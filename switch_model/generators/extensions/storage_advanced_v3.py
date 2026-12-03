# Copyright (c) 2016-2017 The Switch Authors. All rights reserved.
# Licensed under the Apache License, Version 2.0, which is in the LICENSE file.

"""
This module defines storage technologies. It builds on top of generic
generators, adding components for deciding how much energy to build into
storage, when to charge, energy accounting, etc.

INPUT FILE FORMAT
    Import storage parameters. Optional columns are noted with a *.

    generation_projects_info.csv
        GENERATION_PROJECT, ...
        gen_storage_efficiency, gen_discharge_efficiency*, gen_store_to_release_ratio*,
        gen_storage_energy_to_power_ratio*, gen_storage_max_cycles_per_year*
        gen_self_discharge_rate*, gen_land_use_rate*

    # TODO: maybe move the columns above to a storage_gen_info file to avoid the weird index
    # reading and avoid having to create these extra columns for all projects;
    # Alternatively, say that these values are specified for _all_ projects (maybe with None
    # as default) and then define STORAGE_GENS as the subset of projects for which
    # gen_storage_efficiency has been specified, then require valid settings for all
    # STORAGE_GENS.

    gen_build_costs.csv
        GENERATION_PROJECT, build_year, ...
        gen_storage_energy_overnight_cost

    gen_build_predetermined.csv
        GENERATION_PROJECT, build_year, ...,
        gen_predetermined_storage_energy_mwh*

"""
import math

import pandas as pd
from scipy import fft

from pyomo.environ import *
import os, collections
from switch_model.financials import capital_recovery_factor as crf
from switch_model.tools.graph import graph

dependencies = (
    "switch_model.timescales",
    "switch_model.balancing.load_zones",
    "switch_model.financials",
    "switch_model.energy_sources.properties",
    "switch_model.generators.core.build",
    "switch_model.generators.core.dispatch",
)


def define_components(mod):
    """

    STORAGE_GENS is the subset of projects that can provide energy storage.

    STORAGE_GEN_BLD_YRS is the subset of GEN_BLD_YRS, restricted
    to storage projects.

    gen_storage_efficiency[STORAGE_GENS] describes the round trip
    efficiency of a storage technology. A storage technology that is 75
    percent efficient would have a storage_efficiency of .75. If 1 MWh
    was stored in such a storage project, 750 kWh would be available for
    extraction later. Internal leakage or energy dissipation of storage
    technologies is assumed to be neglible, which is consistent with
    short-duration storage technologies currently on the market which
    tend to consume stored power within 1 day. If a given storage
    technology has significant internal discharge when it stores power
    for extended time perios, then those behaviors will need to be
    modeled in more detail.

    gen_discharge_efficiency[STORAGE_GENS] describes the efficiency during
    discharging. A discharge efficiency of 0.90 means that 90% of the energy
    stored reaches the grid during discharging. Note that gen_storage_efficiency
    is the efficiency while charging. To only specify the round trip efficiency
    set gen_storage_efficiency to the round trip efficiency and leave this
    parameter at its default of 1.

    gen_store_to_release_ratio[STORAGE_GENS] describes the maximum rate
    that energy can be stored, expressed as a ratio of discharge power
    capacity. This is an optional parameter and will default to 1. If a
    storage project has 1 MW of dischage capacity and a gen_store_to_release_ratio
    of 1.2, then it can consume up to 1.2 MW of power while charging.

    gen_storage_energy_to_power_ratio[STORAGE_GENS], if specified, restricts
    the storage capacity (in MWh) to be a fixed multiple of the output
    power (in MW), i.e., specifies a particular number of hours of
    storage capacity. Omit this column or specify "." to allow Switch
    to choose the energy/power ratio. (Note: gen_storage_energy_overnight_cost
    or gen_overnight_cost should often be set to 0 when using this.)

    gen_storage_max_cycles_per_year[STORAGE_GENS], if specified, restricts
    the number of charge/discharge cycles each storage project can perform
    per year; one cycle is defined as discharging an amount of energy
    equal to the storage capacity of the project.

    gen_self_discharge_rate[STORAGE_GENS] is the fraction of the charge that is lost
    over a day. This is used for certain types of storage such as thermal energy
    storage that slowly loses its charge over time. Default is 0 (no self discharge).

    gen_land_use_rate[STORAGE_GENS] is the amount of land used in square meters per MWh
    of storage for the given storage technology. Defaults to 0.

    gen_storage_energy_overnight_cost[(g, bld_yr) in
    STORAGE_GEN_BLD_YRS] is the overnight capital cost per MWh of
    energy capacity for building the given storage technology installed in the
    given investment period. This is only defined for storage technologies.
    Note that this describes the energy component and the overnight_cost
    describes the power component.

    gen_predetermined_storage_energy_mwh[(g, bld_yr) in
    PREDETERMINED_GEN_BLD_YRS] is the amount of storage that has either been
    installed previously, or is slated for installation and is not a free
    decision variable. This is analogous to gen_predetermined_cap, but in
    units of energy of storage capacity (MWh) rather than power (MW).

    BuildStorageEnergy[(g, bld_yr) in STORAGE_GEN_BLD_YRS]
    is a decision of how much energy capacity to build onto a storage
    project. This is analogous to BuildGen, but for energy rather than power.

    StorageEnergyInstallCosts[PERIODS] is an expression of the
    annual costs incurred by the BuildStorageEnergy decision.

    StorageEnergyCapacity[g, period] is an expression describing the
    cumulative available energy capacity of BuildStorageEnergy. This is
    analogous to GenCapacity.

    STORAGE_GEN_TPS is the subset of GEN_TPS,
    restricted to storage projects.

    ChargeStorage[(g, t) in STORAGE_GEN_TPS] is a dispatch
    decision of how much to charge a storage project in each timepoint.

    StorageNetCharge[LOAD_ZONE, TIMEPOINT] is an expression describing the
    aggregate impact of ChargeStorage in each load zone and timepoint.

    Charge_Storage_Upper_Limit[(g, t) in STORAGE_GEN_TPS]
    constrains ChargeStorage to available power capacity (accounting for
    gen_store_to_release_ratio)

    StateOfCharge[(g, t) in STORAGE_GEN_TPS] is a variable
    for tracking state of charge. This value stores the state of charge at
    the end of each timepoint for each storage project.

    Track_State_Of_Charge[(g, t) in STORAGE_GEN_TPS] constrains
    StateOfCharge based on the StateOfCharge in the previous timepoint,
    ChargeStorage and DispatchGen.

    State_Of_Charge_Upper_Limit[(g, t) in STORAGE_GEN_TPS]
    constrains StateOfCharge based on installed energy capacity.

    LandUseRate[g, period] is an expression for the amount of land used
    in meters squared for a given storage project during a given period.
    """

    mod.STORAGE_GENS = Set(within=mod.GENERATION_PROJECTS, dimen=1)

    mod.STORAGE_GEN_PERIODS = Set(
        within=mod.GEN_PERIODS,
        initialize=lambda m: [
            (g, p) for g in m.STORAGE_GENS for p in m.PERIODS_FOR_GEN[g]
        ],
    )

    mod.gen_storage_efficiency = Param(
        mod.STORAGE_GENS,
        input_file="generation_projects_info.csv",
        within=PercentFraction,
    )

    mod.storage_lower_bound_duration = Param(
        mod.STORAGE_GENS,
        input_file="generation_projects_info.csv",
        within=NonNegativeReals,
        default=float("inf"),
    )

    mod.storage_upper_bound_duration = Param(
        mod.STORAGE_GENS,
        input_file="generation_projects_info.csv",
        within=NonNegativeReals,
        default=float("inf"),
    )



    mod.STORAGE_COSTSEGS = Set(
        input_file='storage_costsegments.csv',
        input_optional=True,
        dimen=2, validate=lambda m, g, s: (
                g in m.STORAGE_GENS))
    
    mod.STORAGE_DEGRADATION = Set(
        dimen=1,
        within=mod.STORAGE_GENS,
        initialize =lambda m: set(g for (g,s) in m.STORAGE_COSTSEGS)
    )

    def check_duration_in_storage_degradation(m, g):
        return (m.storage_upper_bound_duration[g] == m.storage_lower_bound_duration[g]) and (m.storage_upper_bound_duration[g]!="inf")
    
    mod.require_fixed_duration_for_degradation_modeling = BuildCheck(
        mod.STORAGE_DEGRADATION,
        rule=check_duration_in_storage_degradation
    )

    mod.STORAGE_NODEGRADATION = Set(
        dimen=1,
        within=mod.STORAGE_GENS,
        initialize =lambda m: m.STORAGE_GENS - m.STORAGE_DEGRADATION
    )
  
    mod.storage_dischargeseg_cost = Param(
        mod.STORAGE_COSTSEGS,
        input_file='storage_costsegments.csv',
        input_column="dis_seg_cost",
        within=NonNegativeReals,
        input_optional=True,
        default=0)
    
    mod.storage_chargeseg_cost = Param(
        mod.STORAGE_COSTSEGS,
        input_file='storage_costsegments.csv',
        input_column="ch_seg_cost",
        within=NonNegativeReals,
        input_optional=True,
        default=0)

    mod.fix_initial_soc = Param(
        mod.STORAGE_GENS,
        within=Boolean, 
        default=False,
        input_file="generation_projects_info.csv")
    
    mod.initial_relative_soc = Param(
        mod.STORAGE_NODEGRADATION,
        input_file='generation_projects_info.csv',
        input_column="initial_relative_soc",
        within=NonNegativeReals,
        default=float('inf'))

    mod.initial_relative_soc_by_seg = Param(
        mod.STORAGE_COSTSEGS,
        input_file='storage_costsegments.csv',
        input_column="initial_relative_soc_by_seg",
        within=NonNegativeReals,
        default=float('inf'))
    
    def check_initial_soc(m, g):
        if m.fix_initial_soc[g]==True:
                return 0<= m.initial_relative_soc[g] <= 1
        else:
                return True
        
    def check_initial_soc_by_seg(m, g, s):
        if m.fix_initial_soc[g]==True:
                return 0<= m.initial_relative_soc_by_seg[g,s] <= 1
        else:
                return True    

    mod.require_soc_between_zero_and_one = BuildCheck(
        mod.STORAGE_NODEGRADATION,
        rule=check_initial_soc
    )

    mod.require_soc_by_seg_between_zero_and_one = BuildCheck(
        mod.STORAGE_COSTSEGS,
        rule=check_initial_soc_by_seg
    )

    
    mod.gen_discharge_efficiency = Param(
        mod.STORAGE_GENS,
        within=PercentFraction,
        default=1,
        input_file="generation_projects_info.csv",
        doc="The percent of stored energy that reaches the grid during discharging",
    )

    mod.gen_store_to_release_ratio = Param(
        mod.STORAGE_GENS,
        within=NonNegativeReals,
        input_file="generation_projects_info.csv",
        default=1.0,
    )
     
    mod.gen_storage_max_cycles_per_year = Param(
        mod.STORAGE_GENS,
        within=NonNegativeReals,
        input_file="generation_projects_info.csv",
        default=float("inf"),
    )
    mod.gen_self_discharge_rate = Param(
        mod.STORAGE_GENS,
        within=PercentFraction,
        default=0,
        input_file="generation_projects_info.csv",
        doc="Percent of stored energy lost per day.",
    )
    mod.gen_land_use_rate = Param(
        mod.STORAGE_GENS,
        within=NonNegativeReals,
        default=0,
        input_file="generation_projects_info.csv",
        doc="Meters squared of land used per MWh of storage",
    )

    mod.STORAGE_GEN_BLD_YRS = Set(
        dimen=2,
        initialize=lambda m: [
            (g, bld_yr) for g in m.STORAGE_GENS for bld_yr in m.BLD_YRS_FOR_GEN[g]
        ],
    )
    mod.gen_storage_energy_overnight_cost = Param(
        mod.STORAGE_GEN_BLD_YRS,
        input_file="gen_build_costs.csv",
        within=NonNegativeReals,
    )

    mod.min_data_check("gen_storage_energy_overnight_cost")

    mod.gen_predetermined_storage_energy_mwh = Param(
        mod.PREDETERMINED_GEN_BLD_YRS,
        input_file="gen_build_predetermined.csv",
        within=NonNegativeReals,
    )
    mod.PREDETERMINED_STORAGE_GEN_BLD_YRS = Set(
        initialize=mod.PREDETERMINED_GEN_BLD_YRS,
        filter=lambda m, g, bld_yr: (g, bld_yr)
        in m.gen_predetermined_storage_energy_mwh,
    )

    def bounds_BuildStorageEnergy(m, g, bld_yr):
        if (g, bld_yr) in m.PREDETERMINED_STORAGE_GEN_BLD_YRS:
            return (
                m.gen_predetermined_storage_energy_mwh[g, bld_yr],
                m.gen_predetermined_storage_energy_mwh[g, bld_yr],
            )
        else:
            return (0, None)

    mod.BuildStorageEnergy = Var(
        mod.STORAGE_GEN_BLD_YRS,
        within=NonNegativeReals,
        bounds=bounds_BuildStorageEnergy,
    )

    # Some projects are retired before the first study period, so they
    # don't appear in the objective function or any constraints.
    # In this case, pyomo may leave the variable value undefined even
    # after a solve, instead of assigning a value within the allowed
    # range. This causes errors in the Progressive Hedging code, which
    # expects every variable to have a value after the solve. So as a
    # starting point we assign an appropriate value to all the existing
    # projects here.
    # TODO Don't include projects that are retired in the first study period in
    #   the model in the first place. Same thing in build.py with BuildGen.
    def BuildStorageEnergy_assign_default_value(m, g, bld_yr):
        m.BuildStorageEnergy[g, bld_yr] = m.gen_predetermined_storage_energy_mwh[
            g, bld_yr
        ]

    mod.BuildStorageEnergy_assign_default_value = BuildAction(
        mod.PREDETERMINED_STORAGE_GEN_BLD_YRS,
        rule=BuildStorageEnergy_assign_default_value,
    )

    # Summarize capital costs of energy storage for the objective function
    # Note: A bug in to 2.0.0b3 - 2.0.5, assigned costs that were several times
    # too high
    mod.StorageEnergyFixedCost = Expression(
        mod.PERIODS,
        rule=lambda m, p: sum(
            sum(
                m.BuildStorageEnergy[g, bld_yr]
                * m.gen_storage_energy_overnight_cost[g, bld_yr]
                * crf(m.interest_rate, m.gen_max_age[g])
                for bld_yr in m.BLD_YRS_FOR_GEN_PERIOD[g, p]
            )
            for g in m.STORAGE_GENS
        ),
    )
    mod.Cost_Components_Per_Period.append("StorageEnergyFixedCost")

    mod.StorageEnergyCapacity = Expression(
        mod.STORAGE_GENS,
        mod.PERIODS,
        rule=lambda m, g, period: sum(
            m.BuildStorageEnergy[g, bld_yr]
            for bld_yr in m.BLD_YRS_FOR_GEN_PERIOD[g, period]
        ),
    )

    mod.LandUse = Expression(
        mod.STORAGE_GENS,
        mod.PERIODS,
        rule=lambda m, g, p: m.gen_land_use_rate[g] * m.StorageEnergyCapacity[g, p],
    )

    mod.STORAGE_GEN_TPS = Set(
        dimen=2,
        initialize=lambda m: (
            (g, tp) for g in m.STORAGE_GENS for tp in m.TPS_FOR_GEN[g]
        ),
    )

    mod.STORAGE_DEGRADATION_TPS = Set(
        dimen=2,
        initialize=lambda m: (
            (g, tp) for g in m.STORAGE_DEGRADATION for tp in m.TPS_FOR_GEN[g]
        ),
    ) 

    mod.STORAGE_NODEGRADATION_TPS = Set(
        dimen=2,
        initialize=lambda m: (
            (g, tp) for g in m.STORAGE_NODEGRADATION for tp in m.TPS_FOR_GEN[g]
        ),
    ) 

    mod.SEG_IN_STORAGE = Set(
        mod.STORAGE_DEGRADATION,
        initialize=lambda m, gen: (
            sg for (g,sg) in m.STORAGE_COSTSEGS if g==gen
        ))

    mod.storage_numberseg = Param(
        mod.STORAGE_DEGRADATION,
        initialize=lambda m, g: (
            max(m.SEG_IN_STORAGE[g])))
    
    mod.STORAGE_TPS_SEG = Set(
        dimen=3,
        initialize=lambda m: (
            (g, tp, sg) for (g,sg) in m.STORAGE_COSTSEGS for tp in m.TPS_FOR_GEN[g]),
    )

    mod.ChargeStorage = Var(mod.STORAGE_GEN_TPS, within=NonNegativeReals)

    mod.ChargeStorageBySeg = Var(mod.STORAGE_TPS_SEG, within=NonNegativeReals)

    mod.DischargeStorageBySeg = Var(mod.STORAGE_TPS_SEG, within=NonNegativeReals)

    mod.Total_Discharge = Constraint(mod.STORAGE_DEGRADATION_TPS , rule=lambda m,g,t: m.DispatchGen[g, t] == sum(m.DischargeStorageBySeg[g,t,s] for s in m.SEG_IN_STORAGE[g]))    

    mod.Total_Charge = Constraint(mod.STORAGE_DEGRADATION_TPS , rule=lambda m,g,t: m.ChargeStorage[g, t] == sum(m.ChargeStorageBySeg[g,t,s] for s in m.SEG_IN_STORAGE[g]))    

    mod.StorageDischarge_DegradationCost_per_Storage = Expression(
        mod.STORAGE_DEGRADATION_TPS,
        rule=lambda m, g, t: sum( m.DischargeStorageBySeg[g, t, s]*m.storage_dischargeseg_cost[g,s] for s in m.SEG_IN_STORAGE[g]),
    )

    mod.StorageCharge_DegradationCost_per_Storage = Expression(
        mod.STORAGE_DEGRADATION_TPS,
        rule=lambda m, g, t: sum( m.ChargeStorageBySeg[g, t, s]*m.storage_chargeseg_cost[g,s] for s in m.SEG_IN_STORAGE[g]),
    )

    mod.Storage_DegradationCost_per_Storage = Expression(
        mod.STORAGE_DEGRADATION_TPS,
        rule=lambda m, g, t: m.StorageDischarge_DegradationCost_per_Storage[g,t] + m.StorageCharge_DegradationCost_per_Storage[g,t])
    
    mod.Storage_DegradationCostTP = Expression(
        mod.TIMEPOINTS,
        rule=lambda m,t: sum(m.Storage_DegradationCost_per_Storage[g,t] for g in m.STORAGE_DEGRADATION if t in m.TPS_FOR_GEN[g])
    )

    mod.Cost_Components_Per_TP.append('Storage_DegradationCostTP')

    # Summarize storage charging for the energy balance equations
    # TODO: rename this StorageTotalCharging or similar (to indicate it's a
    # sum for a zone, not a net quantity for a project)
    def rule(m, z, t):
        # Construct and cache a set for summation as needed
        if not hasattr(m, "Storage_Charge_Summation_dict"):
            m.Storage_Charge_Summation_dict = collections.defaultdict(set)
            for g, t2 in m.STORAGE_GEN_TPS:
                z2 = m.gen_load_zone[g]
                m.Storage_Charge_Summation_dict[z2, t2].add(g)
        # Use pop to free memory
        relevant_projects = m.Storage_Charge_Summation_dict.pop((z, t), {})
        return sum(m.ChargeStorage[g, t] for g in relevant_projects)

    mod.StorageNetCharge = Expression(mod.LOAD_ZONES, mod.TIMEPOINTS, rule=rule)
    # Register net charging with zonal energy balance. Discharging is already
    # covered by DispatchGen.
    mod.Zone_Power_Withdrawals.append("StorageNetCharge")

    # use fixed energy/power ratio (# hours of capacity) when specified
    #mod.Enforce_Fixed_Energy_Storage_Ratio = Constraint(
    #    mod.STORAGE_GEN_BLD_YRS,
    #    rule=lambda m, g, y: Constraint.Skip
    #    if m.gen_storage_energy_to_power_ratio[g] == float("inf")  # no value specified
    #    else (
    #        m.BuildStorageEnergy[g, y]
    #        == m.gen_storage_energy_to_power_ratio[g] * m.BuildGen[g, y]
    #    ),
    #)

    def storage_duration_bounds_rule(m, g, y):
        if ((m.storage_upper_bound_duration[g]==m.storage_lower_bound_duration[g]) and (m.storage_upper_bound_duration[g]==float('inf'))):
            return Constraint.Skip
        elif ((m.storage_upper_bound_duration[g]==m.storage_lower_bound_duration[g]) and (m.storage_upper_bound_duration[g]!=float('inf'))):
            return (m.BuildStorageEnergy[g, y]
                    == m.storage_upper_bound_duration[g] * m.BuildGen[g, y])
        elif (m.storage_upper_bound_duration[g]!=m.storage_lower_bound_duration[g]):
            if m.storage_upper_bound_duration[g]!=float('inf'):
                return m.BuildStorageEnergy[g, y] <= m.storage_upper_bound_duration[g] * m.BuildGen[g, y]
            elif m.storage_lower_bound_duration[g]!=float('inf'):
                return m.BuildStorageEnergy[g, y] >= m.storage_lower_bound_duration[g] * m.BuildGen[g, y]
        
    mod.Enfore_Storage_Duration = Constraint(
        mod.STORAGE_GEN_BLD_YRS,
        rule=storage_duration_bounds_rule)


    mod.Charge_Storage_Upper_Limit_by_Segment = Constraint(
        mod.STORAGE_TPS_SEG, rule=lambda m, g, t, s: m.ChargeStorageBySeg[g, t, s] <= m.DispatchUpperLimit[g, t] * m.gen_store_to_release_ratio[g] / m.storage_upper_bound_duration[g]
    )

    mod.Discharge_Storage_Upper_Limit_by_Segment = Constraint(
        mod.STORAGE_TPS_SEG, rule=lambda m, g, t, s:  m.DischargeStorageBySeg[g, t, s] <= m.DispatchUpperLimit[g, t] * m.gen_store_to_release_ratio[g] / m.storage_upper_bound_duration[g]
    )

    mod.Charge_Storage_Upper_Limit = Constraint(
        mod.STORAGE_NODEGRADATION_TPS, rule=lambda m,g,t : m.ChargeStorage[g, t]<= m.DispatchUpperLimit[g, t] * m.gen_store_to_release_ratio[g])

    mod.StateOfChargeBySeg = Var(mod.STORAGE_TPS_SEG, within=NonNegativeReals)

    mod.StateOfCharge = Var(mod.STORAGE_GEN_TPS, within=NonNegativeReals)

    mod.Sum_StateOfChargeBySeg = Constraint(mod.STORAGE_DEGRADATION_TPS, rule=lambda m,g,t:  m.StateOfCharge[g,t] == sum(m.StateOfChargeBySeg[g,t,s] for s in m.SEG_IN_STORAGE[g]))

    mod.StorageFlowBySeg = Expression(
        mod.STORAGE_TPS_SEG,
        rule=lambda m, g, t, s: m.ChargeStorageBySeg[g, t, s] * m.gen_storage_efficiency[g]
        - m.DischargeStorageBySeg[g, t, s] / m.gen_discharge_efficiency[g],
    )

    mod.StorageFlow = Expression(
        mod.STORAGE_NODEGRADATION_TPS,
        rule=lambda m, g, t: m.ChargeStorage[g, t] * m.gen_storage_efficiency[g]
        - m.DispatchGen[g, t] / m.gen_discharge_efficiency[g],
    )


    def Track_State_Of_Charge_by_Segment_rule(m, g, t, s):
        storage_efficiency = 1 - m.gen_self_discharge_rate[g]
        tp_duration_days = m.tp_duration_hrs[t] / 24
        # Energy in storage that remains from the energy in storage at the previous timepoint
        carry_over_energy = (
            m.StateOfChargeBySeg[g, m.tp_previous[t], s]
            * storage_efficiency**tp_duration_days
        )
        # Energy change due to flow in or out of the battery (StorageFlow).
        flow_energy = m.StorageFlowBySeg[g, t, s] * (
            # If there's no decay, it's simply StorageFlow * tp_duration_hrs
            m.tp_duration_hrs[t]
            if storage_efficiency == 1
            else
            # If there is decay, we need to account for energy decay during the timepoint duration.
            # To derive the following expression, simply solve the differential equation:
            # dZ/dt = -rZ + StorageFlow
            # where r is the instantaneous decay rate, Z is the state of charge and t is time.
            # Note that exp(-24r) = (1 - daily_decay_rate).
            24
            * (storage_efficiency**tp_duration_days - 1)
            / math.log(storage_efficiency)
        )

        return m.StateOfChargeBySeg[g, t, s] == carry_over_energy + flow_energy

    mod.Track_State_Of_Charge_By_Segment = Constraint(
        mod.STORAGE_TPS_SEG, rule=Track_State_Of_Charge_by_Segment_rule
    )

    mod.State_Of_Charge_Upper_Limit_by_Segment = Constraint(
        mod.STORAGE_TPS_SEG, rule=lambda m, g, t, s: m.StateOfChargeBySeg[g, t, s] <= m.StorageEnergyCapacity[g, m.tp_period[t]]/m.storage_numberseg[g]
    )

    def Track_State_Of_Charge_rule(m, g, t):
        storage_efficiency = 1 - m.gen_self_discharge_rate[g]
        tp_duration_days = m.tp_duration_hrs[t] / 24
        # Energy in storage that remains from the energy in storage at the previous timepoint
        carry_over_energy = (
            m.StateOfCharge[g, m.tp_previous[t]]
            * storage_efficiency**tp_duration_days
        )
        # Energy change due to flow in or out of the battery (StorageFlow).
        flow_energy = m.StorageFlow[g, t] * (
            # If there's no decay, it's simply StorageFlow * tp_duration_hrs
            m.tp_duration_hrs[t]
            if storage_efficiency == 1
            else
            # If there is decay, we need to account for energy decay during the timepoint duration.
            # To derive the following expression, simply solve the differential equation:
            # dZ/dt = -rZ + StorageFlow
            # where r is the instantaneous decay rate, Z is the state of charge and t is time.
            # Note that exp(-24r) = (1 - daily_decay_rate).
            24
            * (storage_efficiency**tp_duration_days - 1)
            / math.log(storage_efficiency)
        )

        return m.StateOfCharge[g, t] == carry_over_energy + flow_energy

    mod.Track_State_Of_Charge = Constraint(
        mod.STORAGE_NODEGRADATION_TPS, rule=Track_State_Of_Charge_rule
    )

    def State_Of_Charge_Upper_Limit_rule(m, g, t):
        return m.StateOfCharge[g, t] <= m.StorageEnergyCapacity[g, m.tp_period[t]]

    mod.State_Of_Charge_Upper_Limit = Constraint(
        mod.STORAGE_NODEGRADATION_TPS, rule=State_Of_Charge_Upper_Limit_rule
    )
   
    mod.LAST_TPS_IN_STORAGE = Set(
        mod.STORAGE_GENS,
        initialize=lambda m, g: set.intersection( set(m.TPS_IN_TS[ts].last() for ts in m.TIMESERIES), m.TPS_FOR_GEN[g])
        )
    

    mod.STORAGE_LAST_TPS  = Set(
        dimen=2,
        initialize=lambda m: (
            (g, tp)
                for g in m.STORAGE_GENS
                    for tp in m.LAST_TPS_IN_STORAGE[g]))
    
    mod.STORAGE_LAST_TPS_SEG = Set(
        dimen=3,
        initialize= lambda m: (
            (g, tp, s) for (g,s) in m.STORAGE_COSTSEGS for tp in m.LAST_TPS_IN_STORAGE[g]
        )
    )

    mod.Set_Initial_Soc_by_Seg = Constraint(
        mod.STORAGE_LAST_TPS_SEG, rule=lambda m, g, t, s: (m.StateOfChargeBySeg[g, t, s] == m.StorageEnergyCapacity[g, m.tp_period[t]]/m.storage_numberseg[g]*m.initial_relative_soc_by_seg[g,s])
                                                            if ((m.fix_initial_soc[g] == True) and (g in m.STORAGE_DEGRADATION)) else Constraint.Skip)
    
    mod.Set_Initial_Soc = Constraint(
        mod.STORAGE_LAST_TPS, rule=lambda m, g, t: (m.StateOfCharge[g, t] == m.StorageEnergyCapacity[g, m.tp_period[t]]*m.initial_relative_soc[g])
                                                            if ((m.fix_initial_soc[g] == True) and (g in m.STORAGE_NODEGRADATION)) else Constraint.Skip)
  
    # batteries can only complete the specified number of cycles per year, averaged over each period
    mod.Battery_Cycle_Limit = Constraint(
        mod.STORAGE_GEN_PERIODS,
        rule=lambda m, g, p:
        # solvers sometimes perform badly with infinite constraint
        Constraint.Skip
        if m.gen_storage_max_cycles_per_year[g] == float("inf")
        else (
            sum(
                m.DispatchGen[g, tp] * m.tp_duration_hrs[tp]
                for tp in m.TPS_IN_PERIOD[p]
            )
            <= m.gen_storage_max_cycles_per_year[g]
            * m.StorageEnergyCapacity[g, p]
            * m.period_length_years[p]
        ),
    )


def load_inputs(mod, switch_data, inputs_dir):
    # Base the set of storage projects on storage efficiency being specified.
    # TODO: define this in a more normal way
    switch_data.data()["STORAGE_GENS"] = {
        None: list(switch_data.data(name="gen_storage_efficiency").keys())
    }


def post_solve(instance, outdir):
    """
    Export storage build information to storage_builds.csv,
    storage capacity to storage_capacity.csv, and storage
    dispatch info to storage_dispatch.csv
    """
    import switch_model.reporting as reporting

    # Write how much is built each build year for each project to storage_builds.csv
    reporting.write_table(
        instance,
        instance.STORAGE_GEN_BLD_YRS,
        output_file=os.path.join(outdir, "storage_builds.csv"),
        headings=(
            "generation_project",
            "build_year",
            "load_zone",
            "IncrementalPowerCapacityMW",
            "IncrementalEnergyCapacityMWh",
        ),
        values=lambda m, g, bld_yr: (
            g,
            bld_yr,
            m.gen_load_zone[g],
            m.BuildGen[g, bld_yr],
            m.BuildStorageEnergy[g, bld_yr],
        ),
    )
    # Write the total capacity for each project at each period to storage_capacity.csv
    reporting.write_table(
        instance,
        instance.STORAGE_GEN_PERIODS,
        output_file=os.path.join(outdir, "storage_capacity.csv"),
        headings=(
            "generation_project",
            "period",
            "load_zone",
            "OnlinePowerCapacityMW",
            "OnlineEnergyCapacityMWh",
        ),
        values=lambda m, g, p: (
            g,
            p,
            m.gen_load_zone[g],
            m.GenCapacity[g, p],
            m.StorageEnergyCapacity[g, p],
        ),
    )
    # Write how much is dispatched by each project at each time point to storage_dispatch.csv
    reporting.write_table(
        instance,
        instance.STORAGE_GEN_TPS,
        output_file=os.path.join(outdir, "storage_dispatch.csv"),
        # TODO renaming heading to timestamp (and update graphing accordingly)
        headings=(
            "generation_project",
            "timepoint",
            "load_zone",
            "ChargeMW",
            "DischargeMW",
            "StateOfCharge",
        ),
        values=lambda m, g, t: (
            g,
            m.tp_timestamp[t],
            m.gen_load_zone[g],
            m.ChargeStorage[g, t],
            m.DispatchGen[g, t],
            m.StateOfCharge[g, t],
        ),)
    
    reporting.write_table(
        instance,
        instance.STORAGE_TPS_SEG,
        output_file=os.path.join(outdir, "storage_dispatch_by_segment.csv"),
        # TODO renaming heading to timestamp (and update graphing accordingly)
        headings=(
            "generation_project",
            "load_zone",
            "timepoint",
            "segment",
            "ChargeMW",
            "DischargeMW",
            "StateOfCharge",
        ),
        values=lambda m, g, t, s: (
            g,
            m.gen_load_zone[g],
            m.tp_timestamp[t],
            s,
            m.ChargeStorageBySeg[g, t, s],
            m.DischargeStorageBySeg[g, t, s],
            m.StateOfChargeBySeg[g, t, s],
        ),)
    reporting.write_table(
        instance,
        instance.STORAGE_DEGRADATION_TPS,
        output_file=os.path.join(outdir, "storage_cost_by_segment.csv"),
        # TODO renaming heading to timestamp (and update graphing accordingly)
        headings=(
            "generation_project",
            "timepoint",
            "DischargeCost",
            "ChargeCost",
        ),
        values=lambda m, g, t: (
            g,
            m.tp_timestamp[t],
            m.StorageDischarge_DegradationCost_per_Storage[g,t],
            m.StorageCharge_DegradationCost_per_Storage[g,t],
        ),)
