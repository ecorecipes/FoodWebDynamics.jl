# FoodWebDynamics.jl

```@docs
FoodWebDynamics
```

The model follows SI §8 of Domínguez-García et al. (2019). The constants the SI leaves open,
and the places where it contradicts its own dataset, are settled against their Dataset S1:
- the metabolic exponent −0.25;
- no metabolic loss for plants;
- the handling-time constant h₀ = 0.4;
- the survival rule `N ≥ floor(0.9 iniN)`;
- diet weights kept after extinctions.

See the docstring of [`BioenergeticParameters`](@ref).

## Management actions, resilience, and decision analysis

Food-web models (`FoodWebModel`, `ATNModel`, `ExtendedATN`, `Community`, `ATNCommunity`)
and [`FoodWebScenario`](@ref) implement the shared `EcologicalInterfaces` verbs
(`with_parameters`, `apply_action`, `simulate`, `outcome`) together with typed management
actions (`HarvestEffort`, `InvasivePredatorRemoval`, `NutrientManagement`,
`MarineProtectedArea`, `PollutantMitigation`, `FoodWebManagementAction`,
`CompositeFoodWebAction`, and `EcologicalInterfaces.no_intervention`) and pluggable
resilience definitions (`AsymptoticResilience`, `TransientReactivity`,
`RecoveryDebtResilience`).

When `DecisionAnalysis.jl` is loaded, the `FoodWebDynamicsDecisionAnalysisExt` extension
provides [`foodweb_utility`](@ref), [`foodweb_decision_problem`](@ref), and
[`foodweb_biomass_survey`](@ref) (`AbstractStudyDesign`) for expected utility, minimax
regret, EVPI, and survey EVSI under common random numbers.
