# API Reference

## Food webs

```@docs
FoodWeb
niche_model
richness
connectance
isbasal
trophic_levels
```

## The bioenergetic model

```@docs
BioenergeticParameters
AllometricExponents
draw_exponents
FoodWebModel
kill!
set_mortality!
rhs!
jacobian!
jacobian
reaction_network
```

## Assembly and perturbation

```@docs
SteadyStateOptions
settle!
polish!
consumers
isolated_plants
Community
biomass
assemble_community
PERTURBATION_STEADY
```

## Observed webs

```@docs
ObservedWeb
read_gateway
trophic_species
relative_masses
```

## Allometric trophic networks

The scaled, unscaled and nutrient models of the ATN family in one general form. Their vector
fields and trajectories agree with ATNr 1.1.2; see `test/test_atnr.jl`.

```@docs
ATNModel
PlantGrowth
LogisticGrowth
NutrientGrowth
atn_rhs!
steady_state!
steady_community
ATNCommunity
scaled_atn
unscaled_atn
nutrient_atn
arrhenius
link_strength
lmatrix_web
to_ode_problem
```

## Adaptive foraging and pollutants

An optional layer over any ATN model; see the vignette `vignettes/01_pollution`.

```@docs
ExtendedATN
initial_state
extended_rhs!
simulate
Pollutant
release
allometric_pollutant
```

## Open composable ATN layers

```@docs
ATNLayer
LayeredATN
biomass_layer
foraging_layer
toxicokinetics_layer
stage_cannibalism_layer
shepherd_recruitment_layer
spatial_refuge_layer
compose_layers
⊕
layer_rhs!
layered_rhs!
state_layout
read_ports
write_ports
open_ports
isclosed
```

## Management actions, scenarios, and decision analysis

Food-web models and [`FoodWebScenario`](@ref) implement the `EcologicalInterfaces` adapter
verbs (`with_parameters`, `apply_action`, `simulate`, `outcome`) and pluggable resilience
evaluation (`evaluate_resilience` for `AsymptoticResilience`, `TransientReactivity`, and
`RecoveryDebtResilience`).

Loading `DecisionAnalysis.jl` activates the `FoodWebDynamicsDecisionAnalysisExt`
weak-dependency extension, providing [`foodweb_utility`](@ref),
[`foodweb_decision_problem`](@ref), and [`foodweb_biomass_survey`](@ref) for expected
utility, minimax regret, EVPI, and survey EVSI with common random numbers.

```@docs
FoodWebScenario
HarvestEffort
InvasivePredatorRemoval
NutrientManagement
MarineProtectedArea
PollutantMitigation
FoodWebManagementAction
CompositeFoodWebAction
foodweb_utility
foodweb_decision_problem
foodweb_biomass_survey
```

## Linearisation and qualitative/matrix extensions

```@docs
linearise
flux_matrix
community_jacobian
sign_diagram
trophic_quotient_naturality
```
