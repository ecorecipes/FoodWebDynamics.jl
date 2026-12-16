"""
    FoodWebDynamics

Food-web structure and dynamics. It covers:

- **Structure:** niche-model webs (Williams & Martinez 2000) and observed GATEWAy webs, which
  can be aggregated into trophic species.
- **Dynamics:** the allometric bioenergetic model, with the calibration that reproduces
  Domínguez-García, Dakos & Kéfi (2019), and the general allometric trophic network (ATN)
  family with adaptive foraging and pollutant bioaccumulation.
- **Assembly:** community assembly as in their SI §8–9.
- **Perturbations and management:** removing species, pressing mortality, harvesting effort,
  marine protected areas, nutrient management, invasive predator removal, and pollutant
  mitigation via `EcologicalInterfaces` verbs and optional `DecisionAnalysis` integration.

A [`Community`](@ref) implements the community interface of ResilienceCore (`state`,
`present_species`, `with_mortality`, `without_species`, `jacobian`), so ResilienceCore's
simulation-based metrics and EcologicalResilience.jl's datasets work on it directly. Food-web
models and [`FoodWebScenario`](@ref) also implement `EcologicalInterfaces` adapter verbs
(`with_parameters`, `apply_action`, `simulate`, `outcome`) and pluggable
`evaluate_resilience` definitions (`AsymptoticResilience`, `TransientReactivity`,
`RecoveryDebtResilience`).
"""
module FoodWebDynamics

using CSV: CSV
using DataFrames: DataFrame, groupby
using EcologicalInterfaces: EcologicalInterfaces, AbstractEcologicalAction, NoIntervention
import EcologicalInterfaces: simulate
using ForwardDiff: ForwardDiff
using LinearAlgebra: I, eigvals, issuccess, lu
using OrdinaryDiffEqTsit5: Tsit5
using Random: Random, AbstractRNG
using ResilienceCore: ResilienceCore
import ResilienceCore: richness, jacobian, state, present_species, with_mortality,
    without_species, linearise, derivation_events, derivation_ledger
using SciMLBase: SciMLBase, ODEFunction, ODEProblem, DiscreteCallback
using Statistics: mean
import StructuredPopulationCore: to_ode_problem

export FoodWeb, niche_model, richness, connectance, isbasal, trophic_levels
export BioenergeticParameters, AllometricExponents, draw_exponents, FoodWebModel, kill!,
    set_mortality!, rhs!, jacobian!, jacobian
export SteadyStateOptions, settle!, polish!, consumers, isolated_plants, Community,
    biomass, assemble_community
export state, present_species, with_mortality, without_species, linearise,
    derivation_events, derivation_ledger, PERTURBATION_STEADY
export ObservedWeb, read_gateway, trophic_species, relative_masses
export reaction_network
export ATNModel, ATNCommunity, AlleeSink, PlantGrowth, LogisticGrowth, NutrientGrowth, atn_rhs!,
    steady_state!, steady_community, scaled_atn, unscaled_atn, nutrient_atn, arrhenius,
    link_strength, lmatrix_web, to_ode_problem
export Pollutant, release, allometric_pollutant, ExtendedATN, initial_state, extended_rhs!,
    simulate
export ATNLayer, LayeredATN, biomass_layer, foraging_layer, toxicokinetics_layer,
    stage_cannibalism_layer, shepherd_recruitment_layer, spatial_refuge_layer,
    compose_layers, ⊕, layer_rhs!, layered_rhs!, state_layout, read_ports, write_ports,
    open_ports, isclosed
export flux_matrix, community_jacobian, sign_diagram, trophic_quotient_naturality,
    flow_network
export FoodWebScenario, HarvestEffort, InvasivePredatorRemoval, NutrientManagement,
    MarineProtectedArea, PollutantMitigation, FoodWebManagementAction,
    CompositeFoodWebAction
export foodweb_utility, foodweb_decision_problem, foodweb_biomass_survey

include("niche.jl")
include("bioenergetic.jl")
include("assembly.jl")
include("community.jl")
include("gateway.jl")
include("atn.jl")
include("extended.jl")
include("layers.jl")
include("resilience.jl")
include("interfaces.jl")

"""
    reaction_network(model::FoodWebModel, B = nothing; name = :foodweb)

The living part of `model` as a Catalyst `ReactionSystem` (requires `using Catalyst`). There is
one species `Bᵢ` per living population, and the reactions are:

- `∅ → Bᵢ` for plant growth;
- `Bᵢ → ∅` for metabolic and natural losses, with a symbolic mortality multiplier `μᵢ`;
- `Bⱼ → eⱼ B_c` for consumer `c` feeding on `j`, with the full functional response as its rate,
  so the assimilation efficiency is a stoichiometry.

`q` and `K` are symbolic too. Returns `(network, species, mortality, u0, parameters)`, where
`u0` maps species to `B` (if given) and `parameters` maps parameters to the model's values.
Its ODEs are those of [`rhs!`](@ref), and its symbolic Jacobian equals [`jacobian!`](@ref).
"""
function reaction_network end

"""
    flux_matrix(model, B; meta = nothing, living_only = true) -> CommunityMatrices.FluxMatrix
    flux_matrix(c::Union{Community,ATNCommunity}; meta = nothing, living_only = true) -> CommunityMatrices.FluxMatrix

Pairwise biomass/energy feeding flux matrix `F` (`F[i, j]` is the rate at which consumer `i`
removes biomass of resource `j`) wrapped as a `CommunityMatrices.FluxMatrix` with full
`MatrixMetadata` (requires `using CommunityMatrices`).
"""
function flux_matrix end

"""
    community_jacobian(model, eq; meta = nothing, living_only = true, t = 0.0) -> CommunityMatrices.Jacobian
    community_jacobian(c::Union{Community,ATNCommunity}; meta = nothing) -> CommunityMatrices.Jacobian

Wrap [`linearise`](@ref)`(model, eq)` as a typed `CommunityMatrices.Jacobian` carrying
`MatrixMetadata` (requires `using CommunityMatrices`).
"""
function community_jacobian end

"""
    sign_diagram(model, eq; atol = 1e-10, taxa = nothing, living_only = true, t = 0.0) -> CausalLoopDiagram
    sign_diagram(c::Union{Community,ATNCommunity}; atol = 1e-10, taxa = nothing) -> CausalLoopDiagram
    sign_diagram(web::FoodWeb; taxa = nothing) -> CausalLoopDiagram
    sign_diagram(w::ObservedWeb) -> CausalLoopDiagram

Extract a `CausalLoopDiagrams.CausalLoopDiagram` from the linearised Jacobian of a food-web model
at `eq` or from a structural feeding web (requires `using CausalLoopDiagrams`). Entry `(i, j)` of
the Jacobian (`∂(duᵢ/dt)/∂uⱼ`) becomes a link from factor `j` to factor `i`.
"""
function sign_diagram end

"""
    trophic_quotient_naturality(model, eq; atol = 1e-10, taxa = nothing, groups = nothing,
                                living_only = true)
    trophic_quotient_naturality(c::Union{Community,ATNCommunity}; atol = 1e-10, taxa = nothing)
    trophic_quotient_naturality(w::ObservedWeb)
    trophic_quotient_naturality(web::FoodWeb; taxa = nothing)

Check whether qualitative sign extraction ([`sign_diagram`](@ref)) commutes with trophic-species
quotienting ([`trophic_species`](@ref)) via `ResilienceCore.check_naturality` (requires
`using CausalLoopDiagrams`).

Compares `CausalLoopDiagrams.coarsen(sign_diagram(model, eq), trophic_map)` (extract signs first,
then push forward in the `Polarity` rig) against `sign_diagram` of the equilibrium-weighted
trophic-lumped Jacobian `L * J * W` (or lumped feeding web). Returns a named tuple carrying both
`strict_report` (`exact::Bool`) and `lax_report` (`lax::Bool`, checking `lumped_sign ⊑ coarsened_sign`
in the `Polarity` subset order), together with `ambiguous_links`, `fine_diagram`,
`coarsened_diagram`, `lumped_diagram`, `trophic_map`, `groups`, and `comparison`.
"""
function trophic_quotient_naturality end

"""
    flow_network(model, u; names = nothing, living_only = false, check_balance = true, balance_atol = 1e-3) -> EcosystemEnergetics.FlowNetwork
    flow_network(c::Union{Community, ATNCommunity}; kwargs...) -> EcosystemEnergetics.FlowNetwork
    flow_network(model, sol::SciMLBase.ODESolution; tmin = nothing, kwargs...) -> EcosystemEnergetics.FlowNetwork

Convert an assembled food-web equilibrium (`Community`, `ATNCommunity`, or `(model, u)`) or
ODE trajectory `(model, sol)` into a mass-balanced `EcosystemEnergetics.FlowNetwork` for
Ecological Network Analysis (`ena_metrics`, `window_of_vitality`, `mixed_trophic_impact`)
(requires `using EcosystemEnergetics`).

Feeding flux `Φ_{c, r}` from resource `r` to consumer `c` is placed in `flows[r, c]`,
unassimilated egestion `(1 - e_r) Φ_{c, r}` and metabolic losses `x_i B_i` enter
`respirations[i]`, non-predatory mortality and Allee sink losses enter `exports[i]`, and
basal primary production enters `inputs[i]`.
"""
function flow_network end

end
