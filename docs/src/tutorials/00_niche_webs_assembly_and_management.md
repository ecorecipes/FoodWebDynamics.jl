# Niche webs, community assembly, Jacobian stability, and management decisions
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [1. Generating a niche-model food
  web](#1-generating-a-niche-model-food-web)
- [2. Bioenergetic community assembly and analytic
  Jacobian](#2-bioenergetic-community-assembly-and-analytic-jacobian)
  - [Perturbations via `ResilienceCore` community
    verbs](#perturbations-via-resiliencecore-community-verbs)
- [3. Management actions and decision analysis under
  uncertainty](#3-management-actions-and-decision-analysis-under-uncertainty)
- [References](#references)

## Overview

This introductory tutorial walks through the core `FoodWebDynamics.jl`
workflow from network structure to management decisions:

1.  **Niche-model food webs** (`niche_model`, `connectance`, `isbasal`,
    `trophic_levels`);
2.  **Allometric bioenergetic community assembly**
    (`assemble_community`, `richness`, `biomass`);
3.  **Analytic Jacobian & resilience diagnostics** (`jacobian`,
    `linearise`, `ResilienceCore.resilience`,
    `ResilienceCore.reactivity`, and species removal / mortality presses
    via `without_species` and `with_mortality`);
4.  **Management actions and decision analysis** (`FoodWebScenario`,
    `HarvestEffort`, `MarineProtectedArea`, `InvasivePredatorRemoval`,
    `CompositeFoodWebAction`, and the `DecisionAnalysis.jl` extension
    `foodweb_utility`, `foodweb_decision_problem`, `decide`, `evpi`).

## Setup

``` julia
using FoodWebDynamics
using DecisionAnalysis
using EcologicalInterfaces
using ResilienceCore
using LinearAlgebra
using Plots
using Printf
using Random: Xoshiro
```

## 1. Generating a niche-model food web

The niche model of Williams & Martinez (2000) draws a directed feeding
matrix with target richness $S$ and expected directed connectance $C$.

``` julia
rng = Xoshiro(2026)
web = niche_model(rng, 20, 0.15)
tl = trophic_levels(web)

println("Niche web:")
println("  Richness S        = ", richness(web))
println("  Connectance C     = ", round(connectance(web); digits = 3))
println("  Basal species     = ", count(isbasal(web)))
if tl !== nothing
    println("  Max trophic level = ", round(maximum(tl); digits = 2))
end
```

    Niche web:
      Richness S        = 20
      Connectance C     = 0.105
      Basal species     = 6
      Max trophic level = 4.0

## 2. Bioenergetic community assembly and analytic Jacobian

`assemble_community` draws niche webs and allometric exponents,
integrates the bioenergetic ODE to equilibrium, polishes the steady
state with Newton’s method, and retains communities meeting the survival
and coexistence filters of Domínguez-García, Dakos & Kéfi (2019).

``` julia
c, attempts = let rng_asm = Xoshiro(1), k = 0, comm = nothing
    while comm === nothing
        k += 1
        comm, _ = assemble_community(rng_asm, 15)
    end
    comm, k
end

J = jacobian(c)
eigs = eigvals(J)
λ_dom = maximum(real, eigs)
op = linearise(c)

@printf "Assembled community in %d attempt(s):\n" attempts
@printf "  Persisting richness = %d / %d\n" richness(c) c.initial_richness
@printf "  Total biomass       = %.3f\n" sum(biomass(c))
@printf "  Dominant Re(λ)      = %.5f\n" λ_dom
@printf "  Resilience (-Re λ₁) = %.5f\n" ResilienceCore.resilience(op)
@printf "  Reactivity          = %.5f\n" ResilienceCore.reactivity(op)
```

    Assembled community in 7 attempt(s):
      Persisting richness = 15 / 15
      Total biomass       = 4.911
      Dominant Re(λ)      = -0.01074
      Resilience (-Re λ₁) = 0.01074
      Reactivity          = 0.86235

Let’s inspect the eigenvalue spectrum of the analytic Jacobian alongside
the trophic-level distribution of persisting species biomass.

``` julia
tl_c = trophic_levels(c.model.web; alive = c.model.alive)
alive_idx = findall(c.model.alive)

p1 = scatter(real.(eigs), imag.(eigs);
             xlabel = "Re(λ)", ylabel = "Im(λ)",
             title = "Analytic Jacobian spectrum",
             color = :steelblue, ms = 5, legend = false)
vline!(p1, [0.0]; color = :crimson, ls = :dash, lw = 1.5)

p2 = scatter(tl_c[alive_idx], c.B[alive_idx];
             xlabel = "Trophic level", ylabel = "Equilibrium biomass",
             title = "Persisting species biomass",
             color = :forestgreen, ms = 6, legend = false)

plot(p1, p2; layout = (1, 2), size = (860, 340))
```

![](00_niche_webs_assembly_and_management_files/figure-commonmark/cell-5-output-1.svg)

### Perturbations via `ResilienceCore` community verbs

A `Community` implements `with_mortality` (press perturbation) and
`without_species` (primary extinction), letting us compare how the
ecosystem responds to losing a top predator versus a mortality press:

``` julia
top_sp = alive_idx[argmax(tl_c[alive_idx])]
c_pressed = with_mortality(c, fill(1.10, length(c.B)))
c_removed = without_species(c, top_sp)

@printf "Baseline biomass:                    %.3f (richness = %d)\n" sum(biomass(c)) richness(c)
@printf "After +10%% mortality press:          %.3f (richness = %d)\n" sum(biomass(c_pressed)) richness(c_pressed)
@printf "After removing top predator (sp %d): %.3f (richness = %d)\n" top_sp sum(biomass(c_removed)) richness(c_removed)
```

    Baseline biomass:                    4.911 (richness = 15)
    After +10% mortality press:          4.897 (richness = 15)
    After removing top predator (sp 14): 4.915 (richness = 14)

## 3. Management actions and decision analysis under uncertainty

Loading `DecisionAnalysis.jl` activates the
`FoodWebDynamicsDecisionAnalysisExt` extension. We build a
3-trophic-level Allometric Trophic Network (`scaled_atn`) wrapped in a
`FoodWebScenario` under uncertain basal carrying capacity $K$ (low
vs. high productivity regime) and metabolic rate $x$, and compare four
management policies:

- `:moratorium` (`no_intervention`)
- `:cautious` (`HarvestEffort` + `MarineProtectedArea` via
  `CompositeFoodWebAction`)
- `:intensive` (heavy `HarvestEffort` on consumers)
- `:remove_top` (`InvasivePredatorRemoval` of the top predator)

``` julia
A_chain = Bool[
    false false false;
    true  false false;
    false true  false
]
chain_web = FoodWeb(A_chain)
atn = scaled_atn(chain_web; mass = [1.0, 10.0, 100.0], K = 10.0)
scen = FoodWebScenario(atn; u0 = [3.0, 1.5, 0.5], tspan = (0.0, 40.0))

# Prior uncertainty spanning low- and high-productivity regimes
draws = (;
    K = vcat(fill(2.5, 10), fill(18.0, 10)),
    x = 0.28 .+ 0.08 .* rand(Xoshiro(7), 20),
)

actions = [
    :moratorium => no_intervention,
    :cautious => CompositeFoodWebAction(
        HarvestEffort(0.06; targets = :consumers, cost_per_unit = 1.0),
        MarineProtectedArea(0.35; habitat_boost = 1.15, cost = 0.1),
    ),
    :intensive => HarvestEffort(0.45; targets = :consumers, cost_per_unit = 2.0),
    :remove_top => InvasivePredatorRemoval(3; removal_fraction = 1.0, cost = 0.2),
]

u_obj = foodweb_utility(
    :weighted;
    weights = (; harvest_yield = 0.4, min_guild_biomass = 4.0, persistence = 6.0),
    cost_weight = 1.0,
)

dp = foodweb_decision_problem(
    scen, actions;
    draws = draws,
    utility = u_obj,
    replicates = 1,
    seed = 17,
    baseline = :moratorium,
)

dec_eu = decide(dp, MaxExpectedUtility())
dec_mr = decide(dp, MinimaxRegret())
eu_ests = expected_utility_estimates(dp)
mr_vals = max_regret(dp)
v_evpi = evpi(dp)

println("Expected utility & maximum regret by action:")
for (lbl, eu, mr) in zip(action_labels(dp), eu_ests, mr_vals)
    @printf "  %-12s  E[U] = %7.3f ± %.3f   Max regret = %6.3f\n" string(lbl) eu.value eu.standard_error mr
end
println()
println("Max-expected-utility choice: ", first_choice(dec_eu))
println("Minimax-regret choice:       ", first_choice(dec_mr))
@printf "Expected Value of Perfect Information (EVPI): %.3f\n" v_evpi
```

    Expected utility & maximum regret by action:
      moratorium    E[U] =  12.298 ± 0.633   Max regret =  8.431
      cautious      E[U] =  12.980 ± 0.715   Max regret =  7.545
      intensive     E[U] =  13.389 ± 1.971   Max regret =  5.398
      remove_top    E[U] =   4.870 ± 0.038   Max regret = 19.096

    Max-expected-utility choice: intensive
    Minimax-regret choice:       intensive
    Expected Value of Perfect Information (EVPI): 2.577

``` julia
labels = string.(action_labels(dp))
eu_vals = [e.value for e in eu_ests]
eu_ses  = [e.standard_error for e in eu_ests]

bar(labels, eu_vals; yerror = eu_ses,
    color = [:gray60, :steelblue, :darkorange, :firebrick],
    xlabel = "Management action", ylabel = "Expected utility",
    title = "Food-web management under productivity uncertainty (EVPI = $(round(v_evpi; digits = 2)))",
    legend = false)
```

![](00_niche_webs_assembly_and_management_files/figure-commonmark/cell-8-output-1.svg)

Because the optimal policy depends on whether the ecosystem is in the
low- or high-productivity regime, EVPI is strictly positive — motivating
pre-decision monitoring (which can be valued with
`foodweb_biomass_survey` and `DecisionAnalysis.evsi`).

## References

- Domínguez-García, V., Dakos, V., & Kéfi, S. (2019). Unveiling
  dimensions of stability in complex ecological networks. *PNAS*,
  116(51), 25714–25720.
- Williams, R. J., & Martinez, N. D. (2000). Simple rules yield complex
  food webs. *Nature*, 404, 180–183.
