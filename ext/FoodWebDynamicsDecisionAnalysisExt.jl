"""
    FoodWebDynamicsDecisionAnalysisExt

Weak-dependency extension bridging `FoodWebDynamics.jl` and `DecisionAnalysis.jl`.
Provides:
- `FoodWebConservationUtility <: EcologicalInterfaces.AbstractUtility` via
  `foodweb_utility`;
- `foodweb_decision_problem` building a `DecisionAnalysis.DecisionProblem` via
  `DecisionAnalysis.outcomes` (with common random numbers) and `payoff_table`;
- `FoodWebBiomassSurvey <: DecisionAnalysis.AbstractStudyDesign` via
  `foodweb_biomass_survey` supporting `DecisionAnalysis.SummaryStatistics` and
  `DecisionAnalysis.ImportanceSampling` for EVSI.
"""
module FoodWebDynamicsDecisionAnalysisExt

using DecisionAnalysis: DecisionAnalysis, AbstractStudyDesign, DecisionProblem,
                        FunctionUtility, SampleBelief, outcomes, payoff_table
using EcologicalInterfaces: AbstractUtility, NoIntervention, outcome, simulate,
                            with_parameters
using FoodWebDynamics: FoodWebDynamics, CompositeFoodWebAction, FoodWebManagementAction,
                       FoodWebScenario, HarvestEffort, InvasivePredatorRemoval,
                       MarineProtectedArea, NutrientManagement, PollutantMitigation,
                       _FoodWebLike, _norm_tspan
using Random: AbstractRNG, Xoshiro

# ==============================================================================
# 1. FoodWebConservationUtility
# ==============================================================================

"""
    FoodWebConservationUtility <: EcologicalInterfaces.AbstractUtility

Typed food-web utility mapping a simulation outcome `NamedTuple` to a scalar payoff for
`DecisionAnalysis.jl`, optionally deducting `cost_weight * o.management_cost`.

Construct via `FoodWebDynamics.foodweb_utility`. Supports single-metric objectives
(`:total_biomass`, `:richness`, `:persistence`, `:basal_biomass`, `:consumer_biomass`,
`:min_guild_biomass`, `:min_biomass`, `:harvest_yield`, `:mean_trophic_level`), weighted
linear combinations (`metric = :weighted` with `weights`), or custom callables
(`metric = :custom` with `fn`).
"""
struct FoodWebConservationUtility{F} <: AbstractUtility
    metric::Symbol
    weights::Union{Nothing,Vector{Pair{Symbol,Float64}}}
    fn::F
    cost_weight::Float64
    scale::Float64
end

function (u::FoodWebConservationUtility)(o::NamedTuple)
    cost = haskey(o, :management_cost) ? Float64(o.management_cost) : 0.0
    base = if u.metric === :custom
        Float64(u.fn(o))
    elseif u.metric === :weighted
        acc = 0.0
        for (k, w) in u.weights
            haskey(o, k) ||
                throw(ArgumentError("outcome tuple missing required metric :$k (available: $(keys(o)))"))
            acc += w * Float64(o[k])
        end
        acc
    else
        haskey(o, u.metric) ||
            throw(ArgumentError("outcome tuple missing metric :$(u.metric) (available: $(keys(o)))"))
        Float64(o[u.metric])
    end
    return u.scale * base - u.cost_weight * cost
end

function Base.show(io::IO, u::FoodWebConservationUtility)
    print(io, "FoodWebConservationUtility(:", u.metric)
    u.cost_weight == 0.0 || print(io, ", cost_weight=", u.cost_weight)
    u.scale == 1.0 || print(io, ", scale=", u.scale)
    print(io, ")")
    return nothing
end

function _foodweb_utility(metric::Symbol=:total_biomass;
                          weights=nothing,
                          fn=nothing,
                          cost_weight::Real=0.0,
                          scale::Real=1.0)
    sc = Float64(scale)
    (isfinite(sc) && sc > 0.0) ||
        throw(ArgumentError("utility scale must be finite and > 0, got $scale"))
    cw = Float64(cost_weight)
    (isfinite(cw) && cw >= 0.0) ||
        throw(ArgumentError("cost_weight must be finite and >= 0, got $cost_weight"))
    if metric === :custom
        fn === nothing &&
            throw(ArgumentError("metric = :custom requires keyword argument `fn`"))
        return FoodWebConservationUtility(:custom, nothing, fn, cw, sc)
    elseif metric === :weighted
        weights === nothing &&
            throw(ArgumentError("metric = :weighted requires keyword argument `weights`"))
        pairs_vec = Pair{Symbol,Float64}[]
        for (k, v) in pairs(weights)
            fv = Float64(v)
            isfinite(fv) ||
                throw(ArgumentError("weights must be finite, got $k => $v"))
            push!(pairs_vec, Symbol(k) => fv)
        end
        isempty(pairs_vec) &&
            throw(ArgumentError("weights must contain at least one metric => weight pair"))
        return FoodWebConservationUtility(:weighted, pairs_vec, nothing, cw, sc)
    else
        return FoodWebConservationUtility(metric, nothing, nothing, cw, sc)
    end
end

# ==============================================================================
# 2. DecisionProblem builder
# ==============================================================================

function _auto_action_label(item, i::Int)
    if item isa NoIntervention
        return :no_intervention
    elseif item isa FoodWebManagementAction
        return item.name
    elseif item isa HarvestEffort
        return Symbol(:harvest_, i)
    elseif item isa InvasivePredatorRemoval
        return Symbol(:removal_, i)
    elseif item isa NutrientManagement
        return Symbol(:nutrient_, i)
    elseif item isa MarineProtectedArea
        return Symbol(:mpa_, i)
    elseif item isa PollutantMitigation
        return Symbol(:mitigation_, i)
    elseif item isa CompositeFoodWebAction
        return Symbol(:composite_, i)
    else
        return Symbol(:action_, i)
    end
end

function _normalise_actions(actions)
    if actions isa NamedTuple
        return Pair{Symbol,Any}[Symbol(k) => v for (k, v) in pairs(actions)]
    elseif actions isa AbstractDict
        return Pair{Symbol,Any}[Symbol(k) => v for (k, v) in pairs(actions)]
    end
    out = Pair{Symbol,Any}[]
    for (i, item) in enumerate(actions)
        if item isa Pair
            push!(out, Symbol(first(item)) => last(item))
        else
            push!(out, _auto_action_label(item, i) => item)
        end
    end
    return out
end

function _build_belief(draws)
    if draws === nothing
        return SampleBelief([(;)])
    elseif draws isa SampleBelief
        return draws
    else
        return SampleBelief(draws)
    end
end

function _resolve_utility(utility)
    if utility isa AbstractUtility
        return utility
    elseif utility isa Symbol
        return _foodweb_utility(utility)
    else
        return FunctionUtility(o -> Float64(utility(o)); name=:foodweb_custom)
    end
end

function _foodweb_decision_problem(prob::_FoodWebLike, actions;
                                   draws=nothing,
                                   utility=_foodweb_utility(:total_biomass),
                                   replicates::Integer=1,
                                   seed::Integer=1,
                                   baseline=nothing,
                                   feasible=nothing,
                                   belief=nothing,
                                   on_error::Symbol=:throw,
                                   threaded::Bool=false)
    act_pairs = _normalise_actions(actions)
    isempty(act_pairs) && throw(ArgumentError("actions must be non-empty"))
    sample_bel = _build_belief(draws)
    tbl = outcomes(prob, act_pairs, sample_bel;
                   replicates=Int(replicates), seed=Int(seed),
                   on_error=on_error, threaded=threaded)
    u = _resolve_utility(utility)
    payoff = payoff_table(tbl, u)
    bel = belief === nothing ? SampleBelief(tbl) : belief
    base_sym = baseline === nothing ? first(payoff.actions) : Symbol(baseline)
    return DecisionProblem(payoff, bel; feasible, baseline=base_sym)
end

# ==============================================================================
# 3. FoodWebBiomassSurvey (<: DecisionAnalysis.AbstractStudyDesign) for EVSI
# ==============================================================================

const _LOG_SURVEY_FLOOR = 1e-8

"""
    FoodWebBiomassSurvey <: DecisionAnalysis.AbstractStudyDesign

Pre-decision biomass / trophic-guild survey design for food-web value-of-information
analysis (`DecisionAnalysis.evsi`).

Observes `n_samples` independent transects or hauls of the baseline food-web outcome
`metrics` (by default `(:basal_biomass, :consumer_biomass)`), returning the sample-mean
sufficient statistics `(; obs_<metric1>, obs_<metric2>, ...)` on either the log scale
(`log_scale = true`, modelling multiplicative survey error) or the linear scale
(`log_scale = false`). Supports both `DecisionAnalysis.SummaryStatistics` and
`DecisionAnalysis.ImportanceSampling`.
"""
struct FoodWebBiomassSurvey{P<:_FoodWebLike} <: AbstractStudyDesign
    prob::P
    metrics::Vector{Symbol}
    n_samples::Int
    obs_sd::Vector{Float64}
    log_scale::Bool
    survey_tspan::Union{Nothing,Tuple{Float64,Float64}}
    cache::Dict{NamedTuple,Vector{Float64}}
    lock::ReentrantLock
end

function Base.show(io::IO, s::FoodWebBiomassSurvey)
    print(io, "FoodWebBiomassSurvey(metrics=", Tuple(s.metrics), ", n_samples=",
          s.n_samples,
          ", log_scale=", s.log_scale, ")")
    return nothing
end

function _foodweb_biomass_survey(prob::_FoodWebLike;
                                 metrics=(:basal_biomass, :consumer_biomass),
                                 n_samples::Integer=10,
                                 obs_sd::Union{Real,AbstractVector{<:Real}}=0.15,
                                 log_scale::Bool=true,
                                 survey_tspan=nothing)
    mvec = Symbol[Symbol(m) for m in metrics]
    isempty(mvec) && throw(ArgumentError("metrics must be non-empty"))
    allunique(mvec) || throw(ArgumentError("metrics must be distinct, got $mvec"))
    n_samples >= 1 || throw(ArgumentError("n_samples must be at least 1, got $n_samples"))
    sd_vec = if obs_sd isa Real
        fill(Float64(obs_sd), length(mvec))
    else
        length(obs_sd) == length(mvec) ||
            throw(DimensionMismatch("obs_sd length ($(length(obs_sd))) must match metrics length ($(length(mvec)))"))
        Float64.(collect(obs_sd))
    end
    all(x -> isfinite(x) && x > 0.0, sd_vec) ||
        throw(ArgumentError("obs_sd entries must be finite and positive, got $obs_sd"))
    ts = if survey_tspan === nothing
        nothing
    else
        t = _norm_tspan(survey_tspan)
        (isfinite(t[1]) && isfinite(t[2]) && t[2] >= t[1]) ||
            throw(ArgumentError("survey_tspan must be finite with t0 <= t1, got $t"))
        t
    end
    clean_prob = prob isa FoodWebScenario ?
                 FoodWebScenario(prob; process_noise=0.0) : prob
    return FoodWebBiomassSurvey(clean_prob, mvec, Int(n_samples), sd_vec, Bool(log_scale),
                                ts, Dict{NamedTuple,Vector{Float64}}(), ReentrantLock())
end

function _survey_latent_mean(s::FoodWebBiomassSurvey, θ)
    key = NamedTuple(θ)
    cached = lock(s.lock) do
        return get(s.cache, key, nothing)
    end
    cached !== nothing && return cached
    p_θ = with_parameters(s.prob, key)
    if s.survey_tspan !== nothing
        p_θ = FoodWebScenario(p_θ; tspan=s.survey_tspan)
    end
    o = outcome(p_θ, simulate(p_θ; rng=Xoshiro(1)))
    μ = Vector{Float64}(undef, length(s.metrics))
    for (i, m) in enumerate(s.metrics)
        haskey(o, m) ||
            throw(ArgumentError("outcome tuple $(keys(o)) has no metric :$m"))
        v = Float64(getproperty(o, m))
        μ[i] = s.log_scale ? log(max(v, _LOG_SURVEY_FLOOR)) : v
    end
    lock(s.lock) do
        return s.cache[key] = μ
    end
    return μ
end

function DecisionAnalysis.simulate_study(rng::AbstractRNG, s::FoodWebBiomassSurvey, θ)
    μ = _survey_latent_mean(s, θ)
    inv_sqrtn = 1.0 / sqrt(Float64(s.n_samples))
    vals = Tuple(μ[i] + s.obs_sd[i] * inv_sqrtn * randn(rng) for i in eachindex(s.metrics))
    names = Tuple(Symbol(:obs_, m) for m in s.metrics)
    return NamedTuple{names}(vals)
end

function DecisionAnalysis.study_loglikelihood(s::FoodWebBiomassSurvey, data::NamedTuple, θ)
    μ = _survey_latent_mean(s, θ)
    ll = 0.0
    n = Float64(s.n_samples)
    @inbounds for (i, m) in enumerate(s.metrics)
        k = Symbol(:obs_, m)
        haskey(data, k) ||
            throw(ArgumentError("survey data $(keys(data)) missing expected field :$k"))
        d = Float64(getproperty(data, k)) - μ[i]
        sd = s.obs_sd[i]
        ll -= 0.5 * n * (d * d) / (sd * sd)
    end
    return ll
end

function DecisionAnalysis.study_posterior(::AbstractRNG, ::FoodWebBiomassSurvey, data,
                                          prior; draws::Integer=1000)
    throw(ArgumentError("FoodWebBiomassSurvey has no closed-form conjugate posterior; " *
                        "use SummaryStatistics or ImportanceSampling"))
end

end # module FoodWebDynamicsDecisionAnalysisExt
