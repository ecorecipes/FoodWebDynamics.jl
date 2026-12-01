# EcologicalInterfaces adapter verbs, typed food-web management actions, pluggable
# resilience dispatches, and DecisionAnalysis extension entry points.

const _BaseFoodWebLike = Union{FoodWebModel,ATNModel,ExtendedATN,Community,ATNCommunity}

_base_model(m::FoodWebModel) = m
_base_model(m::ATNModel) = m
_base_model(x::ExtendedATN) = x.base
_base_model(c::Community) = c.model
_base_model(c::ATNCommunity) = c.model

_norm_tspan(t::Real) = (0.0, Float64(t))
_norm_tspan(t::Tuple{Real,Real}) = (Float64(t[1]), Float64(t[2]))
function _norm_tspan(t)
    throw(ArgumentError("tspan must be a real duration or a (t0, t1) tuple, got $t"))
end

function _validate_nonneg_vec(v, S::Int, name::Symbol)
    vec = if v === nothing
        zeros(Float64, S)
    elseif v isa Real
        fill(Float64(v), S)
    elseif v isa AbstractVector
        length(v) == S ||
            throw(DimensionMismatch("$name must have length $S, got $(length(v))"))
        Float64.(collect(v))
    else
        throw(ArgumentError("$name must be nothing, a real scalar, or a length-$S vector"))
    end
    all(x -> isfinite(x) && x >= 0.0, vec) ||
        throw(ArgumentError("$name entries must be finite and nonnegative"))
    return vec
end

# ==============================================================================
# 1. Typed FoodWebScenario wrapper
# ==============================================================================

"""
    FoodWebScenario(model; u0 = nothing, tspan = (0.0, 100.0), harvest_rate = nothing,
                    extra_mortality = nothing, refuge_fraction = 0.0,
                    management_cost = 0.0, process_noise = 0.0)
    FoodWebScenario(model, u0, tspan)

Immutable scenario wrapper pairing a food-web model (`FoodWebModel`, `ATNModel`,
`ExtendedATN`, `Community`, or `ATNCommunity`) with initial state `u0`, integration
horizon `tspan`, per-species harvest mortality `harvest_rate`, non-harvest culling
mortality `extra_mortality`, marine protected area / refuge fraction `refuge_fraction`
(in `[0, 1]`, scaling effective fishing mortality by `1 - refuge_fraction`), accumulated
`management_cost`, and optional lognormal initial-biomass `process_noise` (default `0.0`,
deterministic).

Implements all `EcologicalInterfaces` adapter verbs (`with_parameters`, `apply_action`,
`simulate`, `outcome`) and pluggable resilience evaluation (`evaluate_resilience`).
"""
struct FoodWebScenario{M<:_BaseFoodWebLike}
    model::M
    u0::Union{Nothing,Vector{Float64}}
    tspan::Tuple{Float64,Float64}
    harvest_rate::Vector{Float64}
    extra_mortality::Vector{Float64}
    refuge_fraction::Float64
    management_cost::Float64
    process_noise::Float64

    function FoodWebScenario(model::M;
                             u0::Union{Nothing,AbstractVector{<:Real}}=nothing,
                             tspan=(0.0, 100.0),
                             harvest_rate=nothing,
                             extra_mortality=nothing,
                             refuge_fraction::Real=0.0,
                             management_cost::Real=0.0,
                             process_noise::Real=0.0) where {M<:_BaseFoodWebLike}
        S = length(_base_model(model).mass)
        ts = _norm_tspan(tspan)
        (isfinite(ts[1]) && isfinite(ts[2]) && ts[2] >= ts[1]) ||
            throw(ArgumentError("tspan must be finite with t0 <= t1, got $ts"))
        u_vec = if u0 === nothing
            nothing
        else
            uv = Float64.(collect(u0))
            all(x -> isfinite(x) && x >= 0.0, uv) ||
                throw(ArgumentError("u0 entries must be finite and nonnegative"))
            uv
        end
        hr = _validate_nonneg_vec(harvest_rate, S, :harvest_rate)
        em = _validate_nonneg_vec(extra_mortality, S, :extra_mortality)
        rf = Float64(refuge_fraction)
        (isfinite(rf) && 0.0 <= rf <= 1.0) ||
            throw(ArgumentError("refuge_fraction must lie in [0, 1], got $refuge_fraction"))
        mc = Float64(management_cost)
        (isfinite(mc) && mc >= 0.0) ||
            throw(ArgumentError("management_cost must be finite and nonnegative, got $management_cost"))
        pn = Float64(process_noise)
        (isfinite(pn) && pn >= 0.0) ||
            throw(ArgumentError("process_noise must be finite and nonnegative, got $process_noise"))
        return new{M}(model, u_vec, ts, hr, em, rf, mc, pn)
    end
end

function FoodWebScenario(model::_BaseFoodWebLike,
                         u0::Union{Nothing,AbstractVector{<:Real}},
                         tspan)
    return FoodWebScenario(model; u0=u0, tspan=tspan)
end

function FoodWebScenario(s::FoodWebScenario;
                         model=s.model,
                         u0=s.u0,
                         tspan=s.tspan,
                         harvest_rate=s.harvest_rate,
                         extra_mortality=s.extra_mortality,
                         refuge_fraction::Real=s.refuge_fraction,
                         management_cost::Real=s.management_cost,
                         process_noise::Real=s.process_noise)
    return FoodWebScenario(model; u0=u0, tspan=tspan, harvest_rate=harvest_rate,
                           extra_mortality=extra_mortality,
                           refuge_fraction=refuge_fraction,
                           management_cost=management_cost,
                           process_noise=process_noise)
end

const _FoodWebLike = Union{_BaseFoodWebLike,FoodWebScenario}

_base_model(s::FoodWebScenario) = _base_model(s.model)
_as_scenario(s::FoodWebScenario) = s
_as_scenario(m::_BaseFoodWebLike) = FoodWebScenario(m)

_effective_harvest(s::FoodWebScenario) = (1.0 - s.refuge_fraction) .* s.harvest_rate
_total_extra_loss(s::FoodWebScenario) = _effective_harvest(s) .+ s.extra_mortality

function Base.show(io::IO, s::FoodWebScenario)
    print(io, "FoodWebScenario(", nameof(typeof(s.model)), ", tspan=", s.tspan)
    if any(!iszero, s.harvest_rate)
        print(io, ", max_harvest=", round(maximum(s.harvest_rate); sigdigits=4))
    end
    s.refuge_fraction > 0.0 && print(io, ", refuge=", round(s.refuge_fraction; sigdigits=4))
    s.management_cost > 0.0 && print(io, ", cost=", round(s.management_cost; sigdigits=4))
    s.process_noise > 0.0 && print(io, ", noise=", round(s.process_noise; sigdigits=4))
    print(io, ")")
    return nothing
end

# ==============================================================================
# 2. Typed food-web management actions (<: AbstractEcologicalAction)
# ==============================================================================

const _HARVEST_TARGETS = (:consumers, :top_predators, :basal, :all)

"""
    HarvestEffort(effort; targets = :consumers, catchability = nothing, cost_per_unit = 0.0)

Management action (`<: EcologicalInterfaces.AbstractEcologicalAction`) setting per-capita
harvesting / fishing effort `effort >= 0` on targeted species.

`targets` may be `:consumers` (default), `:top_predators`, `:basal`, `:all`, a single
species index, or a vector of species indices. Optional `catchability` scales effort per
species (`h_i = effort * q_i` on targeted species; defaults to `1.0`). Adds
`effort * cost_per_unit` to `management_cost`. Effective harvest mortality during simulation
is further scaled by `(1 - refuge_fraction)` when combined with
[`MarineProtectedArea`](@ref).
"""
struct HarvestEffort <: AbstractEcologicalAction
    effort::Float64
    targets::Union{Symbol,Vector{Int}}
    catchability::Union{Nothing,Vector{Float64}}
    cost_per_unit::Float64

    function HarvestEffort(effort::Real;
                           targets::Union{Symbol,Integer,AbstractVector{<:Integer}}=:consumers,
                           catchability::Union{Nothing,AbstractVector{<:Real}}=nothing,
                           cost_per_unit::Real=0.0)
        ef = Float64(effort)
        (isfinite(ef) && ef >= 0.0) ||
            throw(ArgumentError("effort must be finite and nonnegative, got $effort"))
        cu = Float64(cost_per_unit)
        (isfinite(cu) && cu >= 0.0) ||
            throw(ArgumentError("cost_per_unit must be finite and nonnegative, got $cost_per_unit"))
        tgt = if targets isa Symbol
            targets in _HARVEST_TARGETS ||
                throw(ArgumentError("targets symbol must be one of $_HARVEST_TARGETS, got :$targets"))
            targets
        elseif targets isa Integer
            targets >= 1 || throw(ArgumentError("species index must be >= 1, got $targets"))
            Int[Int(targets)]
        else
            idx = unique(Int.(collect(targets)))
            isempty(idx) &&
                throw(ArgumentError("targets must specify at least one species"))
            all(>=(1), idx) || throw(ArgumentError("species indices must be >= 1"))
            idx
        end
        q = if catchability === nothing
            nothing
        else
            qv = Float64.(collect(catchability))
            all(x -> isfinite(x) && x >= 0.0, qv) ||
                throw(ArgumentError("catchability entries must be finite and nonnegative"))
            qv
        end
        return new(ef, tgt, q, cu)
    end
end

"""
    InvasivePredatorRemoval(species; removal_fraction = 1.0, extra_mortality = 0.0,
                            cost = 0.0)

Management action (`<: EcologicalInterfaces.AbstractEcologicalAction`) targeting invasive
predator or consumer species (by single index or vector of indices).

- `removal_fraction = 1.0` (default): full eradication (marks targeted species dead and
  zeroes initial biomass before integration).
- `0 <= removal_fraction < 1.0`: pulse suppression reducing initial biomass of targeted
  species by `removal_fraction`, optionally paired with sustained culling mortality
  `extra_mortality >= 0` (which does not contribute to commercial `harvest_yield`).
- `cost >= 0`: added to `management_cost`.
"""
struct InvasivePredatorRemoval <: AbstractEcologicalAction
    species::Vector{Int}
    removal_fraction::Float64
    extra_mortality::Float64
    cost::Float64

    function InvasivePredatorRemoval(species::Union{Integer,AbstractVector{<:Integer}};
                                     removal_fraction::Real=1.0,
                                     extra_mortality::Real=0.0,
                                     cost::Real=0.0)
        sp = species isa Integer ? Int[Int(species)] : unique(Int.(collect(species)))
        isempty(sp) && throw(ArgumentError("species must specify at least one index"))
        all(>=(1), sp) || throw(ArgumentError("species indices must be >= 1"))
        rf = Float64(removal_fraction)
        (isfinite(rf) && 0.0 <= rf <= 1.0) ||
            throw(ArgumentError("removal_fraction must lie in [0, 1], got $removal_fraction"))
        em = Float64(extra_mortality)
        (isfinite(em) && em >= 0.0) ||
            throw(ArgumentError("extra_mortality must be finite and nonnegative, got $extra_mortality"))
        c = Float64(cost)
        (isfinite(c) && c >= 0.0) ||
            throw(ArgumentError("cost must be finite and nonnegative, got $cost"))
        return new(sp, rf, em, c)
    end
end

"""
    NutrientManagement(; carrying_capacity_scale = 1.0, nutrient_supply_scale = 1.0,
                       turnover_scale = 1.0, growth_rate_scale = 1.0, cost = 0.0)

Management action (`<: EcologicalInterfaces.AbstractEcologicalAction`) adjusting basal
carrying capacity, nutrient loading, turnover, or primary-producer growth rates (for
example eutrophication abatement or habitat fertilisation).

For logistic models (`FoodWebModel`, `ATNModel{LogisticGrowth}`), scales `K` by
`carrying_capacity_scale` and basal `r`/`growth` by `growth_rate_scale`. For explicit
nutrient models (`ATNModel{NutrientGrowth}`), scales `supply` by `nutrient_supply_scale`
(or by `carrying_capacity_scale` when `nutrient_supply_scale == 1.0`), `turnover` by
`turnover_scale`, and basal `r` by `growth_rate_scale`. Adds `cost` to `management_cost`.
"""
struct NutrientManagement <: AbstractEcologicalAction
    carrying_capacity_scale::Float64
    nutrient_supply_scale::Float64
    turnover_scale::Float64
    growth_rate_scale::Float64
    cost::Float64

    function NutrientManagement(; carrying_capacity_scale::Real=1.0,
                                nutrient_supply_scale::Real=1.0,
                                turnover_scale::Real=1.0,
                                growth_rate_scale::Real=1.0,
                                cost::Real=0.0)
        kc = Float64(carrying_capacity_scale)
        ns = Float64(nutrient_supply_scale)
        ts = Float64(turnover_scale)
        gr = Float64(growth_rate_scale)
        c = Float64(cost)
        (isfinite(kc) && kc > 0.0) ||
            throw(ArgumentError("carrying_capacity_scale must be finite and > 0"))
        (isfinite(ns) && ns > 0.0) ||
            throw(ArgumentError("nutrient_supply_scale must be finite and > 0"))
        (isfinite(ts) && ts > 0.0) ||
            throw(ArgumentError("turnover_scale must be finite and > 0"))
        (isfinite(gr) && gr > 0.0) ||
            throw(ArgumentError("growth_rate_scale must be finite and > 0"))
        (isfinite(c) && c >= 0.0) ||
            throw(ArgumentError("cost must be finite and nonnegative"))
        return new(kc, ns, ts, gr, c)
    end
end

"""
    MarineProtectedArea(refuge_fraction; predation_refuge = 0.0, habitat_boost = 1.0,
                        cost = 0.0)

Management action (`<: EcologicalInterfaces.AbstractEcologicalAction`) establishing a marine
protected area or spatial refuge covering fraction `refuge_fraction` in `[0, 1]`.

Reduces effective harvesting mortality by the protected fraction
(`h_eff = (1 - refuge_fraction) * harvest_rate`, composing multiplicatively if multiple
protected areas are stacked). Optionally provides structural prey shelter by scaling
capture/feeding coefficients by `1 - predation_refuge` (`0 <= predation_refuge < 1`),
enhances habitat carrying capacity or nutrient supply by `habitat_boost > 0`, and adds
`cost >= 0` to `management_cost`.
"""
struct MarineProtectedArea <: AbstractEcologicalAction
    refuge_fraction::Float64
    predation_refuge::Float64
    habitat_boost::Float64
    cost::Float64

    function MarineProtectedArea(refuge_fraction::Real;
                                 predation_refuge::Real=0.0,
                                 habitat_boost::Real=1.0,
                                 cost::Real=0.0)
        rf = Float64(refuge_fraction)
        (isfinite(rf) && 0.0 <= rf <= 1.0) ||
            throw(ArgumentError("refuge_fraction must lie in [0, 1], got $refuge_fraction"))
        pr = Float64(predation_refuge)
        (isfinite(pr) && 0.0 <= pr < 1.0) ||
            throw(ArgumentError("predation_refuge must lie in [0, 1), got $predation_refuge"))
        hb = Float64(habitat_boost)
        (isfinite(hb) && hb > 0.0) ||
            throw(ArgumentError("habitat_boost must be finite and > 0, got $habitat_boost"))
        c = Float64(cost)
        (isfinite(c) && c >= 0.0) ||
            throw(ArgumentError("cost must be finite and nonnegative, got $cost"))
        return new(rf, pr, hb, c)
    end
end

"""
    PollutantMitigation(; load_scale = 0.5, decay_scale = 1.0, cost = 0.0)

Management action (`<: EcologicalInterfaces.AbstractEcologicalAction`) mitigating pollutant
contamination in an [`ExtendedATN`](@ref) by scaling the environmental release `load` by
`load_scale >= 0` and environmental `decay` rate by `decay_scale > 0`. On models without a
pollutant, leaves ecological dynamics unchanged while recording `cost >= 0`.
"""
struct PollutantMitigation <: AbstractEcologicalAction
    load_scale::Float64
    decay_scale::Float64
    cost::Float64

    function PollutantMitigation(; load_scale::Real=0.5,
                                 decay_scale::Real=1.0,
                                 cost::Real=0.0)
        ls = Float64(load_scale)
        ds = Float64(decay_scale)
        c = Float64(cost)
        (isfinite(ls) && ls >= 0.0) ||
            throw(ArgumentError("load_scale must be finite and nonnegative"))
        (isfinite(ds) && ds > 0.0) ||
            throw(ArgumentError("decay_scale must be finite and > 0"))
        (isfinite(c) && c >= 0.0) ||
            throw(ArgumentError("cost must be finite and nonnegative"))
        return new(ls, ds, c)
    end
end

"""
    FoodWebManagementAction(name::Symbol, fn; cost = 0.0)

Custom management intervention (`<: EcologicalInterfaces.AbstractEcologicalAction`) applying
pure transformation `fn(prob)` to a food-web model or [`FoodWebScenario`](@ref) and adding
optional `cost >= 0` to `management_cost`.
"""
struct FoodWebManagementAction{F} <: AbstractEcologicalAction
    name::Symbol
    fn::F
    cost::Float64

    function FoodWebManagementAction(name::Union{Symbol,AbstractString}, fn::F;
                                     cost::Real=0.0) where {F}
        c = Float64(cost)
        (isfinite(c) && c >= 0.0) ||
            throw(ArgumentError("cost must be finite and nonnegative"))
        return new{F}(Symbol(name), fn, c)
    end
end

"""
    CompositeFoodWebAction(actions...)
    CompositeFoodWebAction(actions::AbstractVector{<:AbstractEcologicalAction})

Sequential composition of multiple food-web management actions
(`<:` `EcologicalInterfaces.AbstractEcologicalAction`), applied left-to-right via
`EcologicalInterfaces.apply_action`. Useful for evaluating bundled policies such as
combining [`HarvestEffort`](@ref) with [`MarineProtectedArea`](@ref) or
[`NutrientManagement`](@ref).
"""
struct CompositeFoodWebAction <: AbstractEcologicalAction
    actions::Vector{AbstractEcologicalAction}

    function CompositeFoodWebAction(actions::AbstractVector{<:AbstractEcologicalAction})
        isempty(actions) &&
            throw(ArgumentError("CompositeFoodWebAction requires at least one action"))
        return new(AbstractEcologicalAction[a for a in actions])
    end
end

function CompositeFoodWebAction(first::AbstractEcologicalAction,
                                rest::AbstractEcologicalAction...)
    return CompositeFoodWebAction(AbstractEcologicalAction[first, rest...])
end

# ==============================================================================
# 3. to_ode_problem extensions
# ==============================================================================

function _foodweb_ode_problem(m::FoodWebModel, u0::AbstractVector, tspan,
                              extra_loss::Union{Nothing,AbstractVector{Float64}}=nothing)
    u = Vector{Float64}(u0)
    ts = _norm_tspan(tspan)
    if extra_loss === nothing || all(iszero, extra_loss)
        return ODEProblem(ODEFunction{true}(rhs!; jac=jacobian!), u, ts, copy(m))
    end
    loss = copy(extra_loss)
    S = length(m.mass)
    function rhs_h!(du, B, mod, t)
        rhs!(du, B, mod, t)
        @inbounds for i in 1:S
            mod.alive[i] && (du[i] -= loss[i] * B[i])
        end
        return du
    end
    function jac_h!(J, B, mod, t=0.0)
        jacobian!(J, B, mod, t)
        @inbounds for i in 1:S
            mod.alive[i] && (J[i, i] -= loss[i])
        end
        return J
    end
    return ODEProblem(ODEFunction{true}(rhs_h!; jac=jac_h!), u, ts, copy(m))
end

function to_ode_problem(m::FoodWebModel, u0::AbstractVector, tspan)
    return _foodweb_ode_problem(m, u0, tspan)
end
to_ode_problem(c::Community, tspan) = to_ode_problem(c.model, c.B, tspan)
to_ode_problem(c::Community, u0::AbstractVector, tspan) = to_ode_problem(c.model, u0, tspan)
to_ode_problem(c::ATNCommunity, tspan) = to_ode_problem(c.model, c.u, tspan)
function to_ode_problem(c::ATNCommunity, u0::AbstractVector, tspan)
    return to_ode_problem(c.model, u0, tspan)
end

function to_ode_problem(s::FoodWebScenario, u0::AbstractVector=_default_u0(s),
                        tspan=s.tspan)
    loss = _total_extra_loss(s)
    if all(iszero, loss)
        return to_ode_problem(s.model, u0, _norm_tspan(tspan))
    end
    ts = _norm_tspan(tspan)
    if s.model isa FoodWebModel
        return _foodweb_ode_problem(s.model, u0, ts, loss)
    elseif s.model isa Community
        return _foodweb_ode_problem(s.model.model, u0, ts, loss)
    elseif s.model isa Union{ATNModel,ATNCommunity}
        m = copy(_base_model(s.model))
        S = length(m.mass)
        lcopy = copy(loss)
        function atn_rhs_h!(du, u, p, t)
            atn_rhs!(du, u, p, t)
            @inbounds for i in 1:S
                p.alive[i] && (du[i] -= lcopy[i] * u[i])
            end
            return du
        end
        return ODEProblem(ODEFunction{true}(atn_rhs_h!), Vector{Float64}(u0), ts, m)
    elseif s.model isa ExtendedATN
        x = ExtendedATN(copy(s.model.base), s.model.links, s.model.adaptation,
                        s.model.pollutant, s.model.avoidance)
        S, _, _, ie = offsets(x)
        lcopy = copy(loss)
        function ext_rhs_h!(du, u, y, t)
            extended_rhs!(du, u, y, t)
            @inbounds for i in 1:S
                if y.base.alive[i]
                    du[i] -= lcopy[i] * u[i]
                    y.pollutant === nothing || (du[ie + 1 + i] -= lcopy[i] * u[ie + 1 + i])
                end
            end
            return du
        end
        return ODEProblem(ODEFunction{true}(ext_rhs_h!), Vector{Float64}(u0), ts, x)
    end
    return to_ode_problem(s.model, u0, ts)
end

# ==============================================================================
# 4. Helper copy & parameter updaters
# ==============================================================================

_as_species_vec(v::Real, S::Int) = fill(Float64(v), S)
function _as_species_vec(v::AbstractVector, S::Int)
    length(v) == S || throw(DimensionMismatch("expected length $S, got $(length(v))"))
    return Vector{Float64}(v)
end

function _update_bioenergetic_params(p::BioenergeticParameters, updates::Dict{Symbol,Any})
    kw = Dict{Symbol,Any}(f => getfield(p, f) for f in fieldnames(BioenergeticParameters))
    for (k, v) in updates
        kw[k] = v
    end
    return BioenergeticParameters(; kw...)
end

copy_if_vec(x::AbstractVector) = copy(x)
copy_if_vec(x) = x

function _update_pollutant(pol::Pollutant, θ::NamedTuple, S::Int)
    kw = Dict{Symbol,Any}(f => copy_if_vec(getfield(pol, f)) for f in fieldnames(Pollutant))
    for (k, v) in pairs(θ)
        haskey(kw, k) || throw(ArgumentError("Pollutant has no field :$k"))
        if k in (:uptake, :depuration, :sensitivity)
            kw[k] = _as_species_vec(v, S)
        else
            kw[k] = Float64(v)
        end
    end
    return Pollutant(; kw...)
end

const _POLLUTANT_FIELDS = fieldnames(Pollutant)
const _BIOENERGETIC_FIELDS = fieldnames(BioenergeticParameters)

function _copy_foodweb_deep(m::FoodWebModel)
    S = length(m.mass)
    return FoodWebModel(m.web, m.params, m.exponents, copy(m.trophic_level), copy(m.mass),
                        copy(m.basal), copy(m.growth), copy(m.metabolism),
                        copy(m.base_mortality), copy(m.mortality), copy(m.efficiency),
                        copy(m.attack), copy(m.handling), [copy(r) for r in m.resources],
                        copy(m.alive), copy(m.w), copy(m.threshold), zeros(S), zeros(S),
                        zeros(S), [copy(a) for a in m.link_attack],
                        [copy(a) for a in m.link_ah])
end

function _copy_atn_deep(m::ATNModel)
    g = m.growth isa LogisticGrowth ?
        LogisticGrowth(copy(m.growth.r), copy(m.growth.K), copy(m.growth.α)) :
        NutrientGrowth(copy(m.growth.r), copy(m.growth.K), copy(m.growth.v),
                       copy(m.growth.supply), m.growth.turnover)
    return ATNModel(m.web, copy(m.mass), copy(m.basal), g, copy(m.metabolism),
                    copy(m.base_mortality), copy(m.mortality), copy(m.rate),
                    copy(m.numerator), copy(m.denominator), copy(m.half_saturation),
                    copy(m.interference), copy(m.hill), copy(m.efficiency),
                    copy(m.alive), copy(m.threshold), [copy(r) for r in m.resources])
end

function _copy_model_deep(m::FoodWebModel)
    return _copy_foodweb_deep(m)
end
_copy_model_deep(m::ATNModel) = _copy_atn_deep(m)
function _copy_model_deep(x::ExtendedATN)
    pol = x.pollutant === nothing ? nothing :
          Pollutant(copy(x.pollutant.uptake), copy(x.pollutant.depuration),
                    copy(x.pollutant.sensitivity), x.pollutant.assimilation,
                    x.pollutant.decay, x.pollutant.load, x.pollutant.peak,
                    x.pollutant.width)
    return ExtendedATN(_copy_atn_deep(x.base), copy(x.links), x.adaptation, pol,
                       x.avoidance)
end
function _copy_model_deep(c::Community)
    return Community(_copy_foodweb_deep(c.model), copy(c.B), c.initial_richness,
                     c.dynamic_richness)
end
function _copy_model_deep(c::ATNCommunity)
    return ATNCommunity(_copy_atn_deep(c.model), copy(c.u))
end

function _update_foodweb_model(m::FoodWebModel, θ::NamedTuple)
    S = length(m.mass)
    bp_updates = Dict{Symbol,Any}()
    direct = Pair{Symbol,Any}[]
    for (k, v) in pairs(θ)
        if k in _BIOENERGETIC_FIELDS
            bp_updates[k] = v
        elseif k in (:r, :growth, :x, :metabolism, :mortality, :base_mortality, :threshold)
            push!(direct, k => v)
        else
            throw(ArgumentError("unknown parameter :$k for FoodWebModel"))
        end
    end
    m2 = if isempty(bp_updates)
        _copy_foodweb_deep(m)
    else
        new_p = _update_bioenergetic_params(m.params, bp_updates)
        mass_arg = haskey(bp_updates, :Z) ? nothing : m.mass
        rebuilt = FoodWebModel(m.web, new_p, m.exponents; mass=mass_arg)
        copyto!(rebuilt.alive, m.alive)
        copyto!(rebuilt.mortality, m.mortality)
        update_diets!(rebuilt)
        rebuilt
    end
    for (k, v) in direct
        if k === :r || k === :growth
            if v isa Real
                for i in 1:S
                    m2.growth[i] = m2.basal[i] ? Float64(v) : 0.0
                end
            else
                copyto!(m2.growth, _as_species_vec(v, S))
            end
        elseif k === :x || k === :metabolism
            if v isa Real
                for i in 1:S
                    m2.metabolism[i] = (m2.basal[i] && !m2.params.plant_metabolism) ? 0.0 :
                                       Float64(v) * m2.mass[i]^m2.params.metabolic_exponent
                end
            else
                copyto!(m2.metabolism, _as_species_vec(v, S))
            end
        elseif k === :mortality
            set_mortality!(m2, v)
        elseif k === :base_mortality
            copyto!(m2.base_mortality, _as_species_vec(v, S))
        elseif k === :threshold
            copyto!(m2.threshold, _as_species_vec(v, S))
        end
    end
    return m2
end

function _update_atn_model(m::ATNModel, θ::NamedTuple)
    m2 = _copy_atn_deep(m)
    S = length(m2.mass)
    g = m2.growth
    r_new = copy(g.r)
    K_new = copy(g.K)
    supply_new = g isa NutrientGrowth ? copy(g.supply) : nothing
    turnover_new = g isa NutrientGrowth ? g.turnover : nothing

    # Apply x before y if both are given so rate = x * y uses the updated x.
    ordered = sort(collect(pairs(θ)); by=kv -> kv[1] === :y ? 2 : kv[1] === :T ? 3 : 1)
    for (k, v) in ordered
        if k === :K
            if g isa LogisticGrowth
                copyto!(K_new, _as_species_vec(v, S))
            else
                if v isa Real
                    fill!(K_new, Float64(v))
                else
                    copyto!(K_new, Matrix{Float64}(v))
                end
            end
        elseif k === :r
            if v isa Real
                for i in 1:S
                    r_new[i] = m2.basal[i] ? Float64(v) : 0.0
                end
            else
                copyto!(r_new, _as_species_vec(v, S))
            end
        elseif k === :x || k === :metabolism
            if v isa Real
                m1 = minimum(m2.mass[m2.basal])
                for i in 1:S
                    if m2.metabolism[i] > 0 || !m2.basal[i]
                        m2.metabolism[i] = Float64(v) * (m2.mass[i] / m1)^-0.25
                    end
                end
            else
                copyto!(m2.metabolism, _as_species_vec(v, S))
            end
        elseif k === :y
            yv = _as_species_vec(v, S)
            for i in 1:S
                m2.rate[i] = m2.metabolism[i] * yv[i]
            end
        elseif k === :T
            Tval = Float64(v)
            m2.numerator .*= arrhenius(-0.38, Tval)
            m2.denominator .*= arrhenius(-0.38 + 0.26, Tval)
            r_new .*= arrhenius(-0.84, Tval)
            m2.metabolism .*= arrhenius(-0.69, Tval)
            if g isa LogisticGrowth
                K_new .*= arrhenius(0.71, Tval)
            end
        elseif k === :D || k === :turnover
            g isa NutrientGrowth ||
                throw(ArgumentError("parameter :$k requires a NutrientGrowth ATNModel"))
            turnover_new = Float64(v)
        elseif k === :S || k === :supply || k === :nutrient_supply
            g isa NutrientGrowth ||
                throw(ArgumentError("parameter :$k requires a NutrientGrowth ATNModel"))
            if v isa Real
                fill!(supply_new, Float64(v))
            else
                length(v) == length(supply_new) ||
                    throw(DimensionMismatch("expected $(length(supply_new)) nutrients, got $(length(v))"))
                copyto!(supply_new, Float64.(v))
            end
        elseif k === :rate
            copyto!(m2.rate, _as_species_vec(v, S))
        elseif k === :half_saturation
            copyto!(m2.half_saturation, _as_species_vec(v, S))
        elseif k === :interference
            copyto!(m2.interference, _as_species_vec(v, S))
        elseif k === :hill
            copyto!(m2.hill, _as_species_vec(v, S))
        elseif k === :efficiency
            copyto!(m2.efficiency, _as_species_vec(v, S))
        elseif k === :mortality
            copyto!(m2.mortality, _as_species_vec(v, S))
        elseif k === :base_mortality
            copyto!(m2.base_mortality, _as_species_vec(v, S))
        elseif k === :threshold
            copyto!(m2.threshold, _as_species_vec(v, S))
        else
            throw(ArgumentError("unknown parameter :$k for ATNModel"))
        end
    end
    new_g = g isa LogisticGrowth ?
            LogisticGrowth(r_new, K_new, copy(g.α)) :
            NutrientGrowth(r_new, K_new, copy(g.v), supply_new, turnover_new)
    return ATNModel(m2.web, m2.mass, m2.basal, new_g, m2.metabolism, m2.base_mortality,
                    m2.mortality, m2.rate, m2.numerator, m2.denominator, m2.half_saturation,
                    m2.interference, m2.hill, m2.efficiency, m2.alive, m2.threshold,
                    m2.resources)
end

function _extract_scenario_keys(θ::NamedTuple)
    u0 = nothing
    tspan = nothing
    harvest_rate = nothing
    extra_mortality = nothing
    refuge_fraction = nothing
    management_cost = nothing
    process_noise = nothing
    rest_keys = Symbol[]
    rest_vals = Any[]
    for (k, v) in pairs(θ)
        if k === :B0 || k === :u0
            u0 = Vector{Float64}(v)
        elseif k === :tspan
            tspan = _norm_tspan(v)
        elseif k === :harvest_rate
            harvest_rate = v
        elseif k === :extra_mortality
            extra_mortality = v
        elseif k === :refuge_fraction
            refuge_fraction = Float64(v)
        elseif k === :management_cost
            management_cost = Float64(v)
        elseif k === :process_noise
            process_noise = Float64(v)
        else
            push!(rest_keys, k)
            push!(rest_vals, v)
        end
    end
    rest = NamedTuple{Tuple(rest_keys)}(Tuple(rest_vals))
    scen_kw = (u0=u0, tspan=tspan, harvest_rate=harvest_rate,
               extra_mortality=extra_mortality, refuge_fraction=refuge_fraction,
               management_cost=management_cost, process_noise=process_noise)
    return rest, scen_kw
end

function _has_scenario_override(scen_kw)
    return any(!isnothing, values(scen_kw))
end

# ==============================================================================
# 5. EcologicalInterfaces.with_parameters
# ==============================================================================

EcologicalInterfaces.with_parameters(m::_FoodWebLike, ::Nothing) = m

function _wrap_with_scen_kw(m::_BaseFoodWebLike, scen_kw)
    return FoodWebScenario(m;
                           u0=scen_kw.u0,
                           tspan=something(scen_kw.tspan, (0.0, 100.0)),
                           harvest_rate=scen_kw.harvest_rate,
                           extra_mortality=scen_kw.extra_mortality,
                           refuge_fraction=something(scen_kw.refuge_fraction, 0.0),
                           management_cost=something(scen_kw.management_cost, 0.0),
                           process_noise=something(scen_kw.process_noise, 0.0))
end

function EcologicalInterfaces.with_parameters(m::FoodWebModel, θ::NamedTuple)
    isempty(θ) && return m
    rest, scen_kw = _extract_scenario_keys(θ)
    m2 = isempty(rest) ? _copy_foodweb_deep(m) : _update_foodweb_model(m, rest)
    return _has_scenario_override(scen_kw) ? _wrap_with_scen_kw(m2, scen_kw) : m2
end

function EcologicalInterfaces.with_parameters(m::ATNModel, θ::NamedTuple)
    isempty(θ) && return m
    rest, scen_kw = _extract_scenario_keys(θ)
    m2 = isempty(rest) ? _copy_atn_deep(m) : _update_atn_model(m, rest)
    return _has_scenario_override(scen_kw) ? _wrap_with_scen_kw(m2, scen_kw) : m2
end

function EcologicalInterfaces.with_parameters(x::ExtendedATN, θ::NamedTuple)
    isempty(θ) && return x
    rest, scen_kw = _extract_scenario_keys(θ)
    S = length(x.base.mass)
    adaptation = x.adaptation
    avoidance = x.avoidance
    pol = x.pollutant
    pol_keys = Symbol[]
    pol_vals = Any[]
    base_keys = Symbol[]
    base_vals = Any[]
    for (k, v) in pairs(rest)
        if k === :adaptation
            adaptation = Float64(v)
        elseif k === :avoidance
            avoidance = Bool(v)
        elseif k === :pollutant
            if v === nothing || v isa Pollutant
                pol = v
            elseif v isa NamedTuple
                pol === nothing &&
                    throw(ArgumentError("cannot patch pollutant fields when ExtendedATN has no pollutant"))
                pol = _update_pollutant(pol, v, S)
            else
                throw(ArgumentError("pollutant override must be Pollutant, NamedTuple, or nothing"))
            end
        elseif k in _POLLUTANT_FIELDS && pol !== nothing
            push!(pol_keys, k)
            push!(pol_vals, v)
        else
            push!(base_keys, k)
            push!(base_vals, v)
        end
    end
    if !isempty(pol_keys)
        pol = _update_pollutant(pol, NamedTuple{Tuple(pol_keys)}(Tuple(pol_vals)), S)
    end
    base2 = isempty(base_keys) ? _copy_atn_deep(x.base) :
            _update_atn_model(x.base, NamedTuple{Tuple(base_keys)}(Tuple(base_vals)))
    x2 = ExtendedATN(base2, copy(x.links), adaptation, pol, avoidance)
    return _has_scenario_override(scen_kw) ? _wrap_with_scen_kw(x2, scen_kw) : x2
end

function EcologicalInterfaces.with_parameters(c::Community, θ::NamedTuple)
    isempty(θ) && return c
    rest, scen_kw = _extract_scenario_keys(θ)
    m2 = isempty(rest) ? _copy_foodweb_deep(c.model) : _update_foodweb_model(c.model, rest)
    B2 = scen_kw.u0 === nothing ? copy(c.B) : scen_kw.u0
    c2 = Community(m2, B2, c.initial_richness, c.dynamic_richness)
    scen_only = (u0=nothing, tspan=scen_kw.tspan, harvest_rate=scen_kw.harvest_rate,
                 extra_mortality=scen_kw.extra_mortality,
                 refuge_fraction=scen_kw.refuge_fraction,
                 management_cost=scen_kw.management_cost,
                 process_noise=scen_kw.process_noise)
    return _has_scenario_override(scen_only) ? _wrap_with_scen_kw(c2, scen_only) : c2
end

function EcologicalInterfaces.with_parameters(c::ATNCommunity, θ::NamedTuple)
    isempty(θ) && return c
    rest, scen_kw = _extract_scenario_keys(θ)
    m2 = isempty(rest) ? _copy_atn_deep(c.model) : _update_atn_model(c.model, rest)
    u2 = if scen_kw.u0 === nothing
        copy(c.u)
    elseif length(scen_kw.u0) == length(m2.mass) && nnutrients(m2.growth) > 0
        vcat(scen_kw.u0, c.u[(length(m2.mass) + 1):end])
    else
        scen_kw.u0
    end
    c2 = ATNCommunity(m2, u2)
    scen_only = (u0=nothing, tspan=scen_kw.tspan, harvest_rate=scen_kw.harvest_rate,
                 extra_mortality=scen_kw.extra_mortality,
                 refuge_fraction=scen_kw.refuge_fraction,
                 management_cost=scen_kw.management_cost,
                 process_noise=scen_kw.process_noise)
    return _has_scenario_override(scen_only) ? _wrap_with_scen_kw(c2, scen_only) : c2
end

function EcologicalInterfaces.with_parameters(s::FoodWebScenario, θ::NamedTuple)
    isempty(θ) && return s
    rest, scen_kw = _extract_scenario_keys(θ)
    m2 = isempty(rest) ? _copy_model_deep(s.model) :
         EcologicalInterfaces.with_parameters(s.model, rest)
    if m2 isa FoodWebScenario
        m2 = m2.model
    end
    return FoodWebScenario(m2;
                           u0=scen_kw.u0 === nothing ?
                              (s.u0 === nothing ? nothing : copy(s.u0)) :
                              scen_kw.u0,
                           tspan=something(scen_kw.tspan, s.tspan),
                           harvest_rate=scen_kw.harvest_rate === nothing ?
                                        copy(s.harvest_rate) : scen_kw.harvest_rate,
                           extra_mortality=scen_kw.extra_mortality === nothing ?
                                           copy(s.extra_mortality) :
                                           scen_kw.extra_mortality,
                           refuge_fraction=something(scen_kw.refuge_fraction,
                                                     s.refuge_fraction),
                           management_cost=something(scen_kw.management_cost,
                                                     s.management_cost),
                           process_noise=something(scen_kw.process_noise, s.process_noise))
end

# ==============================================================================
# 6. EcologicalInterfaces.apply_action
# ==============================================================================

function _remove_species(c::Community, idx)
    return without_species(c, idx)
end
function _remove_species(c::ATNCommunity, idx)
    if idx isa Integer
        return without_species(c, idx)
    end
    model = copy(c.model)
    u = copy(c.u)
    for i in idx
        model.alive[i] = false
        u[i] = 0.0
    end
    u2, _ = steady_state!(model, u)
    return ATNCommunity(model, u2)
end
function _remove_species(m::FoodWebModel, idx)
    m2 = _copy_foodweb_deep(m)
    for i in idx
        m2.alive[i] = false
    end
    update_diets!(m2)
    return m2
end
function _remove_species(m::ATNModel, idx)
    m2 = _copy_atn_deep(m)
    for i in idx
        m2.alive[i] = false
    end
    return m2
end
function _remove_species(x::ExtendedATN, idx)
    base2 = _remove_species(x.base, idx)
    return ExtendedATN(base2, copy(x.links), x.adaptation, x.pollutant, x.avoidance)
end
function _remove_species(s::FoodWebScenario, idx)
    m2 = _remove_species(s.model, idx)
    u0 = s.u0 === nothing ? nothing : copy(s.u0)
    if u0 !== nothing
        for i in idx
            u0[i] = 0.0
        end
    end
    return FoodWebScenario(s; model=m2, u0=u0)
end

function _apply_mortality(c::Community, v)
    factors = _as_species_vec(v, length(c.B))
    return with_mortality(c, factors)
end
function _apply_mortality(c::ATNCommunity, v)
    factors = _as_species_vec(v, length(c.model.mass))
    return with_mortality(c, factors)
end
function _apply_mortality(m::FoodWebModel, v)
    m2 = _copy_foodweb_deep(m)
    set_mortality!(m2, v)
    return m2
end
function _apply_mortality(m::ATNModel, v)
    m2 = _copy_atn_deep(m)
    copyto!(m2.mortality, _as_species_vec(v, length(m2.mass)))
    return m2
end
function _apply_mortality(x::ExtendedATN, v)
    return ExtendedATN(_apply_mortality(x.base, v), copy(x.links), x.adaptation,
                       x.pollutant, x.avoidance)
end
function _apply_mortality(s::FoodWebScenario, v)
    return FoodWebScenario(s; model=_apply_mortality(s.model, v))
end

function _resolve_harvest_targets(m::Union{FoodWebModel,ATNModel}, targets)
    S = length(m.mass)
    if targets isa Vector{Int}
        all(i -> 1 <= i <= S, targets) ||
            throw(BoundsError(1:S, targets))
        return targets
    elseif targets === :all
        return collect(1:S)
    elseif targets === :basal
        return findall(m.basal)
    elseif targets === :consumers
        return findall(.!m.basal)
    elseif targets === :top_predators
        A = m.web.A
        tops = [i
                for i in 1:S
                if m.alive[i] && !m.basal[i] &&
                   !any(c -> c != i && m.alive[c] && A[c, i], 1:S)]
        if !isempty(tops)
            return tops
        end
        # Fallback for cyclic consumer webs: highest-trophic-level living consumers
        cons = [i for i in 1:S if m.alive[i] && !m.basal[i]]
        isempty(cons) && return Int[]
        L = _model_trophic_levels(m)
        maxL = maximum(L[i] for i in cons)
        return [i for i in cons if L[i] >= maxL - 1e-8]
    end
    throw(ArgumentError("unsupported harvest targets $targets"))
end

function _scale_nutrients_or_K(m::FoodWebModel, kc::Float64, ns::Float64, ts::Float64,
                               gr::Float64)
    updates = Dict{Symbol,Any}()
    kc != 1.0 && (updates[:K] = m.params.K * kc)
    m2 = isempty(updates) ? _copy_foodweb_deep(m) :
         _update_foodweb_model(m, NamedTuple{Tuple(keys(updates))}(Tuple(values(updates))))
    if gr != 1.0
        for i in eachindex(m2.growth)
            m2.basal[i] && (m2.growth[i] *= gr)
        end
    end
    return m2
end

function _scale_nutrients_or_K(m::ATNModel, kc::Float64, ns::Float64, ts::Float64,
                               gr::Float64)
    m2 = _copy_atn_deep(m)
    g = m2.growth
    if g isa LogisticGrowth
        r_new = [m2.basal[i] ? g.r[i] * gr : g.r[i] for i in eachindex(g.r)]
        K_new = g.K .* kc
        new_g = LogisticGrowth(r_new, K_new, copy(g.α))
    else
        r_new = [m2.basal[i] ? g.r[i] * gr : g.r[i] for i in eachindex(g.r)]
        supply_factor = ns != 1.0 ? ns : kc
        supply_new = g.supply .* supply_factor
        turnover_new = g.turnover * ts
        new_g = NutrientGrowth(r_new, copy(g.K), copy(g.v), supply_new, turnover_new)
    end
    return ATNModel(m2.web, m2.mass, m2.basal, new_g, m2.metabolism, m2.base_mortality,
                    m2.mortality, m2.rate, m2.numerator, m2.denominator, m2.half_saturation,
                    m2.interference, m2.hill, m2.efficiency, m2.alive, m2.threshold,
                    m2.resources)
end

function _scale_nutrients_or_K(x::ExtendedATN, kc::Float64, ns::Float64, ts::Float64,
                               gr::Float64)
    return ExtendedATN(_scale_nutrients_or_K(x.base, kc, ns, ts, gr), copy(x.links),
                       x.adaptation, x.pollutant, x.avoidance)
end
function _scale_nutrients_or_K(c::Community, kc::Float64, ns::Float64, ts::Float64,
                               gr::Float64)
    return Community(_scale_nutrients_or_K(c.model, kc, ns, ts, gr), copy(c.B),
                     c.initial_richness, c.dynamic_richness)
end
function _scale_nutrients_or_K(c::ATNCommunity, kc::Float64, ns::Float64, ts::Float64,
                               gr::Float64)
    return ATNCommunity(_scale_nutrients_or_K(c.model, kc, ns, ts, gr), copy(c.u))
end

function _scale_predation(m::FoodWebModel, factor::Float64)
    m2 = _copy_foodweb_deep(m)
    m2.attack .*= factor
    for c in eachindex(m2.link_attack)
        m2.link_attack[c] .*= factor
        m2.link_ah[c] .*= factor
    end
    return m2
end
function _scale_predation(m::ATNModel, factor::Float64)
    m2 = _copy_atn_deep(m)
    m2.numerator .*= factor
    m2.denominator .*= factor
    return m2
end
function _scale_predation(x::ExtendedATN, factor::Float64)
    return ExtendedATN(_scale_predation(x.base, factor), copy(x.links), x.adaptation,
                       x.pollutant, x.avoidance)
end
function _scale_predation(c::Community, factor::Float64)
    return Community(_scale_predation(c.model, factor), copy(c.B), c.initial_richness,
                     c.dynamic_richness)
end
function _scale_predation(c::ATNCommunity, factor::Float64)
    return ATNCommunity(_scale_predation(c.model, factor), copy(c.u))
end

function _eradicate_without_equilibrate(m::FoodWebModel, idxs::Vector{Int})
    m2 = _copy_foodweb_deep(m)
    for i in idxs
        m2.alive[i] = false
    end
    update_diets!(m2)
    return m2
end
function _eradicate_without_equilibrate(m::ATNModel, idxs::Vector{Int})
    m2 = _copy_atn_deep(m)
    for i in idxs
        m2.alive[i] = false
    end
    return m2
end
function _eradicate_without_equilibrate(x::ExtendedATN, idxs::Vector{Int})
    return ExtendedATN(_eradicate_without_equilibrate(x.base, idxs), copy(x.links),
                       x.adaptation, x.pollutant, x.avoidance)
end
function _eradicate_without_equilibrate(c::Community, idxs::Vector{Int})
    m2 = _eradicate_without_equilibrate(c.model, idxs)
    B2 = copy(c.B)
    for i in idxs
        B2[i] = 0.0
    end
    return Community(m2, B2, c.initial_richness, c.dynamic_richness)
end
function _eradicate_without_equilibrate(c::ATNCommunity, idxs::Vector{Int})
    m2 = _eradicate_without_equilibrate(c.model, idxs)
    u2 = copy(c.u)
    for i in idxs
        u2[i] = 0.0
    end
    return ATNCommunity(m2, u2)
end

EcologicalInterfaces.apply_action(m::_FoodWebLike, ::Nothing) = m
EcologicalInterfaces.apply_action(m::_FoodWebLike, ::NoIntervention) = m

function EcologicalInterfaces.apply_action(prob::_FoodWebLike, act::HarvestEffort)
    scen = _as_scenario(prob)
    bm = _base_model(scen)
    S = length(bm.mass)
    t_idx = _resolve_harvest_targets(bm, act.targets)
    if act.catchability !== nothing && length(act.catchability) != S
        throw(DimensionMismatch("catchability has length $(length(act.catchability)), expected $S"))
    end
    h = zeros(Float64, S)
    for i in t_idx
        q = act.catchability === nothing ? 1.0 : act.catchability[i]
        h[i] = act.effort * q
    end
    return FoodWebScenario(scen;
                           model=_copy_model_deep(scen.model),
                           harvest_rate=h,
                           management_cost=scen.management_cost +
                                           act.effort * act.cost_per_unit)
end

function EcologicalInterfaces.apply_action(prob::_FoodWebLike, act::InvasivePredatorRemoval)
    scen = _as_scenario(prob)
    bm = _base_model(scen)
    S = length(bm.mass)
    all(i -> 1 <= i <= S, act.species) || throw(BoundsError(1:S, act.species))
    em_new = copy(scen.extra_mortality)
    if act.removal_fraction >= 1.0
        m2 = _eradicate_without_equilibrate(scen.model, act.species)
        u0_new = scen.u0 === nothing ? nothing : copy(scen.u0)
        if u0_new !== nothing
            for i in act.species
                u0_new[i] = 0.0
            end
        end
        return FoodWebScenario(scen;
                               model=m2,
                               u0=u0_new,
                               extra_mortality=em_new,
                               management_cost=scen.management_cost + act.cost)
    end
    m2 = _copy_model_deep(scen.model)
    u0_new = scen.u0 === nothing ? _default_u0(m2) : copy(scen.u0)
    keep = 1.0 - act.removal_fraction
    for i in act.species
        u0_new[i] *= keep
        em_new[i] += act.extra_mortality
    end
    return FoodWebScenario(scen;
                           model=m2,
                           u0=u0_new,
                           extra_mortality=em_new,
                           management_cost=scen.management_cost + act.cost)
end

function EcologicalInterfaces.apply_action(prob::_FoodWebLike, act::NutrientManagement)
    scen = _as_scenario(prob)
    m2 = _scale_nutrients_or_K(scen.model, act.carrying_capacity_scale,
                               act.nutrient_supply_scale, act.turnover_scale,
                               act.growth_rate_scale)
    return FoodWebScenario(scen;
                           model=m2,
                           management_cost=scen.management_cost + act.cost)
end

function EcologicalInterfaces.apply_action(prob::_FoodWebLike, act::MarineProtectedArea)
    scen = _as_scenario(prob)
    m2 = _copy_model_deep(scen.model)
    if act.predation_refuge > 0.0
        m2 = _scale_predation(m2, 1.0 - act.predation_refuge)
    end
    if act.habitat_boost != 1.0
        m2 = _scale_nutrients_or_K(m2, act.habitat_boost, act.habitat_boost, 1.0, 1.0)
    end
    rf_new = 1.0 - (1.0 - scen.refuge_fraction) * (1.0 - act.refuge_fraction)
    return FoodWebScenario(scen;
                           model=m2,
                           refuge_fraction=rf_new,
                           management_cost=scen.management_cost + act.cost)
end

function EcologicalInterfaces.apply_action(prob::_FoodWebLike, act::PollutantMitigation)
    scen = _as_scenario(prob)
    m2 = if scen.model isa ExtendedATN && scen.model.pollutant !== nothing
        pol0 = scen.model.pollutant
        pol2 = Pollutant(copy(pol0.uptake), copy(pol0.depuration), copy(pol0.sensitivity),
                         pol0.assimilation, pol0.decay * act.decay_scale,
                         pol0.load * act.load_scale, pol0.peak, pol0.width)
        ExtendedATN(_copy_atn_deep(scen.model.base), copy(scen.model.links),
                    scen.model.adaptation, pol2, scen.model.avoidance)
    else
        _copy_model_deep(scen.model)
    end
    return FoodWebScenario(scen;
                           model=m2,
                           management_cost=scen.management_cost + act.cost)
end

function EcologicalInterfaces.apply_action(prob::_FoodWebLike, act::FoodWebManagementAction)
    res = act.fn(prob)
    if act.cost == 0.0
        return res
    end
    scen = _as_scenario(res)
    return FoodWebScenario(scen; management_cost=scen.management_cost + act.cost)
end

function EcologicalInterfaces.apply_action(prob::_FoodWebLike, act::CompositeFoodWebAction)
    cur = prob
    for sub in act.actions
        cur = EcologicalInterfaces.apply_action(cur, sub)
    end
    return cur
end

function EcologicalInterfaces.apply_action(m::_FoodWebLike, action::NamedTuple)
    isempty(action) && return m
    cur = m
    # Apply parameter overrides first, then interventions (:mortality, :remove), then :tspan
    if haskey(action, :p)
        cur = EcologicalInterfaces.with_parameters(cur, action.p)
    end
    param_keys = Symbol[]
    param_vals = Any[]
    for (k, v) in pairs(action)
        k in (:p, :mortality, :remove, :tspan) && continue
        push!(param_keys, k)
        push!(param_vals, v)
    end
    if !isempty(param_keys)
        cur = EcologicalInterfaces.with_parameters(cur,
                                                   NamedTuple{Tuple(param_keys)}(Tuple(param_vals)))
    end
    if haskey(action, :mortality)
        cur = _apply_mortality(cur, action.mortality)
    end
    if haskey(action, :remove)
        cur = _remove_species(cur, action.remove)
    end
    if haskey(action, :tspan)
        ts = _norm_tspan(action.tspan)
        cur = FoodWebScenario(cur; tspan=ts)
    end
    return cur
end

EcologicalInterfaces.apply_action(m::_FoodWebLike, action::Function) = action(m)

# ==============================================================================
# 7. EcologicalInterfaces.simulate
# ==============================================================================

function _default_u0(m::FoodWebModel)
    return [m.alive[i] ? 0.5 : 0.0 for i in eachindex(m.mass)]
end
function _default_u0(m::ATNModel)
    B = [m.alive[i] ? 0.5 : 0.0 for i in eachindex(m.mass)]
    return m.growth isa NutrientGrowth ? vcat(B, copy(m.growth.supply)) : B
end
function _default_u0(x::ExtendedATN)
    B = [x.base.alive[i] ? 0.5 : 0.0 for i in eachindex(x.base.mass)]
    return initial_state(x, B)
end
_default_u0(c::Community) = copy(c.B)
_default_u0(c::ATNCommunity) = copy(c.u)
_default_u0(s::FoodWebScenario) = s.u0 === nothing ? _default_u0(s.model) : copy(s.u0)

function _atn_extinction_callback(m::ATNModel)
    S = length(m.mass)
    dying(u) = any(i -> m.alive[i] && u[i] < m.threshold[i], 1:S)
    function extinguish!(integ)
        for i in 1:S
            if m.alive[i] && integ.u[i] < m.threshold[i]
                m.alive[i] = false
                integ.u[i] = 0.0
            end
        end
        return SciMLBase.derivative_discontinuity!(integ, true)
    end
    return DiscreteCallback((u, t, integ) -> dying(u), extinguish!;
                            save_positions=(false, false))
end

function _simulate_foodweb(m::FoodWebModel, u0::AbstractVector, tspan;
                           extra_loss::Union{Nothing,AbstractVector{Float64}}=nothing,
                           alg=Tsit5(), reltol::Real=1e-8, abstol::Real=1e-10,
                           kwargs...)
    m_sim = copy(m)
    u = Vector{Float64}(u0)
    for i in eachindex(u)
        m_sim.alive[i] || (u[i] = 0.0)
        if m_sim.alive[i] && u[i] < m_sim.threshold[i]
            kill!(m_sim, u, i)
        end
    end
    prob = _foodweb_ode_problem(m_sim, u, _norm_tspan(tspan), extra_loss)
    return SciMLBase.solve(prob, alg; callback=extinction_callback(), reltol=reltol,
                           abstol=abstol, kwargs...)
end

function _simulate_atn(m::ATNModel, u0::AbstractVector, tspan;
                       extra_loss::Union{Nothing,AbstractVector{Float64}}=nothing,
                       alg=Tsit5(), reltol::Real=1e-8, abstol::Real=1e-10,
                       kwargs...)
    m_sim = copy(m)
    u = Vector{Float64}(u0)
    S = length(m_sim.mass)
    if length(u) == S && nnutrients(m_sim.growth) > 0
        u = vcat(u, copy(m_sim.growth.supply))
    end
    for i in 1:S
        if !m_sim.alive[i] || u[i] < m_sim.threshold[i]
            m_sim.alive[i] = false
            u[i] = 0.0
        end
    end
    ts = _norm_tspan(tspan)
    prob = if extra_loss === nothing || all(iszero, extra_loss)
        to_ode_problem(m_sim, u, ts)
    else
        loss = copy(extra_loss)
        function atn_rhs_h!(du, state_u, p, t)
            atn_rhs!(du, state_u, p, t)
            @inbounds for i in 1:S
                p.alive[i] && (du[i] -= loss[i] * state_u[i])
            end
            return du
        end
        ODEProblem(ODEFunction{true}(atn_rhs_h!), u, ts, m_sim)
    end
    return SciMLBase.solve(prob, alg; callback=_atn_extinction_callback(m_sim),
                           reltol=reltol, abstol=abstol, kwargs...)
end

function _simulate_extended(x::ExtendedATN, u0::AbstractVector, tspan;
                            extra_loss::Union{Nothing,AbstractVector{Float64}}=nothing,
                            saveat=Float64[], reltol::Real=1e-8, abstol::Real=1e-10,
                            alg=Tsit5(), kwargs...)
    S = length(x.base.mass)
    u = length(u0) == S ? initial_state(x, u0) : Vector{Float64}(u0)
    ts = _norm_tspan(tspan)
    if extra_loss === nothing || all(iszero, extra_loss)
        sol, _ = simulate(x, u, ts; saveat=saveat, reltol=reltol, abstol=abstol,
                          alg=alg)
        return sol
    end
    y = ExtendedATN(copy(x.base), x.links, x.adaptation, x.pollutant, x.avoidance)
    m = y.base
    _, _, _, ie = offsets(y)
    for i in 1:S
        if !m.alive[i] || u[i] < m.threshold[i]
            m.alive[i] = false
            u[i] = 0.0
            y.pollutant === nothing || (u[ie + 1 + i] = 0.0)
        end
    end
    dying(st) = any(i -> m.alive[i] && st[i] < m.threshold[i], 1:S)
    function extinguish!(integ)
        for i in 1:S
            if m.alive[i] && integ.u[i] < m.threshold[i]
                m.alive[i] = false
                integ.u[i] = 0.0
                y.pollutant === nothing || (integ.u[ie + 1 + i] = 0.0)
            end
        end
    end
    loss = copy(extra_loss)
    function ext_rhs_h!(du, st, p, t)
        extended_rhs!(du, st, p, t)
        @inbounds for i in 1:S
            if p.base.alive[i]
                du[i] -= loss[i] * st[i]
                p.pollutant === nothing || (du[ie + 1 + i] -= loss[i] * st[ie + 1 + i])
            end
        end
        return du
    end
    stops = y.pollutant === nothing ? Float64[] : [y.pollutant.peak]
    prob = ODEProblem(ODEFunction{true}(ext_rhs_h!), u, ts, y)
    sol = SciMLBase.solve(prob, alg;
                          callback=DiscreteCallback((st, t, i) -> dying(st), extinguish!),
                          saveat=saveat, reltol=reltol, abstol=abstol, tstops=stops,
                          kwargs...)
    SciMLBase.successful_retcode(sol) ||
        error("the integration of the extended ATN stopped early (retcode $(sol.retcode))")
    return sol
end

function EcologicalInterfaces.simulate(m::FoodWebModel; rng=nothing, u0=nothing,
                                       tspan=(0.0, 100.0), kwargs...)
    return _simulate_foodweb(m, u0 === nothing ? _default_u0(m) : u0, tspan; kwargs...)
end

function EcologicalInterfaces.simulate(m::ATNModel; rng=nothing, u0=nothing,
                                       tspan=(0.0, 100.0), kwargs...)
    return _simulate_atn(m, u0 === nothing ? _default_u0(m) : u0, tspan; kwargs...)
end

function EcologicalInterfaces.simulate(x::ExtendedATN; rng=nothing, u0=nothing,
                                       tspan=(0.0, 100.0), kwargs...)
    return _simulate_extended(x, u0 === nothing ? _default_u0(x) : u0, tspan; kwargs...)
end

function EcologicalInterfaces.simulate(c::Community; rng=nothing, u0=nothing,
                                       tspan=(0.0, 100.0), kwargs...)
    return _simulate_foodweb(c.model, u0 === nothing ? c.B : u0, tspan; kwargs...)
end

function EcologicalInterfaces.simulate(c::ATNCommunity; rng=nothing, u0=nothing,
                                       tspan=(0.0, 100.0), kwargs...)
    return _simulate_atn(c.model, u0 === nothing ? c.u : u0, tspan; kwargs...)
end

function EcologicalInterfaces.simulate(s::FoodWebScenario; rng=nothing, u0=nothing,
                                       tspan=nothing, kwargs...)
    u_use = u0 === nothing ? _default_u0(s) : Vector{Float64}(u0)
    ts_use = tspan === nothing ? s.tspan : _norm_tspan(tspan)
    bm = _base_model(s)
    S = length(bm.mass)
    if s.process_noise > 0.0
        # Always draw S normals in fixed species order for strict CRN alignment across actions.
        rng_use = rng === nothing ? Random.default_rng() : rng
        σ = s.process_noise
        z = randn(rng_use, S)
        @inbounds for i in 1:S
            if bm.alive[i] && u_use[i] > 0.0
                u_use[i] *= exp(σ * z[i] - 0.5 * σ * σ)
            end
        end
    end
    loss = _total_extra_loss(s)
    extra = all(iszero, loss) ? nothing : loss
    if s.model isa FoodWebModel
        return _simulate_foodweb(s.model, u_use, ts_use; extra_loss=extra, kwargs...)
    elseif s.model isa Community
        return _simulate_foodweb(s.model.model, u_use, ts_use; extra_loss=extra, kwargs...)
    elseif s.model isa ATNModel
        return _simulate_atn(s.model, u_use, ts_use; extra_loss=extra, kwargs...)
    elseif s.model isa ATNCommunity
        return _simulate_atn(s.model.model, u_use, ts_use; extra_loss=extra, kwargs...)
    else
        return _simulate_extended(s.model, u_use, ts_use; extra_loss=extra, kwargs...)
    end
end

# ==============================================================================
# 8. EcologicalInterfaces.outcome
# ==============================================================================

_model_trophic_levels(m::FoodWebModel) = m.trophic_level
function _model_trophic_levels(m::ATNModel)
    L = trophic_levels(m.web)
    return L === nothing ? [m.basal[i] ? 1.0 : 2.0 for i in eachindex(m.mass)] : L
end

function _trapezoidal_harvest_yield(sol::SciMLBase.AbstractSciMLSolution,
                                    h_eff::AbstractVector{Float64})
    all(iszero, h_eff) && return 0.0
    n = length(sol.t)
    n < 2 && return 0.0
    S = length(h_eff)
    yield = 0.0
    prev_rate = 0.0
    u1 = sol.u[1]
    @inbounds for i in 1:S
        prev_rate += h_eff[i] * max(Float64(u1[i]), 0.0)
    end
    @inbounds for k in 2:n
        dt = Float64(sol.t[k]) - Float64(sol.t[k - 1])
        uk = sol.u[k]
        cur_rate = 0.0
        for i in 1:S
            cur_rate += h_eff[i] * max(Float64(uk[i]), 0.0)
        end
        if dt > 0.0
            yield += 0.5 * (prev_rate + cur_rate) * dt
        end
        prev_rate = cur_rate
    end
    return yield
end

function _foodweb_outcome(m::Union{FoodWebModel,ATNModel}, u::AbstractVector;
                          harvest_yield::Float64=0.0,
                          management_cost::Float64=0.0)
    S = length(m.mass)
    L = _model_trophic_levels(m)
    total = 0.0
    basal_b = 0.0
    consumer_b = 0.0
    tl_weighted = 0.0
    n_alive = 0
    min_b = Inf
    has_consumers = false
    @inbounds for i in 1:S
        m.basal[i] || (has_consumers = true)
        bi = (m.alive[i] && u[i] >= m.threshold[i]) ? max(Float64(u[i]), 0.0) : 0.0
        if bi > 0.0
            n_alive += 1
            total += bi
            li = isfinite(L[i]) ? Float64(L[i]) : (m.basal[i] ? 1.0 : 2.0)
            tl_weighted += li * bi
            if m.basal[i]
                basal_b += bi
            else
                consumer_b += bi
            end
            bi < min_b && (min_b = bi)
        end
    end
    min_guild = has_consumers ? min(basal_b, consumer_b) : basal_b
    mean_tl = total > 0.0 ? tl_weighted / total : 0.0
    return (total_biomass=total,
            richness=Float64(n_alive),
            persistence=S == 0 ? 0.0 : n_alive / S,
            basal_biomass=basal_b,
            consumer_biomass=consumer_b,
            min_guild_biomass=min_guild,
            min_biomass=n_alive == 0 ? 0.0 : min_b,
            harvest_yield=harvest_yield,
            mean_trophic_level=mean_tl,
            management_cost=management_cost)
end

EcologicalInterfaces.outcome(c::Community) = _foodweb_outcome(c.model, c.B)
EcologicalInterfaces.outcome(c::ATNCommunity) = _foodweb_outcome(c.model, c.u)

function EcologicalInterfaces.outcome(prob::_FoodWebLike,
                                      sol::SciMLBase.AbstractSciMLSolution)
    u_end = isempty(sol.u) ? _default_u0(prob) : sol.u[end]
    m_sol = hasproperty(sol, :prob) && hasproperty(sol.prob, :p) &&
            sol.prob.p isa Union{FoodWebModel,ATNModel,ExtendedATN} ?
            _base_model(sol.prob.p) : _base_model(prob)
    yield = prob isa FoodWebScenario ?
            _trapezoidal_harvest_yield(sol, _effective_harvest(prob)) : 0.0
    cost = prob isa FoodWebScenario ? prob.management_cost : 0.0
    return _foodweb_outcome(m_sol, u_end; harvest_yield=yield, management_cost=cost)
end

function EcologicalInterfaces.outcome(prob::_FoodWebLike,
                                      res::Tuple{SciMLBase.AbstractSciMLSolution,Any})
    return EcologicalInterfaces.outcome(prob, res[1])
end

# ==============================================================================
# 9. ResilienceCore.linearise & EcologicalInterfaces.evaluate_resilience
# ==============================================================================

function _linearise_target(m::Union{FoodWebModel,ATNModel,ExtendedATN}, eq::AbstractVector;
                           t::Real=0.0, living_only::Bool=true)
    if m isa ExtendedATN
        return ResilienceCore.linearise(m, eq; t=t, living_only=living_only)
    end
    return ResilienceCore.linearise(m, eq; living_only=living_only)
end
function _linearise_target(c::Community, eq::AbstractVector; t::Real=0.0,
                           living_only::Bool=true)
    return ResilienceCore.linearise(c.model, eq; living_only=living_only)
end
function _linearise_target(c::ATNCommunity, eq::AbstractVector; t::Real=0.0,
                           living_only::Bool=true)
    return ResilienceCore.linearise(c.model, eq; living_only=living_only)
end

function ResilienceCore.linearise(s::FoodWebScenario, eq::AbstractVector; t::Real=0.0,
                                  living_only::Bool=true)
    op = _linearise_target(s.model, eq; t=t, living_only=living_only)
    loss = _total_extra_loss(s)
    all(iszero, loss) && return op
    J = copy(op.J)
    bm = _base_model(s)
    S = length(bm.mass)
    idx = _active_indices(s.model isa Community ? s.model.model :
                          s.model isa ATNCommunity ? s.model.model : s.model;
                          living_only=living_only)
    if s.model isa ExtendedATN && s.model.pollutant !== nothing
        _, _, _, ie = offsets(s.model)
        for (pos, state_i) in enumerate(idx)
            if 1 <= state_i <= S
                bm.alive[state_i] && (J[pos, pos] -= loss[state_i])
            elseif ie + 2 <= state_i <= ie + 1 + S
                sp_i = state_i - (ie + 1)
                bm.alive[sp_i] && (J[pos, pos] -= loss[sp_i])
            end
        end
    else
        for (pos, state_i) in enumerate(idx)
            if 1 <= state_i <= S && bm.alive[state_i]
                J[pos, pos] -= loss[state_i]
            end
        end
    end
    return ResilienceCore.ContinuousJacobian(J, op.equilibrium)
end

function _resolve_resilience_equilibrium(target::_FoodWebLike,
                                         eq::Union{Nothing,AbstractVector{<:Real}})
    if eq !== nothing
        return target, Float64.(collect(eq))
    elseif target isa Community
        return target, copy(target.B)
    elseif target isa ATNCommunity
        return target, copy(target.u)
    elseif target isa FoodWebScenario && target.u0 === nothing &&
           all(iszero, _total_extra_loss(target)) && target.model isa Community
        return target, copy(target.model.B)
    elseif target isa FoodWebScenario && target.u0 === nothing &&
           all(iszero, _total_extra_loss(target)) && target.model isa ATNCommunity
        return target, copy(target.model.u)
    end
    sim_target = target isa FoodWebScenario ?
                 FoodWebScenario(target; process_noise=0.0) : target
    sol = EcologicalInterfaces.simulate(sim_target)
    u_eq = copy(sol.u[end])
    if hasproperty(sol, :prob) && hasproperty(sol.prob, :p) &&
       sol.prob.p isa Union{FoodWebModel,ATNModel,ExtendedATN}
        eff_model = sol.prob.p
        if target isa FoodWebScenario
            eff_target = FoodWebScenario(target; model=eff_model, u0=u_eq)
            return eff_target, u_eq
        end
        return eff_model, u_eq
    end
    return target, u_eq
end

function _linearise_for_resilience(target::_FoodWebLike, eq::Vector{Float64};
                                   living_only::Bool=true)
    if target isa FoodWebScenario
        return ResilienceCore.linearise(target, eq; living_only=living_only)
    end
    return _linearise_target(target, eq; living_only=living_only)
end

function _integrated_biomass_debt(ts::AbstractVector{<:Real},
                                  us::AbstractVector{<:AbstractVector{<:Real}},
                                  S::Int,
                                  baseline_biomass::Float64,
                                  horizon::Float64,
                                  normalized::Bool)
    n = length(ts)
    b = Vector{Float64}(undef, n)
    @inbounds for k in 1:n
        uk = us[k]
        acc = 0.0
        for i in 1:S
            acc += max(Float64(uk[i]), 0.0)
        end
        b[k] = acc
    end
    raw = 0.0
    @inbounds for k in 1:(n - 1)
        dt = Float64(ts[k + 1]) - Float64(ts[k])
        dt <= 0.0 && continue
        d1 = max(0.0, baseline_biomass - b[k])
        d2 = max(0.0, baseline_biomass - b[k + 1])
        raw += 0.5 * (d1 + d2) * dt
    end
    mean_debt = horizon > 0.0 ? raw / horizon : NaN
    frac_debt = (baseline_biomass > 0.0 && horizon > 0.0) ?
                raw / (baseline_biomass * horizon) : NaN
    val = normalized ? frac_debt : raw
    return val, raw, mean_debt, frac_debt, b[end]
end

if isdefined(EcologicalInterfaces, :evaluate_resilience)
    function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.AsymptoticResilience,
                                                      target::_FoodWebLike;
                                                      eq::Union{Nothing,
                                                                AbstractVector{<:Real}}=nothing,
                                                      living_only::Bool=true)
        eff_target, u_eq = _resolve_resilience_equilibrium(target, eq)
        op = _linearise_for_resilience(eff_target, u_eq; living_only=living_only)
        if isempty(op.J)
            return EcologicalInterfaces.ResilienceEstimate(NaN, def,
                                                           :asymptotic_return_rate;
                                                           metadata=(;
                                                                     max_real_eigval=NaN,
                                                                     is_stable=false,
                                                                     richness=0,
                                                                     equilibrium=u_eq))
        end
        ret_rate = ResilienceCore.resilience(op)
        return EcologicalInterfaces.ResilienceEstimate(ret_rate, def,
                                                       :asymptotic_return_rate;
                                                       metadata=(;
                                                                 max_real_eigval=-ret_rate,
                                                                 is_stable=(ret_rate >
                                                                            0.0),
                                                                 richness=richness(_base_model(eff_target)),
                                                                 equilibrium=u_eq))
    end

    function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.TransientReactivity,
                                                      target::_FoodWebLike;
                                                      eq::Union{Nothing,
                                                                AbstractVector{<:Real}}=nothing,
                                                      living_only::Bool=true)
        eff_target, u_eq = _resolve_resilience_equilibrium(target, eq)
        op = _linearise_for_resilience(eff_target, u_eq; living_only=living_only)
        if isempty(op.J)
            return EcologicalInterfaces.ResilienceEstimate(NaN, def, :transient_reactivity;
                                                           metadata=(;
                                                                     is_reactive=false,
                                                                     richness=0,
                                                                     equilibrium=u_eq))
        end
        r0 = ResilienceCore.reactivity(op)
        return EcologicalInterfaces.ResilienceEstimate(r0, def, :transient_reactivity;
                                                       metadata=(;
                                                                 is_reactive=(r0 > 0.0),
                                                                 richness=richness(_base_model(eff_target)),
                                                                 equilibrium=u_eq))
    end

    function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.RecoveryDebtResilience,
                                                      target::_FoodWebLike;
                                                      eq::Union{Nothing,
                                                                AbstractVector{<:Real}}=nothing,
                                                      pulse_fraction::Real=0.5,
                                                      u_perturbed::Union{Nothing,
                                                                         AbstractVector{<:Real}}=nothing,
                                                      horizon::Union{Nothing,Real}=nothing)
        pf = Float64(pulse_fraction)
        (isfinite(pf) && 0.0 <= pf < 1.0) ||
            throw(ArgumentError("pulse_fraction must lie in [0, 1), got $pulse_fraction"))
        H = Float64(something(def.horizon, horizon, 50.0))
        (isfinite(H) && H > 0.0) ||
            throw(ArgumentError("horizon must be positive and finite, got $H"))
        eff_target, u_eq = _resolve_resilience_equilibrium(target, eq)
        bm = _base_model(eff_target)
        S = length(bm.mass)
        B_star = sum(i -> bm.alive[i] ? max(u_eq[i], 0.0) : 0.0, 1:S)
        u_start = if u_perturbed === nothing
            u_p = copy(u_eq)
            scale = 1.0 - pf
            @inbounds for i in 1:S
                u_p[i] = bm.alive[i] ? u_p[i] * scale : 0.0
            end
            inner = eff_target isa FoodWebScenario ? eff_target.model : eff_target
            if inner isa ExtendedATN && inner.pollutant !== nothing
                _, _, _, ie = offsets(inner)
                @inbounds for i in 1:S
                    u_p[ie + 1 + i] = bm.alive[i] ? u_p[ie + 1 + i] * scale : 0.0
                end
            end
            u_p
        else
            Float64.(collect(u_perturbed))
        end
        # Ensure recovery trajectory is deterministic regardless of scenario process_noise
        sim_target = eff_target isa FoodWebScenario ?
                     FoodWebScenario(eff_target; process_noise=0.0) : eff_target
        sol = EcologicalInterfaces.simulate(sim_target; u0=u_start, tspan=(0.0, H))
        val, raw, mean_debt, frac_debt, final_b = _integrated_biomass_debt(sol.t, sol.u, S,
                                                                           B_star, H,
                                                                           def.normalized)
        return EcologicalInterfaces.ResilienceEstimate(val, def, :recovery_debt;
                                                       horizon=H,
                                                       counterfactual=B_star,
                                                       metadata=(; raw_debt=raw,
                                                                 mean_debt=mean_debt,
                                                                 fractional_debt=frac_debt,
                                                                 normalized=def.normalized,
                                                                 baseline_biomass=B_star,
                                                                 final_biomass=final_b,
                                                                 pulse_fraction=pf))
    end
end

# ==============================================================================
# 10. DecisionAnalysis weak-dependency extension entry points
# ==============================================================================

"""
    foodweb_utility(metric::Symbol = :total_biomass; weights = nothing, fn = nothing,
                    cost_weight = 0.0, scale = 1.0)

Construct a `FoodWebConservationUtility <: EcologicalInterfaces.AbstractUtility` mapping
food-web simulation outcomes (`:total_biomass`, `:richness`, `:persistence`,
`:basal_biomass`, `:consumer_biomass`, `:min_guild_biomass`, `:min_biomass`,
`:harvest_yield`, `:mean_trophic_level`, `:weighted`, or `:custom`) to a scalar payoff for
`DecisionAnalysis.jl`, optionally deducting `cost_weight * o.management_cost`.

Requires `using DecisionAnalysis` (extension `FoodWebDynamicsDecisionAnalysisExt`).
"""
function foodweb_utility(metric::Symbol=:total_biomass; kwargs...)
    ext = Base.get_extension(FoodWebDynamics, :FoodWebDynamicsDecisionAnalysisExt)
    ext === nothing &&
        error("foodweb_utility requires DecisionAnalysis.jl: load it with `using DecisionAnalysis`.")
    return ext._foodweb_utility(metric; kwargs...)
end

"""
    foodweb_decision_problem(prob, actions; draws = nothing,
                             utility = foodweb_utility(:total_biomass),
                             replicates = 1, seed = 1, baseline = nothing,
                             feasible = nothing, belief = nothing,
                             on_error = :throw, threaded = false)

Build a `DecisionAnalysis.DecisionProblem` directly from a food-web model or
[`FoodWebScenario`](@ref), candidate management `actions` (including
`EcologicalInterfaces.no_intervention`, [`HarvestEffort`](@ref),
[`InvasivePredatorRemoval`](@ref), [`NutrientManagement`](@ref),
[`MarineProtectedArea`](@ref), [`PollutantMitigation`](@ref),
[`CompositeFoodWebAction`](@ref), or [`FoodWebManagementAction`](@ref)), and uncertain
parameter `draws`.

Runs `DecisionAnalysis.outcomes` with common random numbers (CRN), builds the payoff table
with `utility` (an `EcologicalInterfaces.AbstractUtility`, an outcome-field `Symbol`, or a
callable `o -> Real`), and returns a `DecisionAnalysis.DecisionProblem`.

Requires `using DecisionAnalysis` (extension `FoodWebDynamicsDecisionAnalysisExt`).
"""
function foodweb_decision_problem(prob::_FoodWebLike, actions; kwargs...)
    ext = Base.get_extension(FoodWebDynamics, :FoodWebDynamicsDecisionAnalysisExt)
    ext === nothing &&
        error("foodweb_decision_problem requires DecisionAnalysis.jl: load it with `using DecisionAnalysis`.")
    return ext._foodweb_decision_problem(prob, actions; kwargs...)
end

"""
    foodweb_biomass_survey(prob; metrics = (:basal_biomass, :consumer_biomass),
                           n_samples = 10, obs_sd = 0.15, log_scale = true,
                           survey_tspan = nothing)

Construct a `FoodWebBiomassSurvey <: DecisionAnalysis.AbstractStudyDesign` representing a
pre-decision ecological biomass / trophic survey of `n_samples` independent transects or
hauls observing outcome `metrics` (for example `(:basal_biomass, :consumer_biomass)` or
`(:total_biomass, :mean_trophic_level)`) with measurement standard deviation `obs_sd` (on
the log scale when `log_scale = true`, or additive normal when `log_scale = false`).

Supports both `DecisionAnalysis.SummaryStatistics` and `DecisionAnalysis.ImportanceSampling`
for expected value of sample information (`DecisionAnalysis.evsi`).

Requires `using DecisionAnalysis` (extension `FoodWebDynamicsDecisionAnalysisExt`).
"""
function foodweb_biomass_survey(prob::_FoodWebLike; kwargs...)
    ext = Base.get_extension(FoodWebDynamics, :FoodWebDynamicsDecisionAnalysisExt)
    ext === nothing &&
        error("foodweb_biomass_survey requires DecisionAnalysis.jl: load it with `using DecisionAnalysis`.")
    return ext._foodweb_biomass_survey(prob; kwargs...)
end
