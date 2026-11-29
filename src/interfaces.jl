# EcologicalInterfaces adapter verbs for FoodWebModel, ATNModel, ExtendedATN, Community, and
# ATNCommunity.

# Internal scenario wrapper carrying an optional custom initial state and integration horizon
# when `with_parameters` or `apply_action` sets `B0`/`u0` or `tspan` on a bare model.
struct FoodWebScenario{M}
    model::M
    u0::Union{Nothing,Vector{Float64}}
    tspan::Tuple{Float64,Float64}
end

const _FoodWebLike = Union{FoodWebModel,ATNModel,ExtendedATN,Community,ATNCommunity,FoodWebScenario}

_norm_tspan(t::Real) = (0.0, Float64(t))
_norm_tspan(t::Tuple{Real,Real}) = (Float64(t[1]), Float64(t[2]))
function _norm_tspan(t)
    throw(ArgumentError("tspan must be a real duration or a (t0, t1) tuple, got $t"))
end

# ------------------------------------------------------------------ to_ode_problem extensions

function to_ode_problem(m::FoodWebModel, u0::AbstractVector, tspan)
    return ODEProblem(ODEFunction{true}(rhs!; jac = jacobian!), Vector{Float64}(u0),
                      _norm_tspan(tspan), copy(m))
end
to_ode_problem(c::Community, tspan) = to_ode_problem(c.model, c.B, tspan)
to_ode_problem(c::Community, u0::AbstractVector, tspan) = to_ode_problem(c.model, u0, tspan)
to_ode_problem(c::ATNCommunity, tspan) = to_ode_problem(c.model, c.u, tspan)
to_ode_problem(c::ATNCommunity, u0::AbstractVector, tspan) = to_ode_problem(c.model, u0, tspan)
function to_ode_problem(s::FoodWebScenario, u0::AbstractVector = _default_u0(s),
                        tspan = s.tspan)
    return to_ode_problem(s.model, u0, tspan)
end

# ------------------------------------------------------------------ helper copy & param updaters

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
copy_if_vec(x::AbstractVector) = copy(x)
copy_if_vec(x) = x

const _POLLUTANT_FIELDS = fieldnames(Pollutant)
const _BIOENERGETIC_FIELDS = fieldnames(BioenergeticParameters)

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
        FoodWebModel(m.web, m.params, m.exponents, copy(m.trophic_level), copy(m.mass),
                     copy(m.basal), copy(m.growth), copy(m.metabolism),
                     copy(m.base_mortality), copy(m.mortality), copy(m.efficiency),
                     copy(m.attack), copy(m.handling), [copy(r) for r in m.resources],
                     copy(m.alive), copy(m.w), copy(m.threshold), zeros(S), zeros(S),
                     zeros(S), [copy(a) for a in m.link_attack], [copy(a) for a in m.link_ah])
    else
        new_p = _update_bioenergetic_params(m.params, bp_updates)
        mass_arg = haskey(bp_updates, :Z) ? nothing : m.mass
        rebuilt = FoodWebModel(m.web, new_p, m.exponents; mass = mass_arg)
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
    ordered = sort(collect(pairs(θ)); by = kv -> kv[1] === :y ? 2 : kv[1] === :T ? 3 : 1)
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
                    m2.interference, m2.hill, m2.efficiency, m2.alive, m2.threshold, m2.resources)
end

function _extract_scenario_keys(θ::NamedTuple)
    u0 = nothing
    tspan = nothing
    rest_keys = Symbol[]
    rest_vals = Any[]
    for (k, v) in pairs(θ)
        if k === :B0 || k === :u0
            u0 = Vector{Float64}(v)
        elseif k === :tspan
            tspan = _norm_tspan(v)
        else
            push!(rest_keys, k)
            push!(rest_vals, v)
        end
    end
    rest = NamedTuple{Tuple(rest_keys)}(Tuple(rest_vals))
    return rest, u0, tspan
end

# ------------------------------------------------------------------ with_parameters

EcologicalInterfaces.with_parameters(m::_FoodWebLike, ::Nothing) = m

function EcologicalInterfaces.with_parameters(m::FoodWebModel, θ::NamedTuple)
    isempty(θ) && return m
    rest, u0, tspan = _extract_scenario_keys(θ)
    m2 = isempty(rest) ? copy(m) : _update_foodweb_model(m, rest)
    (u0 === nothing && tspan === nothing) && return m2
    return FoodWebScenario(m2, u0, something(tspan, (0.0, 100.0)))
end

function EcologicalInterfaces.with_parameters(m::ATNModel, θ::NamedTuple)
    isempty(θ) && return m
    rest, u0, tspan = _extract_scenario_keys(θ)
    m2 = isempty(rest) ? _copy_atn_deep(m) : _update_atn_model(m, rest)
    (u0 === nothing && tspan === nothing) && return m2
    return FoodWebScenario(m2, u0, something(tspan, (0.0, 100.0)))
end

function EcologicalInterfaces.with_parameters(x::ExtendedATN, θ::NamedTuple)
    isempty(θ) && return x
    rest, u0, tspan = _extract_scenario_keys(θ)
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
    (u0 === nothing && tspan === nothing) && return x2
    return FoodWebScenario(x2, u0, something(tspan, (0.0, 100.0)))
end

function EcologicalInterfaces.with_parameters(c::Community, θ::NamedTuple)
    isempty(θ) && return c
    rest, u0, tspan = _extract_scenario_keys(θ)
    m2 = isempty(rest) ? copy(c.model) : _update_foodweb_model(c.model, rest)
    B2 = u0 === nothing ? copy(c.B) : u0
    c2 = Community(m2, B2, c.initial_richness, c.dynamic_richness)
    return tspan === nothing ? c2 : FoodWebScenario(c2, nothing, tspan)
end

function EcologicalInterfaces.with_parameters(c::ATNCommunity, θ::NamedTuple)
    isempty(θ) && return c
    rest, u0, tspan = _extract_scenario_keys(θ)
    m2 = isempty(rest) ? _copy_atn_deep(c.model) : _update_atn_model(c.model, rest)
    u2 = if u0 === nothing
        copy(c.u)
    elseif length(u0) == length(m2.mass) && nnutrients(m2.growth) > 0
        vcat(u0, c.u[(length(m2.mass) + 1):end])
    else
        u0
    end
    c2 = ATNCommunity(m2, u2)
    return tspan === nothing ? c2 : FoodWebScenario(c2, nothing, tspan)
end

function EcologicalInterfaces.with_parameters(s::FoodWebScenario, θ::NamedTuple)
    isempty(θ) && return s
    rest, u0_new, tspan_new = _extract_scenario_keys(θ)
    m2 = isempty(rest) ? s.model : EcologicalInterfaces.with_parameters(s.model, rest)
    if m2 isa FoodWebScenario
        return FoodWebScenario(m2.model, something(u0_new, m2.u0, Some(s.u0)),
                               something(tspan_new, m2.tspan))
    end
    return FoodWebScenario(m2, u0_new === nothing ? s.u0 : u0_new,
                           something(tspan_new, s.tspan))
end

# ------------------------------------------------------------------ apply_action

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
    m2 = copy(m)
    for i in idx
        m2.alive[i] = false
    end
    update_diets!(m2)
    return m2
end
function _remove_species(m::ATNModel, idx)
    m2 = copy(m)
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
    return FoodWebScenario(m2, u0, s.tspan)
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
    m2 = copy(m)
    set_mortality!(m2, v)
    return m2
end
function _apply_mortality(m::ATNModel, v)
    m2 = copy(m)
    copyto!(m2.mortality, _as_species_vec(v, length(m2.mass)))
    return m2
end
function _apply_mortality(x::ExtendedATN, v)
    return ExtendedATN(_apply_mortality(x.base, v), copy(x.links), x.adaptation, x.pollutant,
                       x.avoidance)
end
function _apply_mortality(s::FoodWebScenario, v)
    return FoodWebScenario(_apply_mortality(s.model, v), s.u0, s.tspan)
end

EcologicalInterfaces.apply_action(m::_FoodWebLike, ::Nothing) = m
EcologicalInterfaces.apply_action(m::_FoodWebLike, ::NoIntervention) = m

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
        cur = EcologicalInterfaces.with_parameters(cur, NamedTuple{Tuple(param_keys)}(Tuple(param_vals)))
    end
    if haskey(action, :mortality)
        cur = _apply_mortality(cur, action.mortality)
    end
    if haskey(action, :remove)
        cur = _remove_species(cur, action.remove)
    end
    if haskey(action, :tspan)
        ts = _norm_tspan(action.tspan)
        cur = cur isa FoodWebScenario ? FoodWebScenario(cur.model, cur.u0, ts) :
              FoodWebScenario(cur, nothing, ts)
    end
    return cur
end

EcologicalInterfaces.apply_action(m::_FoodWebLike, action) = action(m)

# ------------------------------------------------------------------ simulate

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
                            save_positions = (false, false))
end

function _simulate_foodweb(m::FoodWebModel, u0::AbstractVector, tspan;
                           alg = Tsit5(), reltol::Real = 1e-8, abstol::Real = 1e-10,
                           kwargs...)
    m_sim = copy(m)
    u = Vector{Float64}(u0)
    for i in eachindex(u)
        m_sim.alive[i] || (u[i] = 0.0)
        if m_sim.alive[i] && u[i] < m_sim.threshold[i]
            kill!(m_sim, u, i)
        end
    end
    prob = ODEProblem(ODEFunction{true}(rhs!; jac = jacobian!), u, _norm_tspan(tspan), m_sim)
    return SciMLBase.solve(prob, alg; callback = extinction_callback(), reltol = reltol,
                           abstol = abstol, kwargs...)
end

function _simulate_atn(m::ATNModel, u0::AbstractVector, tspan;
                       alg = Tsit5(), reltol::Real = 1e-8, abstol::Real = 1e-10, kwargs...)
    m_sim = copy(m)
    u = Vector{Float64}(u0)
    S = length(m_sim.mass)
    for i in 1:S
        if !m_sim.alive[i] || u[i] < m_sim.threshold[i]
            m_sim.alive[i] = false
            u[i] = 0.0
        end
    end
    prob = to_ode_problem(m_sim, u, _norm_tspan(tspan))
    return SciMLBase.solve(prob, alg; callback = _atn_extinction_callback(m_sim),
                           reltol = reltol, abstol = abstol, kwargs...)
end

function EcologicalInterfaces.simulate(m::FoodWebModel; rng = nothing, u0 = nothing,
                                       tspan = (0.0, 100.0), kwargs...)
    return _simulate_foodweb(m, u0 === nothing ? _default_u0(m) : u0, tspan; kwargs...)
end

function EcologicalInterfaces.simulate(m::ATNModel; rng = nothing, u0 = nothing,
                                       tspan = (0.0, 100.0), kwargs...)
    return _simulate_atn(m, u0 === nothing ? _default_u0(m) : u0, tspan; kwargs...)
end

function EcologicalInterfaces.simulate(x::ExtendedATN; rng = nothing, u0 = nothing,
                                       tspan = (0.0, 100.0), kwargs...)
    S = length(x.base.mass)
    u = if u0 === nothing
        _default_u0(x)
    elseif length(u0) == S
        initial_state(x, u0)
    else
        Vector{Float64}(u0)
    end
    sol, _ = simulate(x, u, _norm_tspan(tspan); kwargs...)
    return sol
end

function EcologicalInterfaces.simulate(c::Community; rng = nothing, u0 = nothing,
                                       tspan = (0.0, 100.0), kwargs...)
    return _simulate_foodweb(c.model, u0 === nothing ? c.B : u0, tspan; kwargs...)
end

function EcologicalInterfaces.simulate(c::ATNCommunity; rng = nothing, u0 = nothing,
                                       tspan = (0.0, 100.0), kwargs...)
    return _simulate_atn(c.model, u0 === nothing ? c.u : u0, tspan; kwargs...)
end

function EcologicalInterfaces.simulate(s::FoodWebScenario; rng = nothing, u0 = nothing,
                                       tspan = nothing, kwargs...)
    u_use = u0 === nothing ? s.u0 : u0
    ts_use = tspan === nothing ? s.tspan : _norm_tspan(tspan)
    return EcologicalInterfaces.simulate(s.model; rng = rng, u0 = u_use, tspan = ts_use,
                                         kwargs...)
end

# ------------------------------------------------------------------ outcome

_base_model(m::FoodWebModel) = m
_base_model(m::ATNModel) = m
_base_model(x::ExtendedATN) = x.base
_base_model(c::Community) = c.model
_base_model(c::ATNCommunity) = c.model
_base_model(s::FoodWebScenario) = _base_model(s.model)

function _foodweb_outcome(m::Union{FoodWebModel,ATNModel}, u::AbstractVector)
    S = length(m.mass)
    total = 0.0
    basal_b = 0.0
    consumer_b = 0.0
    n_alive = 0
    min_b = Inf
    for i in 1:S
        bi = (m.alive[i] && u[i] >= m.threshold[i]) ? max(Float64(u[i]), 0.0) : 0.0
        if bi > 0.0
            n_alive += 1
            total += bi
            if m.basal[i]
                basal_b += bi
            else
                consumer_b += bi
            end
            bi < min_b && (min_b = bi)
        end
    end
    return (total_biomass = total,
            richness = Float64(n_alive),
            persistence = S == 0 ? 0.0 : n_alive / S,
            basal_biomass = basal_b,
            consumer_biomass = consumer_b,
            min_biomass = n_alive == 0 ? 0.0 : min_b)
end

EcologicalInterfaces.outcome(c::Community) = _foodweb_outcome(c.model, c.B)
EcologicalInterfaces.outcome(c::ATNCommunity) = _foodweb_outcome(c.model, c.u)

function EcologicalInterfaces.outcome(prob::_FoodWebLike, sol::SciMLBase.AbstractSciMLSolution)
    u_end = isempty(sol.u) ? _default_u0(prob) : sol.u[end]
    m_sol = hasproperty(sol, :prob) && hasproperty(sol.prob, :p) &&
            sol.prob.p isa Union{FoodWebModel,ATNModel,ExtendedATN} ?
            _base_model(sol.prob.p) : _base_model(prob)
    return _foodweb_outcome(m_sol, u_end)
end

function EcologicalInterfaces.outcome(prob::_FoodWebLike, res::Tuple{SciMLBase.AbstractSciMLSolution,Any})
    return EcologicalInterfaces.outcome(prob, res[1])
end
