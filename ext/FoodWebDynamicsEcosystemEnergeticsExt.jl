module FoodWebDynamicsEcosystemEnergeticsExt

using EcosystemEnergetics: EcosystemEnergetics, FlowNetwork, flow_network_from_ode,
    ena_metrics, window_of_vitality
using FoodWebDynamics: FoodWebDynamics, ATNCommunity, ATNModel, Community, FoodWebModel,
    LogisticGrowth, NutrientGrowth, nstate
using SciMLBase: ODESolution

function _instantaneous_flows_atn(model::ATNModel, u::AbstractVector{<:Real})
    S = length(model.mass)
    n = nstate(model)
    (length(u) == S || length(u) == n) ||
        throw(DimensionMismatch("state has $(length(u)) entries; expected $S (biomasses) or $n (full state)"))
    B = Float64[model.alive[i] ? max(Float64(u[i]), 0.0) : 0.0 for i in 1:S]

    # flows[r, c] is biomass flux FROM resource r TO consumer c (ENA convention)
    F = zeros(Float64, S, S)
    egestion = zeros(Float64, S)
    for c in 1:S
        (model.alive[c] && !isempty(model.resources[c])) || continue
        Bc = B[c]
        Bc > 0.0 || continue
        hc = model.hill[c]
        den = model.half_saturation[c] + model.interference[c] * Bc
        for r in model.resources[c]
            if model.alive[r] && B[r] > 0.0
                den += model.denominator[c, r] * (B[r]^hc)
            end
        end
        scale = model.rate[c] * Bc / den
        for r in model.resources[c]
            (model.alive[r] && B[r] > 0.0) || continue
            flux = scale * model.numerator[c, r] * (B[r]^hc)
            F[r, c] += flux
            egestion[c] += (1.0 - model.efficiency[r]) * flux
        end
    end

    IN = zeros(Float64, S)
    g = model.growth
    if g isa LogisticGrowth
        plants = Int[i for i in 1:S if model.basal[i] && model.alive[i]]
        for i in plants
            s = 0.0
            for j in plants
                s += g.α[i, j] * B[j]
            end
            gross = g.r[i] * (1.0 - s / g.K[i]) * B[i]
            if gross >= 0.0
                IN[i] = gross
            else
                # Net crowding loss when B > K leaves as respiratory/density dissipation
                egestion[i] += -gross
            end
        end
    elseif g isa NutrientGrowth
        length(u) == n ||
            throw(DimensionMismatch("NutrientGrowth ATNModel requires full state length $n (got $(length(u)))"))
        nn = length(g.supply)
        N = Float64[max(Float64(u[S + l]), 0.0) for l in 1:nn]
        for i in 1:S
            (model.basal[i] && model.alive[i] && B[i] > 0.0) || continue
            G = minimum(N[l] / (g.K[l, i] + N[l]) for l in 1:nn)
            IN[i] = g.r[i] * G * B[i]
        end
    end

    EX = zeros(Float64, S)
    RESP = zeros(Float64, S)
    sink = model.allee_sink
    for i in 1:S
        model.alive[i] || continue
        Bi = B[i]
        RESP[i] = model.metabolism[i] * Bi + egestion[i]
        mort = model.mortality[i] * model.base_mortality[i] * Bi
        allee = (sink !== nothing && sink.strength[i] > 0.0 && Bi > 0.0) ?
            (sink.strength[i] * Bi / (sink.half_saturation[i] + Bi)) : 0.0
        EX[i] = mort + allee
    end
    return F, IN, EX, RESP
end

function _instantaneous_flows_fwm(model::FoodWebModel, B::AbstractVector{<:Real})
    return _instantaneous_flows_atn(ATNModel(model), B)
end

function _build_flow_network(
        F::Matrix{Float64},
        IN::Vector{Float64},
        EX::Vector{Float64},
        RESP::Vector{Float64},
        alive::BitVector,
        efficiencies::Vector{Float64};
        names::Union{Nothing, AbstractVector} = nothing,
        living_only::Bool = false,
        check_balance::Bool = true,
        balance_atol::Real = 1.0e-3,
        strict_thermodynamics::Bool = true,
    )::FlowNetwork
    S = length(alive)
    idx = living_only ? findall(alive) : collect(1:S)
    isempty(idx) && throw(ArgumentError("no compartments selected for FlowNetwork"))
    all_names = if names === nothing
        Symbol[Symbol(:sp, i) for i in 1:S]
    else
        length(names) == S ||
            throw(ArgumentError("names length $(length(names)) != $S"))
        Symbol[Symbol(x) for x in names]
    end
    sub_names = Symbol[all_names[i] for i in idx]
    return flow_network_from_ode(
        F[idx, idx], IN[idx], EX[idx], RESP[idx];
        names = sub_names,
        living = trues(length(idx)),
        efficiencies = efficiencies[idx],
        check_balance = check_balance,
        balance_atol = balance_atol,
        strict_thermodynamics = strict_thermodynamics,
    )
end

function FoodWebDynamics.flow_network(
        model::ATNModel,
        u::AbstractVector{<:Real};
        names::Union{Nothing, AbstractVector} = nothing,
        living_only::Bool = false,
        check_balance::Bool = true,
        balance_atol::Real = 1.0e-3,
        strict_thermodynamics::Bool = true,
    )::FlowNetwork
    F, IN, EX, RESP = _instantaneous_flows_atn(model, u)
    return _build_flow_network(
        F, IN, EX, RESP, model.alive, model.efficiency;
        names = names, living_only = living_only,
        check_balance = check_balance, balance_atol = balance_atol,
        strict_thermodynamics = strict_thermodynamics,
    )
end

function FoodWebDynamics.flow_network(
        model::FoodWebModel,
        B::AbstractVector{<:Real};
        names::Union{Nothing, AbstractVector} = nothing,
        living_only::Bool = false,
        check_balance::Bool = true,
        balance_atol::Real = 1.0e-3,
        strict_thermodynamics::Bool = true,
    )::FlowNetwork
    F, IN, EX, RESP = _instantaneous_flows_fwm(model, B)
    return _build_flow_network(
        F, IN, EX, RESP, model.alive, model.efficiency;
        names = names, living_only = living_only,
        check_balance = check_balance, balance_atol = balance_atol,
        strict_thermodynamics = strict_thermodynamics,
    )
end

function FoodWebDynamics.flow_network(c::ATNCommunity; kwargs...)::FlowNetwork
    return FoodWebDynamics.flow_network(c.model, c.u; kwargs...)
end

function FoodWebDynamics.flow_network(c::Community; kwargs...)::FlowNetwork
    return FoodWebDynamics.flow_network(c.model, c.B; kwargs...)
end

function FoodWebDynamics.flow_network(
        model::Union{ATNModel, FoodWebModel},
        sol::ODESolution;
        tmin::Union{Nothing, Real} = nothing,
        names::Union{Nothing, AbstractVector} = nothing,
        living_only::Bool = false,
        check_balance::Bool = false,
        balance_atol::Real = 1.0e-2,
        strict_thermodynamics::Bool = true,
    )::FlowNetwork
    isempty(sol.t) && throw(ArgumentError("ODESolution is empty"))
    t_cut = tmin === nothing ? sol.t[1] : Float64(tmin)
    keep = Int[k for k in eachindex(sol.t) if sol.t[k] >= t_cut]
    isempty(keep) && (keep = Int[length(sol.t)])

    S = length(model.mass)
    if length(keep) == 1
        return FoodWebDynamics.flow_network(
            model, sol.u[keep[1]];
            names = names, living_only = living_only,
            check_balance = check_balance, balance_atol = balance_atol,
            strict_thermodynamics = strict_thermodynamics,
        )
    end

    # Trapezoidal time average of instantaneous flows over sol.t[keep]
    F_acc = zeros(Float64, S, S)
    IN_acc = zeros(Float64, S)
    EX_acc = zeros(Float64, S)
    RESP_acc = zeros(Float64, S)
    eval_fn = model isa ATNModel ? _instantaneous_flows_atn : _instantaneous_flows_fwm

    F_prev, IN_prev, EX_prev, RESP_prev = eval_fn(model, sol.u[keep[1]])
    t_prev = Float64(sol.t[keep[1]])
    T_tot = 0.0
    for idx_k in 2:length(keep)
        k = keep[idx_k]
        t_cur = Float64(sol.t[k])
        dt = t_cur - t_prev
        F_cur, IN_cur, EX_cur, RESP_cur = eval_fn(model, sol.u[k])
        if dt > 0.0
            w = 0.5 * dt
            F_acc .+= w .* (F_prev .+ F_cur)
            IN_acc .+= w .* (IN_prev .+ IN_cur)
            EX_acc .+= w .* (EX_prev .+ EX_cur)
            RESP_acc .+= w .* (RESP_prev .+ RESP_cur)
            T_tot += dt
        end
        F_prev, IN_prev, EX_prev, RESP_prev = F_cur, IN_cur, EX_cur, RESP_cur
        t_prev = t_cur
    end

    if T_tot > 0.0
        F_acc ./= T_tot
        IN_acc ./= T_tot
        EX_acc ./= T_tot
        RESP_acc ./= T_tot
    else
        F_acc .= F_prev
        IN_acc .= IN_prev
        EX_acc .= EX_prev
        RESP_acc .= RESP_prev
    end

    return _build_flow_network(
        F_acc, IN_acc, EX_acc, RESP_acc, model.alive, model.efficiency;
        names = names, living_only = living_only,
        check_balance = check_balance, balance_atol = balance_atol,
        strict_thermodynamics = strict_thermodynamics,
    )
end

# Direct EcosystemEnergetics constructor & diagnostic dispatches (owned FoodWebDynamics types)
EcosystemEnergetics.FlowNetwork(c::ATNCommunity; kwargs...) =
    FoodWebDynamics.flow_network(c; kwargs...)

EcosystemEnergetics.FlowNetwork(c::Community; kwargs...) =
    FoodWebDynamics.flow_network(c; kwargs...)

EcosystemEnergetics.FlowNetwork(model::ATNModel, u::AbstractVector{<:Real}; kwargs...) =
    FoodWebDynamics.flow_network(model, u; kwargs...)

EcosystemEnergetics.FlowNetwork(model::FoodWebModel, B::AbstractVector{<:Real}; kwargs...) =
    FoodWebDynamics.flow_network(model, B; kwargs...)

EcosystemEnergetics.ena_metrics(c::Union{ATNCommunity, Community}; base::Real = 2.0, kwargs...) =
    ena_metrics(FoodWebDynamics.flow_network(c; kwargs...); base = base)

EcosystemEnergetics.window_of_vitality(
    c::Union{ATNCommunity, Community};
    base::Real = 2.0,
    consumers = nothing,
    lower::Real = 0.22,
    upper::Real = 0.65,
    entropy_threshold::Real = 0.1,
    flow_atol::Real = 1.0e-12,
    kwargs...,
) = window_of_vitality(
    FoodWebDynamics.flow_network(c; kwargs...);
    base = base, consumers = consumers, lower = lower, upper = upper,
    entropy_threshold = entropy_threshold, flow_atol = flow_atol,
)

end # module FoodWebDynamicsEcosystemEnergeticsExt
