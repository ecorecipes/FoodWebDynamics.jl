module FoodWebDynamicsCommunityMatricesExt

using CommunityMatrices: CommunityMatrices, FluxMatrix, Jacobian, MatrixMetadata, SignedDigraph,
                         derived, signed_digraph
using FoodWebDynamics: FoodWebDynamics, ATNCommunity, ATNModel, Community, ExtendedATN,
                       FoodWeb, FoodWebModel, LayeredATN, ObservedWeb, ResilienceCore,
                       adaptive, offsets, nstate, richness, _active_indices, _state_names

function _resolve_meta(meta::Union{Nothing,MatrixMetadata},
                       default_taxa::Vector{String},
                       idx::Union{Nothing,Vector{Int}},
                       state_vars::String,
                       units::String,
                       sign_conv::String,
                       derivation::String)
    if meta === nothing
        return MatrixMetadata(; taxa = default_taxa,
                                state_variables = state_vars,
                                units = units,
                                sign_convention = sign_conv,
                                derivation = derivation,
                                software = "FoodWebDynamics.jl + CommunityMatrices.jl")
    end
    t = if isempty(meta.taxa)
        default_taxa
    elseif length(meta.taxa) == length(default_taxa)
        meta.taxa
    elseif idx !== nothing && maximum(idx; init = 0) <= length(meta.taxa)
        meta.taxa[idx]
    else
        meta.taxa
    end
    base = MatrixMetadata(t, meta.state_variables, meta.units, meta.sign_convention,
                          meta.spatial_bounds, meta.temporal_bounds, meta.derivation,
                          meta.uncertainty, meta.software, meta.licence)
    return derived(base, derivation)
end

# Pairwise feeding flux matrices
################################

function FoodWebDynamics.flux_matrix(model::FoodWebModel, B::AbstractVector;
                                     meta::Union{Nothing,MatrixMetadata} = nothing,
                                     living_only::Bool = true)
    S = length(model.mass)
    length(B) == S || throw(DimensionMismatch("B has $(length(B)) entries for $S species"))
    p1 = 1 + model.params.q
    Bp = [model.alive[j] ? max(Float64(B[j]), 0.0)^p1 : 0.0 for j in 1:S]
    F = zeros(S, S)
    for c in 1:S
        (model.alive[c] && model.w[c] > 0) || continue
        wc = model.w[c]
        res, la, lah = model.resources[c], model.link_attack[c], model.link_ah[c]
        D = 0.0
        for k in eachindex(res)
            D += lah[k] * Bp[res[k]]
        end
        scale = wc / (model.mass[c] * (1 + wc * D))
        Bc = max(Float64(B[c]), 0.0)
        for k in eachindex(res)
            j = res[k]
            model.alive[j] || continue
            F[c, j] = Bc * scale * la[k] * Bp[j]
        end
    end
    idx = living_only ? findall(model.alive) : collect(1:S)
    m = _resolve_meta(meta, ["sp$i" for i in idx], idx,
                      "species biomass", "biomass per time",
                      "entry (i, j) is biomass flux from resource j to consumer i",
                      "pairwise feeding fluxes of FoodWebModel")
    return FluxMatrix(F[idx, idx], max.(Float64.(B[idx]), 0.0); meta = m)
end

function FoodWebDynamics.flux_matrix(model::ATNModel, u::AbstractVector;
                                     meta::Union{Nothing,MatrixMetadata} = nothing,
                                     living_only::Bool = true)
    S = length(model.mass)
    n = nstate(model)
    (length(u) == S || length(u) == n) ||
        throw(DimensionMismatch("state has $(length(u)) entries; expected $S (biomasses) or $n (full state)"))
    B = Float64[u[i] for i in 1:S]
    F = zeros(S, S)
    for c in 1:S
        (model.alive[c] && !isempty(model.resources[c])) || continue
        Bq(r) = model.alive[r] ? max(B[r], 0.0)^model.hill[c] : 0.0
        den = model.half_saturation[c] + model.interference[c] * max(B[c], 0.0)
        for r in model.resources[c]
            den += model.denominator[c, r] * Bq(r)
        end
        scale = model.rate[c] * max(B[c], 0.0) / den
        for r in model.resources[c]
            model.alive[r] || continue
            F[c, r] = scale * model.numerator[c, r] * Bq(r)
        end
    end
    idx = living_only ? findall(model.alive) : collect(1:S)
    m = _resolve_meta(meta, ["sp$i" for i in idx], idx,
                      "species biomass", "biomass per time",
                      "entry (i, j) is biomass flux from resource j to consumer i",
                      "pairwise feeding fluxes of ATNModel")
    return FluxMatrix(F[idx, idx], max.(B[idx], 0.0); meta = m)
end

function FoodWebDynamics.flux_matrix(x::ExtendedATN, u::AbstractVector;
                                     meta::Union{Nothing,MatrixMetadata} = nothing,
                                     living_only::Bool = true)
    m = x.base
    S, _, ia, ie = offsets(x)
    n_full = ie + (x.pollutant === nothing ? 0 : 1 + S)
    (length(u) == S || length(u) == n_full) ||
        throw(DimensionMismatch("state has $(length(u)) entries; expected $S (biomasses) or $n_full (ExtendedATN state)"))
    use_alpha = adaptive(x) && length(u) == n_full
    B = Float64[u[i] for i in 1:S]
    F = zeros(S, S)
    l = 0
    for c in 1:S
        res = m.resources[c]
        n = length(res)
        if !(m.alive[c] && n > 0)
            l += n
            continue
        end
        Bq(r) = m.alive[r] ? max(B[r], 0.0)^m.hill[c] : 0.0
        φ(k) = use_alpha ? max(Float64(u[ia + l + k]), 0.0) * n : 1.0
        den = m.half_saturation[c] + m.interference[c] * max(B[c], 0.0)
        for (k, r) in enumerate(res)
            den += φ(k) * m.denominator[c, r] * Bq(r)
        end
        Bc = max(B[c], 0.0)
        for (k, r) in enumerate(res)
            m.alive[r] || continue
            perunit = m.rate[c] * n * m.numerator[c, r] * Bq(r) / den
            F[c, r] = (φ(k) / n) * perunit * Bc
        end
        l += n
    end
    idx = living_only ? findall(m.alive) : collect(1:S)
    md = _resolve_meta(meta, ["sp$i" for i in idx], idx,
                       "species biomass", "biomass per time",
                       "entry (i, j) is biomass flux from resource j to consumer i",
                       "pairwise feeding fluxes of ExtendedATN")
    return FluxMatrix(F[idx, idx], max.(B[idx], 0.0); meta = md)
end

FoodWebDynamics.flux_matrix(c::Community; meta::Union{Nothing,MatrixMetadata} = nothing,
                            living_only::Bool = true) =
    FoodWebDynamics.flux_matrix(c.model, c.B; meta = meta, living_only = living_only)

FoodWebDynamics.flux_matrix(c::ATNCommunity; meta::Union{Nothing,MatrixMetadata} = nothing,
                            living_only::Bool = true) =
    FoodWebDynamics.flux_matrix(c.model, c.u; meta = meta, living_only = living_only)

# Community Jacobians wrapping ResilienceCore.linearise
#######################################################

function FoodWebDynamics.community_jacobian(model::FoodWebModel, eq::AbstractVector;
                                            meta::Union{Nothing,MatrixMetadata} = nothing,
                                            living_only::Bool = true)
    op = ResilienceCore.linearise(model, eq; living_only = living_only)
    idx = _active_indices(model; living_only = living_only)
    m = _resolve_meta(meta, _state_names(model; living_only = living_only), idx,
                      "species biomass", "per time",
                      "entry (i, j) is ∂(dBᵢ/dt)/∂Bⱼ (effect of j on i)",
                      "linearised Jacobian of FoodWebModel via ResilienceCore.linearise")
    return Jacobian(op; meta = m)
end

function FoodWebDynamics.community_jacobian(model::ATNModel, eq::AbstractVector;
                                            meta::Union{Nothing,MatrixMetadata} = nothing,
                                            living_only::Bool = true)
    op = ResilienceCore.linearise(model, eq; living_only = living_only)
    idx = _active_indices(model; living_only = living_only)
    m = _resolve_meta(meta, _state_names(model; living_only = living_only), idx,
                      "ATN state (biomasses and nutrients)", "per time",
                      "entry (i, j) is ∂(duᵢ/dt)/∂uⱼ (effect of j on i)",
                      "linearised Jacobian of ATNModel via ResilienceCore.linearise")
    return Jacobian(op; meta = m)
end

function FoodWebDynamics.community_jacobian(x::ExtendedATN, eq::AbstractVector;
                                            meta::Union{Nothing,MatrixMetadata} = nothing,
                                            t::Real = 0.0,
                                            living_only::Bool = true)
    op = ResilienceCore.linearise(x, eq; t = t, living_only = living_only)
    idx = _active_indices(x; living_only = living_only)
    m = _resolve_meta(meta, _state_names(x; living_only = living_only), idx,
                      "ExtendedATN state [B; N; α; E; P]", "per time",
                      "entry (i, j) is ∂(duᵢ/dt)/∂uⱼ (effect of j on i)",
                      "linearised Jacobian of ExtendedATN via ResilienceCore.linearise")
    return Jacobian(op; meta = m)
end

function FoodWebDynamics.community_jacobian(sys::LayeredATN, eq::AbstractVector;
                                            meta::Union{Nothing,MatrixMetadata} = nothing,
                                            t::Real = 0.0)
    op = ResilienceCore.linearise(sys, eq; t = t)
    m = _resolve_meta(meta, _state_names(sys), nothing,
                      "LayeredATN state", "per time",
                      "entry (i, j) is ∂(duᵢ/dt)/∂uⱼ (effect of j on i)",
                      "linearised Jacobian of LayeredATN :$(sys.name) via ResilienceCore.linearise")
    return Jacobian(op; meta = m)
end

FoodWebDynamics.community_jacobian(c::Community; meta::Union{Nothing,MatrixMetadata} = nothing) =
    FoodWebDynamics.community_jacobian(c.model, c.B; meta = meta, living_only = true)

FoodWebDynamics.community_jacobian(c::ATNCommunity; meta::Union{Nothing,MatrixMetadata} = nothing) =
    FoodWebDynamics.community_jacobian(c.model, c.u; meta = meta, living_only = true)

# SignedDigraph bridges for FoodWeb, ObservedWeb, and food-web models
#####################################################################

function CommunityMatrices.SignedDigraph(web::FoodWeb; meta::Union{Nothing,MatrixMetadata} = nothing)
    S = richness(web)
    sgn = zeros(Int8, S, S)
    unk = falses(S, S)
    for j in 1:S, i in 1:S
        pos = web.A[i, j]
        neg = web.A[j, i]
        if pos && neg
            unk[i, j] = true
        elseif pos
            sgn[i, j] = Int8(1)
        elseif neg
            sgn[i, j] = Int8(-1)
        end
    end
    m = if meta === nothing
        MatrixMetadata(; taxa = ["sp$i" for i in 1:S],
                         state_variables = "species presence / trophic web",
                         derivation = "trophic interaction signs of FoodWeb",
                         software = "FoodWebDynamics.jl + CommunityMatrices.jl")
    else
        meta
    end
    return SignedDigraph(sgn; unknown = unk, meta = m)
end

CommunityMatrices.signed_digraph(web::FoodWeb; meta::Union{Nothing,MatrixMetadata} = nothing) =
    SignedDigraph(web; meta = meta)

function CommunityMatrices.SignedDigraph(w::ObservedWeb; meta::Union{Nothing,MatrixMetadata} = nothing)
    m = if meta === nothing
        MatrixMetadata(; taxa = copy(w.taxa),
                         state_variables = "observed food-web taxa",
                         derivation = "trophic interaction signs of ObservedWeb $(w.name)",
                         software = "FoodWebDynamics.jl + CommunityMatrices.jl")
    else
        meta
    end
    return SignedDigraph(w.web; meta = m)
end

CommunityMatrices.signed_digraph(w::ObservedWeb; meta::Union{Nothing,MatrixMetadata} = nothing) =
    SignedDigraph(w; meta = meta)

function CommunityMatrices.signed_digraph(model::Union{FoodWebModel,ATNModel,ExtendedATN,LayeredATN},
                                          eq::AbstractVector;
                                          atol::Real = 1e-10,
                                          meta::Union{Nothing,MatrixMetadata} = nothing,
                                          kwargs...)
    J = FoodWebDynamics.community_jacobian(model, eq; meta = meta, kwargs...)
    return signed_digraph(J; atol = atol)
end

CommunityMatrices.SignedDigraph(model::Union{FoodWebModel,ATNModel,ExtendedATN,LayeredATN},
                                eq::AbstractVector;
                                atol::Real = 1e-10,
                                meta::Union{Nothing,MatrixMetadata} = nothing,
                                kwargs...) =
    signed_digraph(model, eq; atol = atol, meta = meta, kwargs...)

CommunityMatrices.signed_digraph(c::Union{Community,ATNCommunity};
                                 atol::Real = 1e-10,
                                 meta::Union{Nothing,MatrixMetadata} = nothing) =
    signed_digraph(FoodWebDynamics.community_jacobian(c; meta = meta); atol = atol)

CommunityMatrices.SignedDigraph(c::Union{Community,ATNCommunity};
                                atol::Real = 1e-10,
                                meta::Union{Nothing,MatrixMetadata} = nothing) =
    signed_digraph(c; atol = atol, meta = meta)

end
