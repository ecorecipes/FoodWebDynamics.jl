module FoodWebDynamicsCausalLoopDiagramsExt

using CausalLoopDiagrams: CausalLoopDiagram, Polarity, POSITIVE, NEGATIVE, NO_EFFECT, INDETERMINATE,
                          add_factor!, add_link!, coarsen, compare_diagrams, link_polarity
using FoodWebDynamics: FoodWebDynamics, ATNCommunity, ATNModel, Community, ExtendedATN,
                       FoodWeb, FoodWebModel, LayeredATN, ObservedWeb, ResilienceCore,
                       nnutrients, richness, trophic_species, _state_names, _trophic_groups

# Helpers
#########

function _cld_from_jacobian(J::AbstractMatrix, names::AbstractVector{Symbol}; atol::Real = 1e-10)
    atol >= 0 || throw(ArgumentError("atol must be nonnegative, got $atol"))
    n = size(J, 1)
    length(names) == n || throw(DimensionMismatch("$(length(names)) names for $n × $n Jacobian"))
    cld = CausalLoopDiagram()
    for f in names
        add_factor!(cld, f)
    end
    for j in 1:n, i in 1:n
        v = J[i, j]
        if v > atol
            add_link!(cld, names[j], names[i], POSITIVE)
        elseif v < -atol
            add_link!(cld, names[j], names[i], NEGATIVE)
        end
    end
    return cld
end

function _resolve_names(default_names::Vector{String}, taxa)
    taxa === nothing && return Symbol.(default_names)
    length(taxa) == length(default_names) ||
        throw(DimensionMismatch("$(length(taxa)) taxa supplied for $(length(default_names)) state variables"))
    return Symbol.(collect(taxa))
end

function _ordered_polarity_matrix(cld::CausalLoopDiagram, names::AbstractVector{Symbol})
    K = length(names)
    P = Matrix{Polarity}(undef, K, K)
    for t in 1:K, s in 1:K
        P[s, t] = link_polarity(cld, names[s], names[t])
    end
    return P
end

# Sign diagram extraction
#########################

function FoodWebDynamics.sign_diagram(model::FoodWebModel, eq::AbstractVector;
                                      atol::Real = 1e-10,
                                      taxa = nothing,
                                      living_only::Bool = true)
    op = ResilienceCore.linearise(model, eq; living_only = living_only)
    names = _resolve_names(_state_names(model; living_only = living_only), taxa)
    return _cld_from_jacobian(op.J, names; atol = atol)
end

function FoodWebDynamics.sign_diagram(model::ATNModel, eq::AbstractVector;
                                      atol::Real = 1e-10,
                                      taxa = nothing,
                                      living_only::Bool = true)
    op = ResilienceCore.linearise(model, eq; living_only = living_only)
    names = _resolve_names(_state_names(model; living_only = living_only), taxa)
    return _cld_from_jacobian(op.J, names; atol = atol)
end

function FoodWebDynamics.sign_diagram(x::ExtendedATN, eq::AbstractVector;
                                      atol::Real = 1e-10,
                                      taxa = nothing,
                                      t::Real = 0.0,
                                      living_only::Bool = true)
    op = ResilienceCore.linearise(x, eq; t = t, living_only = living_only)
    names = _resolve_names(_state_names(x; living_only = living_only), taxa)
    return _cld_from_jacobian(op.J, names; atol = atol)
end

function FoodWebDynamics.sign_diagram(sys::LayeredATN, eq::AbstractVector;
                                      atol::Real = 1e-10,
                                      taxa = nothing,
                                      t::Real = 0.0)
    op = ResilienceCore.linearise(sys, eq; t = t)
    names = _resolve_names(_state_names(sys), taxa)
    return _cld_from_jacobian(op.J, names; atol = atol)
end

FoodWebDynamics.sign_diagram(c::Community; atol::Real = 1e-10, taxa = nothing) =
    FoodWebDynamics.sign_diagram(c.model, c.B; atol = atol, taxa = taxa, living_only = true)

FoodWebDynamics.sign_diagram(c::ATNCommunity; atol::Real = 1e-10, taxa = nothing) =
    FoodWebDynamics.sign_diagram(c.model, c.u; atol = atol, taxa = taxa, living_only = true)

function FoodWebDynamics.sign_diagram(web::FoodWeb; taxa = nothing)
    S = richness(web)
    names = taxa === nothing ? [Symbol(:sp, i) for i in 1:S] : Symbol.(collect(taxa))
    length(names) == S || throw(DimensionMismatch("$(length(names)) taxa for $S species"))
    cld = CausalLoopDiagram()
    for f in names
        add_factor!(cld, f)
    end
    for j in 1:S, i in 1:S
        pos = web.A[i, j]
        neg = web.A[j, i]
        if pos && neg
            add_link!(cld, names[j], names[i], INDETERMINATE)
        elseif pos
            add_link!(cld, names[j], names[i], POSITIVE)
        elseif neg
            add_link!(cld, names[j], names[i], NEGATIVE)
        end
    end
    return cld
end

FoodWebDynamics.sign_diagram(w::ObservedWeb) = FoodWebDynamics.sign_diagram(w.web; taxa = w.taxa)

# Trophic-species quotient naturality
#####################################

function _validate_groups(groups::Vector{Vector{Int}}, n::Int)
    seen = falses(n)
    for g in groups
        isempty(g) && throw(ArgumentError("trophic groups must be non-empty"))
        for i in g
            (1 <= i <= n) || throw(ArgumentError("group index $i out of bounds 1:$n"))
            seen[i] && throw(ArgumentError("duplicate index $i across trophic groups"))
            seen[i] = true
        end
    end
    all(seen) || throw(ArgumentError("trophic groups must partition 1:$n"))
    return groups
end

function _lumping_operators(eq::AbstractVector, groups::Vector{Vector{Int}})
    n = length(eq)
    K = length(groups)
    L = zeros(K, n)
    W = zeros(n, K)
    for (I, g) in enumerate(groups)
        tot = sum(max(Float64(eq[i]), 0.0) for i in g)
        for i in g
            L[I, i] = 1.0
            W[i, I] = tot > 0 ? max(Float64(eq[i]), 0.0) / tot : 1.0 / length(g)
        end
    end
    return L, W
end

function _run_trophic_naturality_jacobian(J_fine::AbstractMatrix,
                                          eq_live::AbstractVector,
                                          fine_names::Vector{Symbol},
                                          all_groups::Vector{Vector{Int}};
                                          atol::Real = 1e-10,
                                          case_prefix::AbstractString = "trophic_quotient")
    n = length(fine_names)
    _validate_groups(all_groups, n)
    K = length(all_groups)
    coarse_names = [Symbol(join(string.(fine_names[g]), " | ")) for g in all_groups]
    trophic_map = Dict{Symbol,Symbol}()
    for (I, g) in enumerate(all_groups), i in g
        trophic_map[fine_names[i]] = coarse_names[I]
    end

    L, W = _lumping_operators(eq_live, all_groups)
    x0 = (J = Matrix{Float64}(J_fine), eq = Vector{Float64}(eq_live), names = fine_names)

    F_extract(x) = _cld_from_jacobian(x.J, x.names; atol = atol)
    G_extract(y) = _cld_from_jacobian(y.J, y.names; atol = atol)
    coarsen_cld(d) = coarsen(d, trophic_map; combine = true)
    lump_state(x) = (J = L * x.J * W, eq = L * x.eq, names = coarse_names)

    strict_metric(d_coarsened, d_lumped) = begin
        Pc = _ordered_polarity_matrix(d_coarsened, coarse_names)
        Pl = _ordered_polarity_matrix(d_lumped, coarse_names)
        Float64(count(Pc .!= Pl))
    end
    lax_metric(d_coarsened, d_lumped) = begin
        Pc = _ordered_polarity_matrix(d_coarsened, coarse_names)
        Pl = _ordered_polarity_matrix(d_lumped, coarse_names)
        Float64(count(i -> !issubset(Pl[i], Pc[i]), eachindex(Pc, Pl)))
    end

    strict_report = ResilienceCore.check_naturality("$(case_prefix)_strict",
                                                    F_extract, G_extract, coarsen_cld, x0;
                                                    step_name = :trophic_quotient,
                                                    metric = strict_metric,
                                                    tolerance = 0.0,
                                                    source_to_target = lump_state)

    lax_report = ResilienceCore.check_naturality("$(case_prefix)_lax",
                                                 F_extract, G_extract, coarsen_cld, x0;
                                                 step_name = :trophic_quotient,
                                                 metric = lax_metric,
                                                 tolerance = 0.0,
                                                 source_to_target = lump_state)

    D_fine = F_extract(x0)
    D_coarsened = strict_report.steps[1].lhs
    D_lumped = strict_report.steps[1].rhs
    J_lumped = L * x0.J * W

    Pc = _ordered_polarity_matrix(D_coarsened, coarse_names)
    Pl = _ordered_polarity_matrix(D_lumped, coarse_names)
    ambiguous_links = [
        (source = coarse_names[s], target = coarse_names[t],
         coarsened = Pc[s, t], lumped = Pl[s, t])
        for s in 1:K, t in 1:K
        if Pc[s, t] == INDETERMINATE && Pl[s, t] != INDETERMINATE
    ]

    return (
        strict_report = strict_report,
        lax_report = lax_report,
        exact = strict_report.passed,
        lax = lax_report.passed,
        fine_diagram = D_fine,
        coarsened_diagram = D_coarsened,
        lumped_diagram = D_lumped,
        lumped_jacobian = J_lumped,
        trophic_map = trophic_map,
        groups = all_groups,
        ambiguous_links = ambiguous_links,
        comparison = compare_diagrams(D_coarsened, D_lumped),
    )
end

function FoodWebDynamics.trophic_quotient_naturality(model::FoodWebModel, eq::AbstractVector;
                                                     atol::Real = 1e-10,
                                                     taxa = nothing,
                                                     groups = nothing,
                                                     living_only::Bool = true)
    op = ResilienceCore.linearise(model, eq; living_only = living_only)
    idx = living_only ? findall(model.alive) : collect(1:length(model.mass))
    fine_names = _resolve_names(_state_names(model; living_only = living_only), taxa)
    all_groups = if groups === nothing
        _, gs = _trophic_groups(FoodWeb(model.web.A[idx, idx]))
        gs
    else
        [collect(Int, g) for g in groups]
    end
    return _run_trophic_naturality_jacobian(op.J, op.equilibrium, fine_names, all_groups;
                                            atol = atol, case_prefix = "foodweb_trophic_quotient")
end

function FoodWebDynamics.trophic_quotient_naturality(model::ATNModel, eq::AbstractVector;
                                                     atol::Real = 1e-10,
                                                     taxa = nothing,
                                                     groups = nothing,
                                                     living_only::Bool = true)
    op = ResilienceCore.linearise(model, eq; living_only = living_only)
    idx = living_only ? findall(model.alive) : collect(1:length(model.mass))
    nn = nnutrients(model.growth)
    fine_names = _resolve_names(_state_names(model; living_only = living_only), taxa)
    all_groups = if groups === nothing
        _, sp_groups = _trophic_groups(FoodWeb(model.web.A[idx, idx]))
        n_sp = length(idx)
        nn > 0 ? vcat(sp_groups, [[n_sp + l] for l in 1:nn]) : sp_groups
    else
        [collect(Int, g) for g in groups]
    end
    return _run_trophic_naturality_jacobian(op.J, op.equilibrium, fine_names, all_groups;
                                            atol = atol, case_prefix = "atn_trophic_quotient")
end

FoodWebDynamics.trophic_quotient_naturality(c::Community; atol::Real = 1e-10, taxa = nothing, groups = nothing) =
    FoodWebDynamics.trophic_quotient_naturality(c.model, c.B; atol = atol, taxa = taxa, groups = groups,
                                                living_only = true)

FoodWebDynamics.trophic_quotient_naturality(c::ATNCommunity; atol::Real = 1e-10, taxa = nothing, groups = nothing) =
    FoodWebDynamics.trophic_quotient_naturality(c.model, c.u; atol = atol, taxa = taxa, groups = groups,
                                                living_only = true)

function FoodWebDynamics.trophic_quotient_naturality(w::ObservedWeb)
    wq = trophic_species(w)
    _, groups = _trophic_groups(w.web, w.living)
    fine_names = Symbol.(w.taxa)
    coarse_names = Symbol.(wq.taxa)
    trophic_map = Dict{Symbol,Symbol}()
    for (I, g) in enumerate(groups), i in g
        trophic_map[fine_names[i]] = coarse_names[I]
    end

    F_extract(obs) = FoodWebDynamics.sign_diagram(obs)
    G_extract(obs) = FoodWebDynamics.sign_diagram(obs)
    coarsen_cld(d) = coarsen(d, trophic_map; combine = true)

    strict_metric(d_coarsened, d_lumped) = begin
        Pc = _ordered_polarity_matrix(d_coarsened, coarse_names)
        Pl = _ordered_polarity_matrix(d_lumped, coarse_names)
        Float64(count(Pc .!= Pl))
    end
    lax_metric(d_coarsened, d_lumped) = begin
        Pc = _ordered_polarity_matrix(d_coarsened, coarse_names)
        Pl = _ordered_polarity_matrix(d_lumped, coarse_names)
        Float64(count(i -> !issubset(Pl[i], Pc[i]), eachindex(Pc, Pl)))
    end

    strict_report = ResilienceCore.check_naturality("observed_web_trophic_quotient_strict",
                                                    F_extract, G_extract, coarsen_cld, w;
                                                    step_name = :trophic_quotient,
                                                    metric = strict_metric,
                                                    tolerance = 0.0,
                                                    source_to_target = trophic_species)
    lax_report = ResilienceCore.check_naturality("observed_web_trophic_quotient_lax",
                                                 F_extract, G_extract, coarsen_cld, w;
                                                 step_name = :trophic_quotient,
                                                 metric = lax_metric,
                                                 tolerance = 0.0,
                                                 source_to_target = trophic_species)
    D_fine = F_extract(w)
    D_coarsened = strict_report.steps[1].lhs
    D_lumped = strict_report.steps[1].rhs
    Pc = _ordered_polarity_matrix(D_coarsened, coarse_names)
    Pl = _ordered_polarity_matrix(D_lumped, coarse_names)
    K = length(coarse_names)
    ambiguous_links = [
        (source = coarse_names[s], target = coarse_names[t],
         coarsened = Pc[s, t], lumped = Pl[s, t])
        for s in 1:K, t in 1:K
        if Pc[s, t] == INDETERMINATE && Pl[s, t] != INDETERMINATE
    ]
    return (
        strict_report = strict_report,
        lax_report = lax_report,
        exact = strict_report.passed,
        lax = lax_report.passed,
        fine_diagram = D_fine,
        coarsened_diagram = D_coarsened,
        lumped_diagram = D_lumped,
        trophic_map = trophic_map,
        groups = groups,
        ambiguous_links = ambiguous_links,
        comparison = compare_diagrams(D_coarsened, D_lumped),
    )
end

function FoodWebDynamics.trophic_quotient_naturality(web::FoodWeb; taxa = nothing)
    S = richness(web)
    tx = taxa === nothing ? ["sp$i" for i in 1:S] : string.(collect(taxa))
    obs = ObservedWeb("web", "unspecified", web, tx, fill(NaN, S), trues(S), fill("", S))
    return FoodWebDynamics.trophic_quotient_naturality(obs)
end

end
