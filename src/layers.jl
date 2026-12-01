# Open composable multi-layer decomposition of ExtendedATN (ADR 0009 compliant, Catlab-free).
#
# An `ExtendedATN` couples up to three modular dynamical layers over shared state slots:
#   1. `biomass_layer`: trophic feeding fluxes, logistic/nutrient plant growth, metabolism, and
#      baseline mortality (slots `:biomass` and optional `:nutrients`; optionally reads `:foraging`).
#   2. `foraging_layer`: replicator dynamics of adaptive foraging efforts on the simplex
#      (slot `:foraging`; reads `:biomass` and `:foraging`, optionally reads `:burden` for toxic
#      avoidance).
#   3. `toxicokinetics_layer`: environmental release/decay, uptake, trophic bioaccumulation,
#      depuration, and toxic mortality feedback onto `:biomass` (slots `:environment`, `:burden`;
#      reads `:biomass`, `:environment`, `:burden`, optionally reads `:foraging`; writes
#      `:biomass`, `:environment`, `:burden`).
#
# Layers compose additively via `compose_layers` / `⊕` onto the merged state layout, forming a
# `LayeredATN` whose vector field `layered_rhs!` reproduces `extended_rhs!` term-by-term.

"""
    ATNLayer(name, slots, reads, writes, params, rhs!; optional_reads = Symbol[])

An open dynamical layer of an allometric trophic network:

- `name::Symbol`: identifier of the layer (e.g. `:biomass`, `:foraging`, `:toxicokinetics`).
- `slots::Vector{Pair{Symbol,Int}}`: named state blocks owned by this layer and their lengths.
- `reads::Vector{Symbol}`: required state slots read by this layer.
- `optional_reads::Vector{Symbol}`: state slots coupled when present in the composed layout.
- `writes::Vector{Symbol}`: state slots to which this layer adds tendencies.
- `params`: layer-specific parameter bundle.
- `rhs!`: in-place additive tendency `(du, u, layout, params, t) -> du` adding (`+=`) into `du`.

Evaluate a standalone layer with [`layer_rhs!`](@ref) or compose layers with
[`compose_layers`](@ref) / [`⊕`](@ref).
"""
struct ATNLayer{P,F}
    name::Symbol
    slots::Vector{Pair{Symbol,Int}}
    reads::Vector{Symbol}
    optional_reads::Vector{Symbol}
    writes::Vector{Symbol}
    params::P
    rhs!::F
    function ATNLayer(name::Symbol,
                      slots::AbstractVector{<:Pair{Symbol,<:Integer}},
                      reads::AbstractVector{Symbol},
                      writes::AbstractVector{Symbol},
                      params::P,
                      rhs!::F;
                      optional_reads::AbstractVector{Symbol} = Symbol[]) where {P,F}
        parsed_slots = Pair{Symbol,Int}[]
        seen = Set{Symbol}()
        for (k, d) in slots
            d >= 0 || throw(ArgumentError("slot :$k must have nonnegative dimension, got $d"))
            k in seen && throw(ArgumentError("duplicate slot :$k in ATNLayer :$name"))
            push!(seen, k)
            push!(parsed_slots, k => Int(d))
        end
        return new{P,F}(name, parsed_slots, unique(Symbol[reads...]),
                        unique(Symbol[optional_reads...]), unique(Symbol[writes...]),
                        params, rhs!)
    end
end

function _build_layout(slots::AbstractVector{Pair{Symbol,Int}})
    layout = Dict{Symbol,UnitRange{Int}}()
    offset = 0
    for (name, dim) in slots
        layout[name] = (offset + 1):(offset + dim)
        offset += dim
    end
    return layout
end

"""
    state_layout(x::Union{ATNLayer,LayeredATN}) -> Dict{Symbol,UnitRange{Int}}

Map from each state slot name to its contiguous index range in the state vector `u`.
"""
state_layout(layer::ATNLayer) = _build_layout(layer.slots)

"""
    read_ports(layer::ATNLayer) -> Vector{Symbol}

Required state slots read by `layer`.
"""
read_ports(layer::ATNLayer) = copy(layer.reads)

"""
    write_ports(layer::ATNLayer) -> Vector{Symbol}

State slots to which `layer` adds tendencies.
"""
write_ports(layer::ATNLayer) = copy(layer.writes)

function _check_layer_ports(layer::ATNLayer, layout::AbstractDict{Symbol,UnitRange{Int}})
    missing_reads = [p for p in layer.reads if !haskey(layout, p)]
    isempty(missing_reads) ||
        throw(ArgumentError("ATNLayer :$(layer.name) requires missing read port(s) $missing_reads"))
    missing_writes = [p for p in layer.writes if !haskey(layout, p)]
    isempty(missing_writes) ||
        throw(ArgumentError("ATNLayer :$(layer.name) requires missing write port(s) $missing_writes"))
    return nothing
end

"""
    layer_rhs!(du, u, layer::ATNLayer, t = 0.0)
    layer_rhs!(du, u, layer::ATNLayer, t, layout)

Evaluate the tendency of `layer`.

- The 3/4-argument form constructs the layer's own state layout from `layer.slots`, zeros `du`,
  and evaluates `layer` (throwing `ArgumentError` if any required read/write port is external).
- The 5-argument form uses a shared `layout::AbstractDict{Symbol,UnitRange{Int}}` and **adds**
  (`+=`) `layer`'s tendency into `du` without zeroing `du` first.
"""
function layer_rhs!(du, u, layer::ATNLayer, t::Real = 0.0)
    layout = state_layout(layer)
    _check_layer_ports(layer, layout)
    n = sum(last, layer.slots; init = 0)
    length(u) == n || throw(DimensionMismatch("state length $(length(u)) != expected $n for layer :$(layer.name)"))
    length(du) == n || throw(DimensionMismatch("du length $(length(du)) != expected $n for layer :$(layer.name)"))
    fill!(du, zero(eltype(du)))
    layer.rhs!(du, u, layout, layer.params, t)
    return du
end

function layer_rhs!(du, u, layer::ATNLayer, t::Real, layout::AbstractDict{Symbol,UnitRange{Int}})
    _check_layer_ports(layer, layout)
    layer.rhs!(du, u, layout, layer.params, t)
    return du
end

"""
    LayeredATN

Additive composition of one or more [`ATNLayer`](@ref)s over a merged state layout (`slots` and
`layout`). Build one with [`compose_layers`](@ref), [`⊕`](@ref), or `LayeredATN(x::ExtendedATN)`.
Evaluate its combined vector field with [`layered_rhs!`](@ref).
"""
struct LayeredATN
    name::Symbol
    layers::Vector{ATNLayer}
    slots::Vector{Pair{Symbol,Int}}
    layout::Dict{Symbol,UnitRange{Int}}
end

state_layout(sys::LayeredATN) = sys.layout
nstate(sys::LayeredATN) = sum(last, sys.slots; init = 0)

"""
    open_ports(sys::LayeredATN) -> Vector{Symbol}

Required read or write ports of constituent layers that are not yet bound to any state slot in
`sys`. Empty when `sys` is closed ([`isclosed`](@ref)).
"""
function open_ports(sys::LayeredATN)
    unbound = Symbol[]
    for layer in sys.layers
        for p in layer.reads
            haskey(sys.layout, p) || p in unbound || push!(unbound, p)
        end
        for p in layer.writes
            haskey(sys.layout, p) || p in unbound || push!(unbound, p)
        end
    end
    return unbound
end

"""
    isclosed(sys::LayeredATN) -> Bool

Whether every required read and write port of every constituent layer is bound to an internal
state slot of `sys` (i.e. `isempty(open_ports(sys))`).
"""
isclosed(sys::LayeredATN) = isempty(open_ports(sys))

# Internal helpers for layer RHS kernels
########################################

function _plant_growth_layered!(dB, du, u, B, m::ATNModel, g::LogisticGrowth, layout)
    S = length(m.mass)
    z = zero(eltype(u))
    for i in 1:S
        (m.basal[i] && m.alive[i]) || continue
        s = z
        for j in 1:S
            (m.basal[j] && m.alive[j]) && (s += g.α[i, j] * B[j])
        end
        dB[i] += g.r[i] * (1 - s / g.K[i]) * B[i]
    end
    return nothing
end

function _plant_growth_layered!(dB, du, u, B, m::ATNModel, g::NutrientGrowth, layout)
    S = length(m.mass)
    z = zero(eltype(u))
    nrng = layout[:nutrients]
    N_raw = @view u[nrng]
    dN = @view du[nrng]
    nn = length(g.supply)
    N = [max(N_raw[l], z) for l in 1:nn]
    for l in 1:nn
        dN[l] += g.turnover * (g.supply[l] - N_raw[l])
    end
    for i in 1:S
        (m.basal[i] && m.alive[i]) || continue
        G = minimum(N[l] / (g.K[l, i] + N[l]) for l in 1:nn)
        uptake = g.r[i] * G * B[i]
        dB[i] += uptake
        for l in 1:nn
            dN[l] -= g.v[l, i] * uptake
        end
    end
    return nothing
end

function _biomass_layer_rhs!(du, u, layout, m::ATNModel, t)
    S = length(m.mass)
    z = zero(eltype(u))
    brng = layout[:biomass]
    B = @view u[brng]
    dB = @view du[brng]
    has_foraging = haskey(layout, :foraging)
    α = has_foraging ? (@view u[layout[:foraging]]) : nothing
    l = 0
    for c in 1:S
        res = m.resources[c]
        n = length(res)
        if !(m.alive[c] && n > 0)
            l += n
            continue
        end
        Bq(r) = m.alive[r] ? max(B[r], z)^m.hill[c] : z
        φ(k) = α !== nothing ? max(α[l + k], z) * n : one(z)
        den = m.half_saturation[c] + m.interference[c] * max(B[c], z)
        for (k, r) in enumerate(res)
            den += φ(k) * m.denominator[c, r] * Bq(r)
        end
        for (k, r) in enumerate(res)
            perunit = m.rate[c] * n * m.numerator[c, r] * Bq(r) / den
            flux = (φ(k) / n) * perunit * B[c]
            dB[c] += m.efficiency[r] * flux
            m.alive[r] && (dB[r] -= flux)
        end
        l += n
    end
    _plant_growth_layered!(dB, du, u, B, m, m.growth, layout)
    for i in 1:S
        m.alive[i] || continue
        mort = m.mortality[i] * m.base_mortality[i]
        dB[i] -= (m.metabolism[i] + mort) * B[i]
    end
    return du
end

struct _ForagingParams{G}
    model::ATNModel{G}
    links::Vector{Tuple{Int,Int}}
    adaptation::Float64
    pollutant::Union{Nothing,Pollutant}
    avoidance::Bool
end

function _foraging_layer_rhs!(du, u, layout, p::_ForagingParams, t)
    m = p.model
    pol = p.pollutant
    S = length(m.mass)
    z = zero(eltype(u))
    T = typeof(one(eltype(u)) * 1.0)
    B = @view u[layout[:biomass]]
    α = @view u[layout[:foraging]]
    dα = @view du[layout[:foraging]]
    P = haskey(layout, :burden) ? (@view u[layout[:burden]]) : nothing
    l = 0
    for c in 1:S
        res = m.resources[c]
        n = length(res)
        if !(m.alive[c] && n > 0)
            l += n
            continue
        end
        Bq(r) = m.alive[r] ? max(B[r], z)^m.hill[c] : z
        φ(k) = max(α[l + k], z) * n
        den = m.half_saturation[c] + m.interference[c] * max(B[c], z)
        for (k, r) in enumerate(res)
            den += φ(k) * m.denominator[c, r] * Bq(r)
        end
        gs = Vector{T}(undef, n)
        avg, tot = z, z
        for (k, r) in enumerate(res)
            perunit = m.rate[c] * n * m.numerator[c, r] * Bq(r) / den
            g = m.efficiency[r] * perunit
            if p.avoidance && pol !== nothing && P !== nothing
                conc_r = B[r] ≤ z ? z : max(P[r], z) / B[r]
                g -= perunit * pol.assimilation * conc_r * pol.sensitivity[c] / max(pol.depuration[c], eps())
            end
            gs[k] = g
            ak = max(α[l + k], z)
            avg += ak * g
            tot += ak
        end
        tot > z && (avg /= tot)
        for k in 1:n
            dα[l + k] += p.adaptation * max(α[l + k], z) * (gs[k] - avg)
        end
        l += n
    end
    return du
end

struct _ToxicokineticsParams{G}
    model::ATNModel{G}
    pollutant::Pollutant
end

function _toxicokinetics_layer_rhs!(du, u, layout, p::_ToxicokineticsParams, t)
    m = p.model
    pol = p.pollutant
    S = length(m.mass)
    z = zero(eltype(u))
    B = @view u[layout[:biomass]]
    dB = @view du[layout[:biomass]]
    E = @view u[layout[:environment]]
    dE = @view du[layout[:environment]]
    P = @view u[layout[:burden]]
    dP = @view du[layout[:burden]]
    α = haskey(layout, :foraging) ? (@view u[layout[:foraging]]) : nothing
    conc(i) = B[i] ≤ z ? z : max(P[i], z) / B[i]
    l = 0
    for c in 1:S
        res = m.resources[c]
        n = length(res)
        if !(m.alive[c] && n > 0)
            l += n
            continue
        end
        Bq(r) = m.alive[r] ? max(B[r], z)^m.hill[c] : z
        φ(k) = α !== nothing ? max(α[l + k], z) * n : one(z)
        den = m.half_saturation[c] + m.interference[c] * max(B[c], z)
        for (k, r) in enumerate(res)
            den += φ(k) * m.denominator[c, r] * Bq(r)
        end
        for (k, r) in enumerate(res)
            perunit = m.rate[c] * n * m.numerator[c, r] * Bq(r) / den
            flux = (φ(k) / n) * perunit * B[c]
            cr = conc(r)
            dP[c] += pol.assimilation * flux * cr
            m.alive[r] && (dP[r] -= flux * cr)
        end
        l += n
    end
    for i in 1:S
        m.alive[i] || continue
        mort = m.mortality[i] * m.base_mortality[i]
        dB[i] -= pol.sensitivity[i] * max(P[i], z)
        dP[i] += pol.uptake[i] * max(E[1], z) * B[i] - (pol.depuration[i] + mort) * P[i]
    end
    dE[1] += release(pol, t) - pol.decay * E[1]
    return du
end

# Layer constructors
####################

"""
    biomass_layer(model::ATNModel; name = :biomass) -> ATNLayer
    biomass_layer(model::FoodWebModel; name = :biomass) -> ATNLayer
    biomass_layer(x::ExtendedATN; name = :biomass) -> ATNLayer

Extract the biomass (and nutrient, for [`NutrientGrowth`](@ref)) dynamical layer of an ATN or
bioenergetic food-web model. Optionally reads `:foraging` efforts when composed with a
[`foraging_layer`](@ref).
"""
function biomass_layer(model::ATNModel; name::Symbol = :biomass)
    S = length(model.mass)
    nn = nnutrients(model.growth)
    slots = nn > 0 ? Pair{Symbol,Int}[:biomass => S, :nutrients => nn] : Pair{Symbol,Int}[:biomass => S]
    rw = nn > 0 ? Symbol[:biomass, :nutrients] : Symbol[:biomass]
    return ATNLayer(name, slots, rw, rw, model, _biomass_layer_rhs!; optional_reads = [:foraging])
end
biomass_layer(model::FoodWebModel; name::Symbol = :biomass) = biomass_layer(ATNModel(model); name = name)
biomass_layer(x::ExtendedATN; name::Symbol = :biomass) = biomass_layer(x.base; name = name)

"""
    foraging_layer(model::ATNModel; adaptation = 1.0, pollutant = nothing, avoidance = false,
                   name = :foraging) -> ATNLayer
    foraging_layer(model::FoodWebModel; kwargs...) -> ATNLayer
    foraging_layer(x::ExtendedATN; name = :foraging) -> ATNLayer

Extract the adaptive-foraging replicator layer (`:foraging` slot, one effort per feeding link).
Reads `:biomass` and `:foraging`, and optionally reads `:burden` when `avoidance = true` and a
[`Pollutant`](@ref) is supplied.
"""
function foraging_layer(model::ATNModel;
                        adaptation::Real = 1.0,
                        pollutant::Union{Nothing,Pollutant} = nothing,
                        avoidance::Bool = false,
                        name::Symbol = :foraging)
    links = [(c, r) for c in eachindex(model.mass) for r in model.resources[c]]
    params = _ForagingParams(model, links, Float64(adaptation), pollutant, avoidance)
    opt = (avoidance && pollutant !== nothing) ? Symbol[:burden] : Symbol[]
    return ATNLayer(name, [:foraging => length(links)], [:biomass, :foraging], [:foraging],
                    params, _foraging_layer_rhs!; optional_reads = opt)
end
foraging_layer(model::FoodWebModel; kwargs...) = foraging_layer(ATNModel(model); kwargs...)
foraging_layer(x::ExtendedATN; name::Symbol = :foraging) =
    foraging_layer(x.base; adaptation = x.adaptation, pollutant = x.pollutant,
                   avoidance = x.avoidance, name = name)

"""
    toxicokinetics_layer(model::ATNModel, pollutant::Pollutant; name = :toxicokinetics) -> ATNLayer
    toxicokinetics_layer(model::FoodWebModel, pollutant::Pollutant; name = :toxicokinetics) -> ATNLayer
    toxicokinetics_layer(x::ExtendedATN; name = :toxicokinetics) -> ATNLayer

Extract the pollutant toxicokinetics and toxic-mortality coupling layer (slots `:environment` and
`:burden`). Reads `:biomass`, `:environment`, `:burden` (and optionally `:foraging`) and writes to
`:biomass`, `:environment`, and `:burden`.
"""
function toxicokinetics_layer(model::ATNModel, pollutant::Pollutant; name::Symbol = :toxicokinetics)
    S = length(model.mass)
    params = _ToxicokineticsParams(model, pollutant)
    return ATNLayer(name, [:environment => 1, :burden => S],
                    [:biomass, :environment, :burden],
                    [:biomass, :environment, :burden],
                    params, _toxicokinetics_layer_rhs!; optional_reads = [:foraging])
end
toxicokinetics_layer(model::FoodWebModel, pollutant::Pollutant; name::Symbol = :toxicokinetics) =
    toxicokinetics_layer(ATNModel(model), pollutant; name = name)
function toxicokinetics_layer(x::ExtendedATN; name::Symbol = :toxicokinetics)
    x.pollutant === nothing &&
        throw(ArgumentError("ExtendedATN has no pollutant; supply a Pollutant to toxicokinetics_layer(model, pollutant)"))
    return toxicokinetics_layer(x.base, x.pollutant; name = name)
end

# Ecological mechanism layers (open modifiers on `:biomass`)
############################################################

struct _StageCannibalismParams
    juvenile_idx::Int
    adult_idx::Int
    kappa::Float64
    r_base::Float64
    maturation_rate::Float64
    adult_mortality::Float64
end

function _stage_cannibalism_rhs!(du, u, layout, p::_StageCannibalismParams, t)
    B = @view u[layout[:biomass]]
    dB = @view du[layout[:biomass]]
    max_idx = max(p.juvenile_idx, p.adult_idx)
    max_idx <= length(B) || throw(BoundsError(B, max_idx))
    z = zero(eltype(u))
    J = max(B[p.juvenile_idx], z)
    A = max(B[p.adult_idx], z)
    rec = p.r_base * A * exp(-p.kappa * A)
    mat = p.maturation_rate * J
    dB[p.juvenile_idx] += rec - mat
    dB[p.adult_idx] += mat - p.adult_mortality * A
    return du
end

"""
    stage_cannibalism_layer(juvenile_idx::Int, adult_idx::Int, kappa::Real;
                            r_base = 1.0, maturation_rate = 0.0, adult_mortality = 0.0,
                            nspecies = nothing, name = :stage_cannibalism) -> ATNLayer

Construct an open [`ATNLayer`](@ref) representing stage-structured Ricker adult-on-juvenile
cannibalism and optional maturation/mortality between species slots `juvenile_idx` (`J`) and
`adult_idx` (`A`) within `:biomass`:

```math
\\begin{aligned}
\\dot{J} &+= r_{\\text{base}} A e^{-\\kappa A} - \\mu_{\\text{mat}} J, \\\\
\\dot{A} &+= \\mu_{\\text{mat}} J - m_A A.
\\end{aligned}
```

The Ricker recruitment term peaks at adult biomass ``A = 1 / \\kappa`` (for ``\\kappa > 0``)
and declines at higher adult densities due to cannibalism. By default (`nspecies = nothing`)
the layer owns no state slots and reads/writes `:biomass` as an open port so it composes
with any [`biomass_layer`](@ref) via [`⊕`](@ref); pass `nspecies` to own a standalone
`:biomass => nspecies` slot.
"""
function stage_cannibalism_layer(juvenile_idx::Int, adult_idx::Int, kappa::Real;
                                 r_base::Real = 1.0,
                                 maturation_rate::Real = 0.0,
                                 adult_mortality::Real = 0.0,
                                 nspecies::Union{Nothing,Int} = nothing,
                                 name::Symbol = :stage_cannibalism)
    juvenile_idx >= 1 || throw(ArgumentError("juvenile_idx must be >= 1, got $juvenile_idx"))
    adult_idx >= 1 || throw(ArgumentError("adult_idx must be >= 1, got $adult_idx"))
    juvenile_idx != adult_idx ||
        throw(ArgumentError("juvenile_idx and adult_idx must be distinct, got $juvenile_idx"))
    kappa >= 0 || throw(ArgumentError("kappa must be nonnegative, got $kappa"))
    r_base >= 0 || throw(ArgumentError("r_base must be nonnegative, got $r_base"))
    maturation_rate >= 0 ||
        throw(ArgumentError("maturation_rate must be nonnegative, got $maturation_rate"))
    adult_mortality >= 0 ||
        throw(ArgumentError("adult_mortality must be nonnegative, got $adult_mortality"))
    slots = Pair{Symbol,Int}[]
    if nspecies !== nothing
        req = max(juvenile_idx, adult_idx)
        nspecies >= req ||
            throw(ArgumentError("nspecies must be >= max(juvenile_idx, adult_idx) = $req, got $nspecies"))
        push!(slots, :biomass => nspecies)
    end
    params = _StageCannibalismParams(juvenile_idx, adult_idx, Float64(kappa),
                                     Float64(r_base), Float64(maturation_rate),
                                     Float64(adult_mortality))
    return ATNLayer(name, slots, [:biomass], [:biomass], params, _stage_cannibalism_rhs!)
end

struct _ShepherdRecruitmentParams
    species_idx::Int
    alpha::Float64
    K::Float64
    beta::Float64
end

function _shepherd_recruitment_rhs!(du, u, layout, p::_ShepherdRecruitmentParams, t)
    B = @view u[layout[:biomass]]
    dB = @view du[layout[:biomass]]
    p.species_idx <= length(B) || throw(BoundsError(B, p.species_idx))
    z = zero(eltype(u))
    Bi = max(B[p.species_idx], z)
    if Bi > z
        dB[p.species_idx] += p.alpha * Bi / (one(z) + (Bi / p.K)^p.beta)
    end
    return du
end

"""
    shepherd_recruitment_layer(species_idx::Int, alpha::Real, K::Real, beta::Real;
                               nspecies = nothing, name = :shepherd_recruitment) -> ATNLayer

Construct an open [`ATNLayer`](@ref) adding Shepherd (1982) stock-recruitment to species
`species_idx` in `:biomass`:

```math
\\dot{B}_i += \\frac{\\alpha B_i}{1 + (B_i / K)^\\beta}.
```

At ``\\beta = 1`` this reduces to saturating Beverton–Holt recruitment; for ``\\beta > 1`` it
produces humped overcompensatory recruitment peaking at ``B_i^* = K (\\beta - 1)^{-1/\\beta}``
(e.g., den-limited semelparous *Octopus vulgaris* recruitment). By default
(`nspecies = nothing`) the layer reads/writes `:biomass` as an open port for composition via
[`⊕`](@ref); pass `nspecies` to own a standalone `:biomass => nspecies` slot.
"""
function shepherd_recruitment_layer(species_idx::Int, alpha::Real, K::Real, beta::Real;
                                    nspecies::Union{Nothing,Int} = nothing,
                                    name::Symbol = :shepherd_recruitment)
    species_idx >= 1 || throw(ArgumentError("species_idx must be >= 1, got $species_idx"))
    alpha >= 0 || throw(ArgumentError("alpha must be nonnegative, got $alpha"))
    K > 0 || throw(ArgumentError("K must be positive, got $K"))
    beta > 0 || throw(ArgumentError("beta must be positive, got $beta"))
    slots = Pair{Symbol,Int}[]
    if nspecies !== nothing
        nspecies >= species_idx ||
            throw(ArgumentError("nspecies must be >= species_idx = $species_idx, got $nspecies"))
        push!(slots, :biomass => nspecies)
    end
    params = _ShepherdRecruitmentParams(species_idx, Float64(alpha), Float64(K),
                                        Float64(beta))
    return ATNLayer(name, slots, [:biomass], [:biomass], params, _shepherd_recruitment_rhs!)
end

struct _SpatialRefugeParams
    predator_idx::Int
    prey_idx::Int
    attack_rate::Float64
    overlap::Float64
    handling_time::Float64
    efficiency::Float64
end

function _spatial_refuge_rhs!(du, u, layout, p::_SpatialRefugeParams, t)
    B = @view u[layout[:biomass]]
    dB = @view du[layout[:biomass]]
    max_idx = max(p.predator_idx, p.prey_idx)
    max_idx <= length(B) || throw(BoundsError(B, max_idx))
    z = zero(eltype(u))
    P = max(B[p.predator_idx], z)
    N = max(B[p.prey_idx], z)
    eff_attack = p.overlap * p.attack_rate
    flux = eff_attack * N * P / (one(z) + eff_attack * p.handling_time * N)
    dB[p.prey_idx] -= flux
    dB[p.predator_idx] += p.efficiency * flux
    return du
end

"""
    spatial_refuge_layer(predator_idx::Int, prey_idx::Int, attack_rate::Real, overlap::Real;
                         handling_time = 0.0, efficiency = 0.5, nspecies = nothing,
                         name = :spatial_refuge) -> ATNLayer

Construct an open [`ATNLayer`](@ref) adding a predator–prey Holling functional response
modulated by spatial habitat-overlap fraction `overlap ∈ [0, 1]`:

```math
\\Phi = \\frac{\\omega a B_{\\text{prey}} B_{\\text{pred}}}{1 + \\omega a h B_{\\text{prey}}},
\\qquad \\dot{B}_{\\text{prey}} -= \\Phi,
\\qquad \\dot{B}_{\\text{pred}} += e \\Phi,
```

where ``\\omega = \\text{overlap}``, ``a = \\text{attack\\_rate}``, ``h = \\text{handling\\_time}``,
and ``e = \\text{efficiency}``. `overlap = 0` yields complete spatial refuge (zero predation)
and `overlap = 1` gives full encounter (e.g., brackish-lagoon salinity refuge for
*Callinectes sapidus* against *Octopus vulgaris*). By default (`nspecies = nothing`) the
layer reads/writes `:biomass` as an open port for composition via [`⊕`](@ref); pass
`nspecies` to own a standalone `:biomass => nspecies` slot.
"""
function spatial_refuge_layer(predator_idx::Int, prey_idx::Int, attack_rate::Real,
                              overlap::Real;
                              handling_time::Real = 0.0,
                              efficiency::Real = 0.5,
                              nspecies::Union{Nothing,Int} = nothing,
                              name::Symbol = :spatial_refuge)
    predator_idx >= 1 || throw(ArgumentError("predator_idx must be >= 1, got $predator_idx"))
    prey_idx >= 1 || throw(ArgumentError("prey_idx must be >= 1, got $prey_idx"))
    predator_idx != prey_idx ||
        throw(ArgumentError("predator_idx and prey_idx must be distinct, got $predator_idx"))
    attack_rate >= 0 || throw(ArgumentError("attack_rate must be nonnegative, got $attack_rate"))
    0 <= overlap <= 1 || throw(ArgumentError("overlap must lie in [0, 1], got $overlap"))
    handling_time >= 0 ||
        throw(ArgumentError("handling_time must be nonnegative, got $handling_time"))
    0 <= efficiency <= 1 ||
        throw(ArgumentError("efficiency must lie in [0, 1], got $efficiency"))
    slots = Pair{Symbol,Int}[]
    if nspecies !== nothing
        req = max(predator_idx, prey_idx)
        nspecies >= req ||
            throw(ArgumentError("nspecies must be >= max(predator_idx, prey_idx) = $req, got $nspecies"))
        push!(slots, :biomass => nspecies)
    end
    params = _SpatialRefugeParams(predator_idx, prey_idx, Float64(attack_rate),
                                  Float64(overlap), Float64(handling_time),
                                  Float64(efficiency))
    return ATNLayer(name, slots, [:biomass], [:biomass], params, _spatial_refuge_rhs!)
end

# Composition
#############

"""
    compose_layers(layers...; name = :extended_atn) -> LayeredATN

Compose [`ATNLayer`](@ref)s (or existing [`LayeredATN`](@ref)s) additively onto a shared state
layout, merging identical slot names (checking dimension agreement). Preserves first-appearance
slot ordering; throws `DimensionMismatch` if two layers declare the same slot with conflicting
dimensions.
"""
function compose_layers(items::Union{ATNLayer,LayeredATN}...; name::Symbol = :extended_atn)
    isempty(items) && throw(ArgumentError("compose_layers requires at least one ATNLayer"))
    flat = ATNLayer[]
    for item in items
        if item isa ATNLayer
            push!(flat, item)
        else
            append!(flat, item.layers)
        end
    end
    slots = Pair{Symbol,Int}[]
    dims = Dict{Symbol,Int}()
    for layer in flat
        for (slot, dim) in layer.slots
            if haskey(dims, slot)
                dims[slot] == dim ||
                    throw(DimensionMismatch("slot :$slot has conflicting dimensions $(dims[slot]) and $dim"))
            else
                dims[slot] = dim
                push!(slots, slot => dim)
            end
        end
    end
    return LayeredATN(name, flat, slots, _build_layout(slots))
end

"""
    l1 ⊕ l2 -> LayeredATN

Associative additive composition of [`ATNLayer`](@ref)s and/or [`LayeredATN`](@ref)s, shorthand
for [`compose_layers`](@ref)`(l1, l2)`.
"""
⊕(a::Union{ATNLayer,LayeredATN}, b::Union{ATNLayer,LayeredATN}) = compose_layers(a, b)

function LayeredATN(x::ExtendedATN; name::Symbol = :extended_atn)
    layers = ATNLayer[biomass_layer(x)]
    adaptive(x) && push!(layers, foraging_layer(x))
    x.pollutant === nothing || push!(layers, toxicokinetics_layer(x))
    return compose_layers(layers...; name = name)
end

"""
    layered_rhs!(du, u, sys::LayeredATN, t = 0.0)

The combined vector field of a closed [`LayeredATN`](@ref): zeros `du` and accumulates each
constituent layer's additive tendency onto the shared state layout. Matches [`extended_rhs!`](@ref)
to machine precision when composed from the corresponding layers of an [`ExtendedATN`](@ref).
"""
function layered_rhs!(du, u, sys::LayeredATN, t::Real = 0.0)
    isclosed(sys) ||
        throw(ArgumentError("LayeredATN :$(sys.name) is open with unbound required port(s) $(open_ports(sys))"))
    n = nstate(sys)
    length(u) == n || throw(DimensionMismatch("state length $(length(u)) != expected $n for LayeredATN :$(sys.name)"))
    length(du) == n || throw(DimensionMismatch("du length $(length(du)) != expected $n for LayeredATN :$(sys.name)"))
    fill!(du, zero(eltype(du)))
    for layer in sys.layers
        layer.rhs!(du, u, sys.layout, layer.params, t)
    end
    return du
end

to_ode_problem(sys::LayeredATN, u0::AbstractVector, tspan) =
    ODEProblem(ODEFunction((du, u, p, t) -> layered_rhs!(du, u, p, t)), Vector{Float64}(u0), tspan, sys)

function _extract_base_atn(sys::LayeredATN)
    for layer in sys.layers
        layer.params isa ATNModel && return layer.params
        layer.params isa _ForagingParams && return layer.params.model
        layer.params isa _ToxicokineticsParams && return layer.params.model
    end
    return nothing
end

function initial_state(sys::LayeredATN, B::AbstractVector; N = nothing)
    m = _extract_base_atn(sys)
    m === nothing && throw(ArgumentError("cannot build initial_state for LayeredATN :$(sys.name) without an ATNModel layer"))
    u = zeros(nstate(sys))
    for (slot, dim) in sys.slots
        rng = sys.layout[slot]
        if slot === :biomass
            length(B) == dim || throw(DimensionMismatch("B has length $(length(B)), expected $dim"))
            u[rng] .= B
        elseif slot === :nutrients
            nvals = something(N, m.growth.supply)
            length(nvals) == dim || throw(DimensionMismatch("N has length $(length(nvals)), expected $dim"))
            u[rng] .= nvals
        elseif slot === :foraging
            links = [(c, r) for c in eachindex(m.mass) for r in m.resources[c]]
            u[rng] .= [1 / length(m.resources[c]) for (c, _) in links]
        elseif slot === :environment || slot === :burden
            u[rng] .= 0.0
        end
    end
    return u
end

function _clamp_nonneg!(v::Vector{Float64})
    @inbounds for i in eachindex(v)
        v[i] < 0.0 && (v[i] = 0.0)
    end
    return v
end

"""
    simulate(layered::LayeredATN, u0::AbstractVector{<:Real}, tspan::Tuple{Real,Real};
             dt = 0.05, clamp_nonneg = true) -> NamedTuple

Integrate a closed [`LayeredATN`](@ref) over `tspan = (t0, t1)` using a fixed-step
fourth-order Runge–Kutta (RK4) scheme calling [`layered_rhs!`](@ref). Returns a named tuple
`(t, u, layout)` with time points `t::Vector{Float64}`, states `u::Vector{Vector{Float64}}`,
and the merged slot layout `layout::Dict{Symbol,UnitRange{Int}}`.

When `clamp_nonneg = true` (the default), state entries are clamped to be nonnegative at each
stage and step. The final step size is shortened if needed so `t[end] == Float64(t1)`.
"""
function simulate(layered::LayeredATN, u0::AbstractVector{<:Real},
                  tspan::Tuple{Real,Real}; dt::Real = 0.05, clamp_nonneg::Bool = true)
    isclosed(layered) ||
        throw(ArgumentError("LayeredATN :$(layered.name) is open with unbound required port(s) $(open_ports(layered))"))
    n = nstate(layered)
    length(u0) == n ||
        throw(DimensionMismatch("u0 has length $(length(u0)), expected $n for LayeredATN :$(layered.name)"))
    t0 = Float64(tspan[1])
    t1 = Float64(tspan[2])
    t1 >= t0 || throw(ArgumentError("tspan must satisfy t1 >= t0, got $tspan"))
    dt_f = Float64(dt)
    dt_f > 0 || throw(ArgumentError("dt must be positive, got $dt"))

    y = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        y[i] = Float64(u0[i])
    end
    clamp_nonneg && _clamp_nonneg!(y)

    ts = Float64[t0]
    us = Vector{Float64}[copy(y)]
    t1 == t0 && return (; t = ts, u = us, layout = layered.layout)

    k1 = Vector{Float64}(undef, n)
    k2 = Vector{Float64}(undef, n)
    k3 = Vector{Float64}(undef, n)
    k4 = Vector{Float64}(undef, n)
    tmp = Vector{Float64}(undef, n)

    tol = 1e-12 * max(dt_f, abs(t1 - t0), 1.0)
    t = t0
    while t < t1 - tol
        h = (t + dt_f >= t1 - tol) ? (t1 - t) : dt_f
        t_next = (t + dt_f >= t1 - tol) ? t1 : (t + h)
        half_h = 0.5 * h

        layered_rhs!(k1, y, layered, t)
        @inbounds for i in 1:n
            tmp[i] = y[i] + half_h * k1[i]
        end
        clamp_nonneg && _clamp_nonneg!(tmp)

        layered_rhs!(k2, tmp, layered, t + half_h)
        @inbounds for i in 1:n
            tmp[i] = y[i] + half_h * k2[i]
        end
        clamp_nonneg && _clamp_nonneg!(tmp)

        layered_rhs!(k3, tmp, layered, t + half_h)
        @inbounds for i in 1:n
            tmp[i] = y[i] + h * k3[i]
        end
        clamp_nonneg && _clamp_nonneg!(tmp)

        layered_rhs!(k4, tmp, layered, t_next)
        h6 = h / 6.0
        @inbounds for i in 1:n
            y[i] += h6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
        end
        clamp_nonneg && _clamp_nonneg!(y)

        t = t_next
        push!(ts, t)
        push!(us, copy(y))
    end
    return (; t = ts, u = us, layout = layered.layout)
end
