# ResilienceCore linearisation and compositional provenance ledgers for food-web models.

function _active_indices(model::FoodWebModel; living_only::Bool=true)
    return living_only ? findall(model.alive) : collect(1:length(model.mass))
end

function _active_indices(model::ATNModel; living_only::Bool=true)
    S = length(model.mass)
    nn = nnutrients(model.growth)
    sp = living_only ? findall(model.alive) : collect(1:S)
    return nn > 0 ? vcat(sp, collect((S + 1):(S + nn))) : sp
end

function _active_indices(x::ExtendedATN; living_only::Bool=true)
    m = x.base
    S, nn, ia, ie = offsets(x)
    n_total = ie + (x.pollutant === nothing ? 0 : 1 + S)
    living_only || return collect(1:n_total)
    idx = Int[]
    for i in 1:S
        m.alive[i] && push!(idx, i)
    end
    for l in 1:nn
        push!(idx, S + l)
    end
    if adaptive(x)
        for (k, (c, _)) in enumerate(x.links)
            m.alive[c] && push!(idx, ia + k)
        end
    end
    if x.pollutant !== nothing
        push!(idx, ie + 1)
        for i in 1:S
            m.alive[i] && push!(idx, ie + 1 + i)
        end
    end
    return idx
end

function _state_names(model::FoodWebModel; living_only::Bool=true)
    return ["sp$i" for i in _active_indices(model; living_only=living_only)]
end

function _state_names(model::ATNModel; living_only::Bool=true)
    S = length(model.mass)
    nn = nnutrients(model.growth)
    sp = living_only ? findall(model.alive) : collect(1:S)
    names = ["sp$i" for i in sp]
    for l in 1:nn
        push!(names, "N$l")
    end
    return names
end

function _state_names(x::ExtendedATN; living_only::Bool=true)
    m = x.base
    S, nn, _, _ = offsets(x)
    names = String[]
    for i in 1:S
        (!living_only || m.alive[i]) && push!(names, "sp$i")
    end
    for l in 1:nn
        push!(names, "N$l")
    end
    if adaptive(x)
        for (c, r) in x.links
            (!living_only || m.alive[c]) && push!(names, "alpha_$(c)_$(r)")
        end
    end
    if x.pollutant !== nothing
        push!(names, "E")
        for i in 1:S
            (!living_only || m.alive[i]) && push!(names, "P$i")
        end
    end
    return names
end

function _state_names(sys::LayeredATN)
    m = _extract_base_atn(sys)
    names = String[]
    for (slot, dim) in sys.slots
        if slot === :biomass
            append!(names, ["sp$i" for i in 1:dim])
        elseif slot === :nutrients
            append!(names, ["N$l" for l in 1:dim])
        elseif slot === :foraging && m !== nothing
            links = [(c, r) for c in eachindex(m.mass) for r in m.resources[c]]
            append!(names, ["alpha_$(c)_$(r)" for (c, r) in links])
        elseif slot === :environment && dim == 1
            push!(names, "E")
        elseif slot === :burden
            append!(names, ["P$i" for i in 1:dim])
        else
            append!(names, ["$(slot)_$i" for i in 1:dim])
        end
    end
    return names
end

"""
    jacobian(x::ExtendedATN, u; t = 0.0)

The Jacobian of [`extended_rhs!`](@ref) at state `u`, computed by forward-mode automatic
differentiation.
"""
function jacobian(x::ExtendedATN, u::AbstractVector; t::Real=0.0)
    uvec = Vector{Float64}(u)
    return ForwardDiff.jacobian((du, s) -> extended_rhs!(du, s, x, t), zeros(length(uvec)),
                                uvec)
end

"""
    jacobian(sys::LayeredATN, u; t = 0.0)

The Jacobian of [`layered_rhs!`](@ref) at state `u`, computed by forward-mode automatic
differentiation.
"""
function jacobian(sys::LayeredATN, u::AbstractVector; t::Real=0.0)
    uvec = Vector{Float64}(u)
    return ForwardDiff.jacobian((du, s) -> layered_rhs!(du, s, sys, t), zeros(length(uvec)),
                                uvec)
end

"""
    linearise(model::FoodWebModel, eq; living_only = true) -> ContinuousJacobian
    linearise(model::ATNModel, eq; living_only = true) -> ContinuousJacobian
    linearise(model::ExtendedATN, eq; t = 0.0, living_only = true) -> ContinuousJacobian
    linearise(sys::LayeredATN, eq; t = 0.0) -> ContinuousJacobian
    linearise(scenario::FoodWebScenario, eq; t = 0.0, living_only = true) -> ContinuousJacobian

Linearise a food-web model or [`FoodWebScenario`](@ref) at state `eq`, returning a
`ResilienceCore.ContinuousJacobian(J, eq_sub)` so all `ResilienceCore` local stability and
reactivity metrics (`resilience`, `reactivity`, `isstable`, `amplification_envelope`,
`press_sensitivity`, `jacobian_profile`, …) apply directly.

For a [`FoodWebScenario`](@ref), effective harvesting mortality `(1 - refuge_fraction) *
harvest_rate` and `extra_mortality` are included on the Jacobian diagonal. With
`living_only = true` (the default), dead species rows and columns are excluded (identical to
the full state when all species are alive).
"""
function ResilienceCore.linearise(model::FoodWebModel, eq::AbstractVector;
                                  living_only::Bool=true)
    S = length(model.mass)
    length(eq) == S ||
        throw(DimensionMismatch("eq has $(length(eq)) entries for $S species"))
    eqvec = Vector{Float64}(eq)
    Jfull = zeros(S, S)
    jacobian!(Jfull, eqvec, model)
    idx = _active_indices(model; living_only=living_only)
    return ResilienceCore.ContinuousJacobian(Jfull[idx, idx], eqvec[idx])
end

function ResilienceCore.linearise(model::ATNModel, eq::AbstractVector;
                                  living_only::Bool=true)
    n = nstate(model)
    length(eq) == n ||
        throw(DimensionMismatch("eq has $(length(eq)) entries for state dimension $n"))
    eqvec = Vector{Float64}(eq)
    Jfull = jacobian(model, eqvec)
    idx = _active_indices(model; living_only=living_only)
    return ResilienceCore.ContinuousJacobian(Jfull[idx, idx], eqvec[idx])
end

function ResilienceCore.linearise(x::ExtendedATN, eq::AbstractVector; t::Real=0.0,
                                  living_only::Bool=true)
    S, _, _, ie = offsets(x)
    n = ie + (x.pollutant === nothing ? 0 : 1 + S)
    length(eq) == n ||
        throw(DimensionMismatch("eq has $(length(eq)) entries for ExtendedATN state dimension $n"))
    eqvec = Vector{Float64}(eq)
    Jfull = jacobian(x, eqvec; t=t)
    idx = _active_indices(x; living_only=living_only)
    return ResilienceCore.ContinuousJacobian(Jfull[idx, idx], eqvec[idx])
end

function ResilienceCore.linearise(sys::LayeredATN, eq::AbstractVector; t::Real=0.0)
    n = nstate(sys)
    length(eq) == n ||
        throw(DimensionMismatch("eq has $(length(eq)) entries for LayeredATN state dimension $n"))
    eqvec = Vector{Float64}(eq)
    J = jacobian(sys, eqvec; t=t)
    return ResilienceCore.ContinuousJacobian(J, eqvec)
end

# Provenance & derivation ledgers (ResilienceCore Phase B.2 protocol)
#####################################################################

function ResilienceCore.derivation_events(m::FoodWebModel)
    S = length(m.mass)
    n_alive = richness(m)
    witness = Dict{Symbol,Any}(:total_species => S,
                               :living_species => n_alive,
                               :basal_species => count(m.basal),
                               :connectance => connectance(m.web),
                               :q => m.params.q,
                               :Z => m.params.Z,
                               :K => m.params.K,
                               :renormalise_diet => m.params.renormalise_diet)
    evs = ResilienceCore.DerivationEvent[ResilienceCore.DerivationEvent(:construct,
                                                                        :FoodWebModel;
                                                                        witness=witness,
                                                                        verification=:checked_runtime,
                                                                        note="bioenergetic food-web model ($n_alive/$S living species, L=$(count(m.web.A)) links)")]
    if n_alive < S
        dead = findall(.!m.alive)
        push!(evs,
              ResilienceCore.DerivationEvent(:extinction, :FoodWebModel;
                                             witness=Dict{Symbol,Any}(:extinct_indices => dead,
                                                                      :remaining => n_alive),
                                             verification=:checked_runtime,
                                             note="$(length(dead)) species removed or extinct"))
    end
    return evs
end

function ResilienceCore.derivation_ledger(m::FoodWebModel; model_name::Symbol=:FoodWebModel)
    meta = Dict{Symbol,Any}(:model_type => "FoodWebModel",
                            :total_species => length(m.mass),
                            :richness => richness(m),
                            :connectance => connectance(m.web),
                            :basal_species => count(m.basal))
    return ResilienceCore.ModelLedger(model_name, ResilienceCore.derivation_events(m), meta)
end

function ResilienceCore.derivation_events(m::ATNModel)
    S = length(m.mass)
    nn = nnutrients(m.growth)
    witness = Dict{Symbol,Any}(:total_species => S,
                               :living_species => richness(m),
                               :nutrients => nn,
                               :growth_type => String(nameof(typeof(m.growth))),
                               :connectance => connectance(m.web))
    return ResilienceCore.DerivationEvent[ResilienceCore.DerivationEvent(:construct,
                                                                         :ATNModel;
                                                                         witness=witness,
                                                                         verification=:checked_runtime,
                                                                         note="ATN model ($(richness(m))/$S living species, $nn nutrient pools)")]
end

function ResilienceCore.derivation_ledger(m::ATNModel; model_name::Symbol=:ATNModel)
    meta = Dict{Symbol,Any}(:model_type => "ATNModel",
                            :total_species => length(m.mass),
                            :richness => richness(m),
                            :nutrients => nnutrients(m.growth),
                            :growth_type => String(nameof(typeof(m.growth))))
    return ResilienceCore.ModelLedger(model_name, ResilienceCore.derivation_events(m), meta)
end

function ResilienceCore.derivation_events(x::ExtendedATN)
    evs = ResilienceCore.derivation_events(x.base)
    witness = Dict{Symbol,Any}(:adaptation => x.adaptation,
                               :has_pollutant => x.pollutant !== nothing,
                               :avoidance => x.avoidance,
                               :nlinks => length(x.links))
    push!(evs,
          ResilienceCore.DerivationEvent(:extend, :ExtendedATN;
                                         inputs=[:ATNModel],
                                         witness=witness,
                                         verification=:checked_runtime,
                                         note="ExtendedATN (adaptive=$(adaptive(x)), pollutant=$(x.pollutant !== nothing), avoidance=$(x.avoidance))"))
    return evs
end

function ResilienceCore.derivation_ledger(x::ExtendedATN; model_name::Symbol=:ExtendedATN)
    meta = Dict{Symbol,Any}(:model_type => "ExtendedATN",
                            :adaptive => adaptive(x),
                            :has_pollutant => x.pollutant !== nothing,
                            :avoidance => x.avoidance,
                            :nlinks => length(x.links))
    return ResilienceCore.ModelLedger(model_name, ResilienceCore.derivation_events(x), meta)
end

function ResilienceCore.derivation_events(layer::ATNLayer)
    witness = Dict{Symbol,Any}(:slots => [String(k) => d for (k, d) in layer.slots],
                               :reads => copy(layer.reads),
                               :optional_reads => copy(layer.optional_reads),
                               :writes => copy(layer.writes))
    return ResilienceCore.DerivationEvent[ResilienceCore.DerivationEvent(:layer, layer.name;
                                                                         inputs=copy(layer.reads),
                                                                         witness=witness,
                                                                         verification=:checked_runtime,
                                                                         note="ATNLayer :$(layer.name) (writes=$(layer.writes))")]
end

function ResilienceCore.derivation_ledger(layer::ATNLayer; model_name::Symbol=layer.name)
    meta = Dict{Symbol,Any}(:model_type => "ATNLayer",
                            :slots => [String(k) => d for (k, d) in layer.slots],
                            :reads => copy(layer.reads),
                            :writes => copy(layer.writes))
    return ResilienceCore.ModelLedger(model_name, ResilienceCore.derivation_events(layer),
                                      meta)
end

function ResilienceCore.derivation_events(sys::LayeredATN)
    evs = ResilienceCore.DerivationEvent[]
    for layer in sys.layers
        append!(evs, ResilienceCore.derivation_events(layer))
    end
    witness = Dict{Symbol,Any}(:slots => [String(k) => d for (k, d) in sys.slots],
                               :nstate => nstate(sys),
                               :closed => isclosed(sys),
                               :open_ports => open_ports(sys))
    push!(evs,
          ResilienceCore.DerivationEvent(:compose, sys.name;
                                         inputs=Symbol[l.name for l in sys.layers],
                                         witness=witness,
                                         verification=:checked_runtime,
                                         note="additive composition of $(length(sys.layers)) ATN layers (state dim $(nstate(sys)))"))
    return evs
end

function ResilienceCore.derivation_ledger(sys::LayeredATN; model_name::Symbol=sys.name)
    meta = Dict{Symbol,Any}(:model_type => "LayeredATN",
                            :layers => Symbol[l.name for l in sys.layers],
                            :slots => [String(k) => d for (k, d) in sys.slots],
                            :nstate => nstate(sys),
                            :closed => isclosed(sys),
                            :open_ports => open_ports(sys))
    return ResilienceCore.ModelLedger(model_name, ResilienceCore.derivation_events(sys),
                                      meta)
end
