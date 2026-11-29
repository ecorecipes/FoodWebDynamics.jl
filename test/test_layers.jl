using ResilienceCore: resilience, reactivity, amplification_envelope, press_sensitivity,
                      sensitivity_matrix, jacobian_profile, derivation_events, derivation_ledger,
                      ledger_dict, ledger_markdown, ModelLedger

function _central_fd_jacobian(f!, u; ε = 1e-6)
    n = length(u)
    J = zeros(n, n)
    fp, fm = zeros(n), zeros(n)
    for l in 1:n
        h = ε * max(abs(u[l]), 1.0)
        up, um = copy(u), copy(u)
        up[l] += h
        um[l] -= h
        f!(fp, up)
        f!(fm, um)
        J[:, l] = (fp - fm) / (2h)
    end
    return J
end

@testset "ResilienceCore.linearise on food-web models" begin
    rng = Xoshiro(42)

    # 1. FoodWebModel (bioenergetic model)
    A = falses(3, 3)
    A[2, 1] = A[3, 2] = true
    p = BioenergeticParameters()
    fwm = FoodWebModel(FoodWeb(A), p, draw_exponents(rng, p))
    B = [0.6, 0.3, 0.15]
    op_fwm = linearise(fwm, B)
    @test op_fwm isa ContinuousJacobian
    @test op_fwm.equilibrium == B
    Jfd_fwm = _central_fd_jacobian((du, x) -> rhs!(du, x, fwm, 0.0), B)
    @test maximum(abs, op_fwm.J - Jfd_fwm) < 1e-6
    @test isfinite(resilience(op_fwm))
    @test isfinite(reactivity(op_fwm))
    @test isfinite(amplification_envelope(op_fwm, 0.5))

    # On a settled bioenergetic equilibrium, ResilienceCore stability & press metrics work directly
    fwm_eq = FoodWebModel(FoodWeb(A), p, draw_exponents(Xoshiro(8), p))
    Beq, ok_eq = settle!(fwm_eq, [0.8, 0.2, 0.05])
    if ok_eq && richness(fwm_eq) >= 1
        op_eq = linearise(fwm_eq, Beq)
        @test isstable(op_eq)
        @test resilience(op_eq) > 0
        @test isfinite(press_sensitivity(op_eq)) && press_sensitivity(op_eq) > 0
        @test size(sensitivity_matrix(op_eq)) == (richness(fwm_eq), richness(fwm_eq))
        @test haskey(jacobian_profile(op_eq), :Rinf)
    end

    # living_only = true vs false when a species is extinct
    fwm_dead = copy(fwm)
    Bd = copy(B)
    kill!(fwm_dead, Bd, 3)
    @test size(linearise(fwm_dead, Bd; living_only = true).J) == (2, 2)
    @test size(linearise(fwm_dead, Bd; living_only = false).J) == (3, 3)

    # 2. ATNModel (scaled logistic and nutrient)
    mass = [1.0, 2.0, 100.0, 1e4]
    web, _ = lmatrix_web(mass; nbasal = 2)
    m_scaled = scaled_atn(web; mass)
    B4 = [0.6, 0.9, 0.4, 0.2]
    op_sc = linearise(m_scaled, B4)
    @test op_sc isa ContinuousJacobian
    Jfd_sc = _central_fd_jacobian((du, x) -> atn_rhs!(du, x, m_scaled, 0.0), B4)
    @test maximum(abs, op_sc.J - Jfd_sc) < 1e-6

    m_nut = nutrient_atn(Xoshiro(13), web; mass)
    u_nut = [B4; 4.5; 6.0]
    op_nut = linearise(m_nut, u_nut)
    Jfd_nut = _central_fd_jacobian((du, x) -> atn_rhs!(du, x, m_nut, 0.0), u_nut)
    @test maximum(abs, op_nut.J - Jfd_nut) < 1e-6

    # 3. ExtendedATN (adaptive foraging + pollutant + avoidance)
    pol = allometric_pollutant(m_scaled; load = 2.0, peak = 50.0, width = 10.0)
    x_full = ExtendedATN(m_scaled; adaptation = 0.8, pollutant = pol, avoidance = true)
    u_ext = initial_state(x_full, B4)
    _, _, ia, ie = FoodWebDynamics.offsets(x_full)
    u_ext[ia + 1] = 0.65
    u_ext[ia + 2] = 0.35
    u_ext[ie + 1] = 0.8
    u_ext[(ie + 2):end] .= [0.12, 0.18, 0.09, 0.05]
    op_ext = linearise(x_full, u_ext; t = 50.0)
    @test op_ext isa ContinuousJacobian
    @test op_ext.equilibrium == u_ext
    Jfd_ext = _central_fd_jacobian((du, s) -> extended_rhs!(du, s, x_full, 50.0), u_ext)
    @test maximum(abs, op_ext.J - Jfd_ext) < 1e-6
    @test isfinite(resilience(op_ext))
    @test isfinite(reactivity(op_ext))
end

@testset "Open composable ATN layers (ExtendedATN decomposition)" begin
    mass = [1.0, 2.0, 100.0, 1e4]
    web, _ = lmatrix_web(mass; nbasal = 2)
    B = [0.6, 0.9, 0.4, 0.2]

    for (label, m, Nvals) in (
        ("logistic", scaled_atn(web; mass), nothing),
        ("nutrient", nutrient_atn(Xoshiro(5), web; mass), [4.2, 5.8]),
    )
        pol = allometric_pollutant(m; load = 1.5, peak = 40.0, width = 12.0)

        # Standalone biomass_layer matches base ATN
        lb = biomass_layer(m)
        @test :biomass in read_ports(lb) && :biomass in write_ports(lb)
        u_base = Nvals === nothing ? copy(B) : vcat(B, Nvals)
        du_layer = layer_rhs!(zeros(length(u_base)), u_base, lb, 0.0)
        du_base = atn_rhs!(zeros(length(u_base)), u_base, m, 0.0)
        @test maximum(abs, du_layer - du_base) < 1e-12

        # Open vs closed composition and strict associativity of ⊕
        lf = foraging_layer(m; adaptation = 1.2, pollutant = pol, avoidance = true)
        lt = toxicokinetics_layer(m, pol)
        open_sys = lf ⊕ lt
        @test !isclosed(open_sys)
        @test open_ports(open_sys) == [:biomass]
        @test_throws ArgumentError layered_rhs!(zeros(FoodWebDynamics.nstate(open_sys)),
                                                zeros(FoodWebDynamics.nstate(open_sys)), open_sys, 0.0)

        sys_left = (lb ⊕ lf) ⊕ lt
        sys_right = lb ⊕ (lf ⊕ lt)
        sys_comp = compose_layers(lb, lf, lt; name = :full_atn)
        @test isclosed(sys_left) && isclosed(sys_right) && isclosed(sys_comp)
        @test isempty(open_ports(sys_comp))
        @test sys_left.slots == sys_right.slots == sys_comp.slots
        @test state_layout(sys_left) == state_layout(sys_right) == state_layout(sys_comp)

        # Match ExtendedATN across all 4 feature combinations to < 1e-12
        for (adapt, use_pol, avoid) in (
            (0.0, false, false),
            (1.2, false, false),
            (0.0, true, false),
            (1.2, true, false),
            (1.2, true, true),
        )
            x = ExtendedATN(m; adaptation = adapt, pollutant = use_pol ? pol : nothing, avoidance = avoid)
            sys = LayeredATN(x)
            u = initial_state(x, B; N = Nvals)
            @test initial_state(sys, B; N = Nvals) == u
            _, _, ia, ie = FoodWebDynamics.offsets(x)
            if adapt > 0
                # deliberately test off-simplex efforts too
                u[ia + 1] = 0.7
                u[ia + 2] = 0.4
            end
            if use_pol
                u[ie + 1] = 0.75
                u[(ie + 2):end] .= [0.15, 0.25, 0.08, 0.04]
            end
            du_ext = extended_rhs!(zeros(length(u)), u, x, 40.0)
            du_lay = layered_rhs!(zeros(length(u)), u, sys, 40.0)
            @test maximum(abs, du_lay - du_ext) < 1e-12

            # Linearised Jacobians also match to < 1e-12
            @test maximum(abs, linearise(sys, u; t = 40.0).J - linearise(x, u; t = 40.0).J) < 1e-12
        end

        # Verify manual ⊕ composition matches ExtendedATN and dead species stay zero
        x_full = ExtendedATN(m; adaptation = 1.2, pollutant = pol, avoidance = true)
        u_full = initial_state(x_full, B; N = Nvals)
        _, _, ia, ie = FoodWebDynamics.offsets(x_full)
        u_full[ia + 1] = 0.6
        u_full[ia + 2] = 0.4
        u_full[ie + 1] = 1.1
        u_full[(ie + 2):end] .= [0.2, 0.1, 0.07, 0.03]
        @test maximum(abs, layered_rhs!(zeros(length(u_full)), u_full, sys_left, 40.0) -
                           extended_rhs!(zeros(length(u_full)), u_full, x_full, 40.0)) < 1e-12
        @test maximum(abs, layered_rhs!(zeros(length(u_full)), u_full, sys_right, 40.0) -
                           extended_rhs!(zeros(length(u_full)), u_full, x_full, 40.0)) < 1e-12

        # Slot-order independence: foraging_layer ⊕ biomass_layer matches reordered state
        sys_perm = foraging_layer(m; adaptation = 1.2) ⊕ biomass_layer(m)
        x_af = ExtendedATN(m; adaptation = 1.2)
        u_af = initial_state(x_af, B; N = Nvals)
        _, _, ia_af, _ = FoodWebDynamics.offsets(x_af)
        u_af[ia_af + 1] = 0.72
        u_af[ia_af + 2] = 0.28
        du_af = extended_rhs!(zeros(length(u_af)), u_af, x_af, 0.0)
        lay_p = state_layout(sys_perm)
        u_perm = zeros(length(u_af))
        u_perm[lay_p[:biomass]] .= u_af[1:4]
        Nvals === nothing || (u_perm[lay_p[:nutrients]] .= u_af[5:6])
        u_perm[lay_p[:foraging]] .= u_af[(ia_af + 1):end]
        du_perm = layered_rhs!(zeros(length(u_perm)), u_perm, sys_perm, 0.0)
        @test du_perm[lay_p[:biomass]] ≈ du_af[1:4] atol = 1e-12
        @test du_perm[lay_p[:foraging]] ≈ du_af[(ia_af + 1):end] atol = 1e-12
    end

    # Dead species in LayeredATN matches ExtendedATN
    m_dead = scaled_atn(web; mass)
    m_dead.alive[4] = false
    pol_d = allometric_pollutant(m_dead)
    x_dead = ExtendedATN(m_dead; adaptation = 0.5, pollutant = pol_d, avoidance = true)
    sys_dead = LayeredATN(x_dead)
    u_dead = initial_state(x_dead, [0.6, 0.9, 0.4, 0.0])
    _, _, _, ie_d = FoodWebDynamics.offsets(x_dead)
    u_dead[ie_d + 1] = 0.5
    u_dead[(ie_d + 2):(ie_d + 4)] .= [0.1, 0.2, 0.05]
    du_e = extended_rhs!(zeros(length(u_dead)), u_dead, x_dead, 10.0)
    du_l = layered_rhs!(zeros(length(u_dead)), u_dead, sys_dead, 10.0)
    @test maximum(abs, du_l - du_e) < 1e-12
    @test du_l[4] == 0.0 && du_l[ie_d + 5] == 0.0

    # ODE lowering of LayeredATN matches ExtendedATN
    m_ode = scaled_atn(web; mass)
    pol_ode = allometric_pollutant(m_ode; peak = 20.0, width = 5.0)
    x_ode = ExtendedATN(m_ode; adaptation = 0.5, pollutant = pol_ode, avoidance = true)
    sys_ode = LayeredATN(x_ode)
    u0_ode = initial_state(x_ode, B)
    prob_x = to_ode_problem(x_ode, u0_ode, (0.0, 10.0))
    prob_s = to_ode_problem(sys_ode, u0_ode, (0.0, 10.0))
    du_px, du_ps = similar(u0_ode), similar(u0_ode)
    prob_x.f(du_px, u0_ode, prob_x.p, 5.0)
    prob_s.f(du_ps, u0_ode, prob_s.p, 5.0)
    @test maximum(abs, du_ps - du_px) < 1e-12

    # Error handling
    @test_throws ArgumentError toxicokinetics_layer(ExtendedATN(m_ode))
    @test_throws ArgumentError compose_layers()
    bad_layer = ATNLayer(:bad, [:biomass => 99], [:biomass], [:biomass], nothing, (du, u, l, p, t) -> du)
    @test_throws DimensionMismatch biomass_layer(m_ode) ⊕ bad_layer
end

@testset "ResilienceCore derivation ledgers for FoodWebModel and LayeredATN" begin
    A = falses(3, 3)
    A[2, 1] = A[3, 2] = true
    p = BioenergeticParameters()
    fwm = FoodWebModel(FoodWeb(A), p, draw_exponents(Xoshiro(11), p))

    evs_fwm = derivation_events(fwm)
    @test length(evs_fwm) == 1
    @test evs_fwm[1].kind == :construct
    led_fwm = derivation_ledger(fwm; model_name = :tri_trophic)
    @test led_fwm isa ModelLedger
    @test led_fwm.model_name == :tri_trophic
    @test led_fwm.metadata[:richness] == 3
    @test occursin("tri_trophic", ledger_markdown(led_fwm))
    @test ledger_dict(led_fwm)["model_name"] == "tri_trophic"

    # Killing a species adds an extinction provenance event
    kill!(fwm, [0.5, 0.3, 0.1], 3)
    @test length(derivation_events(fwm)) == 2
    @test derivation_events(fwm)[2].kind == :extinction

    # LayeredATN ledger records each constituent layer plus the :compose event
    mass = [1.0, 2.0, 100.0, 1e4]
    web, _ = lmatrix_web(mass; nbasal = 2)
    m = scaled_atn(web; mass)
    pol = allometric_pollutant(m)
    x = ExtendedATN(m; adaptation = 0.5, pollutant = pol, avoidance = true)
    sys = LayeredATN(x; name = :ecotox_web)
    evs_sys = derivation_events(sys)
    @test length(evs_sys) == 4
    @test [e.kind for e in evs_sys] == [:layer, :layer, :layer, :compose]
    @test evs_sys[end].inputs == [:biomass, :foraging, :toxicokinetics]
    led_sys = derivation_ledger(sys)
    @test led_sys.model_name == :ecotox_web
    @test led_sys.metadata[:closed] == true
    @test occursin("ecotox_web", ledger_markdown(led_sys))

    # ATNModel and ExtendedATN ledgers
    @test length(derivation_events(m)) == 1
    @test length(derivation_events(x)) == 2
    @test derivation_ledger(x).metadata[:adaptive] == true
end
