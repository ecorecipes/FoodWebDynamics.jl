import EcologicalInterfaces as EI

@testset "EcologicalInterfaces adapter verbs, actions, and resilience" begin
    # Simple deterministic 3-species food chain: basal 1 -> consumer 2 -> top predator 3
    A = Bool[
        false false false;
        true false false;
        false true false
    ]
    web = FoodWeb(A)
    ex = AllometricExponents(0.7, 0.4, -0.6, 0.5)
    fwm = FoodWebModel(web, BioenergeticParameters(), ex)

    expected_outcome_keys = (
        :total_biomass, :richness, :persistence, :basal_biomass,
        :consumer_biomass, :min_guild_biomass, :min_biomass,
        :harvest_yield, :mean_trophic_level, :management_cost,
    )

    @testset "FoodWebModel verbs" begin
        @test EI.with_parameters(fwm, nothing) === fwm
        @test EI.apply_action(fwm, nothing) === fwm
        @test EI.apply_action(fwm, EI.no_intervention) === fwm

        fwm_k = EI.with_parameters(fwm, (K = 2.0, r = 1.5))
        @test fwm_k.params.K == 2.0 && fwm.params.K == 1.0
        @test fwm_k.growth[1] == 1.5 && fwm.growth[1] == 1.0

        fwm_scen = EI.with_parameters(fwm, (K = 1.5, B0 = [0.8, 0.4, 0.2]))
        @test fwm_scen isa FoodWebScenario
        fwm_act = EI.apply_action(fwm_scen, (mortality = 2.0, tspan = (0.0, 50.0)))
        @test fwm.mortality == ones(3)

        sol = EI.simulate(fwm_act; rng = Xoshiro(1))
        @test sol.t[end] ≈ 50.0
        o = EI.outcome(fwm_act, sol)
        @test keys(o) == expected_outcome_keys
        @test all(v -> v isa Float64 && isfinite(v), values(o))
        @test o.total_biomass ≈ o.basal_biomass + o.consumer_biomass
        @test o.min_guild_biomass ≈ min(o.basal_biomass, o.consumer_biomass)
        @test 0.0 <= o.persistence <= 1.0
        @test o.harvest_yield == 0.0
        @test o.management_cost == 0.0
        @test o.mean_trophic_level >= 1.0

        # Deterministic ODE ignores rng when process_noise == 0
        sol2 = EI.simulate(fwm_act; rng = Xoshiro(999))
        @test EI.outcome(fwm_act, sol2) == o
    end

    @testset "ATNModel (scaled and nutrient)" begin
        mass = [1.0, 10.0, 100.0]
        atn = scaled_atn(web; mass = mass, K = 10.0)
        atn_upd = EI.with_parameters(atn, (K = 15.0, r = 1.2, x = 0.25, y = 7.0))
        @test atn_upd.growth.K == fill(15.0, 3) && atn.growth.K == fill(10.0, 3)
        @test atn_upd.growth.r[1] == 1.2

        atn_T = EI.with_parameters(atn, (T = 298.15,))
        @test atn_T.metabolism != atn.metabolism

        atn_rm = EI.apply_action(atn, (remove = 3, tspan = (0.0, 30.0)))
        @test atn.alive == trues(3)
        sol = EI.simulate(atn_rm; rng = Xoshiro(1))
        o = EI.outcome(atn_rm, sol)
        @test o.richness <= 2.0
        @test all(v -> v isa Float64 && isfinite(v), values(o))

        # Nutrient ATN with D (turnover) and S / nutrient_supply
        natn = nutrient_atn(Xoshiro(7), web; mass = mass, nutrients = 2)
        natn_p = EI.with_parameters(natn, (D = 0.5, S = [12.0, 14.0]))
        @test natn_p.growth.turnover == 0.5 && natn.growth.turnover == 0.25
        @test natn_p.growth.supply == [12.0, 14.0]
        natn_a = EI.apply_action(natn_p, (nutrient_supply = [20.0, 20.0], tspan = (0.0, 20.0)))
        sol_n = EI.simulate(natn_a; rng = Xoshiro(1))
        o_n = EI.outcome(natn_a, sol_n)
        @test all(v -> v isa Float64 && isfinite(v), values(o_n))
        @test o_n.total_biomass > 0.0
    end

    @testset "ExtendedATN" begin
        mass = [1.0, 10.0, 100.0]
        atn = scaled_atn(web; mass = mass, K = 10.0)
        pol = allometric_pollutant(atn; load = 0.5, peak = 10.0, width = 5.0)
        ext = ExtendedATN(atn; adaptation = 0.0, pollutant = pol)
        ext2 = EI.with_parameters(ext, (K = 12.0, load = 0.2))
        @test ext2.base.growth.K == fill(12.0, 3) && ext2.pollutant.load == 0.2
        @test ext.pollutant.load == 0.5
        ext_act = EI.apply_action(ext2, (pollutant = (load = 0.0,), tspan = (0.0, 30.0)))
        sol = EI.simulate(ext_act; rng = Xoshiro(1))
        o = EI.outcome(ext_act, sol)
        @test all(v -> v isa Float64 && isfinite(v), values(o))

        # PollutantMitigation action reduces pollutant load and records cost
        scen_ext = FoodWebScenario(ext; tspan = (0.0, 40.0))
        mit = PollutantMitigation(; load_scale = 0.2, decay_scale = 2.0, cost = 0.75)
        @test mit isa EI.AbstractEcologicalAction
        scen_mit = EI.apply_action(scen_ext, mit)
        @test scen_mit.model.pollutant.load ≈ 0.1
        @test scen_mit.model.pollutant.decay ≈ 2.0 * pol.decay
        @test scen_mit.management_cost ≈ 0.75
        @test ext.pollutant.load == 0.5
        o_mit = EI.outcome(scen_mit, EI.simulate(scen_mit; rng = Xoshiro(1)))
        @test o_mit.management_cost ≈ 0.75
        @test all(isfinite, values(o_mit))
    end

    @testset "Typed management actions and FoodWebScenario" begin
        mass = [1.0, 10.0, 100.0]
        atn = scaled_atn(web; mass = mass, K = 10.0)
        scen = FoodWebScenario(atn; u0 = [2.0, 1.0, 0.5], tspan = (0.0, 40.0))
        @test occursin("FoodWebScenario", sprint(show, scen))
        @test EI.apply_action(scen, EI.no_intervention) === scen

        # HarvestEffort on consumers & top predators
        h_cons = HarvestEffort(0.15; targets = :consumers, cost_per_unit = 2.0)
        @test h_cons isa EI.AbstractEcologicalAction
        s_h = EI.apply_action(scen, h_cons)
        @test s_h.harvest_rate == [0.0, 0.15, 0.15]
        @test s_h.management_cost ≈ 0.3
        @test all(iszero, scen.harvest_rate)
        o_bau = EI.outcome(scen, EI.simulate(scen; rng = Xoshiro(1)))
        o_h = EI.outcome(s_h, EI.simulate(s_h; rng = Xoshiro(1)))
        @test o_bau.harvest_yield == 0.0
        @test o_h.harvest_yield > 0.0
        @test o_h.management_cost ≈ 0.3

        h_top = HarvestEffort(0.1; targets = :top_predators, catchability = [0.0, 0.5, 2.0])
        s_top = EI.apply_action(scen, h_top)
        @test s_top.harvest_rate == [0.0, 0.0, 0.2]
        @test to_ode_problem(s_top) isa FoodWebDynamics.SciMLBase.ODEProblem

        # MarineProtectedArea commutes with HarvestEffort and lowers effective harvest mortality
        mpa = MarineProtectedArea(0.4; predation_refuge = 0.1, habitat_boost = 1.2, cost = 0.5)
        @test mpa isa EI.AbstractEcologicalAction
        s_hm = EI.apply_action(s_h, mpa)
        s_mh = EI.apply_action(EI.apply_action(scen, mpa), h_cons)
        @test s_hm.refuge_fraction ≈ 0.4
        @test s_hm.refuge_fraction ≈ s_mh.refuge_fraction
        @test s_hm.harvest_rate == s_mh.harvest_rate
        @test s_hm.management_cost ≈ 0.8
        @test s_hm.model.growth.K == fill(12.0, 3)
        @test s_hm.model.numerator ≈ 0.9 .* atn.numerator
        o_hm = EI.outcome(s_hm, EI.simulate(s_hm; rng = Xoshiro(1)))
        @test o_hm.harvest_yield > 0.0
        @test o_hm.total_biomass > o_h.total_biomass

        # CompositeFoodWebAction reproduces sequential application
        comp = CompositeFoodWebAction(h_cons, mpa)
        s_comp = EI.apply_action(scen, comp)
        @test EI.outcome(s_comp, EI.simulate(s_comp; rng = Xoshiro(1))) == o_hm

        # InvasivePredatorRemoval: full eradication and partial suppression
        rem_full = InvasivePredatorRemoval(3; removal_fraction = 1.0, cost = 0.4)
        s_rf = EI.apply_action(scen, rem_full)
        @test !s_rf.model.alive[3] && atn.alive[3]
        @test s_rf.u0[3] == 0.0 && scen.u0[3] == 0.5
        o_rf = EI.outcome(s_rf, EI.simulate(s_rf; rng = Xoshiro(1)))
        @test o_rf.richness <= 2.0
        @test o_rf.harvest_yield == 0.0
        @test o_rf.management_cost ≈ 0.4

        rem_part = InvasivePredatorRemoval(
            [3]; removal_fraction = 0.5,
            extra_mortality = 0.25, cost = 0.2
        )
        s_rp = EI.apply_action(scen, rem_part)
        @test s_rp.model.alive[3]
        @test s_rp.u0[3] ≈ 0.25
        @test s_rp.extra_mortality == [0.0, 0.0, 0.25]
        o_rp = EI.outcome(s_rp, EI.simulate(s_rp; rng = Xoshiro(1)))
        @test o_rp.harvest_yield == 0.0
        @test o_rp.management_cost ≈ 0.2

        # NutrientManagement on LogisticGrowth, FoodWebModel, and NutrientGrowth
        nm = NutrientManagement(;
            carrying_capacity_scale = 1.5, growth_rate_scale = 1.1,
            cost = 0.6
        )
        s_nm = EI.apply_action(scen, nm)
        @test s_nm.model.growth.K == fill(15.0, 3)
        @test s_nm.model.growth.r[1] ≈ 1.1 * atn.growth.r[1]
        @test s_nm.management_cost ≈ 0.6
        o_nm = EI.outcome(s_nm, EI.simulate(s_nm; rng = Xoshiro(1)))
        @test o_nm.total_biomass > o_bau.total_biomass

        s_fwm_nm = EI.apply_action(FoodWebScenario(fwm; tspan = (0.0, 40.0)), nm)
        @test s_fwm_nm.model.params.K ≈ 1.5
        @test s_fwm_nm.model.growth[1] ≈ 1.1

        natn = nutrient_atn(Xoshiro(7), web; mass = mass, nutrients = 2)
        nm_n = NutrientManagement(;
            nutrient_supply_scale = 1.4, turnover_scale = 0.8,
            cost = 0.3
        )
        s_natn_nm = EI.apply_action(FoodWebScenario(natn; tspan = (0.0, 20.0)), nm_n)
        @test s_natn_nm.model.growth.supply ≈ 1.4 .* natn.growth.supply
        @test s_natn_nm.model.growth.turnover ≈ 0.8 * natn.growth.turnover
        @test s_natn_nm.management_cost ≈ 0.3

        # FoodWebManagementAction custom action
        custom = FoodWebManagementAction(
            :boost_r,
            p -> EI.with_parameters(p, (r = 1.3,));
            cost = 0.25
        )
        s_cust = EI.apply_action(scen, custom)
        @test s_cust.model.growth.r[1] ≈ 1.3
        @test s_cust.management_cost ≈ 0.25

        # Process noise + CRN reproducibility
        scen_noisy = FoodWebScenario(scen; process_noise = 0.1)
        o_n1 = EI.outcome(scen_noisy, EI.simulate(scen_noisy; rng = Xoshiro(11)))
        o_n1_rep = EI.outcome(scen_noisy, EI.simulate(scen_noisy; rng = Xoshiro(11)))
        o_n2 = EI.outcome(scen_noisy, EI.simulate(scen_noisy; rng = Xoshiro(12)))
        @test o_n1 == o_n1_rep
        @test o_n1.total_biomass != o_n2.total_biomass

        # Domain validation errors
        @test_throws ArgumentError HarvestEffort(-0.1)
        @test_throws ArgumentError HarvestEffort(0.1; targets = :invalid)
        @test_throws ArgumentError InvasivePredatorRemoval(1; removal_fraction = 1.5)
        @test_throws ArgumentError NutrientManagement(; carrying_capacity_scale = 0.0)
        @test_throws ArgumentError MarineProtectedArea(1.2)
        @test_throws ArgumentError PollutantMitigation(; decay_scale = 0.0)
        @test_throws ArgumentError CompositeFoodWebAction(EI.AbstractEcologicalAction[])
        @test_throws ArgumentError FoodWebScenario(atn; refuge_fraction = -0.1)
    end

    @testset "Community and ATNCommunity" begin
        B0 = [0.8, 0.4, 0.2]
        m = copy(fwm)
        B_eq, _ = settle!(m, B0)
        comm = Community(m, B_eq, 3, richness(m))
        @test EI.outcome(comm).total_biomass ≈ sum(B_eq[m.alive])
        @test keys(EI.outcome(comm)) == expected_outcome_keys

        c_p = EI.with_parameters(comm, (K = 1.5,))
        @test c_p.model.params.K == 1.5 && comm.model.params.K == 1.0
        c_mort = EI.apply_action(comm, (mortality = 1.5,))
        @test c_mort isa Community && c_mort.model.mortality == fill(1.5, 3)
        @test comm.model.mortality == ones(3)
        c_rm = EI.apply_action(comm, (remove = 3,))
        @test !c_rm.model.alive[3] && comm.model.alive[3]
        sol_c = EI.simulate(c_mort; rng = Xoshiro(1))
        @test all(v -> v isa Float64 && isfinite(v), values(EI.outcome(c_mort, sol_c)))

        mass = [1.0, 10.0, 100.0]
        atn = scaled_atn(web; mass = mass, K = 10.0)
        acomm, _ = steady_community(atn, [1.0, 0.5, 0.2]; tmax = 500.0)
        ac_p = EI.with_parameters(acomm, (K = 12.0,))
        @test ac_p.model.growth.K == fill(12.0, 3) && acomm.model.growth.K == fill(10.0, 3)
        ac_fn = EI.apply_action(acomm, c -> EI.with_parameters(c, (K = 8.0,)))
        @test ac_fn.model.growth.K == fill(8.0, 3)
        sol_ac = EI.simulate(ac_p; rng = Xoshiro(1))
        @test all(v -> v isa Float64 && isfinite(v), values(EI.outcome(ac_p, sol_ac)))
    end

    @testset "EcologicalInterfaces.evaluate_resilience" begin
        B0 = [0.8, 0.4, 0.2]
        m = copy(fwm)
        B_eq, ok = settle!(m, B0)
        @test ok
        comm = Community(m, B_eq, 3, richness(m))

        # FoodWebScenario linearisation reflects harvesting mortality
        scen_base = FoodWebScenario(comm; tspan = (0.0, 50.0))
        scen_harv = EI.apply_action(scen_base, HarvestEffort(0.05; targets = :consumers))
        J_base = linearise(scen_base, comm.B).J
        J_harv = linearise(scen_harv, comm.B).J
        @test J_harv[1, 1] ≈ J_base[1, 1]
        @test J_harv[2, 2] ≈ J_base[2, 2] - 0.05

        if isdefined(EI, :evaluate_resilience)
            # Community matches ResilienceCore linearisation exactly
            r_asym = EI.evaluate_resilience(EI.AsymptoticResilience(), comm)
            @test r_asym isa EI.ResilienceEstimate
            @test r_asym.endpoint === :asymptotic_return_rate
            @test r_asym.value ≈ ResilienceCore.resilience(linearise(comm)) atol = 1.0e-12
            @test r_asym.metadata.is_stable == true

            r_reac = EI.evaluate_resilience(EI.TransientReactivity(), comm)
            @test r_reac isa EI.ResilienceEstimate
            @test r_reac.endpoint === :transient_reactivity
            @test r_reac.value ≈ ResilienceCore.reactivity(linearise(comm)) atol = 1.0e-12

            r_rd = EI.evaluate_resilience(
                EI.RecoveryDebtResilience(; horizon = 40.0), comm;
                pulse_fraction = 0.5
            )
            @test r_rd isa EI.ResilienceEstimate
            @test r_rd.endpoint === :recovery_debt
            @test r_rd.horizon == 40.0
            @test r_rd.counterfactual ≈ sum(B_eq[m.alive])
            @test r_rd.value > 0.0

            r_rd_norm = EI.evaluate_resilience(
                EI.RecoveryDebtResilience(;
                    horizon = 40.0,
                    normalized = true
                ),
                comm; pulse_fraction = 0.5
            )
            @test 0.0 < r_rd_norm.value < 1.0
            @test r_rd_norm.value ≈ r_rd.value / (r_rd.counterfactual * 40.0) atol = 1.0e-12

            r_rd_zero = EI.evaluate_resilience(
                EI.RecoveryDebtResilience(; horizon = 20.0),
                comm; pulse_fraction = 0.0
            )
            @test r_rd_zero.value ≈ 0.0 atol = 1.0e-6

            r_scen_asym = EI.evaluate_resilience(EI.AsymptoticResilience(), scen_harv)
            r_scen_reac = EI.evaluate_resilience(EI.TransientReactivity(), scen_harv)
            r_scen_rd = EI.evaluate_resilience(
                EI.RecoveryDebtResilience(;
                    horizon = 30.0,
                    normalized = true
                ),
                scen_harv; pulse_fraction = 0.4
            )
            @test isfinite(r_scen_asym.value)
            @test isfinite(r_scen_reac.value)
            @test isfinite(r_scen_rd.value) && r_scen_rd.value >= 0.0

            # ATNCommunity and bare ATNModel
            mass = [1.0, 10.0, 100.0]
            atn = scaled_atn(web; mass = mass, K = 10.0)
            acomm, _ = steady_community(atn, [1.0, 0.5, 0.2]; tmax = 500.0)
            r_ac_asym = EI.evaluate_resilience(EI.AsymptoticResilience(), acomm)
            r_ac_reac = EI.evaluate_resilience(EI.TransientReactivity(), acomm)
            r_ac_rd = EI.evaluate_resilience(
                EI.RecoveryDebtResilience(; horizon = 30.0),
                acomm
            )
            @test r_ac_asym.value ≈ ResilienceCore.resilience(linearise(acomm)) atol = 1.0e-12
            @test r_ac_reac.value ≈ ResilienceCore.reactivity(linearise(acomm)) atol = 1.0e-12
            @test isfinite(r_ac_rd.value) && r_ac_rd.value >= 0.0

            @test_throws ArgumentError EI.evaluate_resilience(
                EI.RecoveryDebtResilience(),
                comm; pulse_fraction = 1.0
            )
        end
    end

    @testset "Extension stubs raise helpful error without DecisionAnalysis" begin
        if Base.get_extension(FoodWebDynamics, :FoodWebDynamicsDecisionAnalysisExt) ===
                nothing
            @test_throws ErrorException foodweb_utility(:total_biomass)
            @test_throws ErrorException foodweb_decision_problem(
                fwm,
                [:bau => EI.no_intervention]
            )
            @test_throws ErrorException foodweb_biomass_survey(fwm)
        end
    end
end
