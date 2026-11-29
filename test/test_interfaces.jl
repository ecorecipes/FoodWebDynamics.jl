import EcologicalInterfaces as EI

@testset "EcologicalInterfaces adapter verbs" begin
    # Simple deterministic 3-species food chain: basal 1 -> consumer 2 -> top predator 3
    A = Bool[false false false;
             true  false false;
             false true  false]
    web = FoodWeb(A)
    ex = AllometricExponents(0.7, 0.4, -0.6, 0.5)
    fwm = FoodWebModel(web, BioenergeticParameters(), ex)

    @testset "FoodWebModel" begin
        @test EI.with_parameters(fwm, nothing) === fwm
        @test EI.apply_action(fwm, nothing) === fwm
        @test EI.apply_action(fwm, EI.no_intervention) === fwm

        fwm_k = EI.with_parameters(fwm, (K = 2.0, r = 1.5))
        @test fwm_k.params.K == 2.0 && fwm.params.K == 1.0
        @test fwm_k.growth[1] == 1.5 && fwm.growth[1] == 1.0

        fwm_scen = EI.with_parameters(fwm, (K = 1.5, B0 = [0.8, 0.4, 0.2]))
        fwm_act = EI.apply_action(fwm_scen, (mortality = 2.0, tspan = (0.0, 50.0)))
        @test fwm.mortality == ones(3)

        sol = EI.simulate(fwm_act; rng = Xoshiro(1))
        @test sol.t[end] ≈ 50.0
        o = EI.outcome(fwm_act, sol)
        @test keys(o) == (:total_biomass, :richness, :persistence, :basal_biomass,
                          :consumer_biomass, :min_biomass)
        @test all(v -> v isa Float64 && isfinite(v), values(o))
        @test o.total_biomass ≈ o.basal_biomass + o.consumer_biomass
        @test 0.0 <= o.persistence <= 1.0

        # Deterministic ODE ignores rng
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
    end

    @testset "Community and ATNCommunity" begin
        B0 = [0.8, 0.4, 0.2]
        m = copy(fwm)
        B_eq, _ = settle!(m, B0)
        comm = Community(m, B_eq, 3, richness(m))
        @test EI.outcome(comm).total_biomass ≈ sum(B_eq[m.alive])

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

    if Base.find_package("DecisionAnalysis") !== nothing
        @testset "DecisionAnalysis.outcomes end-to-end" begin
            DA = Base.require(Base.identify_package("DecisionAnalysis"))
            mass = [1.0, 10.0, 100.0]
            atn = scaled_atn(web; mass = mass, K = 10.0)
            draws = (K = [8.0, 12.0], x = [0.28, 0.35])
            actions = [:bau => EI.no_intervention,
                       :remove_top => (remove = 3, tspan = (0.0, 30.0)),
                       :boost_K => (p = (K = 15.0,), tspan = (0.0, 30.0))]
            tbl = DA.outcomes(atn, actions, draws; replicates = 1, seed = 42, on_error = :throw)
            @test DA.run_counts(tbl).ok == 6
            @test DA.run_counts(tbl).failed == 0
            @test :total_biomass in DA.outcome_names(tbl)
            @test :persistence in DA.outcome_names(tbl)
        end
    end
end
