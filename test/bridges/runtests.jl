using Test
using FoodWebDynamics
using DecisionAnalysis
using EcologicalInterfaces
using CommunityMatrices: CommunityMatrices, FluxMatrix, MatrixMetadata, SignedDigraph,
    matrix, matrix_metadata, taxa, unknown_links, signed_digraph
using CausalLoopDiagrams: CausalLoopDiagrams, CausalLoopDiagram, POSITIVE, NEGATIVE,
    NO_EFFECT, INDETERMINATE, factor_names, link_polarity, has_link,
    loops, polarity_matrix
using ResilienceCore: ResilienceCore, NaturalityReport, DerivationEvent, resilience,
    reactivity
using Random: Xoshiro

import CausalLoopDiagrams as CLD
import CommunityMatrices as CM
import DecisionAnalysis as DA
import EcologicalInterfaces as EI
import EcosystemEnergetics as EE
import ResilienceCore as RC

@testset "FoodWebDynamics.jl weakdep bridges" begin
    @testset "Zero export clashes across ecosystem packages" begin
        fwd_set = Set(names(FoodWebDynamics))
        for (nm, mod) in [
                ("EcologicalInterfaces", EI),
                ("DecisionAnalysis", DA),
                ("ResilienceCore", RC),
                ("CausalLoopDiagrams", CLD),
            ]
            other = Set(names(mod))
            conflicts = Symbol[]
            for s in intersect(fwd_set, other)
                if isdefined(FoodWebDynamics, s) && isdefined(mod, s) &&
                        getfield(FoodWebDynamics, s) !== getfield(mod, s)
                    push!(conflicts, s)
                end
            end
            @test isempty(conflicts)
        end
        # CommunityMatrices shares only the pre-existing `sign_diagram` CLD extension verb
        cm_conflicts = [
            s
                for s in intersect(fwd_set, Set(names(CM)))
                if isdefined(FoodWebDynamics, s) && isdefined(CM, s) &&
                getfield(FoodWebDynamics, s) !== getfield(CM, s)
        ]
        @test setdiff(cm_conflicts, [:sign_diagram]) == Symbol[]
    end

    @testset "1. DecisionAnalysis bridge (FoodWebDynamicsDecisionAnalysisExt)" begin
        A = Bool[
            false false false;
            true false false;
            false true false
        ]
        web = FoodWeb(A)
        mass = [1.0, 10.0, 100.0]
        atn = scaled_atn(web; mass = mass, K = 10.0)
        scen = FoodWebScenario(atn; u0 = [3.0, 1.5, 0.5], tspan = (0.0, 40.0))

        # 1a. FoodWebConservationUtility variants
        u_bio = foodweb_utility(:total_biomass)
        @test u_bio isa AbstractUtility
        @test occursin("FoodWebConservationUtility", sprint(show, u_bio))
        u_yield = foodweb_utility(:harvest_yield; cost_weight = 1.0)
        u_weighted = foodweb_utility(
            :weighted;
            weights = (;
                harvest_yield = 0.5, persistence = 5.0,
                mean_trophic_level = 1.0,
            ),
            cost_weight = 1.0
        )
        u_custom = foodweb_utility(
            :custom;
            fn = o -> o.basal_biomass + 2.0 * o.consumer_biomass,
            scale = 0.5
        )

        o_sample = outcome(scen, simulate(scen; rng = Xoshiro(1)))
        @test u_bio(o_sample) ≈ o_sample.total_biomass
        @test u_yield(o_sample) ≈ o_sample.harvest_yield - o_sample.management_cost
        @test u_weighted(o_sample) ≈
            0.5 * o_sample.harvest_yield + 5.0 * o_sample.persistence +
            1.0 * o_sample.mean_trophic_level - o_sample.management_cost
        @test u_custom(o_sample) ≈
            0.5 * (o_sample.basal_biomass + 2.0 * o_sample.consumer_biomass)

        @test_throws ArgumentError foodweb_utility(:custom)
        @test_throws ArgumentError foodweb_utility(:weighted)
        @test_throws ArgumentError foodweb_utility(:total_biomass; scale = -1.0)
        @test_throws ArgumentError foodweb_utility(:total_biomass; cost_weight = -0.5)

        # 1b. Live DecisionAnalysis.outcomes with stochastic process_noise & CRN
        scen_stoch = FoodWebScenario(scen; process_noise = 0.12)
        rng = Xoshiro(42)
        draws_crn = (; K = 7.0 .+ 6.0 .* rand(rng, 8), x = 0.25 .+ 0.12 .* rand(rng, 8))
        actions_crn = [
            :bau => no_intervention,
            :light_fish => HarvestEffort(
                0.08; targets = :consumers,
                cost_per_unit = 0.5
            ),
            :mpa_fish => CompositeFoodWebAction(
                HarvestEffort(
                    0.16;
                    targets = :consumers,
                    cost_per_unit = 0.5
                ),
                MarineProtectedArea(
                    0.4;
                    habitat_boost = 1.15,
                    cost = 0.2
                )
            ),
            :nutrient_boost => NutrientManagement(;
                carrying_capacity_scale = 1.3,
                cost = 0.3
            ),
        ]
        tbl_crn = outcomes(
            scen_stoch, actions_crn, draws_crn; replicates = 4, seed = 101,
            on_error = :throw
        )
        @test run_counts(tbl_crn).ok == 8 * 4 * 4
        @test run_counts(tbl_crn).failed == 0
        @test :harvest_yield in outcome_names(tbl_crn)
        @test :min_guild_biomass in outcome_names(tbl_crn)
        @test :mean_trophic_level in outcome_names(tbl_crn)
        @test :management_cost in outcome_names(tbl_crn)
        # Common random numbers achieve strong positive cross-action correlation
        ρ = crn_correlation(tbl_crn, u_bio)
        @test isfinite(ρ) && ρ > 0.7

        # 1c. foodweb_decision_problem + MaxExpectedUtility, expected_utility_estimates,
        #     MinimaxRegret, max_regret, and EVPI
        # Construct an uncertain productivity/carrying-capacity regime where the optimal
        # policy genuinely depends on the state (creating strictly positive EVPI!):
        # Low K favours protective MPA + low effort; high K favours heavier harvesting.
        draws_tradeoff = (;
            K = vcat(fill(2.5, 10), fill(18.0, 10)),
            x = 0.28 .+ 0.08 .* rand(Xoshiro(7), 20),
        )
        actions_tradeoff = [
            :moratorium => no_intervention,
            :cautious => CompositeFoodWebAction(
                HarvestEffort(
                    0.06;
                    targets = :consumers,
                    cost_per_unit = 1.0
                ),
                MarineProtectedArea(
                    0.35;
                    habitat_boost = 1.15,
                    cost = 0.1
                )
            ),
            :intensive => HarvestEffort(
                0.45; targets = :consumers,
                cost_per_unit = 2.0
            ),
            :remove_top => InvasivePredatorRemoval(
                3; removal_fraction = 1.0,
                cost = 0.2
            ),
        ]
        u_obj = foodweb_utility(
            :weighted;
            weights = (;
                harvest_yield = 0.4, min_guild_biomass = 4.0,
                persistence = 6.0,
            ),
            cost_weight = 1.0
        )
        dp = foodweb_decision_problem(
            scen, actions_tradeoff;
            draws = draws_tradeoff,
            utility = u_obj,
            replicates = 1,
            seed = 17,
            baseline = :moratorium
        )
        @test dp isa DecisionProblem

        dec_eu = decide(dp, MaxExpectedUtility())
        @test first_choice(dec_eu) in action_labels(dp)
        eu_ests = expected_utility_estimates(dp)
        @test length(eu_ests) == length(actions_tradeoff)
        @test all(e -> isfinite(e.value), eu_ests)

        dec_mr = decide(dp, MinimaxRegret())
        @test first_choice(dec_mr) in action_labels(dp)
        mr_vals = max_regret(dp)
        @test all(r -> isfinite(r) && r >= -1.0e-12, mr_vals)

        v_evpi = evpi(dp)
        @test isfinite(v_evpi) && v_evpi >= -1.0e-12
        @test v_evpi > 0.0

        # 1d. FoodWebBiomassSurvey (<: AbstractStudyDesign) and EVSI
        survey = foodweb_biomass_survey(
            scen;
            metrics = (:basal_biomass, :consumer_biomass),
            n_samples = 12,
            obs_sd = 0.12,
            log_scale = true,
            survey_tspan = (0.0, 20.0)
        )
        @test survey isa AbstractStudyDesign
        @test occursin("FoodWebBiomassSurvey", sprint(show, survey))

        θ1 = (K = 2.5, x = 0.3)
        θ2 = (K = 18.0, x = 0.3)
        d1 = simulate_study(Xoshiro(5), survey, θ1)
        @test keys(d1) == (:obs_basal_biomass, :obs_consumer_biomass)
        @test all(isfinite, values(d1))
        # Likelihood peaks at true state θ1 over mismatched state θ2
        @test study_loglikelihood(survey, d1, θ1) > study_loglikelihood(survey, d1, θ2)
        @test_throws ArgumentError study_posterior(Xoshiro(1), survey, d1, (;))

        ss_study = SummaryStatistics(dp, survey; seed = 23)
        evsi_ss = evsi(dp, ss_study)
        @test isfinite(evsi_ss.value)
        @test evsi_ss.value >= -1.0e-6

        is_study = ImportanceSampling(dp, survey; seed = 29)
        evsi_is = evsi(dp, is_study)
        @test isfinite(evsi_is.value)
        @test evsi_is.value > 0.0
        @test evsi_is.value <= v_evpi + 3.0 * evsi_is.standard_error + 1.0e-6

        noisy_survey = foodweb_biomass_survey(
            scen;
            metrics = (:basal_biomass, :consumer_biomass),
            n_samples = 1,
            obs_sd = 3.0,
            log_scale = true,
            survey_tspan = (0.0, 20.0)
        )
        evsi_noisy = evsi(dp, ImportanceSampling(dp, noisy_survey; seed = 29))
        @test isfinite(evsi_noisy.value)
        @test evsi_noisy.value < evsi_is.value

        # 1e. ExtendedATN + PollutantMitigation & FoodWebModel / Community smoke tests
        pol = allometric_pollutant(atn; load = 0.8, peak = 10.0, width = 5.0)
        ext = ExtendedATN(atn; adaptation = 0.0, pollutant = pol)
        scen_ext = FoodWebScenario(ext; tspan = (0.0, 35.0))
        dp_ext = foodweb_decision_problem(
            scen_ext,
            [
                :bau => no_intervention,
                :mitigate => PollutantMitigation(;
                    load_scale = 0.1,
                    decay_scale = 2.0,
                    cost = 0.05
                ),
            ];
            draws = (; load = [0.6, 1.0, 1.4]),
            utility = :total_biomass,
            seed = 31
        )
        @test dp_ext isa DecisionProblem
        @test first_choice(decide(dp_ext, MaxExpectedUtility())) === :mitigate

        # Bioenergetic FoodWebModel decision problem with NutrientManagement + custom action
        ex = AllometricExponents(0.7, 0.4, -0.6, 0.5)
        fwm = FoodWebModel(web, BioenergeticParameters(), ex)
        dp_fwm = foodweb_decision_problem(
            FoodWebScenario(fwm; tspan = (0.0, 40.0)),
            [
                no_intervention,
                NutrientManagement(;
                    carrying_capacity_scale = 1.4
                ),
                FoodWebManagementAction(
                    :boost_both,
                    p -> with_parameters(
                        p,
                        (K = 1.6,)
                    )
                ),
            ];
            draws = (; K = [0.8, 1.0, 1.2]),
            utility = o -> o.total_biomass,
            seed = 37
        )
        @test dp_fwm isa DecisionProblem
        @test first_choice(decide(dp_fwm, MaxExpectedUtility())) === :boost_both
    end

    @testset "2. CommunityMatrices bridge (FoodWebDynamicsCommunityMatricesExt)" begin
        rng = Xoshiro(21)
        A = falses(3, 3)
        A[2, 1] = A[3, 2] = true
        p = BioenergeticParameters()
        fwm = FoodWebModel(FoodWeb(A), p, draw_exponents(rng, p))
        B = [0.7, 0.3, 0.12]

        # FluxMatrix for FoodWebModel and ATNModel(fwm) agree to machine precision
        fm_fwm = flux_matrix(fwm, B)
        @test fm_fwm isa FluxMatrix
        @test size(fm_fwm) == (3, 3)
        @test all(>=(0), matrix(fm_fwm))
        @test matrix(fm_fwm)[2, 1] > 0 && matrix(fm_fwm)[3, 2] > 0
        @test matrix(fm_fwm)[1, 2] == 0.0 && matrix(fm_fwm)[2, 3] == 0.0
        @test fm_fwm.biomass == B
        @test occursin("FoodWebModel", matrix_metadata(fm_fwm).derivation)

        atn_from_fwm = ATNModel(fwm)
        fm_atn = flux_matrix(atn_from_fwm, B)
        @test matrix(fm_atn) ≈ matrix(fm_fwm) atol = 1.0e-14

        # FluxMatrix for ExtendedATN responds to adaptive foraging efforts
        mass = [1.0, 2.0, 100.0, 1.0e4]
        web4, _ = lmatrix_web(mass; nbasal = 2)
        m4 = scaled_atn(web4; mass)
        B4 = [0.6, 0.9, 0.4, 0.2]
        x_af = ExtendedATN(m4; adaptation = 0.5)
        u_eq = initial_state(x_af, B4)
        @test matrix(flux_matrix(x_af, u_eq)) ≈ matrix(flux_matrix(m4, B4)) atol = 1.0e-14
        _, _, ia, _ = FoodWebDynamics.offsets(x_af)
        u_skew = copy(u_eq)
        u_skew[ia + 1] = 0.9
        u_skew[ia + 2] = 0.1
        fm_skew = flux_matrix(x_af, u_skew)
        @test matrix(fm_skew)[3, 1] > matrix(flux_matrix(x_af, u_eq))[3, 1]
        @test matrix(fm_skew)[3, 2] < matrix(flux_matrix(x_af, u_eq))[3, 2]

        # Custom MatrixMetadata preserved
        meta3 = MatrixMetadata(;
            taxa = ["Plant", "Herb", "Pred"],
            derivation = "tri-trophic test"
        )
        fm_meta = flux_matrix(fwm, B; meta = meta3)
        @test taxa(fm_meta) == ["Plant", "Herb", "Pred"]
        @test occursin("tri-trophic test", matrix_metadata(fm_meta).derivation)

        # community_jacobian wraps ResilienceCore.linearise with MatrixMetadata
        cj_fwm = community_jacobian(fwm, B; meta = meta3)
        @test cj_fwm isa CommunityMatrices.Jacobian
        @test matrix(cj_fwm) == linearise(fwm, B).J
        @test cj_fwm.equilibrium == B
        @test taxa(cj_fwm) == ["Plant", "Herb", "Pred"]
        @test resilience(cj_fwm) == resilience(linearise(fwm, B))
        @test reactivity(cj_fwm) == reactivity(linearise(fwm, B))

        cj_atn = community_jacobian(m4, B4)
        @test matrix(cj_atn) == linearise(m4, B4).J
        cj_ext = community_jacobian(x_af, u_eq)
        @test matrix(cj_ext) == linearise(x_af, u_eq).J
        cj_lay = community_jacobian(LayeredATN(x_af), u_eq)
        @test matrix(cj_lay) ≈ matrix(cj_ext) atol = 1.0e-12

        # Community & ATNCommunity convenience wrappers
        c_atn, ok_atn = steady_community(m4, B4; tmax = 1.0e5)
        @test ok_atn
        @test matrix(community_jacobian(c_atn)) == linearise(c_atn).J
        @test size(flux_matrix(c_atn)) == (richness(c_atn), richness(c_atn))

        # SignedDigraph on FoodWeb (with mutual predation -> unknown) and ObservedWeb
        A_igp = falses(3, 3)
        A_igp[2, 1] = A_igp[3, 1] = A_igp[2, 3] = A_igp[3, 2] = true
        sd_web = SignedDigraph(FoodWeb(A_igp))
        @test sd_web.S[2, 1] == 1 && sd_web.S[1, 2] == -1
        @test unknown_links(sd_web)[2, 3] && unknown_links(sd_web)[3, 2]
        @test sd_web.S[2, 3] == 0 && sd_web.S[3, 2] == 0

        sd_mod = signed_digraph(fwm, B; atol = 1.0e-10)
        @test sd_mod.S == signed_digraph(cj_fwm; atol = 1.0e-10).S
    end

    @testset "3. CausalLoopDiagrams bridge (FoodWebDynamicsCausalLoopDiagramsExt)" begin
        # 1. Direct sign_diagram extraction on FoodWebModel & agreement with CommunityMatrices
        A3 = falses(3, 3)
        A3[2, 1] = A3[3, 2] = true
        p = BioenergeticParameters()
        fwm = FoodWebModel(FoodWeb(A3), p, draw_exponents(Xoshiro(31), p))
        B3 = [0.7, 0.3, 0.12]
        cld_fwm = FoodWebDynamics.sign_diagram(
            fwm, B3; atol = 1.0e-10,
            taxa = ["Plant", "Herb", "Pred"]
        )
        @test cld_fwm isa CausalLoopDiagram
        @test factor_names(cld_fwm) == [:Plant, :Herb, :Pred]
        @test link_polarity(cld_fwm, :Plant, :Herb) == POSITIVE
        @test link_polarity(cld_fwm, :Herb, :Plant) == NEGATIVE
        @test link_polarity(cld_fwm, :Herb, :Pred) == POSITIVE
        @test link_polarity(cld_fwm, :Pred, :Herb) == NEGATIVE
        @test link_polarity(cld_fwm, :Plant, :Plant) == NEGATIVE
        @test any(
            l -> length(l.factors) == 2 && CausalLoopDiagrams.balancing(l),
            loops(cld_fwm)
        )

        # Cross-check with CommunityMatrices bridge
        meta3 = MatrixMetadata(; taxa = ["Plant", "Herb", "Pred"])
        cld_cm = CommunityMatrices.sign_diagram(
            community_jacobian(fwm, B3; meta = meta3);
            atol = 1.0e-10
        )
        @test factor_names(cld_cm) == factor_names(cld_fwm)
        @test polarity_matrix(cld_cm) == polarity_matrix(cld_fwm)

        # Structural sign_diagram on FoodWeb with mutual predation produces INDETERMINATE
        A_igp = falses(3, 3)
        A_igp[2, 1] = A_igp[3, 1] = A_igp[2, 3] = A_igp[3, 2] = true
        cld_igp = FoodWebDynamics.sign_diagram(FoodWeb(A_igp); taxa = ["R", "C1", "C2"])
        @test link_polarity(cld_igp, :R, :C1) == POSITIVE
        @test link_polarity(cld_igp, :C1, :R) == NEGATIVE
        @test link_polarity(cld_igp, :C1, :C2) == INDETERMINATE
        @test link_polarity(cld_igp, :C2, :C1) == INDETERMINATE

        # 2. Trophic-species quotient naturality — Structural ObservedWeb (strict)
        A_obs = falses(5, 5)
        A_obs[2, 1] = A_obs[3, 1] = A_obs[4, 2] = A_obs[4, 3] = A_obs[2, 5] = A_obs[3, 5] = true
        obs = ObservedWeb(
            "toy", "lakes", FoodWeb(A_obs), ["p", "h1", "h2", "c", "d"],
            [1.0, 4.0, 16.0, 100.0, NaN], BitVector([1, 1, 1, 1, 0]),
            [
                "photo", "invertebrate", "invertebrate", "ectotherm",
                "detritus",
            ]
        )
        nat_obs = trophic_quotient_naturality(obs)
        @test nat_obs.strict_report isa NaturalityReport
        @test nat_obs.lax_report isa NaturalityReport
        @test nat_obs.exact == true
        @test nat_obs.lax == true
        @test nat_obs.strict_report.max_defect == 0.0
        @test isempty(nat_obs.ambiguous_links)
        @test nat_obs.trophic_map[:h1] == Symbol("h1 | h2")
        @test nat_obs.trophic_map[:h2] == Symbol("h1 | h2")

        # 3. Dynamical EXACT commutativity (aligned signs)
        A_eq = falses(3, 3)
        A_eq[3, 1] = A_eq[3, 2] = true
        num_lin = [0.0 0.0 0.0; 0.0 0.0 0.0; 0.5 0.5 0.0]
        m_aligned = ATNModel(
            FoodWeb(A_eq), [1.0, 1.0, 10.0],
            LogisticGrowth(
                [1.0, 1.0, 0.0], [10.0, 10.0, 10.0],
                ones(3, 3)
            );
            metabolism = [0.1, 0.1, 0.2], rate = [0.0, 0.0, 1.0],
            numerator = num_lin, denominator = zeros(3, 3),
            half_saturation = 1.0, hill = 1.0,
            efficiency = [0.5, 0.5, 0.85]
        )
        B_al = [2.0, 2.5, 0.8]
        nat_exact = trophic_quotient_naturality(
            m_aligned, B_al; atol = 1.0e-10,
            taxa = ["p1", "p2", "c"]
        )
        @test nat_exact.exact == true
        @test nat_exact.lax == true
        @test nat_exact.strict_report.passed == true
        @test nat_exact.strict_report.max_defect == 0.0
        @test nat_exact.lax_report.passed == true
        @test isempty(nat_exact.ambiguous_links)
        @test nat_exact.strict_report.event isa DerivationEvent
        @test link_polarity(
            nat_exact.coarsened_diagram, Symbol("p1 | p2"),
            Symbol("p1 | p2")
        ) == NEGATIVE
        @test link_polarity(
            nat_exact.lumped_diagram, Symbol("p1 | p2"),
            Symbol("p1 | p2")
        ) == NEGATIVE
        @test link_polarity(nat_exact.lumped_diagram, Symbol("p1 | p2"), :c) == POSITIVE
        @test link_polarity(nat_exact.lumped_diagram, :c, Symbol("p1 | p2")) == NEGATIVE

        # 4. Opposite-sign cancellation => LAX monotonicity
        fwm_sat = FoodWebModel(FoodWeb(A_eq), p, draw_exponents(Xoshiro(19), p))
        B_sat = [0.7, 0.7, 0.25]
        J_sat = linearise(fwm_sat, B_sat).J
        @test J_sat[1, 1] < 0 && J_sat[2, 2] < 0
        @test J_sat[1, 2] > 0 && J_sat[2, 1] > 0

        nat_lax = trophic_quotient_naturality(
            fwm_sat, B_sat; atol = 1.0e-10,
            taxa = ["p1", "p2", "c"]
        )
        @test nat_lax.exact == false
        @test nat_lax.strict_report.passed == false
        @test nat_lax.strict_report.max_defect >= 1.0
        @test nat_lax.lax == true
        @test nat_lax.lax_report.passed == true
        @test nat_lax.lax_report.max_defect == 0.0
        @test !isempty(nat_lax.ambiguous_links)
        @test any(
            lk -> lk.source == Symbol("p1 | p2") && lk.target == Symbol("p1 | p2") &&
                lk.coarsened == INDETERMINATE &&
                issubset(lk.lumped, lk.coarsened),
            nat_lax.ambiguous_links
        )
        @test link_polarity(nat_lax.coarsened_diagram, Symbol("p1 | p2"), :c) == POSITIVE
        @test link_polarity(nat_lax.lumped_diagram, Symbol("p1 | p2"), :c) == POSITIVE
        @test link_polarity(nat_lax.coarsened_diagram, :c, Symbol("p1 | p2")) == NEGATIVE
        @test link_polarity(nat_lax.lumped_diagram, :c, Symbol("p1 | p2")) == NEGATIVE

        # 5. Nutrient ATN preserves nutrient nodes as singletons
        m_nut = nutrient_atn(Xoshiro(7), FoodWeb(A_eq); mass = [1.0, 1.0, 100.0])
        u_nut = [0.6, 0.8, 0.25, 4.0, 5.0]
        nat_nut = trophic_quotient_naturality(m_nut, u_nut; atol = 1.0e-10)
        @test nat_nut.lax == true
        @test :N1 in keys(nat_nut.trophic_map) && nat_nut.trophic_map[:N1] == :N1
        @test :N2 in keys(nat_nut.trophic_map) && nat_nut.trophic_map[:N2] == :N2
    end

    @testset "5. EcosystemEnergetics bridge (FoodWebDynamicsEcosystemEnergeticsExt)" begin
        # 1 basal plant + 2 competing herbivores (shared resource)
        A = Bool[
            false false false;
            true false false;
            true false false
        ]
        web = FoodWeb(A)
        mass = [1.0, 10.0, 12.0]
        atn = scaled_atn(web; mass = mass, K = 10.0, interference = 0.8)
        comm, ok = steady_community(atn, [4.0, 1.5, 1.5])
        @test ok
        @test richness(comm) == 3

        net = flow_network(comm; names = [:plant, :cons1, :cons2])
        @test net isa EE.FlowNetwork
        @test net.names == [:plant, :cons1, :cons2]
        @test EE.is_balanced(net; atol = 1.0e-3)
        @test net.flows[1, 2] > 0.0
        @test net.flows[1, 3] > 0.0

        # Direct EcosystemEnergetics constructors & ENA/Window-of-Vitality dispatch
        net2 = EE.FlowNetwork(comm; names = [:plant, :cons1, :cons2])
        @test net2.flows ≈ net.flows
        ena = EE.ena_metrics(comm; names = [:plant, :cons1, :cons2])
        @test ena.total_throughflow > 0.0
        @test ena.trophic.trophic_level[1] ≈ 1.0 atol = 1.0e-10
        @test ena.trophic.trophic_level[2] ≈ 2.0 atol = 1.0e-10
        @test ena.trophic.trophic_level[3] ≈ 2.0 atol = 1.0e-10

        wov = EE.window_of_vitality(comm; names = [:plant, :cons1, :cons2])
        @test wov isa EE.WindowOfVitality
        @test wov.active_consumers == 2
        @test wov.channel_entropy > 0.5
        @test !wov.masked_collapse

        # Extirpating consumer 2 collapses consumer channels (H_channels == 0, masked_collapse)
        comm_ext = without_species(comm, 3)
        wov_ext = EE.window_of_vitality(comm_ext; names = [:plant, :cons1, :cons2])
        @test wov_ext.active_consumers == 1
        @test wov_ext.extirpated_consumers == [:cons2]
        @test wov_ext.channel_entropy == 0.0
        @test wov_ext.channel_collapse
        @test wov_ext.masked_collapse

        # Trajectory conversion via SciMLBase.ODESolution
        prob = FoodWebDynamics.to_ode_problem(atn, [4.0, 1.5, 1.5], (0.0, 300.0))
        sol = FoodWebDynamics.SciMLBase.solve(prob, FoodWebDynamics.Tsit5())
        net_traj = flow_network(atn, sol; tmin = 200.0, names = [:plant, :cons1, :cons2])
        @test net_traj isa EE.FlowNetwork
        @test EE.is_balanced(net_traj; atol = 1.0e-2)

        # Bioenergetic Community conversion
        fwm = FoodWebModel(web, BioenergeticParameters(), draw_exponents(Xoshiro(11), BioenergeticParameters()))
        c_bio = assemble_community(fwm; rng = Xoshiro(11))
        if richness(c_bio) >= 2
            net_bio = EE.FlowNetwork(c_bio; living_only = true, check_balance = false)
            @test net_bio isa EE.FlowNetwork
            @test EE.ena_metrics(net_bio).total_throughflow > 0.0
        end
    end
end
