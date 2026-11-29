using CommunityMatrices: CommunityMatrices, FluxMatrix, MatrixMetadata, SignedDigraph,
                         matrix, matrix_metadata, taxa, unknown_links, signed_digraph
using CausalLoopDiagrams: CausalLoopDiagrams, CausalLoopDiagram, POSITIVE, NEGATIVE, NO_EFFECT,
                          INDETERMINATE, factor_names, link_polarity, has_link, loops,
                          polarity_matrix
using ResilienceCore: NaturalityReport, DerivationEvent, resilience, reactivity

@testset "FoodWebDynamicsCommunityMatricesExt: FluxMatrix, Jacobian, SignedDigraph" begin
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
    @test matrix(fm_atn) ≈ matrix(fm_fwm) atol = 1e-14

    # FluxMatrix for ExtendedATN responds to adaptive foraging efforts
    mass = [1.0, 2.0, 100.0, 1e4]
    web4, _ = lmatrix_web(mass; nbasal = 2)
    m4 = scaled_atn(web4; mass)
    B4 = [0.6, 0.9, 0.4, 0.2]
    x_af = ExtendedATN(m4; adaptation = 0.5)
    u_eq = initial_state(x_af, B4)
    @test matrix(flux_matrix(x_af, u_eq)) ≈ matrix(flux_matrix(m4, B4)) atol = 1e-14
    _, _, ia, _ = FoodWebDynamics.offsets(x_af)
    u_skew = copy(u_eq)
    u_skew[ia + 1] = 0.9
    u_skew[ia + 2] = 0.1
    fm_skew = flux_matrix(x_af, u_skew)
    @test matrix(fm_skew)[3, 1] > matrix(flux_matrix(x_af, u_eq))[3, 1]
    @test matrix(fm_skew)[3, 2] < matrix(flux_matrix(x_af, u_eq))[3, 2]

    # Custom MatrixMetadata preserved
    meta3 = MatrixMetadata(taxa = ["Plant", "Herb", "Pred"], derivation = "tri-trophic test")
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
    @test matrix(cj_lay) ≈ matrix(cj_ext) atol = 1e-12

    # Community & ATNCommunity convenience wrappers
    c_atn, ok_atn = steady_community(m4, B4; tmax = 1e5)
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

    sd_mod = signed_digraph(fwm, B; atol = 1e-10)
    @test sd_mod.S == signed_digraph(cj_fwm; atol = 1e-10).S
end

@testset "FoodWebDynamicsCausalLoopDiagramsExt: sign_diagram and trophic_quotient_naturality" begin
    # 1. Direct sign_diagram extraction on FoodWebModel & agreement with CommunityMatrices.sign_diagram
    A3 = falses(3, 3)
    A3[2, 1] = A3[3, 2] = true
    p = BioenergeticParameters()
    fwm = FoodWebModel(FoodWeb(A3), p, draw_exponents(Xoshiro(31), p))
    B3 = [0.7, 0.3, 0.12]
    cld_fwm = FoodWebDynamics.sign_diagram(fwm, B3; atol = 1e-10, taxa = ["Plant", "Herb", "Pred"])
    @test cld_fwm isa CausalLoopDiagram
    @test factor_names(cld_fwm) == [:Plant, :Herb, :Pred]
    @test link_polarity(cld_fwm, :Plant, :Herb) == POSITIVE
    @test link_polarity(cld_fwm, :Herb, :Plant) == NEGATIVE
    @test link_polarity(cld_fwm, :Herb, :Pred) == POSITIVE
    @test link_polarity(cld_fwm, :Pred, :Herb) == NEGATIVE
    @test link_polarity(cld_fwm, :Plant, :Plant) == NEGATIVE
    # Predator-prey balancing loop is recovered
    @test any(l -> length(l.factors) == 2 && CausalLoopDiagrams.balancing(l), loops(cld_fwm))

    # Cross-check with CommunityMatrices bridge: FoodWebDynamics.sign_diagram == CommunityMatrices.sign_diagram ∘ community_jacobian
    meta3 = MatrixMetadata(taxa = ["Plant", "Herb", "Pred"])
    cld_cm = CommunityMatrices.sign_diagram(community_jacobian(fwm, B3; meta = meta3); atol = 1e-10)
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

    # 2. Trophic-species quotient naturality — Case A: Structural ObservedWeb (strict commutativity)
    A_obs = falses(5, 5)
    A_obs[2, 1] = A_obs[3, 1] = A_obs[4, 2] = A_obs[4, 3] = A_obs[2, 5] = A_obs[3, 5] = true
    obs = ObservedWeb("toy", "lakes", FoodWeb(A_obs), ["p", "h1", "h2", "c", "d"],
                      [1.0, 4.0, 16.0, 100.0, NaN], BitVector([1, 1, 1, 1, 0]),
                      ["photo", "invertebrate", "invertebrate", "ectotherm", "detritus"])
    nat_obs = trophic_quotient_naturality(obs)
    @test nat_obs.strict_report isa NaturalityReport
    @test nat_obs.lax_report isa NaturalityReport
    @test nat_obs.exact == true
    @test nat_obs.lax == true
    @test nat_obs.strict_report.max_defect == 0.0
    @test isempty(nat_obs.ambiguous_links)
    @test nat_obs.trophic_map[:h1] == Symbol("h1 | h2")
    @test nat_obs.trophic_map[:h2] == Symbol("h1 | h2")

    # 3. Trophic-species quotient naturality — Case B: Dynamical EXACT commutativity (aligned signs)
    # Two trophically equivalent plants (1, 2) eaten by consumer 3 with linear functional response
    # (denominator = 0 => zero predator saturation => no apparent mutualism between plants;
    # shared competition => J[1,2] < 0 and J[1,1] < 0, all intra-block signs aligned NEGATIVE!).
    A_eq = falses(3, 3)
    A_eq[3, 1] = A_eq[3, 2] = true
    num_lin = [0.0 0.0 0.0; 0.0 0.0 0.0; 0.5 0.5 0.0]
    m_aligned = ATNModel(FoodWeb(A_eq), [1.0, 1.0, 10.0],
                         LogisticGrowth([1.0, 1.0, 0.0], [10.0, 10.0, 10.0], ones(3, 3));
                         metabolism = [0.1, 0.1, 0.2], rate = [0.0, 0.0, 1.0],
                         numerator = num_lin, denominator = zeros(3, 3),
                         half_saturation = 1.0, hill = 1.0, efficiency = [0.5, 0.5, 0.85])
    B_al = [2.0, 2.5, 0.8]
    nat_exact = trophic_quotient_naturality(m_aligned, B_al; atol = 1e-10, taxa = ["p1", "p2", "c"])
    @test nat_exact.exact == true
    @test nat_exact.lax == true
    @test nat_exact.strict_report.passed == true
    @test nat_exact.strict_report.max_defect == 0.0
    @test nat_exact.lax_report.passed == true
    @test isempty(nat_exact.ambiguous_links)
    @test nat_exact.strict_report.event isa DerivationEvent
    @test link_polarity(nat_exact.coarsened_diagram, Symbol("p1 | p2"), Symbol("p1 | p2")) == NEGATIVE
    @test link_polarity(nat_exact.lumped_diagram, Symbol("p1 | p2"), Symbol("p1 | p2")) == NEGATIVE
    @test link_polarity(nat_exact.lumped_diagram, Symbol("p1 | p2"), :c) == POSITIVE
    @test link_polarity(nat_exact.lumped_diagram, :c, Symbol("p1 | p2")) == NEGATIVE

    # 4. Trophic-species quotient naturality — Case C: Opposite-sign cancellation => LAX monotonicity!
    # Same 3-species topology with Bioenergetic FoodWebModel (handling-time saturation makes
    # J[1,2] > 0 and J[2,1] > 0 via apparent mutualism while J[1,1] < 0 and J[2,2] < 0 via
    # logistic self-regulation!). Coarsening the fine CLD combines + and - into INDETERMINATE,
    # whereas the lumped Jacobian resolves the net sign => strict fails, lax monotonicity holds!
    fwm_sat = FoodWebModel(FoodWeb(A_eq), p, draw_exponents(Xoshiro(19), p))
    B_sat = [0.7, 0.7, 0.25]
    J_sat = linearise(fwm_sat, B_sat).J
    @test J_sat[1, 1] < 0 && J_sat[2, 2] < 0          # direct self-regulation (-)
    @test J_sat[1, 2] > 0 && J_sat[2, 1] > 0          # apparent mutualism via consumer saturation (+)

    nat_lax = trophic_quotient_naturality(fwm_sat, B_sat; atol = 1e-10, taxa = ["p1", "p2", "c"])
    @test nat_lax.exact == false
    @test nat_lax.strict_report.passed == false
    @test nat_lax.strict_report.max_defect >= 1.0
    @test nat_lax.lax == true
    @test nat_lax.lax_report.passed == true
    @test nat_lax.lax_report.max_defect == 0.0
    @test !isempty(nat_lax.ambiguous_links)
    @test any(lk -> lk.source == Symbol("p1 | p2") && lk.target == Symbol("p1 | p2") &&
                    lk.coarsened == INDETERMINATE && issubset(lk.lumped, lk.coarsened),
              nat_lax.ambiguous_links)
    # Off-diagonal consumer-plant links STILL commute strictly
    @test link_polarity(nat_lax.coarsened_diagram, Symbol("p1 | p2"), :c) == POSITIVE
    @test link_polarity(nat_lax.lumped_diagram, Symbol("p1 | p2"), :c) == POSITIVE
    @test link_polarity(nat_lax.coarsened_diagram, :c, Symbol("p1 | p2")) == NEGATIVE
    @test link_polarity(nat_lax.lumped_diagram, :c, Symbol("p1 | p2")) == NEGATIVE

    # 5. Nutrient ATN preserves nutrient nodes as singletons while lumping trophically equivalent plants
    m_nut = nutrient_atn(Xoshiro(7), FoodWeb(A_eq); mass = [1.0, 1.0, 100.0])
    u_nut = [0.6, 0.8, 0.25, 4.0, 5.0]
    nat_nut = trophic_quotient_naturality(m_nut, u_nut; atol = 1e-10)
    @test nat_nut.lax == true
    @test :N1 in keys(nat_nut.trophic_map) && nat_nut.trophic_map[:N1] == :N1
    @test :N2 in keys(nat_nut.trophic_map) && nat_nut.trophic_map[:N2] == :N2
end
