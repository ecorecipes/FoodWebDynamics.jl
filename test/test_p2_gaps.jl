using EcologicalInterfaces: with_parameters

@testset "Priority 2 Gaps: AlleeSink on ATNModel & flow_network stub" begin
    A = Bool[
        false false false;
        true false false;
        true false false
    ]
    web = FoodWeb(A)
    mass = [1.0, 10.0, 10.0]

    @testset "AlleeSink construction and backwards compatibility" begin
        m_default = scaled_atn(web; mass = mass, K = 10.0)
        @test m_default.allee_sink === nothing

        # Zero AlleeSink gives identical vector field and Jacobian to allee_sink = nothing
        m_zero = scaled_atn(web; mass = mass, K = 10.0, allee_sink = AlleeSink(0.0, 0.2, 3))
        u = [3.5, 1.2, 0.8]
        du_def = zeros(3)
        du_zero = zeros(3)
        atn_rhs!(du_def, u, m_default, 0.0)
        atn_rhs!(du_zero, u, m_zero, 0.0)
        @test du_def ≈ du_zero atol = 1.0e-15
        @test jacobian(m_default, u) ≈ jacobian(m_zero, u) atol = 1.0e-15

        # Tuple and NamedTuple shorthands
        m_tup = scaled_atn(web; mass = mass, K = 10.0, allee_sink = ([0.0, 0.0, 0.25], 0.2))
        m_nt = scaled_atn(
            web; mass = mass, K = 10.0,
            allee_sink = (; strength = [0.0, 0.0, 0.25], half_saturation = [0.2, 0.2, 0.2])
        )
        @test m_tup.allee_sink.strength == [0.0, 0.0, 0.25]
        @test m_tup.allee_sink.half_saturation == [0.2, 0.2, 0.2]
        @test m_nt.allee_sink.strength == m_tup.allee_sink.strength

        # Validation errors
        @test_throws ArgumentError AlleeSink([-0.1, 0.0], [0.2, 0.2])
        @test_throws ArgumentError AlleeSink([0.1, 0.0], [0.0, 0.2])
        @test_throws ArgumentError AlleeSink([0.1], [0.2, 0.3])
        @test_throws DimensionMismatch scaled_atn(web; mass = mass, allee_sink = AlleeSink(0.1, 0.2, 2))
    end

    @testset "Exact RHS, ForwardDiff Jacobian, ExtendedATN, LayeredATN, and with_parameters" begin
        a_vec = [0.0, 0.0, 0.30]
        h_vec = [0.25, 0.25, 0.25]
        m_no = scaled_atn(web; mass = mass, K = 10.0)
        m_allee = scaled_atn(web; mass = mass, K = 10.0, allee_sink = AlleeSink(a_vec, h_vec))

        u = [3.5, 1.2, 0.4]
        du_no = zeros(3)
        du_allee = zeros(3)
        atn_rhs!(du_no, u, m_no, 0.0)
        atn_rhs!(du_allee, u, m_allee, 0.0)
        @test du_allee[1] ≈ du_no[1] atol = 1.0e-15
        @test du_allee[2] ≈ du_no[2] atol = 1.0e-15
        @test du_allee[3] ≈ du_no[3] - a_vec[3] * u[3] / (h_vec[3] + u[3]) atol = 1.0e-15

        # ForwardDiff Jacobian exact Allee derivative: d/dB(-a B/(h + B)) = -a h / (h + B)^2
        J_no = jacobian(m_no, u)
        J_allee = jacobian(m_allee, u)
        @test J_allee[3, 3] ≈ J_no[3, 3] - a_vec[3] * h_vec[3] / (h_vec[3] + u[3])^2 atol = 1.0e-12
        @test J_allee[1:2, :] ≈ J_no[1:2, :] atol = 1.0e-12

        # Copy, with_parameters, ExtendedATN, and LayeredATN consistency
        m_copy = copy(m_allee)
        @test m_copy.allee_sink !== nothing
        @test m_copy.allee_sink.strength == a_vec
        m_copy.allee_sink.strength[3] = 0.0
        @test m_allee.allee_sink.strength[3] == 0.30

        m_upd = with_parameters(m_no, (; allee_sink = (a_vec, h_vec)))
        du_upd = zeros(3)
        atn_rhs!(du_upd, u, m_upd, 0.0)
        @test du_upd ≈ du_allee atol = 1.0e-15

        ext_m = ExtendedATN(m_allee)
        du_ext = zeros(3)
        extended_rhs!(du_ext, u, ext_m, 0.0)
        @test du_ext ≈ du_allee atol = 1.0e-15

        lay_m = compose_layers(biomass_layer(m_allee))
        du_lay = zeros(3)
        layered_rhs!(du_lay, u, lay_m, 0.0)
        @test du_lay ≈ du_allee atol = 1.0e-15

        # Unscaled and nutrient constructors accept allee_sink
        m_unsc = unscaled_atn(web; mass = mass, allee_sink = (a_vec, h_vec))
        @test m_unsc.allee_sink.strength == a_vec
        m_nut = nutrient_atn(Xoshiro(3), web; mass = mass, allee_sink = (a_vec, h_vec))
        @test m_nut.allee_sink.strength == a_vec
    end

    @testset "Allee bistability & low-density extirpation in ATNModel" begin
        # 2-species plant-consumer chain where Allee sink on consumer creates bistability:
        # high initial consumer persists, low initial consumer tips to extinction.
        A2 = Bool[false false; true false]
        web2 = FoodWeb(A2)
        m_bist = scaled_atn(
            web2; mass = [1.0, 10.0], K = 10.0, interference = 0.8,
            allee_sink = AlleeSink([0.0, 0.04], [0.05, 0.05])
        )
        c_high, ok_high = steady_community(m_bist, [4.0, 2.5])
        c_low, ok_low = steady_community(m_bist, [4.0, 0.02])
        @test ok_high && ok_low
        @test c_high.model.alive[2]
        @test c_high.u[2] > 0.5
        @test !c_low.model.alive[2]
        @test c_low.u[2] == 0.0
    end
end
