@testset "bioenergetic model" begin
    rng = Xoshiro(5)
    p = BioenergeticParameters()
    web = niche_model(rng, 25, 0.15)
    while trophic_levels(web) === nothing
        web = niche_model(rng, 25, 0.15)
    end
    model = FoodWebModel(web, p, draw_exponents(rng, p))
    @test all(model.mass[model.basal] .== 1)
    @test all(model.mass[.!model.basal] .> 1)

    # analytic Jacobian against central differences
    B = 0.1 .+ rand(rng, 25)
    J = zeros(25, 25)
    jacobian!(J, B, model)
    Jfd = similar(J)
    f1, f2 = zeros(25), zeros(25)
    for l in 1:25
        Bp, Bm = copy(B), copy(B)
        Bp[l] += 1.0e-6
        Bm[l] -= 1.0e-6
        rhs!(f1, Bp, model, 0.0)
        rhs!(f2, Bm, model, 0.0)
        Jfd[:, l] = (f1 - f2) / 2.0e-6
    end
    @test maximum(abs, J - Jfd) < 1.0e-7

    # a lone plant settles at K(1 − d) by default, and at K(1 − x − d) if plants pay metabolism
    A = falses(1, 1)
    lone = FoodWebModel(FoodWeb(A), p, draw_exponents(rng, p))
    Beq, ok = settle!(lone, [0.3])
    @test ok
    @test Beq[1] ≈ p.K * (1 - p.x_plant * p.d0)
    pm = BioenergeticParameters(plant_metabolism = true)
    lone = FoodWebModel(FoodWeb(A), pm, draw_exponents(rng, pm))
    Beq, _ = settle!(lone, [0.3])
    @test Beq[1] ≈ pm.K * (1 - pm.x_plant * (1 + pm.d0))

    # removing a consumer's only resource starves it
    A = falses(2, 2)
    A[2, 1] = true
    pair = FoodWebModel(FoodWeb(A), p, draw_exponents(rng, p))
    Bk = [0.5, 0.2]
    kill!(pair, Bk, 1)
    @test pair.w[2] == 1          # the diet weight is kept (renormalise_diet = false) ...
    Bs, _ = settle!(pair, Bk)
    @test richness(pair) == 0     # ... but nothing is left to eat

    # a consumer of two plants: its weight stays 1/2 when one dies, unless diets are renormalised
    A = falses(3, 3)
    A[3, 1] = A[3, 2] = true
    for (rn, w) in ((false, 0.5), (true, 1.0))
        q = BioenergeticParameters(renormalise_diet = rn)
        ex = draw_exponents(rng, q)
        trio = FoodWebModel(FoodWeb(A), q, ex)
        @test trio.w[3] == 0.5
        B = [0.5, 0.5, 0.2]
        kill!(trio, B, 1)
        @test trio.w[3] == w
        # verify rhs! uses trio.w[3] (0.5 when renormalise_diet=false, 1.0 when true)
        du = zeros(3)
        rhs!(du, B, trio, 0.0)
        bp2 = B[2]^(1 + q.q)
        D = 1 + w * trio.attack[3, 2] * trio.handling[3, 2] * bp2
        F32 = w * trio.attack[3, 2] * bp2 / (trio.mass[3] * D)
        loss3 = trio.metabolism[3] + trio.mortality[3] * trio.base_mortality[3]
        @test du[3] ≈ B[3] * (trio.efficiency[2] * F32 - loss3)
        # verify zero weight skips feeding completely
        trio_zero = FoodWebModel(FoodWeb(A), q, ex)
        kill!(trio_zero, copy(B), 1)
        trio_zero.w[3] = 0.0
        du0 = zeros(3)
        rhs!(du0, B, trio_zero, 0.0)
        @test du0[3] ≈ -loss3 * B[3]
    end

    # if Catalyst is available in the active environment, verify reaction_network matches rhs!
    # under renormalise_diet = false, renormalise_diet = true, and custom w after kill!
    if Base.find_package("Catalyst") !== nothing
        @eval using Catalyst
        for (rn, custom_w) in ((false, nothing), (true, nothing), (false, 0.25), (false, 0.0))
            q = BioenergeticParameters(renormalise_diet = rn)
            ex = draw_exponents(Xoshiro(11), q)
            trio = FoodWebModel(FoodWeb(A), q, ex)
            B = [0.5, 0.6, 0.2]
            kill!(trio, B, 1)
            custom_w === nothing || (trio.w[3] = custom_w)
            du = zeros(3)
            rhs!(du, B, trio, 0.0)
            res = reaction_network(trio, B)
            oprob = ODEProblem(res.network, merge(res.u0, res.parameters), (0.0, 1.0))
            du_cat = similar(oprob.u0)
            oprob.f(du_cat, oprob.u0, oprob.p, 0.0)
            @test du_cat ≈ du[trio.alive] atol = 1.0e-12
        end
    end
end
