using JET
using FoodWebDynamics
using Test

@testset "JET static analysis" begin
    JET.test_package(FoodWebDynamics; target_modules = (FoodWebDynamics,), toplevel_logger = nothing)
end
