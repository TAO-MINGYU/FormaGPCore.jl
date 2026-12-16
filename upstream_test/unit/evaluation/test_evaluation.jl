@testitem "Test validity of expression evaluation" begin
    using SymbolicRegression
    using Random
    include(joinpath(@__DIR__, "..", "..", "test_params.jl"))

    options = Options(;
        default_params..., binary_operators=(+, *, /, -), unary_operators=(cos, sin)
    )


    for fnc in [
        (x1, x2, x3) -> x1 * x2,
        (x1, x2, x3) -> x1 * 3.0f0,
        (x1, x2, x3) -> 3.0f0 * x2,
        (((x1, x2, x3) -> 3.0f0 * 6.0f0), ((x1, x2, x3) -> Node(; val=3.0f0) * 6.0f0)),
        (x1, x2, x3) -> x1 * sin(x2),
        (x1, x2, x3) -> 3.0f0 * sin(x2),

        (x1, x2, x3) -> sin(x1) * x2,
        (x1, x2, x3) -> sin(x1) * 3.0f0,

        (x1, x2, x3) -> cos(x1 * x2),
        (x1, x2, x3) -> cos(x1 * 3.0f0),
        (x1, x2, x3) -> cos(3.0f0 * x2),
        (
            ((x1, x2, x3) -> cos(3.0f0 * -0.5f0)),
            ((x1, x2, x3) -> cos(Node(; val=3.0f0) * -0.5f0)),
        ),

        (x1, x2, x3) -> cos(sin(x1)),
        (((x1, x2, x3) -> cos(sin(3.0f0))), ((x1, x2, x3) -> cos(sin(Node(; val=3.0f0))))),

        (x1, x2, x3) -> (sin(cos(sin(cos(x1) * x3) * 3.0f0) * -0.5f0) + 2.0f0) * 5.0f0,
    ]

        if typeof(fnc) <: Tuple
            realfnc = fnc[1]
            nodefnc = fnc[2]
        else
            realfnc = fnc
            nodefnc = fnc
        end

        global tree = nodefnc(Node("x1"), Node("x2"), Node("x3"))

        N = 100
        nfeatures = 3
        X = randn(MersenneTwister(0), Float32, nfeatures, N)

        test_y = eval_tree_array(tree, X, options)[1]
        true_y = realfnc.(X[1, :], X[2, :], X[3, :])

        zero_tolerance = 1e-6
        @test all(abs.(test_y .- true_y) / N .< zero_tolerance)
    end
end
