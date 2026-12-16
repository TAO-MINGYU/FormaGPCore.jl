@testitem "Basic `randomly_rotate_tree!`" begin
    using SymbolicRegression
    using SymbolicRegression.MutationFunctionsModule: randomly_rotate_tree!

    options = Options(; binary_operators=(+, *, -, /), unary_operators=(cos, exp))
    x1, x2, x3 = (Node(; feature=1), Node(; feature=2), Node(; feature=3))

    @test randomly_rotate_tree!(x1) === x1

    @test length(Set([randomly_rotate_tree!(x1 + x2) for _ in 1:100])) == 1

    expr = (1.5 * x1) + x2


    for _ in 1:100
        @test randomly_rotate_tree!(copy(expr)) in
            (1.5 * (x1 + x2), (1.5 + x1) * x2, (1.5 + x2) * x1)
    end
end

@testitem "Complex `randomly_rotate_tree!`" begin
    using SymbolicRegression
    using SymbolicRegression.MutationFunctionsModule: randomly_rotate_tree!
    using Random: MersenneTwister

    options = Options(; binary_operators=(+, *, -, /), unary_operators=(cos, exp))
    x1, x2, x3 = (Node(; feature=1), Node(; feature=2), Node(; feature=3))

    expr = (1.5 * x1) + (2.5 / x3)



    rng = MersenneTwister(0)
    outs = Set([randomly_rotate_tree!(copy(expr), rng) for _ in 1:300])

    @test outs == Set([
        1.5 * (x1 + (2.5 / x3)),
        ((1.5 * x1) + 2.5) / x3,
        (1.5 + (2.5 / x3)) * x1,
        2.5 / ((1.5 * x1) + x3),
    ])


    expr = (1.5 * exp(x1)) + (2.5 / x3)
    rng = MersenneTwister(0)
    outs = Set([randomly_rotate_tree!(copy(expr), rng) for _ in 1:300])
    @test outs == Set([
        ((1.5 * exp(x1)) + 2.5) / x3,
        1.5 * (exp(x1) + (2.5 / x3)),
        exp(1.5 * x1) + (2.5 / x3),
        (1.5 + (2.5 / x3)) * exp(x1),
        2.5 / ((1.5 * exp(x1)) + x3),
    ])

    expr = exp((1.5 * x1) + (2.5 / x3))
    rng = MersenneTwister(0)
    outs = Set([randomly_rotate_tree!(copy(expr), rng) for _ in 1:500])
    @test outs == Set([
        exp(1.5 * x1) + (2.5 / x3),
        exp(2.5 / ((1.5 * x1) + x3)),
        exp(((1.5 * x1) + 2.5) / x3),
        exp(1.5 * (x1 + (2.5 / x3))),
        exp((1.5 + (2.5 / x3)) * x1),
        (1.5 * x1) + exp(2.5 / x3),
    ])
end
