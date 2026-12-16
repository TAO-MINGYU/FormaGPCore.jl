@testitem "Test NaN detection with LoopVectorization" begin
    println("Testing NaN detection.")
    using SymbolicRegression
    using LoopVectorization

    for T in [Float16, Float32, Float64], turbo in [true, false]
        T == Float16 && turbo && continue
        local options, tree, X

        options = Options(;
            binary_operators=(+, *, /, -, ^),
            unary_operators=(cos, sin, exp, sqrt),
            turbo=turbo,
        )
        @extend_operators options
        tree = exp(exp(exp(exp(Node(T; feature=1) + 1))))
        tree = convert(Node{T}, tree)
        X = fill(T(100), 1, 10)
        output, flag = eval_tree_array(tree, X, options)
        @test !flag

        tree = cos(Node(T; feature=1) / zero(T))
        tree = convert(Node{T}, tree)
        output, flag = eval_tree_array(tree, X, options)
        @test !flag

        tree = safe_sqrt(Node(T; feature=1) - 1)
        tree = convert(Node{T}, tree)
        X = fill(T(0), 1, 10)
        output, flag = eval_tree_array(tree, X, options)
        @test !flag

        tree = (^)(Node(T; feature=1) - 1, 0.5)
        tree = convert(Node{T}, tree)
        X = fill(T(0), 1, 10)
        output, flag = eval_tree_array(tree, X, options)
        @test !flag

        tree = cos(Node(T; feature=1) + T(Inf))
        tree = convert(Node{T}, tree)
        output, flag = eval_tree_array(tree, X, options)
        @test !flag
        tree = cos(Node(T; feature=1) + T(NaN))
        tree = convert(Node{T}, tree)
        output, flag = eval_tree_array(tree, X, options)
        @test !flag
    end

    println("Passed.")
end
