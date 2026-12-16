@testitem "Test feature mutation" begin
    using SymbolicRegression
    using DynamicExpressions: Node
    using StableRNGs: StableRNG

    rng = StableRNG(0)

    @testset "Basic feature mutation" begin
        tree = Node(Float64; feature=1)
        mutated = SymbolicRegression.MutationFunctionsModule.mutate_feature(tree, 3, rng)
        @test mutated.feature != 1
        @test 1 <= mutated.feature <= 3
    end

    @testset "Edge cases" begin
        tree = Node(Float64; feature=1)
        mutated = SymbolicRegression.MutationFunctionsModule.mutate_feature(tree, 1, rng)
        @test mutated.feature == 1

        tree = Node(Float64; val=1.0)
        original_val = tree.val
        mutated = SymbolicRegression.MutationFunctionsModule.mutate_feature(tree, 3, rng)
        @test mutated.val == original_val
    end

    @testset "Mutation weights" begin
        weights = MutationWeights()
        @test hasfield(typeof(weights), :mutate_feature)
        @test weights.mutate_feature == 0.1
    end

    @testset "get_nfeatures_for_mutation API" begin
        using DynamicExpressions: Expression
        using SymbolicRegression.MutationFunctionsModule: get_nfeatures_for_mutation

        operators = OperatorEnum(; binary_operators=[+, *], unary_operators=[cos])
        ex = Expression(Node{Float64}(; feature=1); operators=operators)

        @test get_nfeatures_for_mutation(ex, nothing, 5) == 5
        @test get_nfeatures_for_mutation(ex, nothing, 10) == 10
    end

    @testset "TemplateExpression get_nfeatures_for_mutation" begin
        struct_different_features = TemplateStructure{(:f, :g)}(
            ((; f, g), (x1, x2, x3, x4)) -> f(x1, x2) + g(x1, x3, x4);
        )

        options = Options(;
            binary_operators=(+, *),
            unary_operators=(sin,),
            expression_spec=TemplateExpressionSpec(; structure=struct_different_features),
        )
        operators = options.operators
        variable_names = ["x1", "x2", "x3", "x4"]

        f_expr = ComposableExpression(Node{Float64}(; feature=1); operators, variable_names)
        g_expr = ComposableExpression(Node{Float64}(; feature=1); operators, variable_names)

        template_ex = TemplateExpression(
            (; f=f_expr, g=g_expr); structure=struct_different_features, operators=operators
        )

        using SymbolicRegression.MutationFunctionsModule: get_nfeatures_for_mutation

        @test get_nfeatures_for_mutation(template_ex, :f, 4) == 2
        @test get_nfeatures_for_mutation(template_ex, :g, 4) == 3
    end
end
