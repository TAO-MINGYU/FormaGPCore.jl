@testitem "template expression color function" begin
    using SymbolicRegression.TemplateExpressionModule: _colors

    @test _colors(Val(0)) == ()

    @test _colors(Val(1)) == (:magenta,)
    @test _colors(Val(2)) == (:magenta, :green)
    @test _colors(Val(6)) == (:magenta, :green, :red, :blue, :yellow, :cyan)

    colors_7 = _colors(Val(7))
    @test length(colors_7) == 7
    @test colors_7[1:6] == (:magenta, :green, :red, :blue, :yellow, :cyan)
    @test colors_7[7] == :magenta

    colors_8 = _colors(Val(8))
    @test length(colors_8) == 8
    @test colors_8[7:8] == (:magenta, :green)
end

@testitem "template expression string representation" begin
    using SymbolicRegression
    using StyledStrings: @styled_str, annotatedstring, AnnotatedString
    using DynamicExpressions: string_tree

    struct_simple = TemplateStructure{(:f,),(:p,)}(
        ((; f), (; p), (x,)) -> f(x) + sum(p); num_parameters=(; p=2)
    )

    operators = Options().operators
    variable_names = ["x"]
    x = ComposableExpression(Node{Float64}(; feature=1); operators, variable_names)

    expr = TemplateExpression(
        (; f=x);
        structure=struct_simple,
        operators=operators,
        variable_names=variable_names,
        parameters=(; p=[1.0, 2.0]),
    )

    str_compact = string_tree(expr; pretty=false)
    if VERSION >= v"1.11.0-"
        @test str_compact isa AnnotatedString
    end
    @test occursin("f = ", str_compact)
    @test occursin("; p = ", str_compact)
    @test occursin("[1.0, 2.0]", str_compact)

    str_pretty = string_tree(expr; pretty=true)
    if VERSION >= v"1.11.0-"
        @test str_pretty isa AnnotatedString
    end
    @test occursin("╭ f = ", str_pretty)
    @test occursin("\n╰ p = ", str_pretty)
    @test occursin("[1.0, 2.0]", str_pretty)


    if VERSION >= v"1.11.0-"
        @test any(
            annotation.label == :face && annotation.value == :magenta for
            annotation in str_pretty.annotations
        )
        @test any(
            annotation.label == :face && annotation.value == :green for
            annotation in str_pretty.annotations
        )
        @test !any(
            annotation.label == :face && annotation.value == :red for
            annotation in str_pretty.annotations
        )
    end

    expr_long = TemplateExpression(
        (; f=x);
        structure=TemplateStructure{(:f,),(:p,)}(
            ((; f), (; p), (x,)) -> f(x) + sum(p); num_parameters=(; p=6)
        ),
        operators=operators,
        variable_names=variable_names,
        parameters=(; p=collect(1.0:6.0)),
    )

    str_long = string_tree(expr_long; pretty=true)
    @test occursin("[1.0, 2.0, 3.0, ..., 6.0]", str_long)
end
