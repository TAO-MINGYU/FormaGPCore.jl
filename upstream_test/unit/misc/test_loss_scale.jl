@testitem "loss_scale parameter validation" begin
    using SymbolicRegression

    @test_throws AssertionError Options(loss_scale=:invalid)

    options_log = Options(; loss_scale=:log)
    options_linear = Options(; loss_scale=:linear)

    @test options_log.loss_scale == :log
    @test options_linear.loss_scale == :linear
end

@testitem "loss_scale score computation" begin
    using SymbolicRegression.HallOfFameModule:
        compute_direct_score, compute_zero_centered_score

    @test compute_direct_score(0.5, 1.0, 1.0) ≈ 0.5
    @test compute_direct_score(1.2, 1.0, 1.0) ≈ 0.0

    @test compute_zero_centered_score(0.5, 1.0, 1.0) ≈ log(2) atol = 1e-5
    @test compute_zero_centered_score(0.1, 1.0, 1.0) ≈ log(10) atol = 1e-5
    @test compute_zero_centered_score(2.0, 1.0, 1.0) ≈ 0.0
end

@testitem "loss_scale in choose_best" begin
    using SymbolicRegression
    using SymbolicRegression.MLJInterfaceModule: choose_best

    trees = [1, 2, 3, 4]
    losses = [0.5, 0.3, 0.4, 0.2]
    scores = [0.1, 0.8, 0.5, 0.3]
    complexities = [1, 2, 3, 4]

    options_log = Options(; loss_scale=:log)
    best_idx_log = choose_best(;
        trees=trees,
        losses=losses,
        scores=scores,
        complexities=complexities,
        options=options_log,
    )
    @test best_idx_log == 2

    options_linear = Options(; loss_scale=:linear)
    best_idx_linear = choose_best(;
        trees=trees,
        losses=losses,
        scores=scores,
        complexities=complexities,
        options=options_linear,
    )
    @test best_idx_linear == 4
end

@testitem "loss_scale in pareto_volume" begin
    using SymbolicRegression.LoggingModule: pareto_volume

    test_losses = [0.5, 0.3, 0.2]
    test_complexities = [1, 3, 5]

    @test pareto_volume(test_losses, test_complexities, 10, false) > 0
    @test pareto_volume(test_losses, test_complexities, 10, true) > 0

    neg_losses = [0.1, -0.1, -0.5]
    @test pareto_volume(neg_losses, test_complexities, 10, true) > 0
end

@testitem "loss_scale in MLJ interface" begin
    using SymbolicRegression
    using SymbolicRegression: get_options

    model_log = SRRegressor(; loss_scale=:log)
    model_linear = SRRegressor(; loss_scale=:linear)
    @test get_options(model_log).loss_scale == :log
    @test get_options(model_linear).loss_scale == :linear

    model_mt_log = MultitargetSRRegressor(; loss_scale=:log)
    model_mt_linear = MultitargetSRRegressor(; loss_scale=:linear)
    @test get_options(model_mt_log).loss_scale == :log
    @test get_options(model_mt_linear).loss_scale == :linear
end

@testitem "loss_scale error handling" begin
    using SymbolicRegression
    using SymbolicRegression.CoreModule: Dataset
    using SymbolicRegression.HallOfFameModule: format_hall_of_fame
    using SymbolicRegression.PopMemberModule: PopMember
    using DynamicExpressions: Node

    X = [1.0; 2.0;;]
    y = [3.0]
    dataset = Dataset(X, y; variable_names=["x1", "x2"])

    options_log = Options(; loss_scale=:log, binary_operators=[+, -, *], unary_operators=[])
    options_linear = Options(; loss_scale=:linear)

    hof = HallOfFame(options_log, dataset)
    hof.members[1].tree = Expression(
        Node{Float64}(; feature=1); operators=nothing, variable_names=nothing
    )
    hof.members[1].loss = -1.0
    hof.exists[1] = true

    err = try
        format_hall_of_fame(hof, options_log)
        nothing
    catch e
        e
    end
    @test err isa DomainError
    @test occursin("must be non-negative", err.msg)
    @test occursin("set the `loss_scale` to linear", err.msg)

    result = format_hall_of_fame(hof, options_linear)
    @test result.losses[1] == -1.0f0
    @test result.scores[1] >= 0.0
end

@testitem "string_dominating_pareto_curve header display" begin
    using SymbolicRegression
    using SymbolicRegression.HallOfFameModule: HallOfFame, string_dominating_pareto_curve
    using SymbolicRegression.CoreModule: Dataset
    using DynamicExpressions: Node, Expression

    X = [1.0; 2.0;;]
    y = [3.0]
    dataset = Dataset(X, y; variable_names=["x1", "x2"])

    options_log = Options(; loss_scale=:log, binary_operators=[+, -], unary_operators=[])
    options_linear = Options(;
        loss_scale=:linear, binary_operators=[+, -], unary_operators=[]
    )

    hof = HallOfFame(options_log, dataset)
    hof.members[1].tree = Expression(
        Node{Float64}(; feature=1); operators=nothing, variable_names=nothing
    )
    hof.members[1].loss = 0.5
    hof.exists[1] = true

    output_log = string_dominating_pareto_curve(hof, dataset, options_log)
    @test occursin("Complexity", output_log)
    @test occursin("Loss", output_log)
    @test occursin("Score", output_log)
    @test occursin("Equation", output_log)

    output_linear = string_dominating_pareto_curve(hof, dataset, options_linear)
    @test occursin("Complexity", output_linear)
    @test occursin("Loss", output_linear)
    @test !occursin("Score", output_linear)
    @test occursin("Equation", output_linear)
end
