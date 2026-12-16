@testitem "Test logging" begin
    using SymbolicRegression
    using TensorBoardLogger: TensorBoardLogger, TBLogger
    using Logging: Logging, SimpleLogger
    using LoggingExtras: TeeLogger
    using MLJBase: machine, fit!

    include(joinpath(@__DIR__, "..", "..", "..", "..", "test_params.jl"))

    dir = mktempdir()
    buf = IOBuffer()
    simple_logger = SimpleLogger(buf)
    tb_logger = TBLogger(dir, TensorBoardLogger.tb_overwrite)

    logger = SRLogger(; logger=TeeLogger(simple_logger, tb_logger), log_interval=2)

    niterations = 4
    populations = 36
    model = SRRegressor(;
        binary_operators=[+, -, *, mod],
        unary_operators=[],
        maxsize=40,
        niterations,
        populations,
        logger,
        parallelism=:multiprocessing,
        worker_imports=[:LoggingExtras],
    )

    X = (a=rand(500), b=rand(500))
    y = @. 2 * cos(X.a * 23.5) - X.b^2
    mach = machine(model, X, y)

    fit!(mach)

    b = TensorBoardLogger.steps(tb_logger)
    @test length(b) == (niterations * populations ÷ 2) + 2
    files_and_dirs = readdir(dir)
    @test length(files_and_dirs) == 1
    @test occursin(r"events\.out\.tfevents", only(files_and_dirs))

    s = String(take!(buf))
    @test occursin(r"search\s*\n\s*│\s*data\s*=\s*", s)
end
@testitem "Test convex hull calculation" begin
    using SymbolicRegression.LoggingModule: convex_hull, convex_hull_area

    log_complexities = [1.0, 2.0, 3.0, 4.0]
    log_losses = [4.0, 3.0, 3.0, 2.5]

    push!(log_complexities, 5.0)
    push!(log_losses, 2.5)

    push!(log_losses, 4.0)
    push!(log_complexities, 5.0)

    xy = cat(log_complexities, log_losses; dims=2)
    hull = convex_hull(xy)
    @test length(hull) == 5
    @test hull == [[1.0, 4.0], [5.0, 4.0], [5.0, 2.5], [4.0, 2.5], [2.0, 3.0]]

    area = convex_hull_area(hull)
    true_area = (
        1 * (4.0 - 2.5)
        + 2.0 * (4.0 - 3.0)
        + 1.0 * (4.0 - 3.0) / 2
        + 2.0 * (3.0 - 2.5) / 2
    )
    @test isapprox(area, true_area, atol=1e-10)
end
