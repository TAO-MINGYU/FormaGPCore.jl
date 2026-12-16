module RawProjectionTests

using FormaGPCore, Random, Test

const SR = FormaGPCore.SymbolicRegression
const Seeds = SR.PopulationSeedingModule

function options(; kwargs...)
    return SR.Options(;
        binary_operators=(+, -, *, /), unary_operators=(sin, cos, exp, log, sqrt, SR.square),
        maxsize=30, deterministic=true, save_to_file=false, kwargs...,
    )
end

function propose(algorithm, X, y, opts; kwargs...)
    data = SR.Dataset(X, y)
    SR.update_baseline_loss!(data, opts)
    return algorithm(data, opts; kwargs...)
end

@testset "Implicit fitting without a constant denominator" begin
    for T in (Float32, Float64)
        rng = Xoshiro(7274)
        X = rand(rng, T, 3, 225) .+ T(0.4)
        Z = rand(rng, T, 3, 96) .* 2 .+ T(0.1)
        quotient(x) = @. (T(1.5) * x[2, :] + x[3, :] * x[3, :]) / (x[1, :] + x[2, :])
        for predict in (quotient, x -> log.(quotient(x)))
            opts = options()
            member, work = propose(Seeds.implicit_projection_seed, X, predict(X), opts)
            @test work > 0
            @test member !== nothing
            if member !== nothing
                pred, valid = SR.eval_tree_array(member.tree, Z, opts)
                @test valid
                @test pred ≈ predict(Z) rtol=100 * eps(T)
            end
        end
    end
end

@testset "Raw regression across input widths and evaluation budgets" begin
    rng = Xoshiro(4536)
    for width in (1, 24)
        X = 2 .* rand(rng, width, 384) .- 1
        Z = 3 .* rand(rng, width, 96) .- 1.5
        f(x) = @. 0.48 + 1.9 * sin(x[end, :]) - 0.73 * x[1, :]^2
        opts = options(; max_evals=10000)
        member, work = propose(Seeds.weighted_projection_seed, X, f(X), opts; remaining=5000)
        @test 0 < work <= 5000
        @test member !== nothing
        if member !== nothing
            pred, valid = SR.eval_tree_array(member.tree, Z, opts)
            @test valid
            @test pred ≈ f(Z) rtol=1e-9
        end
        for algorithm in (Seeds.implicit_projection_seed, Seeds.weighted_projection_seed)
            @test propose(algorithm, X, f(X), opts; remaining=1) == (nothing, 0.0)
            @test propose(algorithm, X, f(X), opts; deadline_ns=0) == (nothing, 0.0)
        end
    end
end

@testset "Inverse links and variable-frequency projections" begin
    rng = Xoshiro(46)
    for T in (Float32, Float64)
        X = T(0.3) .+ T(3.4) .* rand(rng, T, 2, 326)
        Z = T(0.1) .+ T(4.6) .* rand(rng, T, 2, 96)
        root(x) = @. sqrt(T(4) + T(1.7) * sin(x[1, :]) * x[2, :] / T(2))
        wave(x) = @. T(0.54) + T(2.9) * sin(T(1.7) * x[1, :] - T(2.2) * x[2, :] + T(0.4))
        for f in (root, wave)
            opts = options()
            member, work = propose(Seeds.weighted_projection_seed, X, f(X), opts; remaining=40000)
            @test 0 < work <= 40000
            @test member !== nothing
            if member !== nothing
                pred, valid = SR.eval_tree_array(member.tree, Z, opts)
                @test valid
                @test pred ≈ f(Z) rtol=max(1e-9, 100 * eps(T))
            end
        end
    end
end

@testset "Sparse ratios and composed transformations" begin
    rng = Xoshiro(12)
    X = randn(rng, 3, 312)
    Z = 1.3 .* randn(rng, 3, 95)
    opts = options()
    nested(x) = @. exp(-sqrt(1 + 0.4 * x[1, :]^2 + 0.2 * x[2, :]^2))
    m, _ = propose(Seeds.implicit_projection_seed, X, nested(X), opts)
    @test m !== nothing
    if m !== nothing
        prediction, valid = SR.eval_tree_array(m.tree, Z, opts)
        @test valid
        @test prediction ≈ nested(Z) rtol=1e-8
    end
    signal(x) = @. 1.6 * x[3, :] * x[1, :] / (1 + 0.7 * x[2, :]^2)
    observed = signal(X) .+ 0.015 .* randn(rng, size(X, 2))
    arithmetic = SR.Options(; binary_operators=(+, *, /), deterministic=true, save_to_file=false)
    member, work = propose(Seeds.weighted_projection_seed, X, observed, arithmetic; remaining=10000)
    @test 0 < work <= 10000
    @test member !== nothing
    if member !== nothing
        prediction, valid = SR.eval_tree_array(member.tree, Z, arithmetic)
        @test valid
        @test prediction ≈ signal(Z) rtol=0.015
    end
end

@testset "Nonlinear arguments and multiplicative factors are fitted together" begin
    rng = Xoshiro(794)
    X = 2 .* rand(rng, 2, 237) .- 1
    Z = 3 .* rand(rng, 2, 72) .- 1.5
    signal(x) = @. 0.8 + 1.4 * x[2, :] * sin(3.56 * x[1, :] - 0.23)
    opts = SR.Options(; binary_operators=(+, *), unary_operators=(sin,),
        maxsize=20, deterministic=true, save_to_file=false)
    member, work = propose(Seeds.weighted_projection_seed, X, signal(X), opts; remaining=30000)
    @test 0 < work <= 30000
    @test member !== nothing
    if member !== nothing
        prediction, valid = SR.eval_tree_array(member.tree, Z, opts)
        @test valid
        @test prediction ≈ signal(Z) rtol=1e-8
    end
end

@testset "Sparse support and separable factors" begin
    rng = Xoshiro(6029)
    opts = SR.Options(; binary_operators=(+, *), deterministic=true, maxsize=22, save_to_file=false)
    for width in (3, 24)
        X = randn(rng, Float32, width, 225)
        Z = 1.5f0 .* randn(rng, Float32, width, 110)
        f(x) = if width == 3
            @. (x[1, :] + x[1, :]^2) * (x[2, :] - x[3, :])^2
        else
            @. 1.3f0 * x[4, :] * x[end, :] + 0.3f0 - x[3, :] * x[14, :]
        end
        member, work = propose(Seeds.implicit_projection_seed, X, f(X), opts; remaining=120)
        @test 0 < work <= 120
        @test member !== nothing
        if member !== nothing
            prediction, valid = SR.eval_tree_array(member.tree, Z, opts)
            @test valid
            @test prediction ≈ f(Z) rtol=1e-5
            @test SR.compute_complexity(member, opts) <= opts.maxsize
        end
    end
end

@testset "Periodic structure with a variable amplitude and a trend" begin
    rng = Xoshiro(853)
    opts = options()
    X = randn(rng, Float32, 4, 264)
    Z = 1.3f0 .* randn(rng, Float32, 4, 78)
    f(x) = @. (0.34f0 + x[2,:]) * cos(2.13f0 * x[1,:] + 0.82f0 * x[4,:]) + 0.3f0 * x[3,:]
    member, work = propose(Seeds.weighted_projection_seed, X, f(X), opts)
    @test work > 0
    @test member !== nothing
    if member !== nothing
        prediction, valid = SR.eval_tree_array(member.tree, Z, opts)
        @test valid
        @test prediction ≈ f(Z) rtol=2e-5
    end
end

@testset "Shifted roots and transformed ratios" begin
    rng = Xoshiro(940)
    X = rand(rng, 3, 292)
    Z = 1.3 .* rand(rng, 3, 85)
    opts = options()
    root(x) = @. 1.1 * x[1,:] - sqrt(0.58 + (x[2,:] + 0.23)^2 + 0.32 * x[1,:]^2)
    wave(x) = @. sin(3.2 * x[1,:] / (x[3,:] + 0.33))
    for (algorithm, f) in ((Seeds.implicit_projection_seed, root), (Seeds.weighted_projection_seed, wave))
        member, work = propose(algorithm, X, f(X), opts)
        @test work > 0
        @test member !== nothing
        if member !== nothing
            prediction, valid = SR.eval_tree_array(member.tree, Z, opts)
            @test valid
            @test prediction ≈ f(Z) rtol=1e-7
        end
    end
end

@testset "Two nonlinear branches share a projected product or quotient" begin
    rng = Xoshiro(821)
    X = rand(rng, 2, 212)
    Z = rand(rng, 2, 96) .* 1.27
    opts = SR.Options(; binary_operators=(+, *, /), unary_operators=(sqrt, exp),
        deterministic=true, maxsize=30, save_to_file=false)
    product(x) = @. sqrt(0.48 + x[1,:]) * (1 - exp(-1.72 * x[2,:]))
    quotient(x) = @. (0.73 + exp(1.25 * x[2,:])) / (1 + sqrt(0.65 + x[1,:]))
    for f in (product, quotient)
        member, work = propose(Seeds.weighted_projection_seed, X, f(X), opts)
        @test work > 0
        @test member !== nothing
        if member !== nothing
            prediction, valid = SR.eval_tree_array(member.tree, Z, opts)
            @test valid
            @test prediction ≈ f(Z) rtol=1e-6
        end
    end
end

@testset "Independent modulation and rational amplitude" begin
    rng = Xoshiro(218)
    X = 2 .* rand(rng, 2, 264) .- 1
    Z = 2.4 .* rand(rng, 2, 87) .- 1.2
    opts = options()
    modulated(x) = @. sin(3.14 * x[1,:] - 0.73 * sin(2.65 * x[2,:]))
    quotient(x) = @. cos(2.65 * x[1,:] + 1.74 * x[2,:]) / (1.45 + 0.35 * x[2,:])
    for (algorithm, f) in ((Seeds.periodic_phase_seed, modulated), (Seeds.weighted_projection_seed, quotient))
        member, work = propose(algorithm, X, f(X), opts)
        @test work > 0
        @test member !== nothing
        if member !== nothing
            prediction, valid = SR.eval_tree_array(member.tree, Z, opts)
            @test valid
            @test prediction ≈ f(Z) rtol=1e-7
        end
    end
end

@testset "A measured factor outside a transformed polynomial" begin
    rng = Xoshiro(479)
    X = rand(rng, 4, 303) .+ 0.1
    Z = 1.5 .* rand(rng, 4, 127) .+ 0.1
    f(x) = @. x[3,:] * exp(-sqrt(0.2 + x[1,:] * x[2,:] + x[4,:]^2))
    opts = options()
    member, work = propose(Seeds.implicit_projection_seed, X, f(X), opts)
    @test 0 < work
    @test member !== nothing
    if member !== nothing
        prediction, valid = SR.eval_tree_array(member.tree, Z, opts)
        @test valid
        @test prediction ≈ f(Z) rtol=1e-7
    end
end

@testset "A sparse nonlinear trend or gain alongside a periodic response" begin
    rng = Xoshiro(2006)
    X = randn(rng, Float32, 3, 315)
    Z = 1.4f0 .* randn(rng, Float32, 3, 124)
    opts = options()
    signal(x) = @. (1.1f0 + 0.74f0 * x[2,:] * x[3,:]) * cos(1.4f0 * x[1,:] - 0.86f0 * x[3,:])
    response(x) = @. cos(2.34f0 * x[2,:] + x[1,:]) / (1.45f0 - 0.31f0 * sin(x[3,:]))
    for f in (signal, response)
        member, work = propose(Seeds.weighted_projection_seed, X, f(X), opts)
        @test work > 0
        @test member !== nothing
        if member !== nothing
            prediction, valid = SR.eval_tree_array(member.tree, Z, opts)
            @test valid
            @test prediction ≈ f(Z) rtol=2e-5
        end
    end
end

@testset "Nonlinear families remain available under strong correlation" begin
    rng = Xoshiro(215)
    opts = options()
    X = 0.2 .+ 2 .* rand(rng, 1, 297)
    Z = 0.12 .+ 2.7 .* rand(rng, 1, 120)
    f(x) = @. (0.65 - exp(-1.4 * x[1,:])) / (0.93 + x[1,:])
    member, work = propose(Seeds.weighted_projection_seed, X, f(X), opts)
    @test work > 0
    @test member !== nothing
    if member !== nothing
        prediction, valid = SR.eval_tree_array(member.tree, Z, opts)
        @test valid
        @test prediction ≈ f(Z) rtol=1e-7
    end
end

@testset "Noisy measurements keep parameter-free combinations available" begin
    rng = Xoshiro(802)
    opts = options()
    X = 0.45 .+ 1.3 .* rand(rng, 2, 365)
    observed = log.(X[2,:]) ./ sqrt.(X[1,:]) .+ 0.01 .* randn(rng, size(X, 2))
    alternatives = SR.PopMember[]
    best, work = propose(Seeds.weighted_projection_seed, X, observed, opts; alternates=alternatives)
    @test work > 0
    @test best !== nothing
    if best !== nothing
        @test any([best; alternatives]) do candidate
            SR.compute_complexity(candidate, opts) <= 5 && candidate.loss <= 0.00015
        end
    end
end

@testset "A transformed response can have a common input factor" begin
    rng = Xoshiro(630)
    X = rand(rng, 3, 320)
    Z = 1.3 .* rand(rng, 3, 90)
    signal(x) = @. log(1.6 + x[2,:] * (0.45 + exp(-1.24 * x[3,:] * x[1,:])))
    opts = options()
    member, work = propose(Seeds.weighted_projection_seed, X, signal(X), opts)
    @test work > 0
    @test member !== nothing
    if member !== nothing
        prediction, valid = SR.eval_tree_array(member.tree, Z, opts)
        @test valid
        @test prediction ≈ signal(Z) rtol=1e-7
    end
end

@testset "Different numerator and denominator degrees and linked roots" begin
    rng = Xoshiro(631)
    X = 0.2 .+ rand(rng, 4, 60)
    Z = 0.1 .+ 1.5 .* rand(rng, 4, 140)
    f(x) = @. (x[1,:]^2 * x[3,:] + x[2,:]) / (x[1,:] + 1.6 * x[4,:])
    g(x) = @. log(0.4 + sqrt(0.61 + x[2,:]^2 + x[4,:] * x[3,:]))
    opts = options()
    for signal in (f, g)
        member, work = propose(Seeds.implicit_projection_seed, X, signal(X), opts)
        @test work > 0
        @test member !== nothing
        if member !== nothing
            prediction, valid = SR.eval_tree_array(member.tree, Z, opts)
            @test valid
            @test prediction ≈ signal(Z) rtol=1e-7
        end
    end
end

@testset "Recover a weak polynomial after refitting a nonlinear pair" begin
    rng = Xoshiro(270)
    X = 2 .* rand(rng, 2, 395) .- 1
    Z = 3 .* rand(rng, 2, 170) .- 1.5
    f(x) = @. sqrt(0.74 + x[1,:]^2) + 0.13 * x[2,:]^3 + 0.02 * x[2,:]^2
    opts = options()
    member, work = propose(Seeds.weighted_projection_seed, X, f(X), opts)
    @test work > 0
    @test member !== nothing
    if member !== nothing
        prediction, valid = SR.eval_tree_array(member.tree, Z, opts)
        @test valid
        @test prediction ≈ f(Z) rtol=1e-7
    end
end

end
