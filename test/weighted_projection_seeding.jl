module WeightedProjectionTests

using FormaGPCore, Random, Test

const SR = FormaGPCore.SymbolicRegression
const Seeds = SR.PopulationSeedingModule

function settings(; costs=[1, 4, 2, 1], maxsize=24, kwargs...)
    return SR.Options(;
        binary_operators=(+, *, -, /), unary_operators=(cos, sin, sqrt, exp),
        complexity_of_variables=costs, maxsize, deterministic=true,
        save_to_file=false, populations=4, kwargs...,
    )
end

function proposal(X, y, options; weights=nothing, kwargs...)
    data = SR.Dataset(X, y; weights)
    SR.update_baseline_loss!(data, options)
    return Seeds.weighted_projection_seed(data, options; kwargs...)
end

@testset "Weighted projection and independent predictions" begin
    rng = Xoshiro(8426)
    for T in (Float32, Float64)
        X = rand(rng, T, 4, 90)
        Z = rand(rng, T, 4, 35)
        predict(A) = @. T(1.7) * cos(A[2, :] - sin(A[4, :])) + T(0.64) * exp(A[1, :])
        y = predict(X)
        weights = vec(X[3, :]) .^ 2
        weights[1] = 0
        y[1] += 100
        opts = settings()
        alternatives = SR.PopMember[]
        member, work = proposal(X, y, opts; weights, alternates=alternatives)
        @test work > 0
        @test member !== nothing
        @test length(alternatives) < opts.populations
        if member !== nothing
            observed, valid = SR.eval_tree_array(member.tree, Z, opts)
            @test valid
            @test observed ≈ predict(Z) rtol=10 * eps(T)
            @test SR.compute_complexity(member, opts) <= opts.maxsize
        end
    end
end

@testset "Weighted projection respects search controls" begin
    rng = Xoshiro(19)
    X = rand(rng, 4, 80)
    X[3, :] = X[1, :]
    y = @. (1.1 + cos(X[4, :])) * (0.75 * X[2, :])
    opts = settings(; maxsize=11)
    member, _ = proposal(X, y, opts)
    @test member !== nothing && member.loss < 1e-24
    @test proposal(X, y, opts; deadline_ns=0) == (nothing, 0.0)
    @test proposal(X, y, settings(; max_evals=1)) == (nothing, 0.0)
    ordinary, _ = proposal(X, y, settings(; costs=nothing))
    @test ordinary !== nothing && ordinary.loss < 1e-24
    restricted, _ = proposal(X, y, settings(; costs=fill(9, 4), maxsize=10))
    @test restricted === nothing
end

@testset "A small third component survives joint refitting" begin
    rng = Xoshiro(115)
    X = rand(rng, 4, 128) .+ 0.2
    y = @. 1.6 * exp(X[1, :] - X[4, :]) + 0.9 * X[3, :] +
        0.025 * cos((X[1, :] + X[3, :]) * X[4, :])
    opts = settings(; maxsize=28)
    member, _ = proposal(X, y, opts; weights=vec(X[2, :]))
    @test member !== nothing && member.loss < 1e-24
end

end
