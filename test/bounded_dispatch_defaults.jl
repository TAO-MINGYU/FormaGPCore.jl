module BoundedDispatchDefaultTests

using FormaGPCore, Test
const SR = FormaGPCore.SymbolicRegression

@testset "Short wall-time budgets reduce implicit dispatch length" begin
    default_cycles = SR.Options().ncycles_per_iteration
    @test SR.Options(;timeout_in_seconds=20,populations=30).ncycles_per_iteration == 80
    @test SR.Options(;timeout_in_seconds=20,populations=60).ncycles_per_iteration == 40
    @test SR.Options(;timeout_in_seconds=0.01,populations=30).ncycles_per_iteration == 24
    @test SR.Options(;timeout_in_seconds=3600).ncycles_per_iteration == default_cycles
    @test SR.Options(;timeout_in_seconds=Inf).ncycles_per_iteration == default_cycles
    @test SR.Options(;timeout_in_seconds=20,ncycles_per_iteration=550).ncycles_per_iteration == 550
end

@testset "An exhausted initialization deadline leaves no auxiliary proposal work" begin
    options = SR.Options(;binary_operators=(+,*,/),unary_operators=(sin,),timeout_in_seconds=20)
    x = reshape(collect(range(-0.8,0.8;length=128)),1,128)
    data = SR.Dataset(x,sin.(vec(x)))
    SR.update_baseline_loss!(data,options)
    @test SR.PopulationSeedingModule.short_term_projection_seed(
        data,options; deadline_ns=0
    ) == (nothing,0.0)
end

@testset "Timed large expressions exchange populations sooner" begin
    ordinary=SR.Options(;timeout_in_seconds=900)
    large=SR.Options(;timeout_in_seconds=900,maxsize=100)
    brief=SR.Options(;timeout_in_seconds=10,populations=20,maxsize=128)
    @test brief.ncycles_per_iteration == SR.Options(;timeout_in_seconds=10,populations=20).ncycles_per_iteration
    @test 24 <= large.ncycles_per_iteration < ordinary.ncycles_per_iteration
    @test SR.Options(;timeout_in_seconds=900,maxsize=100,ncycles_per_iteration=275).ncycles_per_iteration == 275
    @test SR.Options(;maxsize=100).ncycles_per_iteration == SR.Options().ncycles_per_iteration
end

end
