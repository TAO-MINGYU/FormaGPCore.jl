using FormaGPCore
using Test
import MLJModelInterface as MMI

@testset "MLJ identifies the installed FormaGPCore models" begin
    package = Base.PkgId(FormaGPCore)
    models = FormaGPCore.SymbolicRegression.MLJInterfaceModule
    for model in (SRRegressor, MultitargetSRRegressor, models.SRTestRegressor, models.MultitargetSRTestRegressor)
        @test MMI.package_name(model) == package.name
        @test MMI.package_uuid(model) == string(package.uuid)
        @test MMI.package_url(model) == "https://github.com/TAO-MINGYU/FormaGPCore.jl"
        path = split(MMI.load_path(model), '.')
        @test first(path) == package.name
        @test foldl(getproperty, Symbol.(path[2:end]); init=FormaGPCore) === model
    end
end
