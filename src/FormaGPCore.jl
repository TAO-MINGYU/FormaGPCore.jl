module FormaGPCore

using Reexport

include("SymbolicRegression.jl")
@reexport using .SymbolicRegression

export SymbolicRegression

end
