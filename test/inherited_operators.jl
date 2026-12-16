module InheritedOperatorsTests

using FormaGPCore, Random, Test

const SR = FormaGPCore.SymbolicRegression
const V = SR.SemanticVariationModule

@testset "Donor subtrees preserve subtraction and square" begin
    opts = SR.Options(; binary_operators=(*, /, -, +), unary_operators=(SR.square, sin))
    ops = V.operator_indices(opts)
    node = V.constructorof(opts.node_type)
    X = randn(Xoshiro(48), 2, 56)
    x, y = node(Float64; feature=1), node(Float64; feature=2)
    c = node(; val=0.74)
    for (a, b) in ((x,y),(x,c),(c,y))
        t = node(; op=ops.square, l=node(; op=ops.subtract, l=a, r=b))
        values, valid = SR.eval_tree_array(t, X, opts)
        @test valid
        term = V.encode_subtree(t, ops)
        @test term !== nothing
        if term !== nothing
            p = Float64[]
            V.parameters!(p, term)
            @test V.phenotype(permutedims(X), term, p, 0) ≈ values
            child = V.decode_subtree(term, ops, node, Float64)
            @test first(SR.eval_tree_array(child, X, opts)) ≈ values
        end
    end
end

end
