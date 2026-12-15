function nonlinear_factors(rng,pool,x)
    factors = Gene[x,binary(:multiply,x,x)]
    for op in pool.ops
        push!(factors,branch_atom(rng,pool,op,x))
        op === :exp && push!(factors,unary(op,affine(:scale,x,-last(factors).a.value)))
        for sign in (-1.0,1.0)
            translated = affine(:phase,x,sign * pool.shift * (0.25+rand(rng)))
            power = binary(:multiply,translated,translated)
            argument = if op in (:inv,:sqrt,:log)
                affine(:phase,power,pool.shift^2)
            else
                affine(:scale,power,op === :exp ? -1.0 : 1.0)
            end
            push!(factors,unary(op,argument))
        end
    end
    return factors
end

function projection_genes(rng,pool)
    leaves = pool.leaves
    factors = [nonlinear_factors(rng,pool,x) for x in leaves]
    out = reduce(vcat,factors)
    for i in eachindex(leaves), j in 1:i-1
        x,y = leaves[i],leaves[j]
        for sign in (-1.0,1.0)
            u = affine(:scale,x,0.75+1.5*rand(rng))
            v = affine(:scale,y,sign*(0.75+1.5*rand(rng)))
            axis = binary(:add,u,v)
            for op in pool.ops
                bias = op in (:log,:sqrt,:inv) ? (abs(u.value)+abs(v.value))*pool.shift + 1.0 : 0.0
                t = unary(op,op === :exp ? axis : affine(:phase,axis,bias))
                push!(out,t)
                for k in (i,j), p in factors[k]
                    push!(out,binary(:multiply,t,p))
                end
            end
        end
    end
    filter!(t -> t.nodes + 3 <= pool.maxsize,out)
    return out
end

function residual_basis(f,blocks)
    D = hcat(f.Q,blocks...)
    fit = qr(D,ColumnNorm())
    Q = Matrix(fit.Q)[:,1:rank(fit.R)]
    return FitnessSample(f.X,f.y,f.basis,f.design,Q,f.y-Q*(Q'*f.y),f.calls,f.row_scale)
end

function contains_input(t,x)
    t.op === :variable && return t === x
    return contains_input(t.a,x) || (t.b !== nothing && contains_input(t.b,x))
end

function partial_branches(rng,pool)
    f = pool.sample
    d = length(pool.leaves)
    degree = min(8,length(f.y) ÷ (4*d))
    blocks = [scale_rows!(hcat([f.X[:,Int(x.value)].^p for p in 1:degree]...),f) for x in pool.leaves]
    sub = residual_basis(f,blocks)
    mean(abs2,sub.target) > 1e-24 || return nothing
    candidates = projection_genes(rng,pool)
    D = branch_design(sub,candidates)
    lead = branch_tournament(sub,candidates,D,sub,0.0)
    lead === nothing && return nothing
    if rand(rng) < 0.35
        others = [blocks[j] for j in eachindex(blocks) if !contains_input(lead,pool.leaves[j])]
        sub = isempty(others) ? f : residual_basis(f,others)
    end
    term = lead.op === :multiply ? lead.a : lead
    variants = Gene[lead,term]
    for x in pool.leaves, multiplier in nonlinear_factors(rng,pool,x)
        z = binary(:multiply,term,multiplier)
        z.nodes+3<=pool.maxsize && push!(variants,z)
    end
    tuned = branch_tournament(sub,variants,branch_design(sub,variants),sub,0.0)
    tuned === nothing || (lead = tuned)
    genes = Gene[lead]
    main = conditional_sample(f,genes)
    main === nothing && return nothing
    for (i,x) in enumerate(pool.leaves)
        fit = residual_basis(main,[blocks[j] for j in eachindex(blocks) if i != j])
        mean(abs2,fit.target) < 1e-21 && continue
        terms = Gene[x,binary(:multiply,x,x)]
        for op in pool.ops
            push!(terms,branch_atom(rng,pool,op,x))
            op === :exp && push!(terms,unary(op,affine(:scale,x,-last(terms).a.value)))
        end
        t = branch_tournament(fit,terms,branch_design(fit,terms),fit,0.0)
        t === nothing || push!(genes,t)
    end
    trial = evaluate_child(f,genes)
    return trial === nothing ? nothing : improve_block(f,trial,25)
end
