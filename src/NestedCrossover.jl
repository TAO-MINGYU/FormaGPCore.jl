function external_effects(f,pool,ids,blocks,degree)
    base = copy(blocks)
    for i in eachindex(blocks), j in 1:i-1
        pool.leaves[i] in ids && pool.leaves[j] in ids && continue
        z = hcat([blocks[i][:,a].*blocks[j][:,b] for a in 1:degree-1 for b in 1:degree-a]...)
        push!(base,z)
    end
    return residual_basis(f,base)
end

function latent_donors(rng,pool,x,y)
    out = Gene[]
    sx,sy = binary(:multiply,x,x),binary(:multiply,y,y)
    push!(out,binary(:multiply,x,y),binary(:multiply,x,sy),binary(:multiply,sx,y))
    for op in pool.ops
        if op in (:sin,:cos,:exp)
            rate = op === :exp ? rand(rng,(-0.5,0.5)) : 0.5+2*rand(rng)
            push!(out,unary(op,affine(:scale,binary(:multiply,x,y),rate)))
            u,v = affine(:scale,x,rate),affine(:scale,y,rand(rng,(-1.0,1.0)))
            push!(out,unary(op,binary(:add,u,v)))
            push!(out,binary(:multiply,unary(op,u),y),binary(:multiply,x,unary(op,v)))
        else
            for (a,b) in ((x,y),(y,x),(sx,y),(sy,x))
                t = unary(op,affine(:phase,a,pool.shift+rand(rng)))
                push!(out,binary(:multiply,t,b))
            end
        end
    end
    return out
end

function unary_crossings(rng,pool,inner,outer)
    out = Gene[]
    for a in inner, b in outer
        t = binary(:add,a,b)
        for op in pool.ops
            if op in (:sin,:cos,:exp)
                rate = op === :exp ? rand(rng,(-0.5,0.5)) : 0.5+2.5*rand(rng)
                push!(out,unary(op,affine(:scale,t,rate)))
            elseif rand(rng) < 0.25
                push!(out,unary(op,affine(:phase,t,2pool.shift)))
            end
        end
        push!(out,binary(:multiply,a,b))
    end
    return out
end

function interaction_triple(pool,f)
    leaves = pool.leaves
    p = [power_coordinates(view(f.X,:,Int(x.value)),3) for x in leaves]
    ranked = Tuple{Float64,Vector{Gene}}[]
    for i in eachindex(leaves), j in 1:i-1, k in 1:j-1
        terms = hcat([p[i][:,a].*p[j][:,b].*p[k][:,c] for a in 1:3 for b in 1:3 for c in 1:3]...)
        terms .-= f.Q*(f.Q'*terms)
        s = maximum(projected_gains(terms,f;skip=size(f.Q,2)))
        push!(ranked,(s,leaves[[k,j,i]]))
    end
    return last(argmax(first,ranked))
end

function extend_links(rng,pool,latent,ids,singles,donors)
    leads = Offspring[]
    for x in ids
        other = filter(!=(x),ids)
        inner = latent_donors(rng,pool,other...)
        outer = filter(t -> contains_input(t,x),singles)
        for t in donors
            t.nodes <= 16 || continue
            if all(z -> !contains_input(t,z) || z in other,pool.leaves)
                push!(inner,t)
            elseif all(z -> z == x || !contains_input(t,z),pool.leaves)
                push!(outer,t)
            end
        end
        for op in pool.ops
            op in (:sin,:cos) || continue
            push!(outer,unary(op,affine(:phase,affine(:scale,x,0.4+2rand(rng)),2rand(rng)-1)))
        end
        family = unary_crossings(rng,pool,inner,outer)
        design = branch_design(latent,family)
        gains = projected_gains(latent,design,latent)
        picks = Offspring[]
        for j in partialsortperm(gains,1:min(64,length(gains));rev=true)
            gains[j]>0 || break
            trial = evaluate_child(latent,Gene[family[j]])
            trial === nothing || push!(picks,improve_block(latent,trial,5))
        end
        sort!(picks;by=v->v.loss)
        for i in 1:min(10,length(picks))
            push!(leads,improve_block(latent,picks[i],24))
        end
    end
    isempty(leads) && return nothing
    return only(inherit_child(argmin(v -> v.loss,leads)))
end

function prune_links(f,child)
    genes = inherit_child(child)
    for j in length(genes):-1:1
        length(genes)==1 && break
        rest = copy(genes)
        popat!(rest,j)
        trial = evaluate_child(f,rest)
        trial === nothing && continue
        if trial.loss < max(1e-19,1.001*child.loss)
            child = trial
            genes = rest
        end
    end
    return child
end

function nested_branches(rng,pool,donors)
    f = pool.sample
    d = length(pool.leaves)
    singles,pairs = first(interaction_groups(rng,pool,2,donors))
    degree = min(12,length(f.y) ÷ (4d))
    blocks = [power_coordinates(view(f.X,:,Int(x.value)),degree) for x in pool.leaves]
    sub = residual_basis(f,blocks)
    order = min(8,1+floor(Int,sqrt(2*length(f.y)/(d*(d-1)))))
    latent = interaction_subspace(f,pool.leaves,order)
    mean(abs2,latent.target) > 1e-20 || return nothing
    ids = interaction_triple(pool,latent)
    focus = external_effects(f,pool,ids,blocks,order)
    t = extend_links(rng,pool,focus,ids,singles,donors)
    t === nothing && return nothing
    genes = Gene[t]
    design = branch_design(sub,pairs)
    for _ in 1:min(d,branch_capacity(length(f.y),pool.maxsize))
        bg = conditional_sample(sub,genes;tangent=true)
        bg === nothing && break
        room = pool.maxsize - sum(g -> g.nodes+3,genes)
        room >= 4 || break
        trial = group_winner(sub,bg,pairs,design,20,room)
        trial === nothing && break
        trial.loss < 0.75 * mean(abs2,bg.target) || break
        push!(genes,only(inherit_child(trial)))
        child = evaluate_child(sub,genes)
        child === nothing && return nothing
        genes = inherit_child(improve_block(sub,child,24))
    end
    restore_marginals!(pool,genes,[singles],blocks)
    child = evaluate_child(f,genes)
    child === nothing && return nothing
    fit = improve_block(f,child,36)
    limit = branch_capacity(length(f.y),pool.maxsize)
    best = evolve_components(pool,f,[singles,pairs],inherit_child(fit),limit,singles;cycles=2)
    return prune_links(f,improve_block(f,something(best,fit),48))
end

function nested_crossover(ctx,dataset,options,rng)
    n,d = size(ctx.X)
    ids = d <= 8 ? collect(1:d) : Int[t.value for t in ctx.pool.leaves[1:min(end,8)]]
    length(ids) >= 3 || return nothing,0.0
    f = fitness_sample(ctx.X,(ctx.target .- ctx.center) ./ ctx.scale,ids;degree=0)
    pool = mating_pool(f,ids,ctx.pool.ops,terminal.(ids),ctx.pool.maxsize)
    donors = diverse_donors(ctx.population,ctx.ops,ctx.coordinates)
    child = nested_branches(rng,pool,donors)
    tree = child === nothing ? nothing :
        materialize(merge(ctx,(;pool)),child,dataset,options;prune=true)
    if tree !== nothing && child.loss < ctx.branches.loss
        ctx.branches.genes = inherit_child(child)
        ctx.branches.loss = child.loss
        ctx.branches.row_scale = nothing
    end
    return tree,(1+f.calls[])*n/ctx.nrows
end
