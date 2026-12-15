function component_factors(rng,pool,x)
    base = Gene[x]
    nested = Gene[]
    square = binary(:multiply,x,x)
    for op in pool.ops
        if op in (:sin,:cos)
            z = affine(:scale,x,0.6+2.8rand(rng))
            push!(base,unary(op,z),unary(op,affine(:phase,z,0.0)))
        elseif op === :exp
            for rate in (-1.0,1.0)
                push!(base,unary(op,affine(:scale,x,rate)))
            end
        else
            for t in (x,square)
                push!(base,unary(op,affine(:phase,t,pool.shift+rand(rng))))
            end
        end
    end
    for a in base, op in pool.ops
        op in (:sin,:cos) || continue
        a === x && continue
        a.op in (:sin,:cos) && a.a.op === :phase && continue
        push!(nested,unary(op,affine(:scale,a,0.5+3rand(rng))))
    end
    return base,nested
end

function component_groups(rng,pool,donors)
    leaves = pool.leaves
    atoms = [component_factors(rng,pool,x) for x in leaves]
    singles = reduce(vcat,first.(atoms))
    append!(singles,[binary(:multiply,x,x) for x in leaves])
    nested = reduce(vcat,last.(atoms))
    pairs = copy(donors)
    mixed = Gene[]
    expand = rand(rng,Bool)
    for i in eachindex(leaves), j in 1:i-1
        x,y = leaves[i],leaves[j]
        for a in atoms[i][1], b in atoms[j][1]
            push!(pairs,binary(:multiply,a,b))
        end
        for op in pool.ops
            op in (:sin,:cos) || continue
            rate = 0.6+2rand(rng)
            xy = unary(op,affine(:scale,binary(:multiply,x,y),rate))
            push!(pairs,xy)
            for k in eachindex(leaves)
                k in (i,j) && continue
                for a in atoms[k][1]
                    push!(mixed,binary(:multiply,xy,a))
                end
            end
            for sign in (-1.0,1.0)
                u = affine(:scale,x,rate)
                v = affine(:scale,y,sign*(0.6+2rand(rng)))
                ridge = unary(op,binary(:add,u,v))
                push!(pairs,ridge)
                for k in eachindex(leaves)
                    k in (i,j) && continue
                    for a in atoms[k][1]
                        push!(mixed,binary(:multiply,ridge,a))
                    end
                    if expand
                        for a in atoms[k][2]
                            push!(mixed,binary(:multiply,ridge,a))
                        end
                    end
                end
            end
        end
        if :exp in pool.ops
            for sign in (-1.0,1.0)
                axis = binary(:add,x,affine(:scale,y,sign))
                square = binary(:multiply,axis,axis)
                term = unary(:exp,affine(:scale,square,-exp(-1.5+1.6rand(rng))))
                push!(pairs,term)
                for z in leaves
                    push!(mixed,binary(:multiply,term,z))
                end
            end
        end
    end
    return singles,pairs,mixed,nested
end

function component_neighbors(term,factors,leaves)
    options = Gene[term]
    if term.op === :multiply
        push!(options,term.a,term.b)
        for (a,b) in ((term.a,term.b),(term.b,term.a))
            for atom in factors
                any(x -> contains_input(a,x) && contains_input(atom,x),leaves) || continue
                push!(options,binary(:multiply,atom,b))
            end
        end
    elseif term.op in (:sin,:cos,:exp)
        for atom in factors
            push!(options,binary(:multiply,term,atom))
        end
    end
    return options
end

function evolve_components(pool,f,groups,initial,limit,factors;cycles=1)
    designs = [branch_design(f,g) for g in groups]
    genes = copy(initial)
    best = isempty(genes) ? nothing : evaluate_child(f,genes)
    for _ in 1:cycles
        for j in 1:limit
            replace = j <= length(genes)
            background = copy(genes)
            replace && popat!(background,j)
            room = pool.maxsize - 1 - sum(t -> t.nodes+3,background;init=0)
            room >= 4 || break
            sub = conditional_sample(f,background;tangent=true)
            sub === nothing && break
            term = if replace
                variants = component_neighbors(genes[j],factors,pool.leaves)
                select_branch(f,sub,vcat(groups,[variants]),vcat(designs,[branch_design(f,variants)]),room,8)
            else
                select_branch(f,sub,groups,designs,room,8)
            end
            if term === nothing
                replace || break
                continue
            end
            insert!(background,j,term)
            trial = evaluate_child(f,background)
            if trial === nothing
                replace || break
                continue
            end
            child = improve_block(f,trial,12)
            if best === nothing || child.loss < best.loss * (replace ? 1.0 : 0.78)
                best = child
                genes = inherit_child(child)
                child.loss < 1e-22 && return best
            elseif !replace
                break
            end
        end
    end
    return best
end

function restore_marginals!(pool,genes,parts,blocks)
    f = pool.sample
    room = pool.maxsize - 1 - sum(t -> t.nodes+3,genes;init=0)
    picks = Tuple{Float64,Gene}[]
    base = conditional_sample(f,genes;tangent=true)
    base === nothing && return genes
    for (i,x) in enumerate(pool.leaves)
        localfit = residual_basis(base,[blocks[j] for j in eachindex(blocks) if i != j])
        gain = mean(abs2,localfit.target)
        gain > 1e-22 || continue
        groups = [filter(t->contains_input(t,x),g) for g in parts]
        t = select_branch(localfit,localfit,groups,[branch_design(localfit,g) for g in groups],room,8)
        t === nothing && continue
        trial = evaluate_child(localfit,[t])
        trial === nothing && continue
        trial.loss < 0.96gain && push!(picks,(gain-trial.loss,t))
    end
    for (_,t) in sort(picks;by=first,rev=true)
        room >= t.nodes+3 || continue
        push!(genes,t)
        room -= t.nodes+3
    end
    return genes
end

function combine_components(pool,best,singles,nested,factors)
    f = pool.sample
    genes = inherit_child(best)
    D = branch_design(f,genes)
    R = D' * D
    for i in eachindex(genes), j in 1:i-1
        R[i,j]^2 > 0.4 * R[i,i] * R[j,j] || continue
        block = copy(genes)
        deleteat!(block,[j,i])
        sub = conditional_sample(f,block;tangent=true)
        sub === nothing && continue
        family = Gene[]
        for t in (genes[i],genes[j])
            append!(family,component_neighbors(t,factors,pool.leaves))
        end
        room = pool.maxsize - 1 - sum(t -> t.nodes+3,block;init=0)
        winners = [family,singles,nested]
        lead = select_branch(f,sub,winners,[branch_design(f,t) for t in winners],room,12)
        lead === nothing && continue
        push!(block,lead)
        trial = evaluate_child(f,block)
        trial === nothing && continue
        trial = improve_block(f,trial,24)
        if trial.loss < 1.25 * best.loss
            return inherit_child(trial)
        end
    end
    return genes
end

function component_branches(rng,pool,donors)
    f = pool.sample
    d = length(pool.leaves)
    singles,pairs,mixed,nested = component_groups(rng,pool,donors)
    degree = min(14,length(f.y) ÷ (4d))
    blocks = [power_coordinates(view(f.X,:,Int(x.value)),degree) for x in pool.leaves]
    sub = residual_basis(f,blocks)
    mean(abs2,sub.target) > 1e-22 || return nothing
    factors = vcat(singles,nested)
    core = evolve_components(pool,sub,[pairs,mixed],Gene[],d,factors;cycles=2)
    core === nothing && return nothing
    genes = restore_marginals!(pool,inherit_child(core),[singles,nested],blocks)
    trial = evaluate_child(f,genes)
    trial === nothing && return nothing
    fit = improve_block(f,trial,24)
    fit.loss < 1e-22 && return fit
    limit = branch_capacity(length(f.y),pool.maxsize)
    best = evolve_components(pool,f,[singles,pairs,mixed,nested],inherit_child(fit),limit,factors)
    best === nothing && return fit
    best.loss < 1e-22 && return best
    extra = evolve_components(pool,f,[singles,pairs,nested],inherit_child(best),limit,factors)
    child = improve_block(f,something(extra,best),48)
    1e-21 < child.loss < 1e-4 || return child
    genes = combine_components(pool,child,singles,nested,factors)
    solution = evolve_components(pool,f,[singles,pairs,nested],genes,limit,factors)
    solution === nothing && return child
    polished = improve_block(f,solution,36)
    return polished.loss < child.loss ? polished : child
end

function component_crossover(ctx,dataset,options,rng)
    n,d = size(ctx.X)
    ids = d <= 8 ? collect(1:d) : Int[t.value for t in ctx.pool.leaves[1:min(end,8)]]
    length(ids) >= 2 || return nothing,0.0
    m = min(n,384)
    y = (ctx.target[1:m] .- ctx.center) ./ ctx.scale
    f = fitness_sample(ctx.X[1:m,:],y,ids;degree=0)
    donors = diverse_donors(ctx.population,ctx.ops,ctx.coordinates)
    pool = mating_pool(f,ids,ctx.pool.ops,terminal.(ids),ctx.pool.maxsize)
    child = component_branches(rng,pool,donors)
    work = (1+f.calls[])*m
    if child !== nothing && m < n
        full = fitness_sample(ctx.X,(ctx.target .- ctx.center) ./ ctx.scale,ids;degree=0)
        child = evaluate_child(full,inherit_child(child))
        child === nothing || (child = improve_block(full,child,12))
        work += (1+full.calls[])*n
        pool = mating_pool(full,ids,ctx.pool.ops,terminal.(ids),ctx.pool.maxsize)
    end
    tree = child === nothing ? nothing :
        materialize(merge(ctx,(;pool)),child,dataset,options;prune=true)
    if tree !== nothing && child.loss < ctx.branches.loss
        ctx.branches.genes = inherit_child(child)
        ctx.branches.loss = child.loss
        ctx.branches.row_scale = nothing
    end
    return tree,(work+2n)/ctx.nrows
end
