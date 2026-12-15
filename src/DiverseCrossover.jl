function branch_factors(rng,pool,x)
    square = binary(:multiply,x,x)
    terms = Gene[x,square]
    for op in pool.ops
        if op in (:sin,:cos)
            z = affine(:scale,x,0.4+2.0*rand(rng))
            push!(terms,unary(op,rand(rng,Bool) ? z : affine(:phase,z,0.0)))
        elseif op in (:inv,:sqrt,:log)
            push!(terms,unary(op,affine(:phase,x,pool.shift+rand(rng))))
            op === :inv && push!(terms,unary(:inv,affine(:phase,square,1.0+rand(rng))))
        elseif op === :exp
            for p in (-1.0,1.0)
                push!(terms,unary(:exp,affine(:scale,x,p)))
            end
        end
    end
    return terms
end

function wave_crosses(rng,pool,x,y)
    out = Gene[]
    for op in (:sin,:cos)
        op in pool.ops || continue
        for rate in (0.5+2.5*rand(rng),3.0+4.0*rand(rng),7.0+5.0*rand(rng))
            for (a,b) in ((x,y),(y,x))
                u = affine(:scale,a,rate)
                v = affine(:scale,b,rand(rng,(-1.0,1.0)))
                push!(out,unary(op,affine(:phase,binary(:add,u,v),0.0)))
            end
            t = binary(:multiply,affine(:phase,x,0.0),affine(:phase,y,0.0))
            push!(out,unary(op,affine(:scale,t,rate)))
        end
    end
    return out
end

function interaction_groups(rng,pool,arity,donors)
    leaves = pool.leaves
    atoms = [branch_factors(rng,pool,x) for x in leaves]
    singles = reduce(vcat,atoms)
    joint = Gene[]
    products = Gene[]
    pairs = Dict{Tuple{Int,Int},Vector{Gene}}()
    for i in eachindex(leaves), j in 1:i-1
        mix = wave_crosses(rng,pool,leaves[i],leaves[j])
        for a in atoms[i], b in atoms[j]
            push!(mix,binary(:multiply,a,b))
        end
        pairs[(i,j)] = mix
        append!(joint,mix)
    end
    append!(joint,donors)
    if arity == 3
        for ((i,j),group) in pairs, k in eachindex(leaves)
            k in (i,j) && continue
            for a in group
                a.op === :multiply && k>j && continue
                for b in atoms[k]
                    push!(products,binary(:multiply,a,b))
                end
            end
        end
    elseif arity == 4
        for ((i,j),group) in pairs, ((k,l),group2) in pairs
            i>k && !(j in (k,l)) || continue
            for a in group, b in group2
                a.op === :multiply && b.op === :multiply && k>j && continue
                push!(products,binary(:multiply,a,b))
            end
        end
    end
    return [singles,joint],products
end

function linked_terms(pool,genes,atoms)
    items = Gene[]
    for t in genes
        factors = product_factors!(Gene[],t)
        parts = Gene[t]
        for i in eachindex(factors)
            others = [factors[j] for j in eachindex(factors) if j != i]
            isempty(others) && continue
            push!(parts,reduce((a,b)->binary(:multiply,a,b),others))
        end
        for a in parts
            for op in pool.ops
                z = op in (:sin,:cos,:exp) ? affine(:scale,a,1.5) : affine(:phase,a,1.5)
                push!(items,unary(op,z))
            end
        end
        t.op in (:sin,:cos,:exp) || continue
        z = t.a
        while z.op in (:phase,:scale)
            z = z.a
        end
        for a in atoms
            push!(items,binary(:multiply,z,a))
        end
    end
    return items
end

branch_merit(v,penalty) = v.loss * penalty^only(v.genes).nodes

function group_winner(f,main,group,design,n,room)
    isempty(group) && return nothing
    gain = projected_gains(f,design,main)
    for j in eachindex(group)
        g = group[j]
        gain[j] = g.nodes+3<=room ? gain[j]/(1.0+0.0005*g.nodes) : -Inf
    end
    finalists = Offspring[]
    for j in partialsortperm(gain,1:min(n,length(gain));rev=true)
        gain[j] > 0 || break
        v = evaluate_child(main,[group[j]])
        v === nothing && continue
        push!(finalists,improve_block(main,v,3))
    end
    sort!(finalists;by=v->branch_merit(v,1.01))
    best = nothing
    for i in 1:min(length(finalists),5)
        v = improve_block(main,finalists[i],14)
        if best === nothing || branch_merit(v,1.01) < branch_merit(best,1.01)
            best = v
            best.loss < 1e-22 && break
        end
    end
    return best
end

function select_branch(f,sub,sets,D,room,k)
    best = nothing
    for i in eachindex(sets)
        candidate = group_winner(f,sub,sets[i],D[i],k,room)
        candidate === nothing && continue
        if best === nothing || branch_merit(candidate,1.025) < branch_merit(best,1.025)
            best = candidate
            best.loss < 1e-22 && break
        end
    end
    return best === nothing ? nothing : only(inherit_child(best))
end

function interaction_subspace(f,leaves,order)
    B = [power_coordinates(view(f.X,:,Int(x.value)),8) for x in leaves]
    blocks = copy(B)
    for i in eachindex(leaves), j in 1:i-1
        push!(blocks,hcat([B[i][:,a].*B[j][:,b] for a in 1:order-1 for b in 1:order-a]...))
    end
    return residual_basis(f,blocks)
end

function diverse_donors(population,ops,coordinates)
    terms = Gene[]
    population === nothing && return terms
    shapes = Set{UInt}()
    for member in sort(population.members;by=m -> m.loss)
        branches = branch_donors!(Gene[],get_tree(member.tree),ops,coordinates)
        for t in branches
            key = branch_shape(t)
            key in shapes && continue
            push!(shapes,key)
            push!(terms,t)
            length(terms) == 16 && return terms
        end
    end
    return terms
end

function interaction_start(pool,groups,products,arity,focal)
    f = pool.sample
    others = arity == 3 ? filter(!=(focal),pool.leaves) : pool.leaves
    sub = interaction_subspace(f,others,arity == 3 ? 7 : 5)
    terms = arity == 3 ? filter(t -> contains_input(t,focal),products) : products
    trial = group_winner(sub,sub,terms,branch_design(sub,terms),20,pool.maxsize)
    trial === nothing && return nothing
    genes = inherit_child(trial)
    background = [power_coordinates(view(f.X,:,Int(x.value)),7)
        for x in pool.leaves if arity == 4 || !contains_input(first(genes),x)]
    reduced = isempty(background) ? f : residual_basis(f,background)
    conditional = conditional_sample(reduced,genes;tangent=true)
    conditional === nothing && return genes
    choices = [groups[2],linked_terms(pool,genes,groups[1])]
    matrices = [branch_design(reduced,g) for g in choices]
    room = pool.maxsize-genes[1].nodes-3
    other = select_branch(reduced,conditional,choices,matrices,room,12)
    other === nothing && return genes
    model = evaluate_child(reduced,[genes[1],other])
    return model === nothing ? genes : inherit_child(improve_block(reduced,model,35))
end

function diverse_branches(rng,pool,arity,donors)
    f = pool.sample
    groups,products = interaction_groups(rng,pool,arity,donors)
    D = [branch_design(f,group) for group in groups]
    best = nothing
    visits = arity == 3 ? randperm(rng,length(pool.leaves))[1:2] : [1]
    for index in visits
        genes = arity == 2 ? Gene[] :
            interaction_start(pool,groups,products,arity,pool.leaves[index])
        genes === nothing && continue
        for turn in length(genes)+1:min(6,branch_capacity(length(f.y),pool.maxsize))
            sub = conditional_sample(f,genes;tangent=true)
            sub === nothing && break
            room = pool.maxsize-sum(t->t.nodes+3,genes;init=0)
            room >= 4 || break
            if turn == 3 && arity >= 3
                choices,matrices = groups[1:1],D[1:1]
            else
                reuse = linked_terms(pool,genes,groups[1])
                choices = vcat(groups,[reuse])
                matrices = vcat(D,[branch_design(f,reuse)])
            end
            lead = select_branch(f,sub,choices,matrices,room,12)
            lead === nothing && break
            child = evaluate_child(f,vcat(genes,lead))
            child === nothing && break
            child = improve_block(f,child,32)
            if best === nothing || child.loss < best.loss
                best = child
                best.loss < 1e-22 && return best
            end
            turn >= 3 && child.loss > 0.05 && break
            genes = inherit_child(child)
        end
    end
    return best
end

function diverse_crossover(ctx,dataset,options,rng)
    n,d = size(ctx.X)
    ids = if d <= 4
        collect(1:d)
    else
        selected = ctx.pool.leaves
        pick = randperm(rng,length(selected))[1:min(4,length(selected))]
        Int[selected[i].value for i in pick]
    end
    m = min(176,n)
    y = (ctx.target[1:m] .- ctx.center) ./ ctx.scale
    f = fitness_sample(ctx.X[1:m,:],y,ids;degree=0)
    pool = mating_pool(f,ids,ctx.pool.ops,terminal.(ids),ctx.pool.maxsize)
    donors = diverse_donors(ctx.population,ctx.ops,ctx.coordinates)
    child = diverse_branches(rng,pool,min(length(ids),ctx.arity),donors)
    tree = child === nothing ? nothing :
        materialize(merge(ctx,(;pool)),child,dataset,options;prune=true)
    return tree,((1+f.calls[])*m+2*(n-m))/ctx.nrows
end
