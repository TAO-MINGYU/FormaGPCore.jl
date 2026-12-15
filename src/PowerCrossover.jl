function lock_powers(t,values)::Gene
    (t.a === nothing || t.op === :fixed_power) && return t
    a = lock_powers(t.a,values)
    t.b === nothing || return binary(t.op,a,lock_powers(t.b,values))
    if t.op === :power
        p = t.value
        i = searchsortedfirst(values,p)
        lo = values[max(i-1,1)]
        hi = values[min(i,length(values))]
        p = p-lo < hi-p ? lo : hi
        return Gene(:fixed_power,a,nothing,p,a.nparams,a.nodes+2)
    end
    return t.op in (:phase,:scale,:offset) ? affine(t.op,a,t.value) : unary(t.op,a)
end

function signed_powers!(terms,x,values)
    domain = values === nothing ? (-3,-2,2,3,4) : filter(isinteger,values)
    isempty(domain) && return terms
    stride = cld(length(domain),16)
    for i in 1:stride:length(domain)
        p = domain[i]
        p in (0,1) && continue
        a = affine(:phase,x,0.0)
        push!(terms,Gene(:fixed_power,a,nothing,p,a.nparams,a.nodes+2))
    end
    return terms
end

function power_factors(rng,pool,values)
    singles = Gene[]
    pairs = Gene[]
    terms = Gene[]
    for x in pool.leaves
        low = minimum(view(pool.sample.X,:,Int(x.value)))
        low < 0 && signed_powers!(terms,x,values)
        u = affine(:phase,x,max(0.0,-low)+rand(rng))
        bases = [u]
        if :sin in pool.ops || :cos in pool.ops
            op = :sin in pool.ops ? :sin : :cos
            push!(bases,affine(:phase,unary(op,affine(:phase,x,rand(rng))),1.5))
        end
        for a in bases, p in (rand(rng,(-2.5,-1.25)),rand(rng,(1.5,3.0)))
            t = affine(:power,a,p)
            push!(singles,t)
            :inv in pool.ops && push!(singles,unary(:inv,affine(:phase,t,1.5)))
        end
        for y in pool.leaves
            x === y && continue
            mix = Gene[binary(:add,u,affine(:scale,y,0.7)),
                binary(:add,u,binary(:multiply,y,y)),binary(:multiply,u,y)]
            :inv in pool.ops && push!(mix,binary(:multiply,u,unary(:inv,affine(:phase,y,0.5))))
            for a in mix, p in (-2.0,2.0)
                t = affine(:power,a,p)
                push!(pairs,t)
                :inv in pool.ops && push!(pairs,unary(:inv,affine(:phase,t,1.5)))
            end
        end
        push!(terms,x,binary(:multiply,x,x))
        for op in pool.ops
            push!(terms,branch_atom(rng,pool,op,x))
            op === :exp && push!(terms,unary(op,affine(:scale,x,-terms[end].a.value)))
        end
        for p in (-2.0,2.0)
            push!(terms,affine(:power,x,p))
        end
    end
    n = length(terms)+length(singles)
    append!(terms,singles)
    append!(terms,pairs)
    m = length(terms)
    allf = vcat(singles,pairs)
    for i in 1:length(singles), j in i+1:length(allf)
        a,b = allf[i],allf[j]
        any(x -> contains_input(a,x) && contains_input(b,x),pool.leaves) && continue
        push!(terms,binary(:multiply,a,b))
    end
    independent = length(terms)
    if length(pool.leaves) >= 3
        for i in eachindex(pairs), j in 1:i-1
            a,b = pairs[i],pairs[j]
            count(x -> contains_input(a,x) && contains_input(b,x),pool.leaves) == 1 || continue
            push!(terms,binary(:multiply,a,b))
        end
    end
    return terms,(n,m,independent)
end

function power_top(terms,D,sub,k)
    gain = projected_gains(D,sub)
    for i in eachindex(gain)
        gain[i] /= 1+0.0002*terms[i].nodes
    end
    return partialsortperm(gain,1:min(k,length(gain));rev=true)
end

function power_groups(limits,total,donors=0)
    n,m,r = limits .+ donors
    return (1:n,n+1:m,m+1:min(r,total),r+1:total)
end

function power_tournament(terms,D,sub,groups,k,penalty)
    best = nothing
    merit = Inf
    for idx in groups
        isempty(idx) && continue
        candidates = view(terms,idx)
        for i in power_top(candidates,view(D,:,idx),sub,k)
            t = candidates[i]
            child = evaluate_child(sub,[t])
            child === nothing && continue
            trial = improve_block(sub,child,28)
            score = trial.loss * penalty^t.nodes
            if score < merit
                merit,best = score,trial
            end
            merit < 1e-20 && break
        end
        merit < 1e-18 && break
    end
    return best === nothing ? nothing : only(inherit_child(best))
end

function refine_powers(f,genes,values;steps=28)
    child = evaluate_child(f,genes)
    child === nothing && return nothing
    child = improve_block(f,child,steps)
    values === nothing && return child
    return constrain_powers(f,inherit_child(child),values,steps)
end

function constrain_powers(f,genes,values,steps)
    locked = [lock_powers(t,values) for t in genes]
    legal = evaluate_child(f,locked)
    legal === nothing && return nothing
    return improve_block(f,legal,steps)
end

function power_coordinates(x,degree)
    amplitude = maximum(abs,x)
    u = iszero(amplitude) ? x : x ./ amplitude
    return hcat([u.^p for p in 1:degree]...)
end

power_merit(child) = child.loss*1.1^sum(g -> g.nodes,child.genes)

function single_power_pair(f,terms,values,pool)
    x = only(pool.leaves)
    terms = copy(terms)
    square = binary(:multiply,x,x)
    for exponent in (-1.0,1.5)
        push!(terms,affine(:power,affine(:phase,square,1.0),exponent))
    end
    for op in pool.ops
        op in (:sin,:cos) || continue
        arg = affine(:phase,affine(:scale,x,1.0),0.0)
        push!(terms,unary(op,arg))
    end
    unique!(terms)
    room = pool.maxsize
    best = nothing
    for i in eachindex(terms)
        terms[i].op in (:power,:fixed_power) || continue
        pairs = Offspring[]
        for j in eachindex(terms)
            i == j && continue
            terms[i].nodes+terms[j].nodes+6 <= room || continue
            trial = evaluate_child(f,Gene[terms[i],terms[j]])
            trial === nothing || push!(pairs,trial)
        end
        sort!(pairs;by=power_merit)
        for trial in Iterators.take(pairs,6)
            joint = improve_block(f,trial,36)
            if values !== nothing
                joint = constrain_powers(f,inherit_child(joint),values,20)
                joint === nothing && continue
            end
            if best === nothing || power_merit(joint) < power_merit(best)
                best = joint
                best.loss < 1e-22 && return best
            end
        end
    end
    return best
end

function power_trial(rng,pool,values)
    f = pool.sample
    leaves = pool.leaves
    d = length(leaves)
    expand = rand(rng,Bool)
    terms,limits = power_factors(rng,pool,values)
    D = branch_design(f,terms)
    degree = min(10,length(f.y) ÷ (4*d))
    blocks = [power_coordinates(view(f.X,:,Int(x.value)),degree) for x in leaves]
    choices = Gene[]
    groups = power_groups(limits,length(terms))
    order = min(5,degree,max(1,length(f.y) ÷ max(1,d^2)-1))
    for i in eachindex(leaves)
        rest = [j for j in eachindex(leaves) if i != j]
        nuisance = blocks[rest]
        for j in rest, k in rest
            j < k || continue
            z = hcat([blocks[j][:,a].*blocks[k][:,b] for a in 1:order for b in 1:order if a+b<=order+1]...)
            push!(nuisance,z)
        end
        sub = residual_basis(f,nuisance)
        pick = power_tournament(terms,D,sub,groups,18,expand ? 1.08 : 1.18)
        pick === nothing || push!(choices,pick)
    end
    best = nothing
    stop = expand ? length(terms) : limits[2]
    Z = hcat(branch_design(f,choices),view(D,:,1:stop))
    poolterms = vcat(choices,view(terms,1:stop))
    groups = power_groups(limits,length(poolterms),length(choices))
    for t in Iterators.reverse(choices)
        genes = Gene[t]
        if t.nodes+3 <= pool.maxsize
            single = refine_powers(f,genes,values;steps=12)
            if single !== nothing && (best === nothing || power_merit(single) < power_merit(best))
                best = single
                best.loss < 1e-22 && return best
            end
        end
        main = conditional_sample(f,genes;tangent=true)
        main === nothing && continue
        for _ in 1:d
            sum(g->g.nodes+3,genes) + 4 > pool.maxsize && break
            main === nothing && break
            mean(abs2,main.target) < 1e-23 && break
            a = power_tournament(poolterms,Z,main,groups,14,1.12)
            a === nothing && break
            genes = vcat(genes,a)
            child = refine_powers(f,genes,nothing;steps=36)
            child === nothing && break
            genes = inherit_child(child)
            snapped = values === nothing ? child : constrain_powers(f,genes,values,28)
            if snapped !== nothing && sum(g->g.nodes+3,snapped.genes) <= pool.maxsize &&
                (best === nothing || power_merit(snapped) < power_merit(best))
                best = snapped
                best.loss < 1e-22 && return best
            end
            main = conditional_sample(f,genes;tangent=true)
        end
    end
    if d == 1
        joint = single_power_pair(f,terms,values,pool)
        if joint !== nothing && (best === nothing || power_merit(joint) < power_merit(best))
            return joint
        end
    end
    return best
end

function power_crossover(ctx,dataset,options,rng)
    X = Matrix{Float64}(transpose(dataset.X[:,ctx.rows]))
    n,d = size(X)
    ids = if d <= 4
        collect(1:d)
    else
        subset = ctx.pool.leaves
        pick = randperm(rng,length(subset))[1:min(4,length(subset))]
        Int[subset[i].value for i in pick]
    end
    m = min(192,n)
    target = (ctx.target[1:m] .- ctx.center) ./ ctx.scale
    f = fitness_sample(X[1:m,:],target,ids;degree=0)
    pool = mating_pool(f,ids,ctx.pool.ops,terminal.(ids),ctx.pool.maxsize)
    policy = exponent_policy(options)
    values = policy === nothing ? nothing : candidate_values(policy,eltype(dataset.X))
    child = power_trial(rng,pool,values)
    context = merge(ctx,(;pool,X,coordinates=nothing))
    tree = child === nothing ? nothing : materialize(context,child,dataset,options;prune=true)
    return tree,((1+f.calls[])*m+2*(n-m))/ctx.nrows
end
