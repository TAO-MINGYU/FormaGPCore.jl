mutable struct BranchArchive
    genes::Vector{Gene}
    loss::Float64
    visits::Int
    row_scale::Union{Nothing,Vector{Float64}}
end

function branch_donors!(out, tree, ops, coordinates=nothing)
    tree.degree == 0 && return out
    if tree.degree == 2 && tree.op == ops.add
        branch_donors!(out,get_child(tree,1),ops,coordinates)
        return branch_donors!(out,get_child(tree,2),ops,coordinates)
    end
    t = local_gene(encode_subtree(tree,ops),coordinates)
    isnothing(t) && return out
    while t.op in (:scale,:phase)
        t = t.a
    end
    0 < count_links(t) && t.nodes <= 32 && push!(out,t)
    return out
end

function branch_atom(rng,pool,op,x)
    argument = if op in (:log,:sqrt,:inv)
        affine(:phase,x,pool.shift*(1+rand(rng)))
    elseif op === :exp
        affine(:scale,x,rand(rng,(-1.0,1.0)))
    else
        affine(:phase,affine(:scale,x,1 + 2 * rand(rng)),0.0)
    end
    return unary(op,argument)
end

function branch_population(rng, pool, donors; expand=false)
    leaves = pool.leaves
    links = Vector{Gene}[]
    children = copy(donors)
    isempty(pool.sample.basis) && append!(children,leaves)
    for x in leaves
        atoms = Gene[x]
        for op in pool.ops
            t = branch_atom(rng,pool,op,x)
            push!(atoms,t)
            push!(children,t,mutate_gene(rng,t,pool))
            if expand
                for next in pool.ops
                    push!(children,mutate_gene(rng,t,pool;op=next))
                end
            end
            if op === :exp
                push!(children,unary(op,affine(:scale,x,-t.a.value)))
            end
        end
        if expand && length(leaves) <= 6
            square = binary(:multiply,x,x)
            push!(atoms,square)
            isempty(pool.sample.basis) && push!(children,square)
            for op in pool.ops
                t = branch_atom(rng,pool,op,square)
                push!(atoms,t)
                push!(children,t)
            end
        end
        push!(links,atoms)
    end
    for i in eachindex(leaves), j in 1:i
        for a in links[i], b in links[j]
            a === leaves[i] && b === leaves[j] && length(pool.sample.basis) > length(leaves) && continue
            i == j && rand(rng) < 0.8 && continue
            push!(children,binary(:multiply,a,b))
        end
        x,y = leaves[i],leaves[j]
        if expand && i != j
            for sign in (-1.0,1.0)
                axis = binary(:add,x,affine(:scale,y,sign))
                power = binary(:multiply,axis,axis)
                for op in pool.ops
                    curve = mutate_gene(rng,power,pool;op)
                    push!(children,curve)
                    for leaf in leaves
                        push!(children,binary(:multiply,curve,leaf))
                    end
                end
            end
        end
        for op in pool.ops
            if i != j
                u = affine(:scale,x,1.0)
                v = affine(:scale,y,rand(rng,(-1.0,1.0)))
                if op in (:cos,:sin,:exp)
                    for side in (v,affine(:scale,y,-v.value))
                        branch = unary(op,binary(:add,u,side))
                        push!(children,branch)
                        if expand
                            for atoms in links
                                push!(children,binary(:multiply,branch,rand(rng,atoms)))
                            end
                        end
                    end
                else
                    push!(children,mutate_gene(rng,u,pool;side=v,op))
                end
            end
            t = binary(:multiply,x,y)
            z = if op in (:inv,:sqrt,:log)
                unary(op,affine(:phase,t,pool.shift^2+0.5))
            else
                mutate_gene(rng,t,pool;op)
            end
            push!(children,z)
            for atoms in links
                if expand && i == j
                    for atom in atoms
                        push!(children,binary(:multiply,z,atom))
                    end
                else
                    push!(children,binary(:multiply,z,rand(rng,atoms)))
                end
            end
        end
    end
    for t in donors
        push!(children,alter_subtree(rng,pool,t))
        push!(children,binary(:multiply,t,rand(rng,rand(rng,links))))
    end
    return children
end

function branch_jacobian(f, genes, p, weights)
    J = Matrix{Float64}(undef,length(f.y),length(p))
    lo = similar(f.y)
    k = 0
    for (i,t) in enumerate(genes)
        for j in k+1:k+t.nparams
            v = p[j]
            h = 5e-6 * max(abs(v),1.0)
            hi = view(J,:,j)
            p[j] = v+h
            fill_gene!(hi,f.X,t,p,k,f.scratch,0)
            p[j] = v-h
            fill_gene!(lo,f.X,t,p,k,f.scratch,0)
            p[j] = v
            hi .= (hi .- lo) .* (weights[i]/(2h))
        end
        k += t.nparams
    end
    f.calls[] += 2 * length(p)
    return scale_rows!(J,f)
end

function improve_block(f, child, steps)
    genes, p, loss = child.genes, copy(child.p), child.loss
    isempty(p) && return child
    w = workspace(f,length(genes))
    damping = 1e-4
    for _ in 1:steps
        loss <= 1e-28 && break
        D = scale_rows!(gene_columns!(w.columns,f.X,genes,p,f.scratch),f)
        f.calls[] += 1
        mul!(w.coordinates,transpose(f.Q),D)
        mul!(w.projected,f.Q,w.coordinates)
        D .-= w.projected
        fit = factor_projection!(w.solver,D)
        b = projection_solve(w.solver,fit,f.target)
        r = D*b - f.target
        J = branch_jacobian(f,genes,p,b)
        all(isfinite,J) || break
        Q = Matrix(fit.Q)
        J .-= f.Q * (f.Q' * J)
        J .-= Q * (Q' * J)
        G, g = J' * J, J' * r
        all(isfinite,G) && all(isfinite,g) || break
        scale = Diagonal(max.(diag(G),1e-20))
        improved = false
        for _ in 1:6
            candidate = p - damped_step(G,g,scale,damping)
            ok = projected_residual!(w.errors,f,genes,candidate,w)
            value = ok ? mean(abs2,w.errors) : Inf
            if value < loss
                p,loss = candidate,value
                damping = max(damping/5,1e-9)
                improved = true
                break
            end
            damping *= 10
        end
        improved || break
    end
    return Offspring(genes,p,loss)
end

function branch_design(f, candidates)
    D = Matrix{Float64}(undef,length(f.y),length(candidates))
    params = Float64[]
    factors = Dict{Gene,Vector{Float64}}()
    function values(t)
        t.op === :variable && return view(f.X,:,Int(t.value))
        return get!(factors,t) do
            fill_gene!(similar(f.y),f.X,t,parameters!(empty!(params),t),0,f.scratch,0)
        end
    end
    for (i,t) in enumerate(candidates)
        x = view(D,:,i)
        if t.op === :multiply
            x .= values(t.a) .* values(t.b)
        else
            fill_gene!(x,f.X,t,parameters!(empty!(params),t),0,f.scratch,0)
        end
        s = maximum(abs,x)
        if 0 < s < sqrt(sqrt(floatmax(Float64))) / length(x)
            x ./= s
        else
            fill!(view(D,:,i),0.0)
        end
    end
    f.calls[] += length(candidates)
    scale_rows!(D,f)
    D .-= f.Q * (f.Q' * D)
    return D
end

function conditional_sample(f, genes; tangent=false)
    isempty(genes) && return f
    p = mapreduce(t -> parameters!(Float64[],t),vcat,genes)
    D = scale_rows!(gene_columns(f.X,genes,p),f)
    D .-= f.Q * (f.Q' * D)
    fact = qr(D,ColumnNorm())
    rank(fact.R) == length(genes) || return nothing
    f.calls[] += 1
    Q = hcat(f.Q,Matrix(fact.Q))
    if tangent && !isempty(p) && 2*(size(Q,2)+length(p)) < length(f.y)
        J = branch_jacobian(f,genes,p,ones(length(genes)))
        if all(isfinite,J)
            J .-= Q * (Q' * J)
            columns = qr(J,ColumnNorm())
            R = columns.R
            r = count(>(sqrt(eps()) * max(abs(R[1,1]),1.0)),abs.(diag(R)))
            r > 0 && (Q = hcat(Q,Matrix(columns.Q)[:,1:r]))
        end
    end
    r = f.y - Q*(Q'*f.y)
    return FitnessSample(f.X,f.y,f.basis,f.design,Q,r,f.calls,f.row_scale)
end

projected_gains(f,D,sub) = projected_gains(D,sub;skip=size(f.Q,2))

function projected_gains(D,sub;skip=0)
    norms = vec(sum(abs2,D;dims=1))
    if size(sub.Q,2) > skip
        Q = view(sub.Q,:,skip+1:size(sub.Q,2))
        norms .-= vec(sum(abs2,Q' * D;dims=1))
    end
    gain = D' * sub.target
    for j in eachindex(gain)
        gain[j] = norms[j] > 1e-14 ? abs2(gain[j])/norms[j] : -Inf
    end
    return gain
end

function branch_tournament(f, candidates, D, sub, penalty)
    gain = projected_gains(f,D,sub)
    for j in eachindex(gain)
        gain[j] /= 1 + penalty*candidates[j].nodes
    end
    best = nothing
    best_score = -Inf
    variance = mean(abs2,sub.target)
    for j in partialsortperm(gain,1:min(10,length(gain));rev=true)
        gain[j] > 0 || break
        candidate = evaluate_child(sub,[candidates[j]])
        isnothing(candidate) && continue
        child = improve_child(sub,candidate,8)
        score = (variance-child.loss)/(1 + penalty * candidates[j].nodes)
        if score > best_score
            best_score = score
            best = child
        end
    end
    return best === nothing ? nothing : only(inherit_child(best))
end

function factor_exchange(rng, pool, sub, term, atoms)
    candidates = Gene[term]
    sides = term.op === :multiply ? (term.a,term.b) : (term,)
    for a in sides
        push!(candidates,a)
        for b in atoms
            a.nodes+b.nodes <= 28 || continue
            push!(candidates,binary(:multiply,a,b))
        end
    end
    for _ in 1:24
        push!(candidates,alter_subtree(rng,pool,term))
    end
    D = branch_design(sub,candidates)
    return branch_tournament(sub,candidates,D,sub,0.0)
end

function exchange_branches(rng, pool, best, candidates, D, penalty; factors=false, tangent=false)
    f = pool.sample
    atoms = factors ? vcat(pool.leaves,[t for t in candidates if t.b === nothing && t.nodes <= 12]) : Gene[]
    for i in randperm(rng,length(best.genes))
        best.loss < 1e-26 && break
        genes = inherit_child(best)
        old = popat!(genes,i)
        sub = conditional_sample(f,genes;tangent)
        sub === nothing && continue
        t = factors ? factor_exchange(rng,pool,sub,old,atoms) :
            branch_tournament(f,candidates,D,sub,penalty)
        t === nothing && continue
        insert!(genes,i,t)
        sum(g -> g.nodes+3,genes) <= pool.maxsize || continue
        trial = evaluate_child(f,genes)
        trial === nothing && continue
        trial = improve_block(f,trial,6)
        if trial.loss < best.loss * exp((old.nodes-t.nodes)/length(f.y))
            best = trial
        end
    end
    return best
end

function marginal_branches(f, leaves, candidates)
    X,y = f.X,f.y
    degree = min(8,length(y) ÷ (3 * length(leaves)))
    degree >= 3 || return nothing
    genes = Gene[]
    for x in leaves
        terms = [t for t in candidates if single_input(t,x)]
        isempty(terms) && continue
        nuisance = [X[:,Int(z.value)].^p for z in leaves if z !== x for p in 3:degree]
        B = isempty(nuisance) ? f.design : hcat(f.design,scale_rows!(hcat(nuisance...),f))
        Q = Matrix(qr(B,ColumnNorm()).Q)
        sub = FitnessSample(X,y,f.basis,f.design,Q,y-Q*(Q'*y),f.calls,f.row_scale)
        mean(abs2,sub.target) > 1e-22 || continue
        D = branch_design(sub,terms)
        t = branch_tournament(sub,terms,D,sub,0.0)
        t === nothing || push!(genes,t)
    end
    isempty(genes) && return nothing
    child = evaluate_child(f,genes)
    child === nothing && return nothing
    return improve_block(f,child,24)
end

function single_input(t,x)
    t.op === :variable && return t === x
    t.b === nothing || return false
    return count_links(t) <= 1 && single_input(t.a,x)
end

branch_capacity(n, maxsize) = min(20, maxsize ÷ 6, n ÷ 12)

function grow_branches(rng, pool, donors; revisit=false)
    f = pool.sample
    expand = revisit || rand(rng) < 0.35
    candidates = branch_population(rng,pool,donors;expand)
    use_marginals = !revisit && length(f.basis) > length(pool.leaves) && rand(rng) < 0.25
    if use_marginals
        candidate = marginal_branches(f,pool.leaves,candidates)
        candidate !== nothing && return candidate
    end
    D = branch_design(f,candidates)
    genes = Gene[]
    penalty = expand ? 0.0 : rand(rng,(0.0,0.005,0.02))
    if !isempty(donors) && (revisit || rand(rng) < 0.2)
        for j in randperm(rng,length(donors))
            rand(rng) > (revisit ? 0.88 : 0.7) && continue
            t = donors[j]
            push!(genes,t)
            if sum(g -> g.nodes+3,genes) > pool.maxsize*0.8 ||
                evaluate_child(f,genes) === nothing
                pop!(genes)
            end
        end
    end
    best = isempty(genes) ? nothing : evaluate_child(f,genes)
    if revisit && best !== nothing
        best = improve_block(f,best,10)
        best = exchange_branches(rng,pool,best,candidates,D,0.0;factors=true,tangent=true)
        best = exchange_branches(rng,pool,best,candidates,D,0.0;tangent=true)
        genes = inherit_child(best)
    end
    limit = branch_capacity(length(f.y),pool.maxsize)
    for turn in (length(genes)+1):limit
        sub = conditional_sample(f,genes;tangent=expand && turn > length(pool.leaves))
        sub === nothing && break
        mean(abs2,sub.target) <= 1e-26 && break
        t = branch_tournament(f,candidates,D,sub,penalty)
        t === nothing && break
        trial = vcat(genes,t)
        sum(g -> g.nodes+3,trial) <= pool.maxsize || break
        child = evaluate_child(f,trial)
        child === nothing && break
        child = improve_block(f,child,5)
        if best !== nothing && child.loss >= best.loss * (1 - log(length(f.y))/length(f.y))
            break
        end
        best = child
        if turn == length(pool.leaves) || turn == length(pool.leaves)+3
            best = exchange_branches(rng,pool,best,candidates,D,penalty)
            if expand
                best = exchange_branches(rng,pool,best,candidates,D,penalty;factors=true,tangent=true)
            end
        end
        genes = inherit_child(best)
    end
    best === nothing && return nothing
    return improve_block(f,best,25)
end

branch_cost(t) = t.nodes + 3 + 2*t.nparams

function sparse_exchange(f, genes, candidates, D, room, price)
    sub = conditional_sample(f,genes;tangent=true)
    sub === nothing && return nothing
    gains = projected_gains(f,D,sub)
    for (j,t) in enumerate(candidates)
        gains[j] = t.nodes+3 <= room ? gains[j] - price*branch_cost(t) : -Inf
    end
    best = nothing
    risk = mean(abs2,sub.target)
    for j in partialsortperm(gains,1:min(12,length(gains));rev=true)
        isfinite(gains[j]) || break
        t = candidates[j]
        trial = evaluate_child(sub,[t])
        trial === nothing && continue
        child = improve_child(sub,trial,8)
        value = child.loss + price * branch_cost(t) / length(f.y)
        if value < risk
            best = child
            risk = value
        end
    end
    return best === nothing ? nothing : only(inherit_child(best))
end

function paired_start(f, candidates, maxsize, price)
    terms = unique(filter(t -> t.nodes <= 10 && t.nparams <= 2,candidates))
    trials = Offspring[]
    for i in 2:length(terms), j in 1:i-1
        terms[i].nodes + terms[j].nodes + 6 <= maxsize || continue
        child = evaluate_child(f,[terms[i],terms[j]])
        child === nothing || push!(trials,child)
    end
    n = length(f.y)
    risk(c) = c.loss + price * sum(branch_cost,c.genes) / n
    best = nothing
    value = mean(abs2,f.target)
    sort!(trials;by=risk)
    for candidate in Iterators.take(trials,12)
        trial = improve_block(f,candidate,12)
        if risk(trial) < value
            best,value = trial,risk(trial)
        end
    end
    return best
end

function refit_without_intercept(f, child, target, variance, pool=nothing, rng=nothing)
    y = f.row_scale === nothing ? target : target .* f.row_scale
    empty = zeros(length(y),0)
    sub = FitnessSample(f.X,y,Gene[],empty,empty,y,f.calls,f.row_scale)
    trial = evaluate_child(sub,inherit_child(child))
    trial === nothing && return child
    fitted = improve_block(sub,trial,12)
    limit = child.loss + log(length(y))*variance/length(y)
    if fitted.loss > limit && pool !== nothing
        atoms = factor_atoms(rng,pool)
        uncentered = (;sample=sub,maxsize=pool.maxsize)
        for i in eachindex(child.genes)
            candidate = replace_product(uncentered,trial,[i],atoms,variance)
            if candidate.loss < fitted.loss
                fitted = candidate
                fitted.loss <= limit && break
            end
        end
    end
    return fitted.loss <= limit ? fitted : child
end

function product_factors!(out,t)
    if t.op === :multiply
        product_factors!(out,t.a)
        product_factors!(out,t.b)
    else
        push!(out,t)
    end
    return out
end

function factor_neighbors(term,atoms,room)
    factors = product_factors!(Gene[],term)
    terms = Gene[term]
    function extend(a)
        for b in atoms
            a.nodes+b.nodes+4 <= room || continue
            push!(terms,binary(:multiply,a,b))
        end
    end
    extend(term)
    if length(factors) > 1
        for i in eachindex(factors)
            other = [factors[j] for j in eachindex(factors) if j != i]
            t = reduce((x,y)->binary(:multiply,x,y),other)
            push!(terms,t)
            extend(t)
        end
    else
        append!(terms,atoms)
    end
    return terms
end

function factor_atoms(rng,pool)
    atoms = copy(pool.leaves)
    for x in pool.leaves
        square = binary(:multiply,x,x)
        push!(atoms,square)
        for op in pool.ops, argument in (x,square)
            if op === :exp
                for sign in (-1.0,1.0)
                    push!(atoms,unary(op,affine(:scale,argument,sign)))
                end
            else
                push!(atoms,branch_atom(rng,pool,op,argument))
            end
        end
    end
    return atoms
end

function replace_product(pool,best,sites,atoms,price)
    f = pool.sample
    genes = inherit_child(best)
    removed = genes[sites]
    deleteat!(genes,sites)
    room = pool.maxsize - sum(t -> t.nodes+3,genes;init=0)
    neighbors = unique!(reduce(vcat,(factor_neighbors(t,atoms,room) for t in removed)))
    D = branch_design(f,neighbors)
    replacement = sparse_exchange(f,genes,neighbors,D,room,price)
    replacement === nothing && return best
    insert!(genes,first(sites),replacement)
    trial = evaluate_child(f,genes)
    trial === nothing && return best
    fitted = improve_block(f,trial,12)
    risk(c) = c.loss + (price/length(f.y)) * sum(branch_cost,c.genes)
    return risk(fitted) < risk(best) ? fitted : best
end

function merge_products(pool,best,atoms,price)
    length(best.genes) < 2 && return best
    D = branch_design(pool.sample,inherit_child(best))
    G = D' * D
    for i in axes(G,2), j in 1:i-1
        if G[j,i]^2 > 0.25 * G[j,j] * G[i,i]
            merged = replace_product(pool,best,[j,i],atoms,price)
            merged === best || return merged
        end
    end
    return best
end

function refine_factors(rng,pool,child,price)
    atoms = factor_atoms(rng,pool)
    best = merge_products(pool,child,atoms,price)
    for i in randperm(rng,length(best.genes))
        best = replace_product(pool,best,[i],atoms,price)
    end
    return best
end

function sparse_branches(rng, pool, donors, variance)
    f = pool.sample
    candidates = branch_population(rng,pool,donors)
    for x in pool.leaves
        push!(candidates,binary(:multiply,x,x))
        for op in pool.ops
            op in (:sin,:cos) && push!(candidates,unary(op,affine(:scale,x,1.0)))
        end
    end
    D = branch_design(f,candidates)
    n = length(f.y)
    price = variance * rand(rng,(0.5,1.0,1.5))
    capacity = branch_capacity(n,pool.maxsize)
    best = length(pool.leaves) == 1 ? paired_start(f,candidates,pool.maxsize,price) : nothing
    genes = best === nothing ? Gene[] : inherit_child(best)
    risk = best === nothing ? mean(abs2,f.target) : best.loss + price * sum(branch_cost,genes) / n
    for sweep in 1:3
        indices = randperm(rng,length(genes))
        improved = false
        for i in Iterators.flatten((indices,zeros(Int,capacity-length(genes))))
            background = copy(genes)
            i == 0 || popat!(background,i)
            room = pool.maxsize - sum(t -> t.nodes+3,background;init=0)
            t = sparse_exchange(f,background,candidates,D,room,price)
            i == 0 && t === nothing && break
            if t !== nothing
                insert!(background,i == 0 ? length(background)+1 : i,t)
            end
            isempty(background) && continue
            trial = evaluate_child(f,background)
            trial === nothing && continue
            child = improve_block(f,trial,10)
            value = child.loss + price * sum(branch_cost,background) / n
            if value < risk
                best = child
                risk = value
                genes = inherit_child(child)
                improved = true
                t === nothing && break
            elseif i == 0
                break
            end
        end
        improved || break
    end
    if best !== nothing && best.loss > 1e-26 && length(pool.leaves) > 1
        best = refine_factors(rng,pool,best,price)
    end
    return best
end

function refine_origins(f, child, origin)
    isempty(child.genes) && return child
    genes = inherit_child(child)
    expanded = [adjustable_origin(t,origin) for t in genes]
    nparams = sum(t -> t.nparams,expanded)
    length(child.p) < nparams <= min(32,length(f.y) ÷ 8) || return child
    trial = evaluate_child(f,expanded)
    trial === nothing && return child
    trial = improve_block(f,trial,12)
    return trial.loss < child.loss ? trial : child
end

function branch_crossover(ctx, parent, dataset, options, rng)
    n,d = size(ctx.X)
    ids = d <= 12 && 2*(d+1) <= n ? collect(1:d) : Int[t.value for t in ctx.pool.leaves]
    y = (ctx.target .- ctx.center) ./ ctx.scale
    archive = ctx.branches
    revisit = isfinite(archive.loss) && rand(rng) < 0.75
    draw = rand(rng)
    sparse = n >= 64 && archive.visits == 5 && 1e-10 < archive.loss < 0.0625
    partial = archive.visits == 9
    degree = if partial || sparse || draw < 0.15
        0
    elseif draw < 0.45 || (length(ids)+1)*(length(ids)+2) > n
        1
    else
        2
    end
    row_scale = !partial && (sparse || revisit) ? archive.row_scale : nothing
    f = fitness_sample(ctx.X,y,ids;degree,row_scale)
    f === nothing && return nothing,0.0
    donors = copy(archive.genes)
    revisit || branch_donors!(donors,get_tree(parent.tree),ctx.ops,ctx.coordinates)
    pool = mating_pool(f,ids,ctx.pool.ops,terminal.(ids),ctx.pool.maxsize)
    residual_loss = mean(abs2,f.target)
    child = if partial
        partial_branches(rng,pool)
    elseif sparse
        sparse_branches(rng,pool,donors,archive.loss)
    elseif degree > 0 && residual_loss <= max(1e-26,eps(eltype(dataset.X))^2)
        Offspring(Gene[],Float64[],residual_loss)
    else
        grow_branches(rng,pool,donors;revisit)
    end
    if child !== nothing && 1e-26 < child.loss < 0.01 &&
        ctx.coordinates !== nothing && any(!iszero,ctx.coordinates.origin)
        child = refine_origins(f,child,ctx.coordinates.origin)
    end
    if sparse && child !== nothing && draw < 0.5
        child = refit_without_intercept(f,child,ctx.target ./ ctx.scale,archive.loss,pool,rng)
    end
    if child !== nothing && row_scale === nothing && child.loss < archive.loss
        archive.genes = inherit_child(child)
        archive.loss = child.loss
        archive.row_scale = nothing
        if n >= 64 && !isempty(child.genes) && 1e-10 < child.loss < 0.0625
            err = residual(f,child.genes,child.p)
            err === nothing || (archive.row_scale = residual_weights(ctx.X,err))
        end
    end
    context = merge(ctx,(;pool,degree))
    tree = child === nothing ? nothing : materialize(context,child,dataset,options;prune=true)
    return tree,(1+f.calls[])*n/ctx.nrows
end
