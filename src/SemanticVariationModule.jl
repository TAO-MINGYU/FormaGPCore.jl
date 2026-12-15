module SemanticVariationModule
using DynamicExpressions: Expression, Node, constructorof, get_child, get_tree
using Random: randperm
using Optim: BFGS
using LossFunctions: L2DistLoss
using ..CoreModule: create_expression, dimension_policy, safe_log, safe_sqrt, get_indices
using ..CoreModule.OptionsModule: LeastSquaresBFGSOptimizer
using ..CoreModule.ExponentPolicyModule: exponent_policy
using ..PopMemberModule: PopMember

include("SemanticVariation.jl")
include("NoiseRisk.jl")
include("InteractionScreening.jl")
include("BranchCrossover.jl")

function operator_indices(options)
    bin, una = options.operators.binops, options.operators.unaops
    return (; add=findfirst(==(+),bin), multiply=findfirst(==(*),bin),
        inv=findfirst(==(/),bin), sin=findfirst(==(sin),una), cos=findfirst(==(cos),una),
        exp=findfirst(==(exp),una), sqrt=findfirst(f -> f === sqrt || f === safe_sqrt, una),
        log=findfirst(f -> f === log || f === safe_log, una))
end

function variation_context(dataset, options, curmaxsize, rng; population=nothing)
    options.optimizer_algorithm isa Union{LeastSquaresBFGSOptimizer,BFGS} || return nothing
    options.should_optimize_constants && options.child_refinement !== :none || return nothing
    options.population_profiles === nothing && exponent_policy(options) === nothing &&
        dimension_policy(options) === :ignore || return nothing
    options.expression_type === Expression && options.node_type <: Node &&
        options.popmember_type === PopMember || return nothing
    options.loss_function === nothing && options.loss_function_expression === nothing &&
        options.uncertainty_mode === :none && (options.loss_preset === :l2 ||
        (options.loss_preset === :default && options.elementwise_loss isa L2DistLoss)) || return nothing
    dataset.y !== nothing && dataset.weights === nothing && get_indices(dataset) === nothing &&
        eltype(dataset.X) <: Union{Float32,Float64} || return nothing
    dataset.nfeatures >= 1 && dataset.n >= 16 && curmaxsize >= 9 || return nothing
    ops = operator_indices(options)
    any(isnothing,(ops.add,ops.multiply)) && return nothing
    allowed = [op for op in (:log,:sqrt,:sin,:cos,:exp,:inv) if getproperty(ops,op)!==nothing]
    isempty(allowed) && return nothing
    rows = randperm(rng,dataset.n)[1:min(512,dataset.n)]
    X = Matrix{Float64}(transpose(dataset.X[:,rows]))
    y = Float64.(dataset.y[rows])
    center, scale = mean(y), std(y)
    isfinite(scale) && scale>0 && all(isfinite,X) || return nothing
    y .= (y .- center) ./ scale
    coordinates = variation_coordinates!(X;prefer_native=isodd(last(rows)))
    n, d = size(X)
    ids = if 3 <= d <= 6 && n < max(90, 8*d^2)
        collect(1:d)
    elseif d > 3
        interaction_features(X,y; rng)
    else
        mutation_features(X,y)
    end
    isempty(ids) && return nothing
    fraction = length(ids) / size(X,2)
    draw = (first(rows) - 0.5) / dataset.n
    degree = draw < 0.2*fraction ? 0 : draw < 0.4*fraction ? 1 : 2
    quadratic_size = (length(ids)+1)*(length(ids)+2) ÷ 2
    if degree == 2 && 2 * quadratic_size > n
        degree = 1
    end
    nfit = min(n, degree == 2 ? 96 : 192)
    f = fitness_sample(X[1:nfit,:],y[1:nfit],ids; degree)
    f === nothing && return nothing
    donors = isempty(f.basis) ? terminal.(ids) : copy(f.basis)
    pool = mating_pool(f,ids,allowed,donors,curmaxsize)
    branches = if curmaxsize >= 24 && branch_capacity(n,curmaxsize) >= 2 &&
        options.max_evals === nothing
        terms = Gene[]
        if population !== nothing
            best = argmin(m -> m.loss,population.members)
            branch_donors!(terms,get_tree(best.tree),ops,coordinates)
        end
        BranchArchive(terms,Inf,0,nothing)
    end
    return (;pool,center,scale,ops,X,coordinates,target=Float64.(dataset.y[rows]),degree,branches,nrows=dataset.n)
end

function encode_subtree(t,ops)::Union{Nothing,Gene}
    if t.degree == 0
        return t.constant ? nothing : terminal(Int(t.feature))
    end
    a = get_child(t,1)
    if t.degree == 1
        x = encode_subtree(a,ops)
        isnothing(x) && return nothing
        for op in (:sin,:cos,:exp,:log,:sqrt)
            t.op == getproperty(ops,op) && return unary(op,x)
        end
        return nothing
    end
    t.degree == 2 || return nothing
    b = get_child(t,2)
    if t.op == ops.inv
        y = encode_subtree(b,ops)
        y === nothing && return nothing
        d = unary(:inv,y)
        a.degree == 0 && a.constant && return scaled_gene(d,Float64(a.val))
        x = encode_subtree(a,ops)
        return x === nothing ? nothing : binary(:multiply,x,d)
    end
    (t.op == ops.add || t.op == ops.multiply) || return nothing
    if a.degree == 0 && a.constant
        a,b = b,a
    end
    x = encode_subtree(a,ops)
    x === nothing && return nothing
    if b.degree == 0 && b.constant
        return affine(t.op == ops.add ? :phase : :scale,x,Float64(b.val))
    end
    y = encode_subtree(b,ops)
    return y === nothing ? nothing : binary(t.op == ops.add ? :add : :multiply,x,y)
end

function decode_subtree(t, ops, node, ::Type{T}) where {T}
    op = t.op
    op === :variable && return node(T;feature=Int(t.value))
    x = decode_subtree(t.a,ops,node,T)
    if t.b !== nothing
        return node(;op=getproperty(ops,op),l=x,r=decode_subtree(t.b,ops,node,T))
    elseif op === :inv
        return node(;op=ops.inv,l=node(;val=one(T)),r=x)
    elseif op in (:scale,:phase,:offset)
        id = op === :scale ? ops.multiply : ops.add
        (op === :scale ? isone(T(t.value)) : iszero(T(t.value))) && return x
        return node(;op=id,l=x,r=node(;val=T(t.value)))
    end
    return node(;op=getproperty(ops,op),l=x)
end

function normalize_output(t, ops)
    if t.op === :multiply
        return binary(:multiply,normalize_output(t.a,ops),normalize_output(t.b,ops))
    end
    t.op in (:sin,:cos) && t.a.op === :phase && t.a.a.op === :scale || return t
    ops.sin !== nothing && ops.cos !== nothing || return t
    k = t.a.a.value
    a = rem(t.a.value, Float64(pi), RoundNearest) * sign(k)
    op = t.op
    if abs(a) > pi/4
        op = op === :sin ? :cos : :sin
        a -= copysign(pi/2,a)
    end
    return unary(op,affine(:phase,affine(:scale,t.a.a.a,abs(k)),a))
end

function materialize(ctx, child, dataset, options; prune=false)
    (; pool, center, scale, ops) = ctx
    f = pool.sample
    genes = [normalize_output(t,ops) for t in inherit_child(child)]
    p = Float64[]
    for t in genes
        parameters!(p,t)
    end
    terms = vcat(f.basis,genes)
    if prune
        A = hcat(ones(length(ctx.target)),gene_columns(ctx.X,terms,p))
        maximum(abs,A) < sqrt(sqrt(floatmax(Float64))) / size(A,1) || return nothing
        target = ctx.target
        if f.row_scale !== nothing
            scale_rows!(A,f)
            target = target .* f.row_scale
        end
        w = sparse_projection(A,target,terms)
        err = target - A*w
        width = 4.5 * median(abs.(err))
        if width > 1e-10 * scale && maximum(abs,err) > width
            clipped = sqrt.(min.(1.0,width ./ abs.(err)))
            w = sparse_projection(A .* clipped,target .* clipped,terms)
        end
    else
        A = hcat(f.design,gene_columns(f.X,genes,p))
        target = f.y .* scale .+ center
        w = qr(A,ColumnNorm()) \ f.y
        w .*= scale
        w[1] += center
    end
    f.calls[] += 1
    all(isfinite,w) || return nothing
    effects = [abs(w[i])*maximum(abs,view(A,:,i)) for i in eachindex(w)]
    multipliers = ones(length(w))
    if ctx.coordinates !== nothing
        for i in eachindex(terms)
            terms[i],multipliers[i+1] = physical_gene(terms[i],ctx.coordinates)
        end
    end
    keep = Int[]
    remaining = pool.maxsize+1
    for i in sortperm(effects;rev=true)
        effects[i] > 1e-9*scale || break
        size = i == 1 ? 2 : terms[i-1].nodes + (abs(w[i]*multipliers[i]-1)<1e-10 ? 1 : 3)
        size <= remaining || continue
        push!(keep,i)
        remaining -= size
    end
    isempty(keep) && return nothing
    fill!(w,0.0)
    w[keep] = qr(A[:,keep],ColumnNorm()) \ target
    f.calls[] += 1
    node = constructorof(options.node_type)
    T = eltype(dataset.X)
    tol = 1e-9 * scale
    tree = abs(w[1]) <= tol ? nothing : node(;val=T(w[1]))
    for (i,t) in enumerate(terms)
        c = w[i+1]
        abs(c) * maximum(abs,view(A,:,i+1)) > tol || continue
        c *= multipliers[i+1]
        isfinite(T(c)) || return nothing
        term = decode_subtree(t,ops,node,T)
        abs(c-1) <= 1e-10 || (term = node(;op=ops.multiply,l=node(;val=T(c)),r=term))
        tree = tree === nothing ? term : node(;op=ops.add,l=tree,r=term)
    end
    return tree === nothing ? nothing : create_expression(tree,options,dataset)
end

function semantic_variation!(ctx, parent, dataset, options, rng)
    pool = ctx.pool
    if ctx.branches !== nothing
        archive = ctx.branches
        archive.visits += 1
        if archive.visits in (1,5,17,65) && archive.loss > 1e-26
            return branch_crossover(ctx,parent,dataset,options,rng)
        end
    end
    inherited = nothing
    for node in get_tree(parent.tree)
        node.degree == 0 && continue
        t = local_gene(encode_subtree(node,ctx.ops),ctx.coordinates)
        isnothing(t) && continue
        if t.nodes <= 10 && t.nparams <= 3
            inherited = t
            push!(pool.donors,t)
            length(pool.donors) > 128 && popfirst!(pool.donors)
            break
        end
    end
    before = pool.sample.calls[]
    winner = semantic_tournament!(pool,rng,48;inherited)
    if winner !== nothing && 1e-28 < winner.loss < 1e-9
        winner = improve_child(pool.sample,winner,18)
    end
    if winner !== nothing && 1e-26 < winner.loss < 0.01 &&
        ctx.coordinates !== nothing && any(!iszero,ctx.coordinates.origin)
        expanded = [adjustable_origin(t,ctx.coordinates.origin) for t in inherit_child(winner)]
        if sum(t -> t.nparams,expanded) <= 12
            trial = evaluate_child(pool.sample,expanded)
            if trial !== nothing
                trial = improve_child(pool.sample,trial,10)
                trial.loss < winner.loss && (winner = trial)
            end
        end
    end
    prune = winner !== nothing && winner.loss > 1e-10 && ctx.degree < 2
    tree = winner === nothing ? nothing : materialize(ctx,winner,dataset,options; prune)
    work = (pool.sample.calls[]-before)*length(pool.sample.y)/ctx.nrows
    prune && (work += 2 * (length(ctx.target)-length(pool.sample.y)) / ctx.nrows)
    return tree,work
end

end
