using LinearAlgebra: mul!, ColumnNorm, UpperTriangular, Diagonal, diag, dot, qr, rank
using Statistics: mean, median, std

struct Gene
    op::Symbol
    a::Union{Gene,Nothing}
    b::Union{Gene,Nothing}
    value::Float64
    nparams::Int
    nodes::Int
end

terminal(i) = Gene(:variable, nothing, nothing, i, 0, 1)
unary(op, a) = Gene(op, a, nothing, 0, a.nparams, a.nodes + (op === :inv ? 2 : 1))
binary(op, a, b) = Gene(op, a, b, 0, a.nparams + b.nparams, a.nodes + b.nodes + 1)
affine(op, a, c) = Gene(op, a, nothing, c, a.nparams + (op !== :offset), a.nodes + 2)

function variation_coordinates!(X; prefer_native=false)
    origin = zeros(size(X,2))
    gain = ones(size(X,2))
    changed = false
    rescale = any(eachcol(X)) do x
        lo,hi = extrema(x)
        span = hi-lo
        displaced = abs(mean(x)) > 0.25 * span
        center = displaced && (!prefer_native || max(abs(lo),abs(hi)) > 4)
        span > 0 && (span < 0.5 || span > 8 || center)
    end
    rescale || return nothing
    for (i,x) in enumerate(eachcol(X))
        lo,hi = extrema(x)
        radius = (hi-lo)/2
        isfinite(radius) && radius > 0 || continue
        center = mean(x)
        isfinite(center) || continue
        offset = abs(center) > 3 * std(x;mean=center) / sqrt(length(x)) ? center : 0.0
        width = max(abs(lo-offset),abs(hi-offset))
        isfinite(inv(width)) && isfinite(width) || continue
        origin[i] = offset
        gain[i] = inv(width)
        x .= (x .- offset) .* gain[i]
        changed = true
    end
    return changed ? (;origin,gain) : nothing
end

scaled_gene(t,g) = isone(g) ? t : affine(:scale,t,g)

function transform_gene(t, coordinates, to_local::Bool)::Tuple{Gene,Float64}
    if t.op === :variable || (t.op in (:phase,:offset) && t.a.op === :variable)
        x = t.op === :variable ? t : t.a
        v = t.op === :variable ? 0.0 : t.value
        i = Int(x.value)
        c, g = coordinates.origin[i], coordinates.gain[i]
        shift = to_local ? (v+c)*g : v/g-c
        term = iszero(shift) ? x : affine(to_local ? :phase : :offset,x,shift)
        return term, to_local ? inv(g) : g
    end
    a,g = transform_gene(t.a,coordinates,to_local)
    if t.op === :scale
        return a,g*t.value
    elseif t.b !== nothing
        b,h = transform_gene(t.b,coordinates,to_local)
        t.op === :multiply && return binary(:multiply,a,b),g*h
        return binary(:add,scaled_gene(a,g),scaled_gene(b,h)),1.0
    end
    x = scaled_gene(a,g)
    t.op in (:phase,:offset) && return affine(t.op,x,t.value),1.0
    return unary(t.op,x),1.0
end

physical_gene(t,coordinates) = transform_gene(t,coordinates,false)

function local_gene(t,coordinates)
    (t === nothing || coordinates === nothing) && return t
    a,g = transform_gene(t,coordinates,true)
    return scaled_gene(a,g)
end

function adjustable_origin(t,origin)::Gene
    if t.op === :variable
        return iszero(origin[Int(t.value)]) ? t : affine(:phase,t,0.0)
    end
    if t.op === :phase && (t.a.op === :variable || (t.a.op === :scale && t.a.a.op === :variable))
        return t
    end
    a = adjustable_origin(t.a,origin)
    t.b !== nothing && return binary(t.op,a,adjustable_origin(t.b,origin))
    return t.op in (:phase,:scale,:offset) ? affine(t.op,a,t.value) : unary(t.op,a)
end

function parameters!(p, t)
    isnothing(t.a) || parameters!(p, t.a)
    isnothing(t.b) || parameters!(p, t.b)
    t.op in (:scale, :phase, :power) && push!(p, t.value)
    return p
end

function fill_gene!(x, X, t::Gene, p, k, scratch, depth)
    op = t.op
    if op === :variable
        copyto!(x,view(X,:,Int(t.value)))
        return x
    end
    fill_gene!(x,X,t.a,p,k,scratch,depth)
    if t.b !== nothing
        z = if t.b.op === :variable
            view(X,:,Int(t.b.value))
        else
            if depth == length(scratch)
                push!(scratch,Vector{Float64}(undef,size(X,1)))
            end
            fill_gene!(scratch[depth+1],X,t.b,p,k+t.a.nparams,scratch,depth+1)
            scratch[depth+1]
        end
        op === :add ? (x .+= z) : (x .*= z)
    elseif op === :scale
        x .*= p[k + t.nparams]
    elseif op === :phase
        x .+= p[k + t.nparams]
    elseif op === :offset
        x .+= t.value
    elseif op === :power || op === :fixed_power
        exponent = op === :power ? p[k+t.nparams] : t.value
        x .= safe_pow.(x,exponent)
    elseif op === :log
        x .= log.(ifelse.(x .> 0, x, NaN))
    elseif op === :sqrt
        x .= sqrt.(ifelse.(x .>= 0, x, NaN))
    elseif op === :square
        x .*= x
    elseif op === :exp
        x .= exp.(x)
    elseif op === :sin
        x .= sin.(ifelse.(isfinite.(x), x, NaN))
    elseif op === :cos
        x .= cos.(ifelse.(isfinite.(x), x, NaN))
    else
        x .= inv.(x)
    end
    return x
end

function phenotype(X,t::Gene,p,k)
    return fill_gene!(Vector{Float64}(undef,size(X,1)),X,t,p,k,Vector{Float64}[],0)
end

function mutation_features(X, y)
    n, d = size(X)
    if d == 1
        return [1]
    end
    err = map(eachcol(X)) do x
        order = sortperm(x)
        s, v = x[order], y[order]
        r = diff(v) ./ max.(diff(s), eps())
        mean(abs2, diff(r) .* min.(diff(s)[1:end-1], diff(s)[2:end]))
    end
    minimum(err) < 1.5e-3 && return [argmin(err)]
    d == 2 && return [1,2]
    z = (X .- mean(X; dims=1)) ./ max.(std(X; dims=1), eps())
    pairs = [(i,j) for i in 1:d for j in i+1:d]
    A = hcat(ones(n), z, z.^2, z.^3, z.^4, (z[:,i].*z[:,j] for (i,j) in pairs)...)
    fit = qr(A, ColumnNorm())
    coefficients = fit \ y
    scores = zeros(d)
    for i in 1:d
        cols = (1+i):d:(1+4d)
        scores[i] = std(A[:,cols]*coefficients[cols])^2
    end
    for (q,(i,j)) in enumerate(pairs)
        strength = coefficients[1+4d+q]^2
        scores[i] += strength
        scores[j] += strength
    end
    ids = sortperm(scores; rev=true)
    i,j = ids[1:2]
    u,v = z[:,i],z[:,j]
    B = hcat((u.^a .* v.^b for a in 0:8 for b in 0:8-a)...)
    e = mean(abs2,B*(qr(B,ColumnNorm()) \ y)-y)
    return sort(ids[1:(e < 1e-4 ? 2 : 3)])
end

function sparse_projection(A, target, terms)
    n,p = size(A)
    F = qr(A,ColumnNorm())
    R = F.R
    r = count(v -> abs(v) > n * eps() * abs(R[1,1]),diag(R))
    w = zeros(p)
    r == 0 && return w
    active = F.p[1:r]
    U = inv(UpperTriangular(R[1:r,1:r]))
    G = U * U'
    b = U * (F.Q' * target)[1:r]
    sse = sum(abs2, A[:,active] * b - target)
    dof = [i == 1 ? 1 : 1 + terms[i-1].nparams for i in active]
    while length(active) > 1
        costs = abs2.(b) ./ diag(G)
        cost,j = findmin(costs ./ dof)
        cost <= sse * log(n) / (n - length(active)) || break
        sse += costs[j]
        keep = [k for k in eachindex(active) if k != j]
        g = G[keep,j]
        b = b[keep] - g * (b[j] / G[j,j])
        G = G[keep,keep] - (g * g') / G[j,j]
        deleteat!(active,j)
        deleteat!(dof,j)
    end
    w[active] = b
    return w
end

include("SmallProjections.jl")

struct ProjectionWorkspace
    solver::ProjectionQR
    columns::Matrix{Float64}
    coordinates::Matrix{Float64}
    projected::Matrix{Float64}
    errors::Vector{Float64}
end

function workspace(f, count)
    buffers = f.buffers
    while length(buffers) < count
        n,k = length(f.y),length(buffers)+1
        push!(buffers,ProjectionWorkspace(ProjectionQR(n,k),Matrix{Float64}(undef,n,k),
            Matrix{Float64}(undef,size(f.Q,2),k),Matrix{Float64}(undef,n,k),similar(f.y)))
    end
    return buffers[count]
end

struct FitnessSample
    X::Matrix{Float64}
    y::Vector{Float64}
    basis::Vector{Gene}
    design::Matrix{Float64}
    Q::Matrix{Float64}
    target::Vector{Float64}
    calls::Base.RefValue{Int}
    row_scale::Union{Nothing,Vector{Float64}}
    buffers::Vector{ProjectionWorkspace}
    scratch::Vector{Vector{Float64}}
end

function FitnessSample(X,y,basis,design,Q,target,calls,row_scale)
    return FitnessSample(X,y,basis,design,Q,target,calls,row_scale,
        ProjectionWorkspace[],Vector{Float64}[])
end

function fitness_sample(X, y, ids; degree=2, row_scale=nothing)
    basis = degree == 0 ? Gene[] : terminal.(ids)
    if degree == 2
        for i in ids, j in ids
            i <= j && push!(basis, binary(:multiply,terminal(i),terminal(j)))
        end
    end
    A = hcat(ones(length(y)), (phenotype(X,t,nothing,0) for t in basis)...)
    if row_scale !== nothing
        A .*= row_scale
        y = y .* row_scale
    end
    fit = qr(A, ColumnNorm())
    rank(fit.R) == size(A,2) || return nothing
    Q = Matrix(fit.Q)
    return FitnessSample(X, y, basis, A, Q, y-Q*(Q'*y), Ref(0), row_scale)
end

function scale_rows!(D, f)
    f.row_scale === nothing || (D .*= f.row_scale)
    return D
end

function gene_columns!(D,X,genes,p,scratch)
    k = 0
    for (j,t) in enumerate(genes)
        fill_gene!(view(D,:,j),X,t,p,k,scratch,0)
        k += t.nparams
    end
    return D
end

function gene_columns(X,genes,p)
    D = Matrix{Float64}(undef,size(X,1),length(genes))
    return gene_columns!(D,X,genes,p,Vector{Float64}[])
end

function projected_residual!(r, f, genes, p, w)
    D = gene_columns!(w.columns,f.X,genes,p,f.scratch)
    scale_rows!(D,f)
    return solve_residual!(r,f,w,D)
end

function perturbed_residual!(r, f, gene, p, offset, w, column)
    fill_gene!(column,f.X,gene,p,offset,f.scratch,0)
    scale_rows!(column,f)
    return solve_residual!(r,f,w,column)
end

function solve_residual!(r,f,w,changed)
    f.calls[] += 1
    maximum(abs,changed) < sqrt(sqrt(floatmax(Float64))) / length(r) || return false
    D = w.projected
    mul!(w.coordinates,transpose(f.Q),w.columns)
    mul!(D,f.Q,w.coordinates)
    D .= w.columns .- D
    if size(D,2) == 1
        a = view(D,:,1)
        gain = dot(a, f.target) / sum(abs2, D)
        isfinite(gain) || return false
        r .= a .* gain .- f.target
    elseif size(D,2) == 2
        a,b = eachcol(D)
        xx, xy, yy = dot(a,a),dot(a,b),dot(b,b)
        det = xx*yy-xy*xy
        det > 1e-12*xx*yy || return false
        u, v = dot(a,f.target),dot(b,f.target)
        c, d = (u*yy-v*xy)/det,(v*xx-u*xy)/det
        r .= c .* a .+ d .* b .- f.target
    else
        fit = factor_projection!(w.solver,D)
        small,large = extrema(i -> abs(fit.factors[i,i]),1:min(size(D)...))
        small > size(D,1)*eps()*large || return false
        mul!(r,D,projection_solve(w.solver,fit,f.target))
        r .-= f.target
    end
    return true
end

function residual(f,genes,p)
    r = similar(f.y)
    w = workspace(f,length(genes))
    return projected_residual!(r,f,genes,p,w) ? r : nothing
end

struct Offspring
    genes::Vector{Gene}
    p::Vector{Float64}
    loss::Float64
end

function evaluate_child(f, genes)
    p = Float64[]
    for t in genes
        parameters!(p,t)
    end
    w = workspace(f,length(genes))
    projected_residual!(w.errors,f,genes,p,w) || return nothing
    loss = mean(abs2,w.errors)
    return isfinite(loss) ? Offspring(genes,p,loss) : nothing
end

function damped_step(G,g,scale,damping)
    if maximum(scale.diag) > floatmax(Float64) / (2 + damping)
        factor = 0.5 / (1 + damping)
        return (factor * G + (factor * damping) * scale) \ (factor * g)
    end
    return (G + damping * scale) \ g
end

function improve_child(f, child, steps)
    genes, p, loss = child.genes, copy(child.p), child.loss
    (isempty(p) || loss < 1e-29) && return child
    w = workspace(f,length(genes))
    r = residual(f,genes,p)
    J = Matrix{Float64}(undef,length(r),length(p))
    saved = length(genes) > 1 ? similar(r) : nothing
    damping = 1e-4
    for _ in 1:steps
        k = 0
        for (i,t) in enumerate(genes)
            t.nparams == 0 && continue
            x = view(w.columns,:,i)
            saved === nothing || copyto!(saved,x)
            for j in k+1:k+t.nparams
                v = p[j]
                h = 5e-6 * max(abs(v),1.0)
                column = view(J,:,j)
                p[j] = v+h
                hi = perturbed_residual!(column,f,t,p,k,w,x)
                p[j] = v-h
                lo = perturbed_residual!(w.errors,f,t,p,k,w,x)
                p[j] = v
                hi && lo || return Offspring(genes,p,loss)
                column .= (column .- w.errors) ./ (2h)
            end
            saved === nothing || copyto!(x,saved)
            k += t.nparams
        end
        G, g = J' * J, J' * r
        all(isfinite,G) && all(isfinite,g) || break
        scale = Diagonal(max.(diag(G),1e-20))
        improved = false
        for _ in 1:6
            candidate = p - damped_step(G,g,scale,damping)
            ok = projected_residual!(w.errors,f,genes,candidate,w)
            value = ok ? mean(abs2,w.errors) : Inf
            if value < loss
                copyto!(r,w.errors)
                p, loss = candidate, value
                damping = max(damping / 6, 1e-10)
                improved = true
                break
            end
            damping *= 10
        end
        (!improved || loss < 1e-29) && break
    end
    return Offspring(genes,p,loss)
end

function mutate_gene(rng, a, pool; high_frequency=false, side=nothing, op=rand(rng,pool.ops))
    if op in (:log, :sqrt, :inv)
        x = side === nothing ? a : binary(:add,a,side)
        bias = pool.shift
        return unary(op,rand(rng) < 0.8 ? affine(:offset,x,bias) : affine(:phase,x,bias + rand(rng)))
    end
    k = if op === :exp
        rand(rng,(-1.0,-0.5,0.5,1.0))
    elseif high_frequency && rand(rng) < 0.5
        Float64(rand(rng,4:24))
    else
        rand(rng,(1.0,2.0,3.0))
    end
    x = affine(:scale,a,k)
    if side !== nothing
        x = binary(:add,x,side)
    elseif op !== :exp && (high_frequency || rand(rng) < 0.08)
        x = affine(:phase,x,0.0)
    end
    return unary(op,x)
end

function inherit_gene(t, p, offset)
    t.nparams == 0 && return t
    a = inherit_gene(t.a,p,offset)
    b = isnothing(t.b) ? nothing : inherit_gene(t.b,p,offset+t.a.nparams)
    value = t.op in (:scale,:phase,:power) ? p[offset+t.nparams] : t.value
    return Gene(t.op,a,b,value,t.nparams,t.nodes)
end

function inherit_child(child)
    result = Gene[]
    k = 0
    for t in child.genes
        push!(result,inherit_gene(t,child.p,k))
        k += t.nparams
    end
    return result
end

mutable struct MatingPool
    sample::FitnessSample
    leaves::Vector{Gene}
    ops::Vector{Symbol}
    donors::Vector{Gene}
    elite::Vector{Offspring}
    seen::Set{UInt}
    maxsize::Int
    shift::Float64
end

function mating_pool(f, ids, ops, donors, maxsize)
    return MatingPool(f,terminal.(ids),ops,donors,Offspring[],Set{UInt}(),maxsize,
        max(1.0,ceil(maximum(abs,f.X[:,ids]))))
end

function select_gene(rng, pool)
    if !isempty(pool.elite) && rand(rng) < 0.6
        i = min(rand(rng,eachindex(pool.elite)),rand(rng,eachindex(pool.elite)))
        return rand(rng,inherit_child(pool.elite[i]))
    end
    return rand(rng,pool.donors)
end

function twig(rng,pool,x)
    high = length(pool.leaves) == 1 && rand(rng)<0.55
    if rand(rng) < 0.22
        x = binary(:multiply,x,rand(rng) < 0.65 ? x : rand(rng,pool.leaves))
    end
    return mutate_gene(rng,x,pool;high_frequency=high)
end

function alter_subtree(rng, pool, t)
    x = rand(rng,pool.leaves)
    if t.op == :multiply || t.op == :add
        left = rand(rng,Bool)
        a,b = left ? (t.a,t.b) : (t.b,t.a)
        return binary(t.op,alter_subtree(rng,pool,a),b)
    elseif t.op == :variable
        return rand(rng,Bool) ? x : twig(rng,pool,x)
    elseif rand(rng) < 0.35
        return mutate_gene(rng,t,pool)
    end
    if t.op in (:scale,:phase,:offset)
        return affine(t.op,alter_subtree(rng,pool,t.a),t.value)
    end
    return rand(rng,Bool) ? unary(t.op,alter_subtree(rng,pool,t.a)) : twig(rng,pool,x)
end

function breed_elite(rng,pool)
    idx = min(rand(rng,eachindex(pool.elite)),rand(rng,eachindex(pool.elite)))
    genes = inherit_child(pool.elite[idx])
    i = rand(rng,eachindex(genes))
    t = genes[i]
    x = rand(rng,pool.leaves)
    u = rand(rng)
    if u < 0.36
        genes[i] = alter_subtree(rng,pool,t)
    elseif u < 0.6
        genes[i] = binary(:multiply,t,twig(rng,pool,x))
    elseif u < 0.8 && length(genes) < length(pool.leaves)
        push!(genes,twig(rng,pool,x))
    else
        genes[i] = twig(rng,pool,x)
    end
    return genes
end

function reproduce(rng, pool)
    leaves = pool.leaves
    x,y = rand(rng,leaves),rand(rng,leaves)
    if length(leaves)>1 && x == y
        y = rand(rng,leaves)
    end
    !isempty(pool.elite) && rand(rng) < 0.22 && return breed_elite(rng,pool)
    a = rand(rng)<0.15 ? select_gene(rng,pool) : twig(rng,pool,x)
    u = rand(rng)
    if u < 0.15
        a = mutate_gene(rng,a,pool)
        return [rand(rng)<0.35 ? a : mutate_gene(rng,a,pool)]
    elseif u < 0.29
        a = mutate_gene(rng,y,pool;side=a)
        return rand(rng,Bool) ? [a] : [binary(:multiply,a,twig(rng,pool,x))]
    elseif u < 0.36
        t = rand(rng,Bool) ? x : binary(:multiply,x,x)
        s = t === x ? y : binary(:multiply,y,y)
        a = mutate_gene(rng,t,pool;side=s)
        return [binary(:multiply,a,twig(rng,pool,rand(rng,Bool) ? x : y))]
    end
    b = twig(rng,pool,y)
    if rand(rng)<0.55
        a = mutate_gene(rng,a,pool)
        if rand(rng)<0.45
            a = mutate_gene(rng,a,pool)
        end
    end
    if u < 0.72
        return [binary(:multiply,a,b)]
    elseif u < 0.78
        return [a,binary(:multiply,a,y)]
    end
    return [a,b]
end

function add_candidate!(batch, pool, genes)
    sum(t -> t.nodes+1,genes) <= pool.maxsize || return
    free = size(pool.sample.design,2) + sum(t -> 1+t.nparams,genes)
    3 * free <= 2 * length(pool.sample.y) || return
    key = hash(genes)
    key in pool.seen && return
    push!(pool.seen,key)
    child = evaluate_child(pool.sample,genes)
    child === nothing || push!(batch,child)
    return nothing
end

function count_links(t)
    t.op === :variable && return 0
    t.b !== nothing && return count_links(t.a) + count_links(t.b)
    return count_links(t.a) + !(t.op in (:phase,:offset,:scale))
end

function replace_link(rng,pool,t,idx,op)::Gene
    if t.b !== nothing
        n = count_links(t.a)
        if idx <= n
            return binary(t.op,replace_link(rng,pool,t.a,idx,op),t.b)
        end
        return binary(t.op,t.a,replace_link(rng,pool,t.b,idx-n,op))
    elseif t.op in (:phase,:offset,:scale)
        return affine(t.op,replace_link(rng,pool,t.a,idx,op),t.value)
    elseif idx > 1
        return unary(t.op,replace_link(rng,pool,t.a,idx-1,op))
    end
    a = t.a.op in (:phase,:offset,:scale) ? t.a.a : t.a
    a.op === :scale && (a=a.a)
    if a.op === :add && a.a.op === :scale
        return mutate_gene(rng,a.a.a,pool;op,side=a.b)
    end
    return mutate_gene(rng,a,pool;op)
end

function mix_links!(batch, pool, rng, genes)
    sites = [(i,j) for (i,t) in enumerate(genes) for j in 1:count_links(t)]
    length(sites) >= 2 || return
    a = popat!(sites,rand(rng,eachindex(sites)))
    b = rand(rng,sites)
    for u in pool.ops
        g = copy(genes)
        g[a[1]] = replace_link(rng,pool,g[a[1]],a[2],u)
        for v in pool.ops
            h = copy(g)
            h[b[1]] = replace_link(rng,pool,h[b[1]],b[2],v)
            add_candidate!(batch,pool,h)
        end
    end
end

function branch_shape(t::Gene)::UInt
    t.op === :variable && return hash(t.value,hash(t.op))
    left = branch_shape(t.a)
    t.b === nothing && return hash(left,hash(t.op))
    right = branch_shape(t.b)
    return hash(minmax(left,right),hash(t.op))
end

function retain_elite!(elite,child)
    signature = sum(branch_shape,child.genes)
    i = findfirst(t -> length(t.genes)==length(child.genes) && sum(branch_shape,t.genes)==signature,elite)
    if i === nothing
        push!(elite,child)
    elseif child.loss < elite[i].loss
        elite[i] = child
    else
        return elite
    end
    sort!(elite;by=t->t.loss)
    length(elite)>16 && pop!(elite)
    return elite
end

function semantic_tournament!(pool, rng, n; inherited=nothing)
    batch = Offspring[]
    for i in 1:n
        if inherited !== nothing && i <= n ÷ 4
            donor = twig(rng,pool,rand(rng,pool.leaves))
            genes = i % 3 == 0 ? [alter_subtree(rng,pool,inherited)] :
                i % 3 == 1 ? [binary(:multiply,inherited,donor)] : [inherited,donor]
        else
            genes = reproduce(rng,pool)
        end
        add_candidate!(batch,pool,genes)
    end
    isempty(batch) && return nothing
    if length(pool.sample.basis) <= length(pool.leaves) && !isempty(pool.elite)
        champion = inherit_child(first(pool.elite))
        for _ in 1:8
            genes = copy(champion)
            donor = rand(rng,inherit_child(rand(rng,pool.elite)))
            if length(genes) < 3 && rand(rng,Bool)
                push!(genes,donor)
            else
                genes[rand(rng,eachindex(genes))] = donor
            end
            add_candidate!(batch,pool,genes)
        end
    end
    choice = rand(rng)
    template = if choice < 0.4 && !isempty(pool.elite)
        inherit_child(rand(rng,pool.elite))
    elseif choice < 0.7
        argmin(c->c.loss,batch).genes
    else
        rand(rng,batch).genes
    end
    start = length(batch) + 1
    mix_links!(batch,pool,rng,template)
    sibling = start <= length(batch) ? argmin(c->c.loss,view(batch,start:length(batch))) : nothing
    sort!(batch;by=c->c.loss)
    for child in batch
        length(child.genes) == 1 || continue
        t = only(child.genes)
        t.nodes <= 10 || continue
        if length(pool.donors) < 128
            push!(pool.donors,t)
        else
            pool.donors[rand(rng,eachindex(pool.donors))] = t
        end
    end
    best = first(batch)
    finalists = batch[1:min(3,length(batch))]
    sibling !== nothing && !(sibling in finalists) && push!(finalists,sibling)
    for candidate in finalists
        refined = improve_child(pool.sample,candidate,9)
        refined.loss < best.loss && (best=refined)
        best.loss < 1e-26 && break
    end
    retain_elite!(pool.elite,best)
    return best
end
