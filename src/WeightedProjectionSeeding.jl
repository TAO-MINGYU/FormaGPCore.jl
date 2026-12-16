using LinearAlgebra: dot, norm
using ..CoreModule: ComplexityMapping, square

struct ProjectionColumn{N}
    tree::N
    values::Vector{Float64}
end

mutable struct ProjectionSpace{N}
    terms::Vector{ProjectionColumn{N}}
    basis::Vector{Vector{Float64}}
    residual::Vector{Float64}
    original_loss::Float64
    loss::Float64
    best::Union{Nothing,ProjectionColumn{N}}
end

function _projection_space(terms, weights, target)
    basis = Vector{Float64}[]
    residual = copy(target)
    for term in terms
        q = weights .* term.values
        q .-= dot(q, weights) .* weights
        scale = norm(q)
        for other in basis
            q .-= dot(q, other) .* other
        end
        length_q = norm(q)
        length_q > 1e-7 * scale || return nothing
        q ./= length_q
        push!(basis, q)
        residual .-= dot(q, residual) .* q
    end
    loss = dot(residual, residual)
    return ProjectionSpace(terms, basis, residual, loss, loss, nothing)
end

function _screen_column!(spaces, tree, values, weights, buffer, options)
    @. buffer = weights * values
    center = dot(buffer, weights)
    @. buffer -= center * weights
    variance = dot(buffer, buffer)
    isfinite(variance) && variance > eps(Float64) * center^2 || return
    saved = nothing
    penalty = 0.0
    for space in spaces
        partial = variance
        for q in space.basis
            partial -= dot(buffer, q)^2
        end
        partial > 1e-10 * variance || continue
        loss = space.original_loss - dot(buffer, space.residual)^2 / partial
        loss < space.loss || continue
        if loss > 0
            if iszero(penalty)
                n = length(weights)
                penalty = compute_complexity(tree, options) * log(n) / n
            end
            loss *= 1 + penalty
        end
        if loss < space.loss - 1e-12 * space.original_loss
            saved === nothing && (saved = ProjectionColumn(tree, copy(values)))
            space.best = saved
            space.loss = loss
        end
    end
end

function _projection_link(column, op, f, node)
    return ProjectionColumn(node(; op, l=column.tree), f.(column.values))
end

function _projection_atoms(X, features_used, node, ::Type{T}, unary, options) where {T}
    features = [ProjectionColumn(node(T; feature=i), X[i, :]) for i in features_used]
    atoms = copy(features)
    for (op, f) in unary, a in features
        term = _projection_link(a, op, f, node)
        all(isfinite, term.values) || continue
        push!(atoms, term)
        if f === safe_sqrt || f === safe_log
            for (outer, g) in unary
                g in (sin, cos) && push!(atoms, _projection_link(term, outer, g, node))
            end
        end
    end
    sort!(atoms; by=a -> compute_complexity(a.tree, options))
    return first(atoms, 96)
end

function _projection_scan!(spaces, atoms, weights, ops, node, options, deadline_ns, limit;
    deeper=false, interactions=false, direct=nothing)
    buffer, link, pair, triple = ntuple(_ -> similar(weights), 4)
    scanned = Ref(0)
    raw = interactions ? first(filter(a -> iszero(a.tree.degree), atoms), 6) : eltype(atoms)[]
    function modulate(tree, values)
        for a in raw
            scanned[] >= limit && return
            scanned[] += 1
            broadcast!(*, triple, a.values, values)
            product = node(; op=ops.multiply, l=a.tree, r=tree)
            _screen_column!(spaces, product, triple, weights, buffer, options)
        end
    end
    function offer(tree, values; products=false)
        scanned[] += 1
        all(isfinite, values) || return
        _screen_column!(spaces, tree, values, weights, buffer, options)
        products && modulate(tree, values)
        for (op, f) in ops.unary
            scanned[] >= limit && return
            scanned[] += 1
            broadcast!(f, link, values)
            linked = node(; op, l=tree)
            _screen_column!(spaces, linked, link, weights, buffer, options)
            products && modulate(linked, link)
        end
    end
    for a in atoms
        scanned[] >= limit && return scanned[]
        scanned[] += 1
        _screen_column!(spaces, a.tree, a.values, weights, buffer, options)
    end
    small = deeper ? first(atoms, 16) : eltype(atoms)[]
    for (i, a) in enumerate(atoms), (j, b) in enumerate(atoms)
        time_ns() < deadline_ns || return scanned[]
        for (op, f) in ops.binary
            scanned[] >= limit && return scanned[]
            i > j && f in (+, *) && continue
            broadcast!(f, pair, a.values, b.values)
            tree = node(; op, l=a.tree, r=b.tree)
            if direct !== nothing
                error = sum(k -> (pair[k] - direct.y[k])^2, eachindex(pair))
                if error < direct.loss[]
                    direct.tree[] = tree
                    direct.loss[] = error
                end
            end
            products = interactions && i <= 16 && j <= 16
            offer(tree, pair; products)
            if i <= length(small) && j <= length(small)
                for c in small, (outer, g) in ops.binary
                    scanned[] >= limit && return scanned[]
                    broadcast!(g, triple, pair, c.values)
                    offer(node(; op=outer, l=tree, r=c.tree), triple)
                end
            end
        end
    end
    return scanned[]
end

function _projection_tree(terms, coefficients, node, ::Type{T}, ops) where {T}
    plus(a, b) = node(; op=ops.add, l=a, r=b)
    times(a, b) = node(; op=ops.multiply, l=a, r=b)
    number(a) = node(; val=T(a))
    scale(a, x) = abs(a - 1) < 1e-9 ? x : times(number(a), x)
    offset = first(coefficients)
    tree = iszero(offset) ? nothing : number(offset)
    trees = [t.tree for t in terms]
    gains = coefficients[2:end]
    for i in eachindex(trees)
        t = trees[i]
        !iszero(gains[i]) && t.degree == 2 && t.op == ops.multiply || continue
        for j in eachindex(trees)
            (i == j || iszero(gains[j])) && continue
            v = trees[j]
            if v == t.l || v == t.r
                other = v == t.l ? t.r : t.l
                trees[i] = times(v, plus(number(gains[j]), scale(gains[i], other)))
                gains[i], gains[j] = 1, 0
                break
            end
        end
    end
    for (a, term) in zip(gains, trees)
        iszero(a) && continue
        part = scale(a, term)
        tree = tree === nothing ? part : plus(tree, part)
    end
    return tree
end

function _projection_fit(dataset::Dataset{T}, options, terms, weights, y, ops, work; outer=0) where {T}
    design = hcat(weights, (weights .* t.values for t in terms)...)
    fit = _full_rank_fit(design)
    fit === nothing && return nothing, work
    response = weights .* y
    coefficients = fit \ response
    all(isfinite, coefficients) || return nothing, work
    residual = sum(abs2, design * coefficients - response)
    if dataset.weights === nothing && residual > 0
        free = collect(eachindex(coefficients))
        n = length(response)
        allowance = residual * log(n) / n
        for i in eachindex(coefficients)
            fixed = clamp(round(coefficients[i]), -1., 1.)
            fixed == coefficients[i] && continue
            other = filter(!=(i), free)
            trial = copy(coefficients)
            trial[i] = fixed
            trial[other] .= 0
            if !isempty(other)
                reduced = view(design, :, other)
                trial[other] = qr(reduced, ColumnNorm()) \ (response - design * trial)
            end
            error = sum(abs2, design * trial - response)
            error <= residual + allowance || continue
            coefficients, free, residual = trial, other, error
        end
    end
    tolerance = 1e-9 * norm(response)
    for (i, column) in enumerate(eachcol(design))
        abs(coefficients[i]) * norm(column) <= tolerance && (coefficients[i] = 0)
    end
    tree = _projection_tree(terms, coefficients, constructorof(options.node_type), T, ops)
    tree === nothing && return nothing, work
    if outer == -1
        node = constructorof(options.node_type)
        tree = node(; op=ops.divide, l=node(; val=one(T)), r=tree)
    elseif outer != 0
        tree = constructorof(options.node_type)(; op=outer, l=tree)
    end
    size = compute_complexity(tree, options)
    check_constraints(tree, dataset, options, options.maxsize, size) || return nothing, work
    return _score_initial_seed(dataset, options, tree, size, work; max_relative_loss=0.05)
end

function _projection_partners(atoms::Vector{ProjectionColumn{N}}, weights, target,
    fixed=eltype(atoms)[]) where {N}
    primary = _projection_space(fixed, weights, target)
    primary === nothing && return ProjectionSpace{N}[]
    spaces = [primary]
    for atom in atoms
        space = _projection_space([fixed; atom], weights, target)
        space === nothing || push!(spaces, space)
    end
    return spaces
end

include("PhaseProjection.jl")
include("SparseRatioProjection.jl")
include("AdaptiveProjection.jl")

function weighted_projection_seed(dataset::Dataset{T}, options::AbstractOptions;
    alternates=nothing, deadline_ns=Inf, remaining=something(options.max_evals, Inf)) where {T}
    remaining > 1 && time_ns() < deadline_ns || return nothing, 0.0
    _ordinary_seed_problem(dataset, options; allow_weights=true) || return nothing, 0.0
    mapping = options.complexity_mapping
    mapping isa ComplexityMapping || return nothing, 0.0
    dataset.nfeatures >= 1 && dataset.n >= 24 || return nothing, 0.0
    bin, una = options.operators.binops, options.operators.unaops
    add, multiply = findfirst(==(+), bin), findfirst(==(*), bin)
    (add === nothing || multiply === nothing) && return nothing, 0.0
    binary = [(i, f) for (i, f) in enumerate(bin) if f in (+, -, *, /)]
    unary = [(i, f) for (i, f) in enumerate(una) if f in (sin, cos, safe_sqrt, square, safe_log, exp)]
    ops = (; add, multiply, divide=findfirst(==(/), bin), binary, unary)
    sample_size = dataset.weights === nothing ? 192 : 512
    rows = round.(Int, range(1, dataset.n; length=min(sample_size, dataset.n)))
    weights = dataset.weights === nothing ? ones(length(rows)) : Float64.(dataset.weights[rows])
    all(>=(0), weights) && sum(weights) > 0 || return nothing, 0.0
    weights .= sqrt.(weights ./ sum(weights))
    y = Float64.(dataset.y[rows])
    target = weights .* y
    target .-= dot(target, weights) .* weights
    node = constructorof(options.node_type)
    X = Float64.(dataset.X[:, rows])
    all(isfinite, X) && all(isfinite, target) || return nothing, 0.0
    active = dataset.nfeatures <= 8 ? axes(X, 1) : interaction_features(permutedims(X), target)
    isempty(active) && return nothing, 0.0
    atoms = _projection_atoms(X, active, node, T, unary, options)
    if length(active) <= 3 && !isempty(unary) && !isfinite(remaining)
        raw = filter(a -> a.tree.degree == 0, atoms)
        waves = filter(a -> a.tree.degree == 1 && a.tree.l.degree == 0 &&
            any(pair -> first(pair) == a.tree.op && last(pair) in (sin, cos), unary), atoms)
        for a in raw, b in waves
            a.tree == b.tree.l && continue
            tree = node(; op=multiply, l=a.tree, r=b.tree)
            push!(atoms, ProjectionColumn(tree, a.values .* b.values))
        end
    end
    partners = copy(atoms)
    if !isempty(unary)
        raw = first(filter(a -> iszero(a.tree.degree), atoms), 6)
        if length(active) <= 3 && !isfinite(remaining)
            for (i, a) in enumerate(waves), b in view(waves, 1:i-1)
                tree = node(; op=multiply, l=a.tree, r=b.tree)
                push!(partners, ProjectionColumn(tree, a.values .* b.values))
            end
        end
        for (i, a) in enumerate(raw), b in view(raw, 1:i-1)
            tree = node(; op=add, l=a.tree, r=b.tree)
            push!(partners, ProjectionColumn(tree, a.values .+ b.values))
        end
    end
    spaces = _projection_partners(partners, weights, target)
    fraction = length(rows) / dataset.n
    members = PopMember[]
    work = 0.0
    links = _inverse_responses(y, una)
    if ops.divide !== nothing && all(!iszero, y)
        push!(links, (-1, inv.(y)))
    end
    for pass in 1:3
        limit = floor((remaining - work - 1) / fraction)
        limit > 0 || break
        original = length(spaces)
        linked = Tuple{Int,Vector{Float64},UnitRange{Int}}[]
        if pass == 1
            for (outer, z) in Iterators.drop(links, 1)
                u = weights .* z
                u .-= dot(u, weights) .* weights
                isfinite(norm(u)) && norm(u) > 0 || continue
                start = length(spaces) + 1
                append!(spaces, _projection_partners(first(atoms, 16), weights, u))
                push!(linked, (outer, z, start:length(spaces)))
            end
        end
        direct = pass == 1 && dataset.weights === nothing ?
            (; y, loss=Ref(0.01 * length(y) * sum(abs2, target)), tree=Ref{Union{Nothing,typeof(first(atoms).tree)}}(nothing)) : nothing
        work += fraction * _projection_scan!(
            spaces, atoms, weights, ops, node, options, deadline_ns, limit; deeper=pass == 2,
            interactions=pass == 1 && !isempty(unary) && !isfinite(remaining), direct
        )
        if direct !== nothing && direct.tree[] !== nothing && work + 1 <= remaining
            tree = direct.tree[]
            cost = compute_complexity(tree, options)
            if check_constraints(tree, dataset, options, options.maxsize, cost)
                member, work = _score_initial_seed(dataset, options, tree, cost, work; max_relative_loss=0.01)
                member === nothing || push!(members, member)
            end
        end
        for (outer, z, indices) in linked
            work + 1 <= remaining || break
            best = argmin(s -> s.loss, view(spaces, indices))
            best.best === nothing && continue
            best.loss <= 0.01 * spaces[first(indices)].original_loss || continue
            terms = [best.terms; best.best]
            member, work = _projection_fit(dataset, options, terms, weights, z, ops, work; outer)
            member === nothing || push!(members, member)
        end
        resize!(spaces, original)
        sort!(spaces; by=s -> s.loss)
        next = eltype(spaces)[]
        for space in spaces
            work + 1 <= remaining || break
            space.best === nothing && continue
            terms = [space.terms; space.best]
            member, work = _projection_fit(dataset, options, terms, weights, y, ops, work)
            member !== nothing && push!(members, member)
            if pass == 1 && (isempty(space.terms) || length(next) < 8)
                extra = _projection_space(terms, weights, target)
                extra === nothing || push!(next, extra)
            end
        end
        any(m -> m.loss <= max(1e-18, 256 * eps(T)^2) * dataset.baseline_loss, members) && break
        time_ns() < deadline_ns || break
        if pass == 1
            work = _sparse_ratios!(members, atoms, weights, y, dataset, options, ops,
                deadline_ns, remaining, work)
            work = _phase_projection!(members, atoms, X, weights, target, y, dataset, options,
                ops, deadline_ns, remaining, work)
            if !any(m -> m.loss <= max(1e-18, 16 * eps(T)^2) * dataset.baseline_loss, members)
                work = _adaptive_projection!(members, atoms, y, dataset, options, ops,
                    deadline_ns, remaining, work)
            end
            any(m -> m.loss <= max(1e-18, 256 * eps(T)^2) * dataset.baseline_loss, members) && break
        end
        if pass == 2
            strongest = first(spaces)
            strongest.best === nothing && break
            next = _projection_partners(atoms, weights, target, [strongest.best])
        end
        isempty(next) && break
        spaces = next
    end
    isempty(members) && return nothing, work
    sort!(members; by=m -> (m.loss, compute_complexity(m, options)))
    if alternates !== nothing
        seen = Set([compute_complexity(first(members), options)])
        for member in Iterators.drop(members, 1)
            length(alternates) >= options.populations - 1 && break
            size = compute_complexity(member, options)
            size in seen && continue
            push!(seen, size)
            push!(alternates, member)
        end
    end
    return first(members), work
end
