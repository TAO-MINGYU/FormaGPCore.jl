struct AdaptiveTerm
    op::Symbol
    index::Int
    argument::Int
    factor::Int
    start::Vector{Float64}
    denominator::Int
    secondary::Int
end

AdaptiveTerm(op, index, argument, factor, start, denominator=0) =
    AdaptiveTerm(op, index, argument, factor, start, denominator, 0)

_initial_parameters(t::AdaptiveTerm) = t.start

function _short_column(P, t::AdaptiveTerm, p; derivatives=false)
    x = view(P, :, t.argument)
    t.op === :id && return x, ()
    bias = length(p) == 1 ? 0.0 : p[2]
    z = p[1] .* x .+ bias
    if t.secondary > 0
        z .+= p[3] .* view(P, :, t.secondary)
    elseif t.denominator > 0
        denom = view(P, :, t.denominator) .+ p[3]
        z ./= denom
    end
    v = _link_value.(t.op, z)
    g = derivatives ? _link_slope.(t.op, z, v) : nothing
    if t.factor > 0
        u = view(P, :, t.factor)
        v .*= u
        derivatives && (g .*= u)
    end
    derivatives || return v, nothing
    if t.secondary > 0
        return v, (g .* x, g, g .* view(P, :, t.secondary))
    elseif t.denominator > 0
        g ./= denom
        return v, (g .* x, g, -g .* z)
    end
    return v, length(p) == 1 ? (g .* x,) : (g .* x, g)
end

function _adaptive_library(P, ops, factors, limit, d)
    starts = Tuple{Symbol,Int,Vector{Float64}}[]
    for (i, f) in ops.unary
        if f in (sin, cos)
            for scale in (1., 2., 3., 4.5, 6., 8., 10.)
                push!(starts, (f === sin ? :sin : :cos, i, [scale, 0.]))
            end
        elseif f === exp
            for scale in (-3., -1., 1., 3.)
                push!(starts, (:exp, i, [scale]))
            end
        elseif f in (safe_sqrt, safe_log)
            for scale in (-0.8, 0.8)
                push!(starts, (f === safe_log ? :log : :sqrt, i, [scale, 1.]))
            end
        end
    end
    if ops.divide !== nothing
        for scale in (-0.8, 0.8)
            push!(starts, (:inv, ops.divide, [scale, 1.]))
        end
    end
    terms = [AdaptiveTerm(:id, 0, i, 0, Float64[]) for i in axes(P, 2)]
    links = unique([(op, index) for (op,index,_) in starts if op in (:sin, :cos, :exp)])
    if ops.divide !== nothing && 2 <= d <= 5
        for j in 1:(d+d*(d+1)÷2), i in 1:d, (op,index) in links
            j == i && continue
            z = view(P,:,j)
            bias = max(0.3, 0.3 - minimum(z))
            radius = maximum(abs, view(P,:,i) ./ (z .+ bias))
            radius > 0 || continue
            for r in (op === :exp ? (-2., 2.) : (1.5, 3., 6., 9., 12.)), k in (op === :exp ? (0:d) : (0:0))
                length(terms) >= limit && break
                push!(terms, AdaptiveTerm(op, index, i, k, [r/radius, 0., bias], j))
            end
        end
    end
    for i in axes(P, 2), (op, index, p) in starts
        length(terms) >= limit && break
        push!(terms, AdaptiveTerm(op, index, i, 0, p))
    end
    if 1 <= d <= 6
        for i in 1:d, j in i+1:(d+d*(d+1)÷2), (op, index) in links
            for a in (op === :exp ? (-1., 1.) : (1., 3., 6.)), b in (-2., -0.6, 0.6, 2.)
                length(terms) >= limit && break
                push!(terms, AdaptiveTerm(op, index, i, 0, [a, 0., b], 0, j))
            end
        end
    end
    for i in axes(P, 2), (op, index, p) in starts, j in Iterators.drop(factors, 1)
        length(terms) >= limit && break
        push!(terms, AdaptiveTerm(op, index, i, j, p))
    end
    D = Matrix{Float64}(undef, size(P, 1), length(terms))
    for (i, t) in enumerate(terms)
        column = view(D, :, i)
        column .= first(_short_column(P, t, t.start))
        column .-= mean(column)
        magnitude = norm(column)
        magnitude > 1e-12 ? (column ./= magnitude) : fill!(column, 0.)
    end
    return terms, D
end

function _distinct_partners(scores, terms, plain, n)
    top = partialsortperm(scores, 1:min(3, length(scores)); rev=true)
    best = Dict{Symbol,Int}()
    for j in plain
        op = terms[j].op
        prior = get(best, op, 0)
        if prior == 0 || scores[j] > scores[prior]
            best[op] = j
        end
    end
    alternatives = sort!(collect(values(best)); by=j -> (-scores[j], j))
    return first(unique([top; alternatives]), n)
end

function _polynomial_partners(D, terms, scores, polynomial)
    candidates = findall(t -> t.op !== :id && t.argument <= polynomial &&
        (t.factor == 0 || t.denominator == 0 && t.op in (:inv, :exp, :sqrt, :log)), terms)
    isempty(candidates) && return Vector{AdaptiveTerm}[]
    cross = D[:,candidates]' * view(D, :, 1:polynomial)
    ranked = Tuple{Float64,Int,Int}[]
    for (i, c) in zip(candidates, eachrow(cross))
        gains = (scores[1:polynomial] .- scores[i] .* c).^2 ./ max.(1 .- c.^2, 1e-10)
        for j in partialsortperm(gains, 1:min(3, polynomial); rev=true)
            score = scores[i]^2 + gains[j]
            score > 0.92 && push!(ranked, (score, i, j))
        end
    end
    sort!(ranked; by=first, rev=true)
    unique!(x -> (terms[x[2]].op, terms[x[2]].argument, terms[x[2]].denominator, terms[x[2]].secondary, terms[x[2]].factor, x[3]), ranked)
    groups = Vector{AdaptiveTerm}[]
    base = view(D, :, 1:polynomial)
    plain = filter(r -> terms[r[2]].secondary == terms[r[2]].denominator == terms[r[2]].factor == 0, ranked)
    diverse = unique(r -> (terms[r[2]].op, r[3]), plain)
    if polynomial == 3
        for i in candidates
            t = terms[i]
            t.argument == 1 && t.secondary == t.factor == 0 && t.op in (:exp, :inv, :log, :sqrt) || continue
            for j in 1:polynomial
                push!(groups, terms[[i, j]])
            end
        end
    end
    for (_, i, j) in unique([first(ranked, 24); first(diverse, 24)])
        push!(groups, terms[[i, j]])
        length(groups) <= 24 && polynomial >= 2 || continue
        A = D[:, [i, j]]
        fit = qr(A, ColumnNorm())
        projection = fit \ base
        remainder = base - A * projection
        residual = scores[1:polynomial] - projection' * scores[[i, j]]
        gains = residual.^2 ./ max.(vec(sum(abs2, remainder; dims=1)), 1e-10)
        gains[j] = 0
        k = argmax(gains)
        gains[k] > 1e-10 && push!(groups, terms[[i, j, k]])
    end
    return groups
end

function _adaptive_groups(D, terms, P, target, quota, deadline_ns, polynomial)
    y = target / norm(target)
    scores = D' * y
    plain = findall(t -> t.secondary == t.denominator == t.factor == 0, terms)
    chosen = Int[]
    seen = Set{Tuple{Symbol,Int,Int,Int,Int}}()
    for i in sortperm(abs.(scores); rev=true)
        t = terms[i]
        key = (t.op, t.argument, t.factor, t.denominator, t.secondary)
        key in seen && continue
        push!(seen, key)
        push!(chosen, i)
        length(chosen) >= 20 && break
    end
    crosses = D' * D[:, chosen]
    groups = Vector{AdaptiveTerm}[]
    pairs = Tuple{Float64,Int,Int}[]
    for (i, cross) in zip(chosen, eachcol(crosses))
        t = terms[i]
        t.op !== :id && length(groups) < 6 && push!(groups, [t])
        gain = (scores .- scores[i] .* cross).^2 ./ max.(1 .- cross.^2, 1e-10)
        for j in partialsortperm(gain, 1:min(3, length(gain)); rev=true)
            t.op === :id && terms[j].op === :id && continue
            push!(pairs, (scores[i]^2 + gain[j], min(i,j), max(i,j)))
        end
    end
    unique!(p -> (p[2],p[3]), pairs)
    for (score, i, j) in Iterators.take(sort!(pairs; by=first, rev=true), 20)
        score > 0.8 || break
        push!(groups, terms[[i,j]])
    end
    used = 0
    for starter in first(groups, 6)
        length(starter) == 1 || break
        used + 18 <= quota && time_ns() < deadline_ns || break
        loss, _, params, calls = _refine_additive(P, target, starter, 16, deadline_ns)
        used += calls
        1e-12 < loss < 0.35 || continue
        t = first(starter)
        fitted = AdaptiveTerm(t.op, t.index, t.argument, t.factor, only(params), t.denominator, t.secondary)
        v = first(_short_column(P, fitted, only(params)))
        v .-= mean(v)
        norm(v) > 1e-12 || continue
        v ./= norm(v)
        cross = D' * v
        gain = (scores .- dot(y, v) .* cross).^2 ./ max.(1 .- cross.^2, 1e-10)
        for j in _distinct_partners(gain, terms, plain, 8)
            push!(groups, [fitted, terms[j]])
        end
    end
    polynomial > 0 && append!(groups, _polynomial_partners(D, terms, scores, polynomial))
    return groups, used
end

function _residual_partner(P, target, group, p, gain, D, terms, polynomial)
    A = hcat((first(_short_column(P, t, a)) for (t, a) in zip(group, p))...)
    residual = target .- gain[1] .- A * gain[2:end]
    A .-= mean(A; dims=1)
    basis = view(D, :, 1:polynomial)
    orthogonal = basis - A * (qr(A, ColumnNorm()) \ basis)
    energy = vec(sum(abs2, orthogonal; dims=1))
    scores = (orthogonal' * residual).^2 ./ max.(energy, 1e-10)
    reduction, j = findmax(scores)
    reduction > 0.2 * dot(residual, residual) || return nothing
    fitted = [AdaptiveTerm(t.op, t.index, t.argument, t.factor, a, t.denominator, t.secondary)
              for (t, a) in zip(group, p)]
    return [fitted; terms[j]]
end

function _adaptive_tree(dataset::Dataset{T}, options, ops, cols, scales, terms, params,
    coefficients, outer) where {T}
    node = constructorof(options.node_type)
    number(a) = node(; val=T(a))
    multiply(x, y) = node(; op=ops.multiply, l=x, r=y)
    tol = max(1e-11, eps(T))
    parts = eltype(cols)[]
    for (i, (t, p)) in enumerate(zip(terms, params))
        s = scales[t.argument]
        x = cols[t.argument]
        if t.op === :id
            coefficients[i+1] /= s
            push!(parts, x)
            continue
        end
        a = p[1] / s
        b = length(p) > 1 ? p[2] : 0.0
        if t.denominator == t.secondary == 0 && a > 0
            if t.op === :log && t.factor == 0
                coefficients[1] += coefficients[i+1] * log(a)
                a, b = 1., b / a
            elseif t.op === :sqrt
                coefficients[i+1] *= sqrt(a)
                a, b = 1., b / a
            elseif t.op === :inv
                coefficients[i+1] /= a
                a, b = 1., b / a
            end
        end
        if t.denominator > 0
            a *= scales[t.denominator]
            b *= scales[t.denominator]
        end
        arg = abs(a - 1) < tol ? x.tree : multiply(number(a), x.tree)
        if t.secondary > 0
            c = p[3] / scales[t.secondary]
            z = cols[t.secondary].tree
            abs(c - 1) > tol && (z = multiply(number(c), z))
            arg = node(; op=ops.add, l=arg, r=z)
        end
        abs(b) > tol && (arg = node(; op=ops.add, l=arg, r=number(b)))
        if t.denominator > 0
            c = p[3] * scales[t.denominator]
            denom = cols[t.denominator].tree
            abs(c) > tol && (denom = node(; op=ops.add, l=denom, r=number(c)))
            arg = node(; op=ops.divide, l=arg, r=denom)
        end
        tree = t.op === :inv ? node(; op=t.index, l=number(1), r=arg) :
            node(; op=t.index, l=arg)
        if t.factor > 0
            coefficients[i+1] /= scales[t.factor]
            tree = multiply(cols[t.factor].tree, tree)
        end
        push!(parts, ProjectionColumn(tree, x.values))
    end
    for i in eachindex(coefficients)
        abs(coefficients[i] - round(coefficients[i])) < tol && (coefficients[i] = round(coefficients[i]))
    end
    tree = _projection_tree(parts, coefficients, node, T, ops)
    tree === nothing && return nothing
    if outer == -1
        tree = node(; op=ops.divide, l=number(1), r=tree)
    elseif outer > 0
        tree = node(; op=outer, l=tree)
    end
    return tree
end

function _adaptive_ratio!(members, dataset::Dataset{T}, options, ops, cols, scales,
    P, terms, D, y, fraction, deadline_ns, remaining, work) where {T}
    ops.divide === nothing && return work
    node = constructorof(options.node_type)
    design = hcat(P, y)
    linear = AdaptiveTerm(:id, 0, size(design, 2), 0, Float64[])
    centered = y .- mean(y)
    norm(centered) > 0 || return work
    centered ./= norm(centered)
    energy = max.(1 .- (D' * centered).^2, 1e-10)
    simple = findall(a -> a.tree.degree <= 1, cols)
    plain = findall(t -> t.secondary == t.denominator == t.factor == 0 && t.argument <= 1 + length(simple), terms)
    width = count(c -> c.tree.degree == 0, cols)
    for i in Iterators.take(simple, 16)
        work + fraction + 1 <= remaining && time_ns() < deadline_ns || break
        z = y .* view(P, :, i) .* scales[i]
        work += fraction
        r = z .- mean(z)
        r .-= dot(r, centered) .* centered
        norm(r) > 0 || continue
        scores = (D' * (r ./ norm(r))).^2 ./ energy
        partners = _distinct_partners(scores, terms, plain, 9)
        if width == 1 && i == 1
            append!(partners, filter(k -> terms[k].argument <= 2 && terms[k].op in (:log, :sqrt, :exp), plain))
            unique!(partners)
        end
        for k in partners
            width == i == 1 || scores[k] > 0.8 || continue
            t = terms[k]
            t.op === :id && continue
            quota = min(32, floor((remaining - work - 1) / fraction))
            quota >= 2 && time_ns() < deadline_ns || return work
            loss, w, p, calls = _refine_additive(design, z, [t, linear], quota, deadline_ns)
            work += calls * fraction
            loss < 0.005 * mean(abs2, r) || continue
            top = _adaptive_tree(dataset, options, ops, cols, scales, [t], [p[1]], w[1:2], 0)
            top === nothing && continue
            bottom = node(; op=ops.add, l=cols[i].tree, r=node(; val=T(-w[3])))
            tree = node(; op=ops.divide, l=top, r=bottom)
            size = compute_complexity(tree, options)
            check_constraints(tree, dataset, options, options.maxsize, size) || continue
            member, work = _score_initial_seed(dataset, options, tree, size, work; max_relative_loss=0.002)
            member === nothing && continue
            push!(members, member)
            member.loss <= max(1e-18, 16 * eps(T)^2) * dataset.baseline_loss && return work
        end
    end
    return work
end

function _shared_factor_groups(D, terms, scores, width)
    indices = findall(t -> 1 <= t.factor <= width && t.denominator == 0, terms)
    out = [Vector{AdaptiveTerm}[] for _ in axes(scores, 2)]
    isempty(indices) && return out
    cross = D[:,indices]' * view(D,:,1:width)
    for (j, c) in enumerate(eachcol(scores))
        best = Dict{Symbol,Tuple{Float64,Int}}()
        for (r, k) in enumerate(indices)
            t = terms[k]
            i = t.factor
            u = cross[r, i]
            merit = c[i]^2 + (c[k] - u*c[i])^2 / max(1 - u^2, 1e-10)
            merit > first(get(best, t.op, (0.9, 0))) && (best[t.op] = (merit, k))
        end
        for (_, k) in sort!(collect(values(best)); rev=true)
            push!(out[j], terms[[terms[k].factor, k]])
        end
    end
    return out
end

function _adaptive_targets(cols, y, rows, unary, ops, D, terms, width)
    links = [(op, 0, 0, z) for (op, z) in _inverse_responses(y, unary)]
    if ops.divide !== nothing && all(!iszero, y)
        push!(links, (-1, 0, 0, inv.(y)))
    end
    for (i, a) in enumerate(cols)
        a.tree.degree <= 1 || continue
        if all(!iszero, a.values)
            ratio = y ./ a.values
            for (outer, z) in _inverse_responses(ratio, unary)
                push!(links, (outer, i, ops.multiply, z))
            end
            ops.divide !== nothing && all(!iszero, ratio) &&
                push!(links, (-1, i, ops.multiply, inv.(ratio)))
        end
        a.tree.degree == 0 || continue
        for (op, f) in ops.binary
            f in (+, -, /) || continue
            u = f === (+) ? y .- a.values : f === (-) ? y .+ a.values : y .* a.values
            for (outer, z) in _inverse_responses(u, unary)
                push!(links, (outer, i, op, z))
            end
        end
    end
    targets = hcat((z[rows] for (_, _, _, z) in links)...)
    targets .-= mean(targets; dims=1)
    for v in eachcol(targets)
        s = norm(v)
        isfinite(s) && s > 0 ? (v ./= s) : fill!(v, 0.)
    end
    correlations = D' * targets
    pivots = [argmax(abs.(c)) for c in eachcol(correlations)]
    crosses = D' * D[:,pivots]
    merits = zeros(length(links))
    partners = similar(pivots)
    for (j, c) in enumerate(eachcol(correlations))
        i = pivots[j]
        cross = view(crosses, :, j)
        extra = (c .- c[i] .* cross).^2 ./ max.(1 .- cross.^2, 1e-10)
        partners[j] = argmax(extra)
        merits[j] = c[i]^2 + extra[partners[j]]
    end
    order = sortperm(merits; rev=true)
    selected = unique([1; first(order, 12); findall(r -> r[2] == 0, links)])
    groups = _shared_factor_groups(D, terms, view(correlations,:,selected), width)
    for (j, offers) in zip(selected, groups)
        i, k = pivots[j], partners[j]
        terms[i].op !== :id && pushfirst!(offers, [terms[i]])
        if i != k && (terms[i].op !== :id || terms[k].op !== :id)
            push!(offers, terms[[i, k]])
        end
    end
    return collect(zip(links[selected], groups))
end

include("InteractionProjection.jl")

function _adaptive_projection!(members, atoms, y, dataset::Dataset{T}, options,
    ops, deadline_ns, remaining, work) where {T}
    dataset.weights === nothing && time_ns() < deadline_ns || return work
    isempty(ops.unary) && ops.divide === nothing && return work
    node = constructorof(options.node_type)
    raw = filter(a -> iszero(a.tree.degree), atoms)
    if length(raw) > 6
        ids = interaction_features(hcat((a.values for a in raw)...), y)
        isempty(ids) && return work
        raw = raw[ids]
    end
    cols = copy(raw)
    factors = collect(0:length(raw))
    for (i, a) in enumerate(raw), j in 1:i
        b = raw[j]
        tree = node(; op=ops.multiply, l=a.tree, r=b.tree)
        push!(cols, ProjectionColumn(tree, a.values .* b.values))
        i == j && push!(factors, length(cols))
    end
    squares = cols[factors[length(raw)+2:end]]
    for (i, square) in enumerate(squares), (j, a) in enumerate(raw)
        length(raw) > 4 && i != j && continue
        cube = node(; op=ops.multiply, l=square.tree, r=a.tree)
        push!(cols, ProjectionColumn(cube, square.values .* a.values))
    end
    polynomial = length(cols)
    for (i, a) in enumerate(raw), (j, b) in enumerate(raw), (op, f) in ops.binary
        (i == j || f === (*) || (i > j && f === (+))) && continue
        v = f.(a.values, b.values)
        all(isfinite, v) || continue
        push!(cols, ProjectionColumn(node(; op, l=a.tree, r=b.tree), v))
    end
    if length(raw) <= 3
        for a in raw, b in cols[length(raw)+1:polynomial], (op, f) in ops.binary
            f in (+, -) && b.tree.l.degree == 0 && b.tree.l != b.tree.r || continue
            push!(cols, ProjectionColumn(node(; op, l=a.tree, r=b.tree), f.(a.values, b.values)))
        end
    end
    for (i, a) in enumerate(raw), (j, b) in enumerate(raw), (op, f) in ops.binary
        i < j && f in (+, -) || continue
        tree = node(; op, l=a.tree, r=b.tree)
        if isempty(ops.unary)
            idx = findfirst(c -> c.tree == tree, cols)
            idx !== nothing && push!(factors, idx)
        elseif length(raw) <= 4
            square = node(; op=ops.multiply, l=tree, r=tree)
            push!(cols, ProjectionColumn(square, f.(a.values, b.values).^2))
        end
    end
    simple = [a for a in atoms if a.tree.degree == 1 && a.tree.l.degree == 0 &&
        any(b -> a.tree.l == b.tree, raw)]
    append!(cols, Iterators.take(simple, 16))
    if length(raw) <= 3
        for a in raw, b in simple
            product = a.values .* b.values
            all(isfinite, product) || continue
            push!(cols, ProjectionColumn(node(; op=ops.multiply, l=a.tree, r=b.tree), product))
        end
    end
    cols = first(cols, 72)
    filter!(i -> i <= length(cols), factors)
    polynomial = min(length(cols), polynomial)
    rows = round.(Int, range(1, length(y); length=min(112, length(y))))
    P = hcat((c.values[rows] for c in cols)...)
    scales = vec(maximum(abs, P; dims=1))
    scales[iszero.(scales)] .= 1
    P ./= transpose(scales)
    fraction = length(rows) / dataset.n
    limit = floor((remaining - work - 1) / fraction)
    limit >= 400 || return work
    terms, D = _adaptive_library(P, ops, factors, min(10000, 0.6 * limit), length(raw))
    work += size(D,2) * fraction
    links = _adaptive_targets(cols, y, rows, options.operators.unaops, ops, D, terms, length(raw))
    for screen in (true, false)
        time_ns() < deadline_ns && work + 1 + fraction < remaining || break
        if !screen
            work = _adaptive_ratio!(members, dataset, options, ops, cols, scales, P, terms, D,
                y[rows], fraction, deadline_ns, remaining, work)
            any(m -> m.loss <= max(1e-18, 16 * eps(T)^2) * dataset.baseline_loss, members) && return work
            work = _interaction_projection!(members, dataset, options, ops, cols, scales,
                P, terms, D, y[rows], polynomial, fraction, deadline_ns, remaining, work)
            any(m -> m.loss <= max(1e-18, 16 * eps(T)^2) * dataset.baseline_loss, members) && return work
        end
        for ((outer, carrier, combine, z), offers) in links
            time_ns() < deadline_ns && work + 1 + fraction < remaining || break
            offset, spread = mean(z[rows]), std(z[rows])
            isfinite(spread) && spread > 0 || continue
            target = (z[rows] .- offset) ./ spread
            budget = (remaining - work - 1) / fraction
            count = iszero(carrier) && iszero(outer) ? polynomial : 0
            if screen
                groups = offers
            else
                groups, used = _adaptive_groups(D, terms, P, target, budget, deadline_ns, count)
                work += used * fraction
            end
            best_loss = 0.002
            correction_loss = 0.01
            for group in groups
                quota = min(32, floor((remaining - work - 1) / fraction))
                time_ns() < deadline_ns && quota >= 2 || break
                loss, gain, p, calls = _refine_additive(P, target, group, quota, deadline_ns)
                work += fraction * calls
                if count > 0 && length(group) == 2 && 1e-12 < loss < correction_loss
                    correction_loss = loss
                    refined = _residual_partner(P, target, group, p, gain, D, terms, count)
                    refined === nothing || push!(groups, refined)
                end
                loss <= best_loss || continue
                coefficients = gain .* spread
                coefficients[1] += offset
                tree = _adaptive_tree(dataset, options, ops, cols, scales, group, p,
                    coefficients, outer)
                tree === nothing && continue
                if carrier > 0
                    tree = node(; op=combine, l=tree, r=cols[carrier].tree)
                end
                size = compute_complexity(tree, options)
                check_constraints(tree, dataset, options, options.maxsize, size) || continue
                member, work = _score_initial_seed(dataset, options, tree, size, work; max_relative_loss=0.002)
                member === nothing && continue
                best_loss = loss
                push!(members, member)
                member.loss <= max(1e-18, 16 * eps(T)^2) * dataset.baseline_loss && return work
            end
        end
    end
    return work
end
