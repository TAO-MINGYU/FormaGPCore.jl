function _phase_profile(design, H, extra, mode, target, p, gradient)
    phase = design * p
    wave = cos.(phase)
    A = hcat(H, H .* wave)
    fit = qr(A, ColumnNorm())
    coefficient = fit \ target
    residual = A * coefficient - target
    amplitude = H * view(coefficient, size(H, 2)+1:2size(H, 2))
    partner, gain = 0, 0.
    if !isempty(extra)
        B = mode === :trend ? hcat(extra, extra .* wave) : extra
        projection = fit \ B
        orthogonal = B - A * projection
        norms = vec(sum(abs2, orthogonal; dims=1))
        scores = orthogonal' * residual
        gains = scores.^2 ./ norms
        gains[norms .<= 1e-10 .* vec(sum(abs2, B; dims=1))] .= -Inf
        reduction, k = findmax(gains)
        if reduction > 0
            partner = k
            gain = -scores[k] / norms[k]
            coefficient .-= gain .* view(projection,:,k)
            residual .+= gain .* view(orthogonal,:,k)
            amplitude = H * view(coefficient, size(H, 2)+1:2size(H, 2))
            k > size(extra,2) && (amplitude .+= gain .* view(extra,:,k-size(extra,2)))
        end
    end
    if gradient !== nothing
        gradient .= -2 .* (design' * (residual .* amplitude .* sin.(phase)))
    end
    return dot(residual, residual), (coefficient, partner, gain)
end

function _phase_starts(X, direction, frequencies)
    waves = hcat((cis.(a .* X) for a in frequencies)...)
    modulated = direction .* waves
    sums, differences = transpose(waves) * modulated, waves' * modulated
    singles = transpose(waves) * direction
    d = size(X, 2)
    n = length(frequencies)
    starts = Tuple{Float64,Int,Int,Vector{Float64}}[]
    for i in 1:d, j in 1:i
        best = (0., 0, 0, 0.)
        for a in 1:n, b in (i == j ? (0:0) : (-n:n))
            i != j && b == 0 && continue
            k, l = i + (a-1)*d, j + (abs(b)-1)*d
            z = b == 0 ? singles[k] : b > 0 ? sums[l,k] : differences[l,k]
            abs(z) > best[1] && (best = (abs(z), a, b, -angle(z)))
        end
        score, a, b, shift = best
        score > 0 || continue
        second = b == 0 ? 0. : sign(b) * frequencies[abs(b)]
        push!(starts, (score, i, j, [frequencies[a], second, shift]))
    end
    return starts
end

function _phase_projection!(members, atoms, raw_inputs, weights, target, y, dataset::Dataset{T},
    options, ops, deadline_ns, remaining, work) where {T}
    trig = findfirst(pair -> last(pair) === cos, ops.unary)
    trig === nothing && (trig = findfirst(pair -> last(pair) === sin, ops.unary))
    trig === nothing && return work
    op, f = ops.unary[trig]
    scale = norm(target)
    isfinite(scale) && scale > 0 || return work
    response = target ./ scale
    node = constructorof(options.node_type)
    columns = if 8 < size(raw_inputs,1) <= 32
        [ProjectionColumn(node(T; feature=i), raw_inputs[i,:]) for i in axes(raw_inputs,1)]
    else
        first(atoms, 16)
    end
    raw = filter(a -> iszero(a.tree.degree), columns)
    if length(raw) <= 5
        for (i, a) in enumerate(raw), b in view(raw, 1:i-1)
            tree = node(; op=ops.multiply, l=a.tree, r=b.tree)
            push!(columns, ProjectionColumn(tree, a.values .* b.values))
        end
    end
    if length(raw) <= 4
        for b in atoms, a in raw
            length(columns) >= 32 && break
            b.tree.degree == 1 && b.tree.l.degree == 0 || continue
            b.tree.l == a.tree && continue
            any(pair -> first(pair) == b.tree.op && last(pair) in (sin, cos), ops.unary) || continue
            tree = node(; op=ops.multiply, l=a.tree, r=b.tree)
            push!(columns, ProjectionColumn(tree, a.values .* b.values))
        end
    end
    means = [dot(weights, weights .* a.values) for a in columns]
    deviations = [norm(weights .* (a.values .- m)) for (a, m) in zip(columns, means)]
    valid = findall(i -> isfinite(deviations[i]) && deviations[i] > 0, eachindex(columns))
    isempty(valid) && return work
    X = hcat(((columns[i].values .- means[i]) ./ deviations[i] for i in valid)...)
    all(isfinite, X) || return work
    fraction = length(y) / dataset.n
    d = size(X, 2)
    frequencies = isfinite(remaining) ? (1., 2., 3., 4.) : (0.25, 0.5, 1., 2., 3., 4.)
    n = length(frequencies)
    sweep = 2 * (n*d + n^2*d*(d-1))
    ids = findall(i -> iszero(columns[i].tree.degree), valid)
    direction = weights .* response
    sort!(ids; by=i -> abs(dot(X[:,i], direction)) + abs(dot(X[:,i], response.^2)), rev=true)
    resize!(ids, min(6, length(ids)))
    nonlinear = findall(i -> columns[i].tree.degree > 0, valid)
    tol = max(1e-11, 16 * eps(T))
    clean(x) = abs(x - round(x)) < tol ? round(x) : x
    divisors = first(atoms, 24)
    if length(raw) <= 4 && ops.divide !== nothing
        for (i, a) in enumerate(raw), b in view(raw, 1:i-1), (index, g) in ops.binary
            g in (+, -) || continue
            term = node(; op=index, l=a.tree, r=b.tree)
            tree = node(; op=ops.multiply, l=term, r=term)
            push!(divisors, ProjectionColumn(tree, g.(a.values, b.values).^2))
        end
    end
    calls = Ref(0)
    calls[] + sweep + 2 <= (remaining - work - 1) / fraction && time_ns() < deadline_ns || return work
    initial = _phase_starts(X, direction, frequencies)
    calls[] += sweep
    for mode in (:simple, :trend, :ratio)
        mode === :ratio && (ops.divide === nothing || length(divisors) + 6 >= length(y)) && break
        selected = mode === :trend ? ids : Int[]
        limit = floor((remaining - work - 1) / fraction)
        calls[] + 2 <= limit && time_ns() < deadline_ns || break
        H = hcat(weights, weights .* X[:,selected])
        extra = if mode === :ratio
            (weights .* y ./ scale) .* hcat((c.values for c in divisors)...)
        elseif mode === :trend
            weights .* X[:,nonlinear]
        else
            Matrix{Float64}(undef, length(y), 0)
        end
        all(isfinite, extra) || continue
        starts = copy(initial)
        for i in selected
            calls[] + sweep + 2 <= limit && time_ns() < deadline_ns || break
            append!(starts, _phase_starts(X, direction .* view(X,:,i), frequencies))
            calls[] += sweep
        end
        sort!(starts; by=first, rev=true)
        if !isempty(selected)
            detrended = weights .* (response - H * (qr(H, ColumnNorm()) \ response))
            if calls[] + sweep + 2 <= limit && time_ns() < deadline_ns
                adjusted = _phase_starts(X, detrended, frequencies)
                prepend!(starts, first(sort!(adjusted; by=first, rev=true), 10))
                calls[] += sweep
            end
        end
        if mode !== :simple && length(raw) <= 6
            pairs = filter(s -> s[2] in ids && s[3] in ids, initial)
            prepend!(starts, sort!(pairs; by=first, rev=true))
        end
        unique!(s -> (s[2], s[3], s[4][1], s[4][2]), starts)
        for (_, i, j, start) in Iterators.take(starts, isempty(selected) ? 16 : 32)
            limit = floor((remaining - work - 1) / fraction)
            calls[] + 2 <= limit && time_ns() < deadline_ns || break
            design = hcat(view(X, :, i), view(X, :, j), ones(length(y)))
            function profile(p, gradient)
                calls[] += 1
                return _phase_profile(design, H, extra, mode, response, p, gradient)
            end
            p = _short_parameters(profile, start, calls, limit; deadline_ns)
            loss, (coeff, partner, slope) = profile(p, nothing)
            loss < (mode === :simple ? 0.01 : 1e-8) || continue
            u, v = valid[i], valid[j]
            a, b = p[1] / deviations[u], p[2] / deviations[v]
            offset = p[3] - a * means[u] - b * means[v] + (f === sin ? pi / 2 : 0)
            offset = rem2pi(offset, RoundNearest)
            u == v && ((a, b) = (a + b, 0.0))
            inside = _projection_tree(columns[[u, v]], clean.([offset, a, b]), node, T, ops)
            inside === nothing && continue
            terms = columns[valid[selected]]
            parts = reshape(coeff[1:2size(H, 2)], :, 2) .* scale
            for (k, id) in enumerate(valid[selected])
                parts[k+1,:] ./= deviations[id]
                parts[1,:] .-= parts[k+1,:] .* means[id]
            end
            if mode === :trend && partner > 0
                id = valid[nonlinear[mod1(partner, length(nonlinear))]]
                component = partner > length(nonlinear) ? 2 : 1
                push!(terms, columns[id])
                parts = [parts; zeros(1,2)]
                parts[end,component] = slope * scale / deviations[id]
                parts[1,component] -= parts[end,component] * means[id]
            end
            parts[1,1] += dot(weights, weights .* y)
            gain = _projection_tree(terms, clean.(parts[:,2]), node, T, ops)
            gain === nothing && continue
            wave = node(; op, l=inside)
            if !(gain.degree == 0 && gain.constant && gain.val == 1)
                wave = node(; op=ops.multiply, l=gain, r=wave)
            end
            push!(terms, ProjectionColumn(wave, y))
            tree = _projection_tree(terms, [clean.(parts[:,1]); 1.], node, T, ops)
            if mode === :ratio && partner > 0
                bottom = _projection_tree([divisors[partner]], [1., clean(-slope)], node, T, ops)
                tree = node(; op=ops.divide, l=tree, r=bottom)
            end
            cost = compute_complexity(tree, options)
            check_constraints(tree, dataset, options, options.maxsize, cost) || continue
            member, work = _score_initial_seed(dataset, options, tree, cost, work; max_relative_loss=0.01)
            member === nothing && continue
            push!(members, member)
            member.loss <= max(1e-18, 256 * eps(T)^2) * dataset.baseline_loss && return work + fraction * calls[]
        end
    end
    return work + fraction * calls[]
end
