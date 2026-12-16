function _ratio_columns(atoms, ops, node)
    raw = [a for a in atoms if iszero(a.tree.degree)]
    cols = first(atoms, 20)
    for (i, a) in enumerate(raw), b in view(raw, 1:i)
        length(cols) >= 56 && break
        values = a.values .* b.values
        all(isfinite, values) || continue
        tree = node(; op=ops.multiply, l=a.tree, r=b.tree)
        push!(cols, ProjectionColumn(tree, values))
    end
    return cols
end

function _refine_ratio(A, z, weights, d)
    prediction = z
    denominator = ones(length(z))
    w = zeros(size(A, 2) + 1)
    for _ in 1:4
        scale = weights ./ denominator
        B = hcat(A, -prediction .* d) .* scale
        all(isfinite, B) || return nothing
        fit = _full_rank_fit(B)
        fit === nothing && return nothing
        w = fit \ (scale .* z)
        denominator = 1 .+ w[end] .* d
        prediction = (A * w[1:end-1]) ./ denominator
        all(isfinite, prediction) || return nothing
    end
    return w, prediction
end

function _sparse_ratios!(members, atoms, weights, y, dataset::Dataset{T}, options,
    ops, deadline_ns, remaining, work) where {T}
    ops.divide === nothing && return work
    node = constructorof(options.node_type)
    cols = _ratio_columns(atoms, ops, node)
    A = hcat((a.values for a in cols)...)
    B = A .* weights
    all(isfinite, B) || return work
    target = weights .* y
    variance = sum(abs2, target .- dot(target, weights) .* weights)
    fraction = length(y) / dataset.n
    energies = vec(sum(abs2, B; dims=1))
    for den in cols
        q = target .* den.values
        r, C = copy(target), copy(B)
        support = Int[]
        for _ in 1:3
            time_ns() < deadline_ns && work + (length(cols) + 4) * fraction + 1 <= remaining ||
                return work
            magnitude = norm(q)
            isfinite(magnitude) && magnitude > 0 || break
            q ./= magnitude
            r .-= q .* dot(q, r)
            C .-= q * (q' * C)
            work += length(cols) * fraction
            norms = vec(sum(abs2, C; dims=1))
            gains = (C' * r).^2 ./ norms
            gains[norms .<= energies .* 1e-10] .= -Inf
            gain, index = findmax(gains)
            isfinite(gain) && gain > 0 || break
            push!(support, index)
            q = C[:, index]
            sum(abs2, r) - gain <= 0.025 * variance || continue
            work += 4 * fraction
            result = _refine_ratio(A[:, support], y, weights, den.values)
            result === nothing && continue
            w, pred = result
            sum(abs2, weights .* (pred .- y)) <= 0.01 * variance || continue
            top = _projection_tree(cols[support], [0.0; w[1:end-1]], node, T, ops)
            top === nothing && continue
            bottom = _projection_tree([den], [1., w[end]], node, T, ops)
            tree = node(; op=ops.divide, l=top, r=bottom)
            size = compute_complexity(tree, options)
            check_constraints(tree, dataset, options, options.maxsize, size) || continue
            member, work = _score_initial_seed(dataset, options, tree, size, work; max_relative_loss=0.01)
            member === nothing || push!(members, member)
        end
    end
    return work
end
