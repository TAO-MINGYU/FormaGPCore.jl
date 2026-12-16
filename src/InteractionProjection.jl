function _interaction_pairs(D, y, terms, ids, divide, width)
    centered = y .- mean(y)
    norm(centered) > 0 || return Tuple{Float64,Int,Int,Symbol}[]
    centered ./= norm(centered)
    scores = D' * centered
    gram = D' * D
    joint = D' * (centered .* D)
    squares = abs2.(D)
    third = squares' * D
    fourth = squares' * squares
    carrier = y .* D
    carrier .-= mean(carrier; dims=1)
    carrier_scores = carrier' * centered
    carrier_gram = D' * carrier
    energy = vec(sum(abs2, carrier; dims=1))
    ranked = Tuple{Float64,Int,Int,Symbol}[]
    sums = similar(ranked, 0)
    for j in eachindex(ids), i in eachindex(ids)
        a, b = ids[i], ids[j]
        terms[a].op === :id && terms[b].op === :id && continue
        if divide
            residual = energy[j] - carrier_gram[i,j]^2
            if residual > 1e-8 * energy[j]
                gain = (carrier_scores[j] - scores[i] * carrier_gram[i,j])^2 / residual
                score = scores[i]^2 + gain
                score > 0.95 && push!(ranked, (score, a, b, :ratio))
            end
        end
        i < j || continue
        r = gram[i,j]
        abs(r) < 1 - 1e-8 || continue
        additive = scores[i]^2 + (scores[j] - r * scores[i])^2 / (1 - r^2)
        additive > 0.95 && push!(sums, (additive, a, b, :sum))
        left = (third[i,j] - r * third[j,i]) / (1 - r^2)
        right = third[j,i] - r * left
        residual = fourth[i,j] - r^2 / length(y) - left * third[i,j] - right * third[j,i]
        residual > 1e-8 * fourth[i,j] || continue
        gain = (joint[i,j] - left * scores[i] - right * scores[j])^2 / residual
        score = additive + gain
        score > 0.95 && push!(ranked, (score, a, b, :product))
    end
    sort!(ranked; by=first, rev=true)
    key(t) = (t.op, t.argument, t.factor, t.denominator, t.secondary)
    unique!(r -> (key(terms[r[2]]), key(terms[r[3]]), r[4]), ranked)
    plain(t) = t.factor == 0 && t.secondary == 0 && t.denominator == 0
    simple = filter(r -> plain(terms[r[2]]) && plain(terms[r[3]]), ranked)
    leaves = filter(r -> max(terms[r[2]].argument, terms[r[3]].argument) <= width, simple)
    families = unique(r -> (terms[r[2]].op, terms[r[3]].op, r[4]), [leaves; simple])
    sort!(sums; by=first, rev=true)
    unique!(r -> (key(terms[r[2]]), key(terms[r[3]])), sums)
    sparse = filter(r -> plain(terms[r[2]]) && plain(terms[r[3]]), sums)
    return unique([first(ranked, 16); first(leaves, 16); first(simple, 16); first(sums, 12);
        first(sparse, 12); first(families, 48); first(ranked, 64)])
end

function _interaction_tree(dataset::Dataset{T}, options, ops, cols, scales, terms, params,
    w, mode, scale) where {T}
    node = constructorof(options.node_type)
    part(i, a, b) = _adaptive_tree(dataset, options, ops, cols, scales,
        [terms[i]], [params[i]], [a, b], 0)
    if mode === :sum
        return _adaptive_tree(dataset, options, ops, cols, scales, terms, params, scale .* w, 0)
    elseif mode === :ratio
        top = part(1, scale * w[1], scale * w[2])
        bottom = part(2, 1., -w[3])
        (top === nothing || bottom === nothing) && return nothing
        return node(; op=ops.divide, l=top, r=bottom)
    end
    a, b, c, d = scale .* w
    abs(d) > eps(Float64) * scale || return nothing
    left = part(1, c/d, 1.)
    right = part(2, b, d)
    (left === nothing || right === nothing) && return nothing
    tree = node(; op=ops.multiply, l=left, r=right)
    offset = a - b*c/d
    abs(offset) <= max(1e-10, 16eps(T)) * scale && return tree
    return node(; op=ops.add, l=node(; val=T(offset)), r=tree)
end

function _interaction_projection!(members, dataset::Dataset{T}, options, ops, cols, scales,
    P, terms, D, y, polynomial, fraction, deadline_ns, remaining, work) where {T}
    time_ns() < deadline_ns || return work
    scale = sqrt(mean(abs2, y))
    scale > 0 || return work
    target = y ./ scale
    candidates = findall(terms) do t
        t.op === :id || t.argument <= polynomial && (t.factor == 0 || t.op in (:log, :sqrt, :exp)) ||
            t.argument > polynomial && t.factor == 0 && t.op in (:log, :sqrt)
    end
    cap = floor(Int, min(384, sqrt(max(0., (remaining - work - 1) / (2fraction)))))
    cap >= 8 || return work
    width = count(c -> c.tree.degree == 0, cols)
    if length(candidates) > cap
        score = abs.(D' * target)
        plain = filter(i -> terms[i].secondary == terms[i].denominator == terms[i].factor == 0, candidates)
        sort!(plain; by=i -> (terms[i].argument <= width, score[i]), rev=true)
        sort!(candidates; by=i -> score[i], rev=true)
        candidates = first(unique([first(plain, cap ÷ 2); candidates]), cap)
    end
    divide = ops.divide !== nothing
    n = length(candidates)
    work += fraction * (n * (n-1) ÷ 2 + (divide ? n^2 : 0))
    ranked = _interaction_pairs(D[:,candidates], target, terms, candidates, divide, width)
    variance = var(target; corrected=false)
    for (_, i, j, mode) in Iterators.take(ranked, 120)
        quota = min(40, floor((remaining - work - 1) / fraction))
        time_ns() < deadline_ns && quota >= 2 || break
        group = terms[[i, j]]
        loss, w, p, calls = _refine_additive(P, target, group, quota, deadline_ns; mode)
        work += fraction * calls
        loss <= 0.002 * variance || continue
        tree = _interaction_tree(dataset, options, ops, cols, scales, group, p, w, mode, scale)
        tree === nothing && continue
        size = compute_complexity(tree, options)
        check_constraints(tree, dataset, options, options.maxsize, size) || continue
        member, work = _score_initial_seed(dataset, options, tree, size, work; max_relative_loss=0.002)
        member === nothing && continue
        push!(members, member)
        member.loss <= max(1e-18, 16 * eps(T)^2) * dataset.baseline_loss && break
    end
    return work
end
