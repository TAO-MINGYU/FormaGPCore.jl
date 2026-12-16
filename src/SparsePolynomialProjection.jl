function _sparse_support(A, b, solution, tol)
    residual_limit = tol * norm(b)
    order = sortperm(abs.(solution); rev=true)
    for k in 1:min(length(order), 12)
        active = order[1:k]
        B = view(A, :, active)
        c = qr(B, ColumnNorm()) \ b
        norm(B * c - b) <= residual_limit || continue
        out = zeros(length(solution))
        out[active] = c
        return out
    end
    return nothing
end

function _sparse_polynomial_coefficients(B, y, tol, denominator_width)
    k = size(B, 2)
    A = denominator_width == 1 ? B : hcat(B, -y .* view(B, :, 2:denominator_width))
    c = qr(A, ColumnNorm()) \ y
    norm(A * c - y) <= tol * norm(y) || return nothing
    reduced = _sparse_support(A, y, c, tol)
    reduced === nothing && return nothing
    return [reduced[1:k]; 1.0; reduced[k+1:end]; zeros(k - denominator_width)]
end

function _pursuit_terms(X, y)
    terms = _polynomial_terms(size(X, 2), 2)
    B = _monomial_basis(X, terms[2:end])
    B .-= mean(B; dims=1)
    r = y .- mean(y)
    power = sum(abs2, r)
    selected = [1]
    for _ in 1:12
        energies = vec(sum(abs2, B; dims=1))
        gains = (B' * r).^2 ./ max.(energies, 1e-18)
        gain, j = findmax(gains)
        gain > 0 || break
        push!(selected, j + 1)
        q = B[:, j] ./ sqrt(energies[j])
        r .-= q .* dot(q, r)
        sum(abs2, r) <= 1e-8 * power && return terms[selected]
        B .-= q * (q' * B)
    end
    return nothing
end

function _separable_polynomial(dataset::Dataset{T}, options, coeffs, terms, add, multiply) where {T}
    scales = ones(dataset.nfeatures)
    original, _ = _polynomial_seed_tree(dataset, options, coeffs, terms, scales, 1., add, multiply)
    original !== nothing && return original
    node = constructorof(options.node_type)
    for feature in unique(vcat(terms...))
        powers = [count(==(feature), t) for t in terms]
        residual = [filter(!=(feature), t) for t in terms]
        left, right = unique(powers), unique(residual)
        min(length(left), length(right)) > 1 || continue
        length(left) * length(right) == length(terms) || continue
        A = zeros(length(left), length(right))
        for (p, t, c) in zip(powers, residual, coeffs)
            A[findfirst(==(p), left), findfirst(==(t), right)] = c
        end
        i, j = Tuple(argmax(abs.(A)))
        u, v = A[:,j] ./ A[i,j], A[i,:]
        norm(A - u * v') <= max(1e-10, 64 * eps(T)) * norm(A) || continue
        first_tree, _ = _polynomial_seed_tree(dataset, options, u,
            [fill(feature, p) for p in left], scales, 1., add, multiply)
        second_tree, _ = _polynomial_seed_tree(dataset, options, v,
            right, scales, 1., add, multiply)
        if first_tree !== nothing && second_tree !== nothing
            return node(; op=multiply, l=first_tree, r=second_tree)
        end
    end
    return nothing
end
