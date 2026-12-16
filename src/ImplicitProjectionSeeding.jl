using LinearAlgebra: svd

include("SparsePolynomialProjection.jl")

function _inverse_responses(y, unary)
    outputs = [(0, y)]
    for (op, f) in enumerate(unary)
        z = if f === exp && minimum(y) > 0
            log.(y)
        elseif f === safe_log
            exp.(y)
        elseif f === safe_sqrt && minimum(y) >= 0
            y .^ 2
        elseif f === square && minimum(y) >= 0
            sqrt.(y)
        elseif f === sin && maximum(abs, y) <= 1
            asin.(y)
        elseif f === cos && maximum(abs, y) <= 1
            acos.(y)
        else
            continue
        end
        all(isfinite, z) && push!(outputs, (op, z))
    end
    return outputs
end

function _inverse_chains(y, unary)
    links = _inverse_responses(y, unary)
    chains = [(outer, 0, false, z) for (outer, z) in links]
    for (outer, z) in Iterators.drop(links, 1)
        negate = maximum(z) < 0
        for (inner, u) in Iterators.drop(_inverse_responses(negate ? -z : z, unary), 1)
            push!(chains, (outer, inner, negate, u))
        end
    end
    return chains
end

function _implicit_coefficients(basis, response, tol, denominator_width)
    width = size(basis, 2)
    design = hcat(basis, -view(basis, :, 1:denominator_width) .* response)
    fit = svd(design)
    last(fit.S) <= tol * first(fit.S) || return nothing
    solution = fit.Vt[end, :]
    denominator = @view solution[width+1:end]
    pivot = width + argmax(abs.(denominator))
    abs(solution[pivot]) > tol || return nothing
    columns = filter(!=(pivot), eachindex(solution))
    reduced = _sparse_support(view(design, :, columns), -design[:, pivot], solution[columns], tol)
    reduced === nothing && return nothing
    coefficients = zeros(2width)
    coefficients[pivot] = 1
    coefficients[columns] = reduced
    return coefficients
end

function _implicit_tree(dataset::Dataset{T}, options, terms, scales, coefficients, amplitude,
    outer, inner, negate, add, multiply, divide) where {T}
    n = length(terms)
    for (i, term) in enumerate(terms)
        factor = prod(j -> scales[j], term; init=1.0)
        coefficients[i] *= amplitude / factor
        coefficients[n + i] /= factor
    end
    pivot = n + argmax(abs.(coefficients[n+1:end]))
    coefficients ./= coefficients[pivot]
    for i in eachindex(coefficients)
        if abs(abs(coefficients[i]) - 1) <= max(1e-10, 32 * eps(T))
            coefficients[i] = sign(coefficients[i])
        end
    end
    numerator = findall(!iszero, coefficients[1:n])
    denominator = findall(!iszero, coefficients[n+1:end])
    isempty(numerator) && return nothing
    tree = _separable_polynomial(dataset, options, coefficients[numerator],
        terms[numerator], add, multiply)
    tree === nothing && return nothing
    node = constructorof(options.node_type)
    if denominator != [1]
        bottom = _separable_polynomial(dataset, options, coefficients[n .+ denominator],
            terms[denominator], add, multiply)
        bottom === nothing && return nothing
        tree = node(; op=divide, l=tree, r=bottom)
    end
    inner == 0 || (tree = node(; op=inner, l=tree))
    negate && (tree = node(; op=multiply, l=node(; val=-one(T)), r=tree))
    return outer == 0 ? tree : node(; op=outer, l=tree)
end

function _shifted_root(dataset::Dataset{T}, options, basis, terms, scales, y,
    amplitude, width, add, multiply, root, tol) where {T}
    linear = view(basis, :, 1:width)
    A = hcat(basis, y .* linear)
    b = y .^ 2
    fit = qr(A, ColumnNorm()) \ b
    norm(A * fit - b) <= tol * norm(b) || return nothing
    support = _sparse_support(A, b, fit, tol)
    support === nothing && return nothing
    trend = support[end-width+1:end] ./ 2
    centered = y - linear * trend
    sign = minimum(centered) >= 0 ? 1 : -1
    all(>=(0), sign .* centered) || return nothing
    polynomial = _sparse_polynomial_coefficients(basis, centered.^2, tol, 1)
    polynomial === nothing && return nothing
    present = findall(!iszero, polynomial[1:length(terms)])
    isempty(present) && return nothing
    inside, _ = _polynomial_seed_tree(dataset, options, polynomial[present],
        terms[present], scales, amplitude^2, add, multiply)
    inside === nothing && return nothing
    node = constructorof(options.node_type)
    radical = node(; op=root, l=inside)
    sign < 0 && (radical = node(; op=multiply, l=node(; val=-one(T)), r=radical))
    active = findall(!iszero, trend)
    isempty(active) && return radical
    offset, _ = _polynomial_seed_tree(dataset, options, trend[active], terms[active],
        scales, amplitude, add, multiply)
    offset === nothing && return nothing
    return node(; op=add, l=offset, r=radical)
end

function _factored_response_seed(dataset::Dataset{T}, options, X, ids, scales, y, basis, terms,
    add, multiply, divide, tol, work, remaining, deadline_ns) where {T}
    node = constructorof(options.node_type)
    unary = options.operators.unaops
    subtract = findfirst(==(-), options.operators.binops)
    factors = [ProjectionColumn(node(T; feature=i), X[:,i] .* scales[i]) for i in ids]
    for (op, f) in enumerate(unary)
        f in (safe_sqrt, safe_log, sin, cos) || continue
        for a in view(factors, 1:length(ids))
            term = _projection_link(a, op, f, node)
            all(isfinite, term.values) && push!(factors, term)
        end
    end
    fit = qr(basis, ColumnNorm())
    fraction = length(y) / dataset.n
    for a in factors, op in (multiply, add, subtract, divide)
        op === nothing && continue
        z = op == multiply ? y ./ a.values : op == divide ? y .* a.values :
            op == add ? y .- a.values : y .+ a.values
        all(isfinite, z) || continue
        for (outer, inner, negate, u) in _inverse_chains(z, unary)
            time_ns() < deadline_ns && work + 1 + fraction <= remaining || return nothing, work
            amplitude = maximum(abs, u)
            amplitude > 0 || continue
            target = u ./ amplitude
            coefficients = fit \ target
            work += fraction
            norm(basis * coefficients - target) <= tol * norm(target) || continue
            reduced = _sparse_support(basis, target, coefficients, tol)
            reduced === nothing && continue
            c = [reduced; 1.; zeros(length(terms)-1)]
            root = _implicit_tree(dataset, options, terms, scales, c, amplitude,
                outer, inner, negate, add, multiply, divide)
            root === nothing && continue
            tree = node(; op, l=root, r=a.tree)
            cost = compute_complexity(tree, options)
            check_constraints(tree, dataset, options, options.maxsize, cost) || continue
            member, work = _score_initial_seed(dataset, options, tree, cost, work;
                max_relative_loss=max(1e-19, 256 * eps(T)^2))
            member === nothing || return member, work
        end
    end
    return nothing, work
end

function implicit_projection_seed(dataset::Dataset{T}, options::AbstractOptions;
    remaining=Inf, deadline_ns=Inf) where {T}
    _ordinary_seed_problem(dataset, options) || return nothing, 0.0
    dataset.n >= 24 && remaining >= 2 && time_ns() < deadline_ns || return nothing, 0.0
    binary = options.operators.binops
    add, multiply, divide = (findfirst(==(op), binary) for op in (+, *, /))
    any(isnothing, (add, multiply)) && return nothing, 0.0
    n = min(dataset.n, 512)
    rows = round.(Int, range(1, dataset.n; length=n))
    X = Matrix{Float64}(transpose(dataset.X[:, rows]))
    y = Float64.(dataset.y[rows])
    all(isfinite, X) && all(isfinite, y) || return nothing, 0.0
    ids = dataset.nfeatures <= 5 ? axes(X, 2) : interaction_features(X, y)
    isempty(ids) && return nothing, 0.0
    scales = vec(maximum(abs, X; dims=1))
    scales[iszero.(scales)] .= 1
    X ./= transpose(scales)
    outputs = _inverse_chains(y, options.operators.unaops)
    root = findfirst(==(safe_sqrt), options.operators.unaops)
    tol = max(1e-9, 128 * eps(T))
    work = 0.0
    for degree in 0:6
        binomial(length(ids) + degree, degree) <= min(96, 3n ÷ 4) || break
        terms = if degree == 0
            6 <= size(X, 2) <= 48 || continue
            _pursuit_terms(X, y)
        else
            [ids[t] for t in _polynomial_terms(length(ids), degree)]
        end
        terms === nothing && continue
        basis = _monomial_basis(X, terms)
        for (outer, inner, negate, z) in outputs
            time_ns() < deadline_ns && work + 2 <= remaining || return nothing, work
            amplitude = maximum(abs, z)
            amplitude > 0 || continue
            normalized = z ./ amplitude
            k = length(terms)
            work += n / dataset.n
            c = _sparse_polynomial_coefficients(basis, normalized, tol, 1)
            if c === nothing && divide !== nothing && degree > 0 && work + 2 <= remaining
                work += n / dataset.n
                denominator_width = k <= n ÷ 3 ? k : length(ids) + 1
                c = _implicit_coefficients(basis, normalized, tol, denominator_width)
            end
            tree = if c !== nothing
                approx = (basis * c[1:k]) ./ (basis * c[k+1:end])
                maximum(abs, approx .- normalized) < tol || continue
                _implicit_tree(dataset, options, terms, scales, c, amplitude,
                    outer, inner, negate, add, multiply, divide)
            elseif degree == 2 && inner == 0 && root !== nothing && work + 3 <= remaining
                work += 2n / dataset.n
                shifted = _shifted_root(dataset, options, basis, terms, scales, normalized,
                    amplitude, length(ids)+1, add, multiply, root, tol)
                shifted === nothing && continue
                outer == 0 ? shifted : constructorof(options.node_type)(; op=outer, l=shifted)
            else
                continue
            end
            tree === nothing && continue
            size = compute_complexity(tree, options)
            check_constraints(tree, dataset, options, options.maxsize, size) || continue
            member, work = _score_initial_seed(dataset, options, tree, size, work;
                max_relative_loss=max(1e-19, 256 * eps(T)^2))
            member === nothing || return member, work
        end
    end
    if !isempty(options.operators.unaops) && work + 2 <= remaining && time_ns() < deadline_ns
        terms = [ids[t] for t in _polynomial_terms(length(ids), 2)]
        basis = _monomial_basis(X, terms)
        return _factored_response_seed(dataset, options, X, ids, scales, y, basis, terms,
            add, multiply, divide, tol, work, remaining, deadline_ns)
    end
    return nothing, work
end
