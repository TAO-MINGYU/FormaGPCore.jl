using DynamicExpressions: eval_tree_array, get_scalar_constants, set_scalar_constants!
using LinearAlgebra: svd
using Statistics: quantile
using ..HallOfFameModule: frontier_risk_index, calculate_pareto_frontier
using ..ComplexityModule: compute_complexity

function residual_weights(X, residual)
    n = length(residual)
    center = median(residual)
    dev = abs.(residual .- center)
    base = median(dev) / 0.67448975
    isfinite(base) && base > 0 || return nothing
    score = min.(dev,4base)
    score .-= mean(score)
    threshold = 8 * log(n) * mean(abs2,score)
    scale = fill(base,n)
    changed = false
    for x in eachcol(X)
        width = std(x)
        isfinite(width) && width > 0 || continue
        u = (x .- mean(x)) ./ width
        D = hcat(ones(n),u,u.^2)
        fitted = D * (qr(D,ColumnNorm()) \ score)
        sum(abs2,fitted) > threshold || continue
        scale .= clamp.(scale .+ (fitted .- median(fitted)) ./ sqrt(2/pi),0.3base,4base)
        changed = true
    end
    z = dev ./ scale
    tails = mean(abs2,z) > 1.8
    if tails
        lo, hi = quantile(residual,[0.1,0.9])
        tails = abs((hi-center)-(center-lo)) <= (3/sqrt(n)) * (hi-lo)
    end
    changed || tails || return nothing
    weights = base ./ scale
    if tails
        weights .*= sqrt.(min.(1.0,2.0 ./ z))
    end
    return weights ./ sqrt(mean(abs2,weights))
end

function deletion_risk(tree, X, prediction, residual, weights, options)
    work = copy(tree)
    p,refs = get_scalar_constants(work)
    isempty(p) && return mean(abs2,residual),0.0,0
    T = eltype(p)
    J = Matrix{Float64}(undef,length(prediction),length(p))
    for j in eachindex(p)
        value = p[j]
        h = sqrt(eps(T)) * max(one(T),abs(value))
        p[j] = value+h
        set_scalar_constants!(work,p,refs)
        shifted,ok = eval_tree_array(work,X,options)
        p[j] = value
        ok && shifted !== nothing || return mean(abs2,residual),1.0,0
        col = view(J,:,j)
        col .= (shifted .- prediction) .* weights
        m = maximum(abs,col)
        isfinite(m) || return mean(abs2,residual),1.0,0
        if m > 0
            col ./= m
            col ./= sqrt(sum(abs2,col))
        end
    end
    U,S,_ = svd(J)
    r = count(>(max(1e-4,sqrt(eps(T))) * first(S)),S)
    r == 0 && return mean(abs2,residual),0.0,0
    h = vec(sum(abs2,view(U,:,1:r);dims=2))
    press = mean(abs2,residual ./ max.(sqrt(eps()),1 .- h))
    return press,maximum(h),r
end

using ..CoreModule: Dataset
using ..ConstantOptimizationModule: optimize_hof_constants, bounded_optimizer_options,
    OptimizerCallLedger
using ..LossFunctionsModule: eval_cost, update_baseline_loss!
using ..CheckConstraintsModule: check_constraints
using LinearAlgebra: SingularException, LAPACKException
using DynamicExpressions: string_tree

function refinement_data(X, y, weights, options, loss_type)
    options.should_optimize_constants && options.max_evals === nothing || return nothing
    options.optimizer_algorithm isa Union{LeastSquaresBFGSOptimizer,BFGS} || return nothing
    options.autodiff_backend === nothing && options.population_profiles === nothing || return nothing
    opt = options.optimizer_options
    opt.iterations > 0 && opt.callback === nothing || return nothing
    bounded = bounded_optimizer_options(options;
        iterations=min(opt.iterations,8),
        f_calls_limit=opt.f_calls_limit > 0 ? min(opt.f_calls_limit,128) : 128)
    raw = Dataset(X,y,loss_type)
    update_baseline_loss!(raw,options)
    weighted = Dataset(X,y,loss_type;weights=eltype(X).(abs2.(weights)))
    return (;raw,weighted,bounded)
end

function refit_member(member, data, lower, upper, options)
    candidate = try
        optimize_hof_constants(data.weighted,copy(member),options,data.bounded,OptimizerCallLedger())
    catch err
        err isa Union{DomainError,OverflowError,SingularException,LAPACKException} || rethrow()
        return member
    end
    isequal(candidate.tree,member.tree) && return member
    complexity = compute_complexity(candidate.tree,options)
    complexity == compute_complexity(member,options) || return member
    check_constraints(candidate.tree,data.raw,options,options.maxsize,complexity) || return member
    cost,loss = eval_cost(data.raw,candidate,options;complexity)
    isfinite(cost) && lower < loss < upper || return member
    candidate.cost, candidate.loss = cost, loss
    return candidate
end

function noise_risk_index(front, X, y, options; refit=false)
    n = length(y)
    n >= 64 && eltype(X) <: Union{Float32,Float64} || return nothing
    exponent_policy(options) === nothing && dimension_policy(options) === :ignore || return nothing
    options.expression_type === Expression && options.node_type <: Node &&
        options.loss_function === nothing && options.loss_function_expression === nothing &&
        options.uncertainty_mode === :none && (options.loss_preset === :l2 ||
        (options.loss_preset === :default && options.elementwise_loss isa L2DistLoss)) ||
        return nothing
    losses = [m.loss for m in front]
    sizes = [compute_complexity(m,options) for m in front]
    pilot = frontier_risk_index(losses,sizes,n)
    pilot === nothing && return nothing
    limit = 1.5 * minimum(losses)
    rows = round.(Int,range(1,n;length=min(n,2048)))
    inputs = X[:,rows]
    target = Float64.(y[rows])
    predicted,ok = eval_tree_array(front[pilot].tree,inputs,options)
    ok && predicted !== nothing || return nothing
    weights = residual_weights(transpose(Float64.(inputs)),target-predicted)
    data = if refit && weights !== nothing && length(rows) == n
        refinement_data(X,y,weights,options,eltype(losses))
    end
    weights === nothing && (weights = ones(length(rows)))
    alternatives = copy(front)
    scores = fill(Inf,length(front))
    for i in eachindex(front)
        losses[i] <= limit || continue
        tree = front[i].tree
        values,valid = eval_tree_array(tree,inputs,options)
        valid && values !== nothing || continue
        mse = mean(abs2,(target-values) .* weights)
        isfinite(mse) && mse > 0 || continue
        if data !== nothing && i < length(front) && losses[i] > minimum(losses)
            upper = min(limit, losses[i] * (1 + sqrt(2/n)), i == 1 ? Inf : losses[i-1])
            candidate = refit_member(front[i],data,losses[i+1],upper,options)
            if candidate !== front[i]
                adjusted,complete = eval_tree_array(candidate.tree,inputs,options)
                if complete && adjusted !== nothing
                    risk = mean(abs2,(target-adjusted) .* weights)
                    if 0 < risk < mse
                        tree,values,mse = candidate.tree,adjusted,risk
                        alternatives[i] = candidate
                    end
                end
            end
        end
        residual = (target .- values) .* weights
        press,peak,r = deletion_risk(tree,inputs,values,residual,weights,options)
        adjustment = log(press) - log(mse) + 0.5 * peak
        scores[i] = log(mse) + log(n) * (sizes[i]-r) / n + adjustment * length(rows) / n
    end
    isfinite(minimum(scores)) || return nothing
    winner = argmin(scores)
    refit && (front[winner] = alternatives[winner])
    return winner
end

function noise_risk_complexity(hof, X, y::AbstractVector, options)
    front = calculate_pareto_frontier(hof)
    i = noise_risk_index(front,X,y,options)
    return i === nothing ? nothing : compute_complexity(front[i],options)
end


function noise_recommendation(hof, X, y::AbstractVector, options, names)
    front = calculate_pareto_frontier(hof)
    original = copy(front)
    i = noise_risk_index(front,X,y,options;refit=true)
    i === nothing && return (nothing,nothing,nothing)
    size = compute_complexity(front[i],options)
    front[i] === original[i] && return (size,nothing,nothing)
    equation = string_tree(front[i].tree,options;variable_names=names,pretty=false)
    return (size,equation,front[i].loss)
end
