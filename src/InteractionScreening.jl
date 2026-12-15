function screening_coordinates(X)
    n,d = size(X)
    z = ntuple(_ -> similar(X,Float64),4)
    for j in 1:d
        x = view(X,:,j)
        scale = maximum(abs,x)
        for k in eachindex(z)
            v = view(z[k],:,j)
            if k == 1
                v .= x ./ (iszero(scale) ? 1.0 : scale)
            else
                v .= view(z[k-1],:,j) .* view(z[1],:,j)
            end
            v .-= mean(v)
            for i in 1:k-1
                prev = view(z[i],:,j)
                v .-= (dot(v,prev)/n) .* prev
            end
            rms = sqrt(sum(abs2,v)/n)
            rms > 1e-12 ? (v ./= rms) : fill!(v,0.0)
        end
    end
    return z
end

function screening_residual(z, y, active)
    cols = [ones(length(y))]
    for (k,i) in enumerate(active)
        for p in eachindex(z)
            push!(cols,z[p][:,i])
            for q in 1:(length(z)-p), l in 1:k-1
                push!(cols,view(z[p],:,i) .* view(z[q],:,active[l]))
            end
        end
    end
    A = reduce(hcat,cols)
    return y - A * (qr(A,ColumnNorm()) \ y)
end

function interaction_features(X, y; rng=nothing)
    n,d = size(X)
    z = screening_coordinates(X)
    r = y .- mean(y)
    power = sum(abs2,r)
    candidates = collect(1:d)
    if d > 96
        order = sortperm(sum(v -> abs2.(v' * r), z); rev=true)
        candidates = if rng === nothing
            order[1:96]
        else
            vcat(order[1:48],order[48 .+ randperm(rng,d-48)[1:48]])
        end
        z = map(v -> v[:,candidates],z)
    end
    m = length(candidates)
    uv = hcat(z[1],z[2])
    amplitude = (abs2.(z[1]) .+ abs2.(z[2])) ./ 2
    active = Int[]
    limit = min(m,6,max(2,isqrt(n ÷ 8)))
    while length(active) < limit
        energy = sum(abs2,r)
        energy > 1e-9*power || break
        penalty = 10 + 2 * log(m)
        single = sum(v -> abs2.(v' * r), z) ./ energy .- penalty
        single[active] .= -Inf
        gain,i = findmax(single)
        best = (i,0)
        variance = amplitude' * abs2.(r)
        cross = uv' * (uv .* r)
        for b in 2:m, a in 1:b-1
            extra = (a ∉ active) + (b ∉ active)
            0 < extra <= limit-length(active) || continue
            effect = abs2(cross[a,b]) + abs2(cross[a+m,b]) +
                abs2(cross[a,b+m]) + abs2(cross[a+m,b+m])
            noise = extra == 2 ? energy : max(energy,variance[a in active ? a : b])
            score = effect / noise - (penalty + 2 * log(m))
            if score > gain
                best,gain = (a,b),score
            end
        end
        gain <= 0 && !isempty(active) && break
        for j in best
            j > 0 && j ∉ active && push!(active,j)
        end
        length(active) < limit && (r = screening_residual(z,y,active))
    end
    return sort!(candidates[active])
end
