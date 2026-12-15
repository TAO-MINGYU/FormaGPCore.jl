matching_factor(::Nothing,::Nothing) = true

function matching_factor(a::Gene,b::Gene)
    a.op === b.op || return false
    isapprox(a.value,b.value;rtol=1e-10) || return false
    return matching_factor(a.a,b.a) && matching_factor(a.b,b.b)
end

function combine_products(a,c,b,d)
    left = product_factors!(Gene[],a)
    right = product_factors!(Gene[],b)
    common = Gene[]
    for i in reverse(eachindex(left))
        j = findfirst(t -> matching_factor(left[i],t),right)
        j === nothing && continue
        push!(common,popat!(left,i))
        deleteat!(right,j)
    end
    isempty(common) && return nothing
    product(ts) = reduce((x,y) -> binary(:multiply,x,y),ts)
    factor = product(common)
    isempty(left) && isempty(right) && return (factor,c+d)
    x,y,scale = isapprox(c,d;rtol=1e-10) ? (1.0,1.0,c) : (c,d,1.0)
    inner = if isempty(left)
        affine(:offset,scaled_gene(product(right),y),x)
    elseif isempty(right)
        affine(:offset,scaled_gene(product(left),x),y)
    else
        binary(:add,scaled_gene(product(left),x),scaled_gene(product(right),y))
    end
    return binary(:multiply,factor,inner),scale
end

function factor_sum!(terms,coefficients)
    for i in eachindex(terms)
        i >= length(terms) && break
        for j in length(terms):-1:i+1
            pair = combine_products(terms[i],coefficients[i],terms[j],coefficients[j])
            pair === nothing && continue
            terms[i],coefficients[i] = pair
            deleteat!(terms,j)
            deleteat!(coefficients,j)
        end
    end
    return terms
end

function compact_product(t,c,ops,node,::Type{T}) where {T}
    parts = product_factors!(Gene[],t)
    value = isone(c) ? nothing : node(;val=T(c))
    for p in parts
        p.op === :inv && continue
        x = decode_subtree(p,ops,node,T)
        value = value === nothing ? x : node(;op=ops.multiply,l=value,r=x)
    end
    value === nothing && (value = node(;val=one(T)))
    for p in parts
        p.op === :inv || continue
        x = decode_subtree(p.a,ops,node,T)
        value = node(;op=ops.inv,l=value,r=x)
    end
    return value
end
