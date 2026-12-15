using LinearAlgebra: BlasInt, QRPivoted, ldiv!, libblastrampoline, qr!
using LinearAlgebra.BLAS: @blasfunc
using LinearAlgebra.LAPACK: chklapackerror

mutable struct ProjectionQR
    factors::Matrix{Float64}
    rhs::Matrix{Float64}
    work::Vector{Float64}
    capacity::Int
end

function ProjectionQR(n,k)
    return ProjectionQR(Matrix{Float64}(undef,n,k),Matrix{Float64}(undef,n,1),
        Vector{Float64}(undef,1),0)
end

function apply_reflectors!(s,F,nrhs,len)
    m,k = size(F)
    info = Ref{BlasInt}(0)
    ccall((@blasfunc(dormqr_),libblastrampoline),Cvoid,
        (Ref{UInt8},Ref{UInt8},Ref{BlasInt},Ref{BlasInt},Ref{BlasInt},
         Ptr{Float64},Ref{BlasInt},Ptr{Float64},Ptr{Float64},Ref{BlasInt},
         Ptr{Float64},Ref{BlasInt},Ptr{BlasInt},Clong,Clong),
        'L','T',m,nrhs,k,F.factors,m,F.τ,s.rhs,m,s.work,len,info,1,1)
    chklapackerror(info[])
end

projection_solve(s,F,y) = F \ y

function projection_solve(s::ProjectionQR,F::QRPivoted{Float64,Matrix{Float64},Vector{Float64}},y::VecOrMat{Float64})
    m,k = size(F)
    nrhs = size(y,2)
    if !(0 < k <= min(12,m) && nrhs > 0 && size(y,1) == m == size(s.rhs,1))
        return F \ y
    end
    threshold = sqrt(eps())*abs(F.factors[1,1])
    for j in 1:k
        abs(F.factors[j,j]) > threshold || return F \ y
    end
    if nrhs > s.capacity
        nrhs > size(s.rhs,2) && (s.rhs = Matrix{Float64}(undef,m,nrhs))
        apply_reflectors!(s,F,nrhs,-1)
        resize!(s.work,Int(s.work[1]))
        s.capacity = nrhs
    end
    copyto!(s.rhs,1,y,1,length(y))
    apply_reflectors!(s,F,nrhs,length(s.work))
    R = UpperTriangular(view(F.factors,1:k,1:k))
    ldiv!(R,view(s.rhs,1:k,1:nrhs))
    weights = similar(y,k,nrhs)
    for j in 1:nrhs, i in 1:k
        weights[F.p[i],j] = s.rhs[i,j]
    end
    return y isa Vector ? vec(weights) : weights
end

function factor_projection!(s,A)
    size(s.factors) == size(A) || throw(DimensionMismatch("projection shape changed"))
    return qr!(copyto!(s.factors,A),ColumnNorm())
end
