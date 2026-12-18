abstract type AbstractMeanMethod end
abstract type AbstractExactMeanMethod <: AbstractMeanMethod end
abstract type AbstractTraceEstimationMeanMethod <: AbstractMeanMethod end

_is_power_of_two(n::Integer) = n > 0 && (n & (n - 1)) == 0

function _is_hadamard_sampler(sample_method)
    return sample_method === hadamard! ||
           sample_method === hadamard2! ||
           sample_method === hadamard3!
end

function _check_hadamard_shape(nrows::Int, nv::Int)
    nrows == nv || throw(
        ArgumentError(
            "Hadamard sampling requires `nv == nrows` (a square probe matrix), got nv=$nv and nrows=$nrows.",
        ),
    )
    _is_power_of_two(nrows) || throw(
        ArgumentError(
            "Hadamard sampling requires nrows to be a power of two, got nrows=$nrows (nv=$nv).",
        ),
    )
    return nothing
end

"""
    _check_hadamard_nv(sample_method, nrows, nv)

Hadamard columns (`hadamard!`, `hadamard2!`, `hadamard3!`) are mutually
orthogonal with norm² `nrows` only when `nrows` is a power of two and
`nv == nrows` (a complete square basis). Fail fast on any other shape instead
of returning a silently biased estimator.
"""
function _check_hadamard_nv(sample_method, nrows::Int, nv::Int)
    if _is_hadamard_sampler(sample_method)
        _check_hadamard_shape(nrows, nv)
    end
    return nothing
end

function _check_nv(nv::Integer)
    nv > 0 || throw(ArgumentError("Number of trace probes `nv` must be positive, got $nv."))
    return nothing
end

function _resolve_sample_method(sample_method)
    sample_method isa Symbol || return sample_method
    if sample_method === :hutch
        return hutch_rand!
    elseif sample_method === :hadamard
        return hadamard!
    elseif sample_method === :hadamard2
        return hadamard2!
    elseif sample_method === :hadamard3
        return hadamard3!
    else
        throw(
            ArgumentError(
                "Unsupported sample_method $(repr(sample_method)); expected :hutch, :hadamard, :hadamard2, :hadamard3, or a callable.",
            ),
        )
    end
end

function _svd_load_factorization(F::AbstractMatrix; rtol=nothing)
    rows = F isa SparseMatrixCSC ? unique(F.rowval) : collect(axes(F, 1))
    isempty(rows) && throw(
        ArgumentError("SVD load decomposition requires a matrix with at least one row.")
    )
    Fc = Matrix(F[rows, :])
    isempty(Fc) &&
        throw(ArgumentError("SVD load decomposition requires a nonempty load matrix."))
    svdfact = svd(Fc)
    T = float(eltype(Fc))
    tol = if rtol === nothing
        max(size(Fc)...) * eps(T)
    else
        (isfinite(rtol) && rtol > 0) || throw(
            ArgumentError(
                "SVD relative tolerance `rtol` must be positive and finite, got $rtol.",
            ),
        )
        rtol
    end
    isempty(svdfact.S) &&
        throw(ArgumentError("SVD load decomposition produced no singular values."))
    smax = maximum(svdfact.S)
    smax > zero(smax) || throw(
        ArgumentError(
            "Exact SVD load decomposition requires a nonzero load matrix (all singular values are zero).",
        ),
    )
    inds = findall(x -> x > tol * smax, svdfact.S)
    isempty(inds) && throw(
        ArgumentError(
            "No singular value of the load matrix exceeds the relative tolerance (rtol=$tol); cannot build a rank-reduced load basis.",
        ),
    )
    US_dense = svdfact.U[:, inds] * Diagonal(svdfact.S[inds])
    V = svdfact.V[:, inds]
    return rows, US_dense, V, inds
end

struct ExactMean{TF} <: AbstractExactMeanMethod
    F::TF
end
ExactMean() = ExactMean(nothing)

struct ExactSVDMean{TUS} <: AbstractExactMeanMethod
    US::TUS
    n::Int
end
ExactSVDMean() = ExactSVDMean(nothing, 0)
function ExactSVDMean(F::AbstractMatrix; rtol=nothing)
    rows, US_dense, _, inds = _svd_load_factorization(F; rtol)
    I = Int[]
    J = Int[]
    V = eltype(US_dense)[]
    for j in eachindex(inds)
        for i in eachindex(rows)
            push!(I, rows[i])
            push!(J, inds[j])
            push!(V, US_dense[i, j])
        end
    end
    US = sparse(I, J, V, size(F, 1), length(inds))
    return ExactSVDMean(US, size(F, 2))
end

struct TraceEstimationMean{TF,TV,TM} <: AbstractTraceEstimationMeanMethod
    F::TF
    V::TV
    sample_once::Bool
    sample_method::TM
end
function TraceEstimationMean(
    F::AbstractMatrix, nv::Int, sample_once::Bool=true, sample_method=(hutch_rand!)
)
    _check_nv(nv)
    _check_hadamard_nv(sample_method, size(F, 2), nv)
    V = zeros(eltype(F), size(F, 2), nv)
    sample_method(V)
    return TraceEstimationMean(F, V, sample_once, sample_method)
end
struct TraceEstimationSVDMean{TUS,TV,TM} <: AbstractTraceEstimationMeanMethod
    US::TUS
    n::Int
    V::TV
    sample_once::Bool
    sample_method::TM
end
function TraceEstimationSVDMean(
    F::AbstractMatrix,
    nv::Int,
    sample_once::Bool=true,
    sample_method=(hutch_rand!);
    rtol=nothing,
)
    _check_nv(nv)
    US = ExactSVDMean(F; rtol).US
    _check_hadamard_nv(sample_method, size(US, 2), nv)
    V = zeros(eltype(F), size(US, 2), nv)
    sample_method(V)
    sample_once = _is_hadamard_sampler(sample_method) || sample_once
    return TraceEstimationSVDMean(US, size(F, 2), V, sample_once, sample_method)
end
function TraceEstimationSVDMean(
    F::AbstractMatrix,
    V::AbstractMatrix,
    sample_once::Bool=true,
    sample_method=(hutch_rand!);
    rtol=nothing,
)
    _check_nv(size(V, 2))
    US = ExactSVDMean(F; rtol).US
    size(V, 1) == size(US, 2) || throw(
        DimensionMismatch(
            "TraceEstimationSVDMean: V has $(size(V, 1)) rows, but the load SVD basis has $(size(US, 2)) retained modes.",
        ),
    )
    _check_hadamard_nv(sample_method, size(US, 2), size(V, 2))
    sample_once = _is_hadamard_sampler(sample_method) || sample_once
    return TraceEstimationSVDMean(US, size(F, 2), V, sample_once, sample_method)
end

abstract type AbstractDiagonalMethod end
abstract type AbstractExactDiagonalMethod <: AbstractDiagonalMethod end
abstract type AbstractDiagonalEstimationMethod <: AbstractDiagonalMethod end

struct ExactDiagonal{TF,TY,Ttemp} <: AbstractExactDiagonalMethod
    F::TF
    Y::TY # K^-1 F
    temp::Ttemp # f' K^-1 dK/d(filtered x_e) K^-1 f for all e and any one f
end
function ExactDiagonal(F::AbstractMatrix, nE::Int)
    T = float(eltype(F))
    return ExactDiagonal(F, zeros(T, size(F)...), zeros(T, nE))
end

struct ExactSVDDiagonal{TF,TUS,TV,TQ,TY,Ttemp} <: AbstractExactDiagonalMethod
    F::TF
    US::TUS
    V::TV
    Q::TQ # K^-1 US
    Y::TY # Q' dK/d(filtered x_e) Q without the filter
    temp::Ttemp
end
function ExactSVDDiagonal(F::AbstractMatrix, nE::Int; rtol=nothing)
    rows, US_dense, V, inds = _svd_load_factorization(F; rtol)
    I = Int[]
    J = Int[]
    vals = eltype(US_dense)[]
    for j in eachindex(inds)
        for i in eachindex(rows)
            push!(I, rows[i])
            push!(J, inds[j])
            push!(vals, US_dense[i, j])
        end
    end
    US = sparse(I, J, vals, size(F, 1), length(inds))
    T = eltype(US)
    Q = zeros(T, size(US))
    Y = zeros(T, length(inds), length(inds))
    temp = zeros(T, nE)
    return ExactSVDDiagonal(F, US, V, Q, Y, temp)
end

struct DiagonalEstimation{TF,TY,TQ,TV,Ttemp,TM} <: AbstractDiagonalEstimationMethod
    F::TF
    V::TV # all v_i
    Y::TY # K^-1 F v_i for all i
    Q::TQ # K^-1 F * (w .* v_i) for all i
    temp::Ttemp # (w .* v_i)' F' K^-1 dK/d(filtered x_e) K^-1 F v_i for all e and any one v_i
    sample_once::Bool
    sample_method::TM
end
function DiagonalEstimation(
    F::AbstractMatrix, nv::Int, nE::Int, sample_once::Bool=true, sample_method=(hadamard!)
)
    _check_nv(nv)
    _check_hadamard_nv(sample_method, size(F, 2), nv)
    V = zeros(eltype(F), size(F, 2), nv)
    sample_method(V)
    Y = zeros(eltype(F), size(F, 1), nv)
    Q = similar(Y)
    temp = zeros(eltype(F), nE)
    sample_once = _is_hadamard_sampler(sample_method) || sample_once
    return DiagonalEstimation(F, V, Y, Q, temp, sample_once, sample_method)
end
function DiagonalEstimation(
    F::AbstractMatrix,
    V::AbstractMatrix,
    nE::Int,
    sample_once::Bool=true,
    sample_method=(hadamard!),
)
    _check_nv(size(V, 2))
    size(V, 1) == size(F, 2) || throw(
        DimensionMismatch(
            "DiagonalEstimation: V has $(size(V, 1)) rows, expected $(size(F, 2)) (the number of load scenarios).",
        ),
    )
    _check_hadamard_nv(sample_method, size(F, 2), size(V, 2))
    Y = zeros(eltype(F), size(F, 1), size(V, 2))
    Q = similar(Y)
    temp = zeros(eltype(F), nE)
    sample_once = _is_hadamard_sampler(sample_method) || sample_once
    return DiagonalEstimation(F, V, Y, Q, temp, sample_once, sample_method)
end
