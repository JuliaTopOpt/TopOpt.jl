"""
    Coordinates(coords)

Wrapper for the centroid coordinates of the elements, used as the input to the
neural-network model in [`NeuralNetworkFun`](@ref).
"""
struct Coordinates{C}
    coords::C
end

"""
    NNParams(p)

Wrapper for the neural network's weights and biases `p`, the design variables
of a neural-network-parametrized topology optimization.
"""
struct NNParams{W}
    p::W
end

"""
    getcentroids(problem::AbstractTopOptProblem)

Return a vector of the element centroid coordinates for `problem`.
"""
function getcentroids(problem::AbstractTopOptProblem)
    dh = problem.ch.dh
    dim = TopOptProblems.getdim(problem)
    T = float(TopOptProblems.floattype(problem))
    ncells = getncells(dh.grid)
    centroids = Vector{Vector{T}}(undef, ncells)
    for (i, cell) in enumerate(CellIterator(dh))
        coord = Vector{T}(undef, dim)
        fill!(coord, zero(T))
        invn = inv(convert(T, length(cell.coords)))
        for c in cell.coords
            for d in 1:dim
                coord[d] += convert(T, c[d]) * invn
            end
        end
        centroids[i] = coord
    end
    return centroids
end

"""
    AbstractMLModel

Abstract supertype for machine-learning models that re-parametrize the design
(e.g. [`NeuralNetworkFun`](@ref)).
"""
abstract type AbstractMLModel end

"""
    NeuralNetworkFun(nn, problem)

Re-parametrizes the design in terms of a neural network's weights and biases.
`nn` is a `Flux.jl` model whose first layer takes 2 (or 3) coordinates for 2D
(or 3D) and whose last layer returns a scalar in [0, 1]. In prediction mode
the network is called on each element's centroid to produce that element's
design variable.

`params_to_single_out(p, x)` is the optional parameter-aware prediction hook:
it evaluates the network with parameter vector `p` on one input coordinate
`x` and returns the scalar output. It lets `PredictFunctionFun(model, p)` use
optimized parameters instead of the stale initial network weights. The
`TopOptFluxExt` extension is expected to provide this hook; when it is absent,
parameter-aware single-coordinate prediction fails fast rather than silently
using the initial parameters.
"""
struct NeuralNetworkFun{Tm,Ti1,Tp,Ti2,Tc,Tps} <: AbstractMLModel
    model::Tm
    init_params::Ti1
    params_to_out::Tp
    in_to_out::Ti2
    centroids::Tc
    params_to_single_out::Tps
end
function NeuralNetworkFun(model, init_params, params_to_out, in_to_out, centroids)
    return NeuralNetworkFun{
        typeof(model),
        typeof(init_params),
        typeof(params_to_out),
        typeof(in_to_out),
        typeof(centroids),
        Nothing,
    }(
        model, init_params, params_to_out, in_to_out, centroids, nothing
    )
end
"""
    PredictFunctionFun(nn_model[, params])

Prediction function that applies the neural network to each element centroid
to produce the design variable. Used for evaluating a trained model. Pass
`params` (a parameter vector or [`NNParams`](@ref)) to predict with optimized
network parameters; this requires the model's `params_to_single_out(p, x)`
hook.
"""
struct PredictFunctionFun{Tm<:AbstractMLModel,TP} <: Function
    model::Tm
    params::TP
end
PredictFunctionFun(model::AbstractMLModel) = PredictFunctionFun(model, nothing)
# Model outputs may be a scalar or a one-element array/tuple depending on the
# network's final layer; extract the scalar density consistently.
_nn_output_scalar(y::Real) = y
_nn_output_scalar(y::AbstractArray) = y[1]
_nn_output_scalar(y::Tuple) = y[1]
_nn_output_scalar(y) = y

function _predict_scalar(ml::NeuralNetworkFun, params, in::AbstractVector{<:Real})
    if params === nothing
        return _nn_output_scalar(ml.in_to_out(in))
    end
    p = params isa NNParams ? params.p : params
    hook = ml.params_to_single_out
    if hook !== nothing
        return _nn_output_scalar(hook(p, in))
    end
    if p == ml.init_params
        return _nn_output_scalar(ml.in_to_out(in))
    end
    return throw(
        ArgumentError(
            "PredictFunctionFun: prediction with optimized parameters requires a " *
            "NeuralNetworkFun with a `params_to_single_out(p, x)` hook. " *
            "Construct the model through TopOptFluxExt with this hook, or predict " *
            "all centroids with TrainFunctionFun(model)(p).",
        ),
    )
end

function (pf::PredictFunctionFun)(in::AbstractVector{<:Real})
    out = _predict_scalar(pf.model, pf.params, in)
    vals = if out isa AbstractArray
        vec(out)
    elseif out isa Tuple
        collect(out)
    else
        [out]
    end
    return PseudoDensities(vals)
end

"""
    TrainFunctionFun(nn_model)

The training function used in the re-parameterized topology optimization
formulation. Takes the vector of neural-network weights/biases `p` and returns
the vector of element-wise design variables `x`.
"""
struct TrainFunctionFun{Tm<:AbstractMLModel} <: Function
    model::Tm
end
function (tf::TrainFunctionFun)(p::AbstractVector{<:Real})
    return PseudoDensities(tf.model.params_to_out(p))
end

function (ml::NeuralNetworkFun)(x::AbstractVector{<:Coordinates})
    vals = map(c -> _nn_output_scalar(ml.in_to_out(c.coords)), x)
    return PseudoDensities(vals)
end
(ml::NeuralNetworkFun)(x::Coordinates) = PredictFunctionFun(ml)(x.coords)
function (ml::NeuralNetworkFun)(x::Coordinates, p::Union{NNParams,AbstractVector{<:Real}})
    return PredictFunctionFun(ml, p)(x.coords)
end
(ml::NeuralNetworkFun)(x::NNParams) = TrainFunctionFun(ml)(x.p)
