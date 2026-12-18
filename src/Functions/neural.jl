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
    return map(CellIterator(dh)) do cell
        return Vector(mean(cell.coords))
    end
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
"""
struct NeuralNetworkFun{Tm,Ti1,Tp,Ti2,Tc} <: AbstractMLModel
    model::Tm
    init_params::Ti1
    params_to_out::Tp
    in_to_out::Ti2
    centroids::Tc
end

"""
    PredictFunctionFun(nn_model)

Prediction function that applies the neural network to each element centroid
to produce the design variable. Used for evaluating a trained model.
"""
struct PredictFunctionFun{Tm<:AbstractMLModel} <: Function
    model::Tm
end
# Model outputs may be a scalar or a one-element array/tuple depending on the
# network's final layer; extract the scalar density consistently.
_nn_output_scalar(y::Real) = y
_nn_output_scalar(y::AbstractArray) = y[1]
_nn_output_scalar(y::Tuple) = y[1]
_nn_output_scalar(y) = y

function (pf::PredictFunctionFun)(in::AbstractVector{<:Real})
    out = pf.model.in_to_out(in)
    vals = if out isa Real
        [out]
    elseif out isa AbstractArray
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
    coords = getfield.(x, :coords)
    vals = map(c -> _nn_output_scalar(ml.in_to_out(c)), coords)
    return PseudoDensities(vals)
end
(ml::NeuralNetworkFun)(x::Coordinates) = PredictFunctionFun(ml)(x.coords)
(ml::NeuralNetworkFun)(x::NNParams) = TrainFunctionFun(ml)(x.p)
