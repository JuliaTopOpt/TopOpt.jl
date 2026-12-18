module TopOptFluxExt

using Flux
using Flux: destructure
using TopOpt: TopOpt
using TopOpt.TopOptProblems: AbstractTopOptProblem
import TopOpt.Functions: NeuralNetworkFun
using TopOpt.Functions: getcentroids
using Statistics: mean, std

# The NeuralNetworkFun struct and all non-Flux methods live in the main package.
# This extension adds the two constructors that require Flux.destructure.

# Convert a Flux model's parameters to Float64 so training and prediction use
# the same precision as `init_params`. Arrays already stored as Float64 are
# reused without copying.
function _model_to_float64(nn_model)
    changed = Ref(false)
    converted = Flux.fmap(nn_model) do x
        if x isa AbstractArray{Float64}
            return x
        elseif x isa AbstractArray{<:AbstractFloat}
            changed[] = true
            return Float64.(x)
        elseif x isa Float64
            return x
        elseif x isa AbstractFloat
            changed[] = true
            return Float64(x)
        end
        return x
    end
    return changed[] ? converted : nn_model
end

function _validate_centroids(input_coords::AbstractVector{<:AbstractVector{<:Real}})
    isempty(input_coords) && throw(
        ArgumentError("NeuralNetworkFun: at least one centroid coordinate is required")
    )
    dim = length(first(input_coords))
    dim > 0 || throw(
        ArgumentError(
            "NeuralNetworkFun: centroid coordinates must have at least one component"
        ),
    )
    if input_coords isa AbstractVector{Vector{Float64}}
        for (i, coord) in enumerate(input_coords)
            length(coord) == dim || throw(
                ArgumentError(
                    "NeuralNetworkFun: centroid $i has $(length(coord)) components; expected $dim",
                ),
            )
            all(isfinite, coord) || throw(
                ArgumentError(
                    "NeuralNetworkFun: centroid $i contains non-finite coordinates"
                ),
            )
        end
        return input_coords
    end
    centroids = Vector{Vector{Float64}}(undef, length(input_coords))
    for (i, coord) in enumerate(input_coords)
        length(coord) == dim || throw(
            ArgumentError(
                "NeuralNetworkFun: centroid $i has $(length(coord)) components; expected $dim",
            ),
        )
        all(isfinite, coord) || throw(
            ArgumentError("NeuralNetworkFun: centroid $i contains non-finite coordinates"),
        )
        centroids[i] = coord isa Vector{Float64} ? coord : Float64.(coord)
    end
    return centroids
end

function _stack_centroids(centroids::AbstractVector{<:AbstractVector}, dim::Int)
    n = length(centroids)
    X = Matrix{Float64}(undef, dim, n)
    for j in 1:n
        coord = centroids[j]
        for (i, v) in enumerate(coord)
            X[i, j] = Float64(v)
        end
    end
    return X
end

# Extract a scalar output consistently for scalar, array/tuple, and other
# single-output model returns.
_scalar_output(y::Real) = y
_scalar_output(y::AbstractArray) = y[1]
_scalar_output(y::Tuple) = y[1]
_scalar_output(y) = y

# Extract one output per centroid from a batched model result. Throwing here
# tells the caller to fall back to scalar per-centroid calls for models that
# do not support matrix inputs.
function _extract_batch_outputs(y, n::Int)
    if y isa Real
        n == 1 || throw(
            ArgumentError("NeuralNetworkFun: model returned a scalar for $n centroids")
        )
        return [y]
    elseif y isa AbstractArray
        nd = ndims(y)
        if nd == 0
            n == 1 || throw(
                ArgumentError("NeuralNetworkFun: model returned a scalar for $n centroids"),
            )
            return [y[]]
        elseif nd == 1
            length(y) == n || throw(
                ArgumentError(
                    "NeuralNetworkFun: batched model output has length $(length(y)); expected $n",
                ),
            )
            return y isa Vector ? y : collect(y)
        elseif nd == 2
            if size(y, 2) == n && size(y, 1) >= 1
                return y[1, :]
            elseif size(y, 1) == n && size(y, 2) == 1
                return y[:, 1]
            end
        end
        throw(
            ArgumentError(
                "NeuralNetworkFun: batched model output has size $(size(y)); expected one output per centroid",
            ),
        )
    elseif y isa Tuple
        length(y) == n || throw(
            ArgumentError(
                "NeuralNetworkFun: batched model output tuple has length $(length(y)); expected $n",
            ),
        )
        return [_scalar_output(v) for v in y]
    end
    return throw(
        ArgumentError(
            "NeuralNetworkFun: unsupported batched model output type $(typeof(y))"
        ),
    )
end

function _evaluate_model_outputs(model, centroids, X::Matrix{Float64})
    n = length(centroids)
    y = try
        model(X)
    catch
        nothing
    end
    if y !== nothing
        batch_vals = try
            _extract_batch_outputs(y, n)
        catch
            nothing
        end
        if batch_vals !== nothing
            return batch_vals, true
        end
    end
    dim = length(first(centroids))
    outputs = try
        [_scalar_output(model(coord)) for coord in centroids]
    catch err
        throw(
            ArgumentError(
                "NeuralNetworkFun: model evaluation on $(dim)-dimensional centroids failed: " *
                sprint(showerror, err),
            ),
        )
    end
    return outputs, false
end

function _validate_prediction_input(x, dim::Int, transform)
    if x isa AbstractMatrix
        size(x, 1) == dim || throw(
            ArgumentError(
                "NeuralNetworkFun prediction expects $dim coordinates; got $(size(x, 1))",
            ),
        )
        all(isfinite, x) || throw(
            ArgumentError(
                "NeuralNetworkFun prediction coordinates contain non-finite values"
            ),
        )
        xf = eltype(x) === Float64 ? x : Float64.(x)
        return transform === nothing ? xf : transform(xf)
    elseif x isa AbstractVector
        length(x) == dim || throw(
            ArgumentError(
                "NeuralNetworkFun prediction expects $dim coordinates; got $(length(x))"
            ),
        )
        all(isfinite, x) || throw(
            ArgumentError(
                "NeuralNetworkFun prediction coordinates contain non-finite values"
            ),
        )
        xf = eltype(x) === Float64 ? x : Float64.(x)
        return transform === nothing ? xf : transform(xf)
    end
    return throw(
        ArgumentError(
            "NeuralNetworkFun prediction expects an AbstractVector or AbstractMatrix of coordinates; got $(typeof(x))",
        ),
    )
end

function _make_scale_transform(means::Vector{Float64}, scales::Vector{Float64})
    dim = length(means)
    return function (x)
        if x isa AbstractMatrix
            size(x, 1) == dim || throw(
                ArgumentError(
                    "NeuralNetworkFun prediction expects $dim coordinates; got $(size(x, 1))",
                ),
            )
            out = similar(x, Float64)
            for col in axes(x, 2)
                for (i, row) in enumerate(axes(x, 1))
                    out[row, col] = (x[row, col] - means[i]) / scales[i]
                end
            end
            return out
        elseif x isa AbstractVector
            length(x) == dim || throw(
                ArgumentError(
                    "NeuralNetworkFun prediction expects $dim coordinates; got $(length(x))",
                ),
            )
            out = similar(x, Float64)
            for (i, idx) in enumerate(eachindex(x))
                out[idx] = (x[idx] - means[i]) / scales[i]
            end
            return out
        end
        return throw(
            ArgumentError(
                "NeuralNetworkFun prediction expects an AbstractVector or AbstractMatrix of coordinates; got $(typeof(x))",
            ),
        )
    end
end

function _build_neural_network_fun(
    nn_model,
    model_coords::AbstractVector{<:AbstractVector{<:Real}};
    transform::Union{Nothing,Function}=nothing,
    validated::Bool=false,
)
    centroids = validated ? model_coords : _validate_centroids(model_coords)
    dim = length(first(centroids))
    model = _model_to_float64(nn_model)
    p, re = destructure(model)
    init_params = p isa Vector{Float64} ? p : Float64.(p)
    X = _stack_centroids(centroids, dim)

    outputs, batch_ok = _evaluate_model_outputs(model, centroids, X)
    all(isfinite, outputs) || throw(
        ArgumentError(
            "NeuralNetworkFun: model produced non-finite outputs on the centroids"
        ),
    )
    min_output, max_output = extrema(outputs)
    (0.0 <= min_output && max_output <= 1.0) || throw(
        ArgumentError(
            "NeuralNetworkFun: model outputs must lie in [0, 1]; got range " *
            "[$min_output, $max_output]",
        ),
    )

    ncentroids = length(centroids)
    if batch_ok
        params_to_out = p -> _extract_batch_outputs(re(p)(X), ncentroids)
    else
        params_to_out = p -> [_scalar_output(re(p)(c)) for c in centroids]
    end
    validate_input = x -> _validate_prediction_input(x, dim, transform)
    params_to_single_out = function (p, x)
        xf = _validate_prediction_input(x, dim, transform)
        return _scalar_output(re(p)(xf))
    end
    in_to_out = Flux.Chain(validate_input, model)
    return NeuralNetworkFun(
        model, init_params, params_to_out, in_to_out, centroids, params_to_single_out
    )
end

function NeuralNetworkFun(nn_model, input_coords::AbstractVector{<:AbstractVector{<:Real}})
    return _build_neural_network_fun(nn_model, input_coords)
end

# Batched prediction for coordinate-wrapped centroids. Falls back to the
# per-centroid path when the model does not accept matrix inputs.
function _predict_coordinates_batch(
    ml::NeuralNetworkFun, coords::AbstractVector{<:TopOpt.Functions.Coordinates}
)
    n = length(coords)
    n == 0 && return TopOpt.PseudoDensities(Float64[])
    dim = length(first(coords).coords)
    X = Matrix{Float64}(undef, dim, n)
    for j in 1:n
        coord = coords[j].coords
        length(coord) == dim || throw(
            ArgumentError(
                "NeuralNetworkFun prediction expects $dim coordinates; got $(length(coord))",
            ),
        )
        for (i, v) in enumerate(coord)
            X[i, j] = Float64(v)
        end
    end
    vals = try
        _extract_batch_outputs(ml.in_to_out(X), n)
    catch
        [_scalar_output(ml.in_to_out(coords[j].coords)) for j in 1:n]
    end
    return TopOpt.PseudoDensities(vals)
end

function (ml::NeuralNetworkFun)(x::Vector{<:TopOpt.Functions.Coordinates})
    return _predict_coordinates_batch(ml, x)
end

function NeuralNetworkFun(nn_model, problem::AbstractTopOptProblem; scale=true)
    centroids = getcentroids(problem)
    validated = _validate_centroids(centroids)
    if !scale
        return _build_neural_network_fun(nn_model, validated; validated=true)
    end
    dim = length(first(validated))
    means = [mean(c[j] for c in validated) for j in 1:dim]
    stds = [std(c[j] for c in validated) for j in 1:dim]
    scales = [isfinite(s) && s > 0.0 ? s : 1.0 for s in stds]
    all(isfinite, means) && all(isfinite, scales) || throw(
        ArgumentError(
            "NeuralNetworkFun: centroid scaling statistics are not finite " *
            "(mean=$means, scale=$scales)",
        ),
    )
    scaled = [[(c[j] - means[j]) / scales[j] for j in 1:dim] for c in validated]
    transform = _make_scale_transform(means, scales)
    return _build_neural_network_fun(nn_model, scaled; transform, validated=true)
end

end
