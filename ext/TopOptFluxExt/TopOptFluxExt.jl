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
# the same precision as `init_params`.
function _model_to_float64(nn_model)
    return Flux.fmap(nn_model) do x
        if x isa AbstractArray{<:AbstractFloat}
            return Float64.(x)
        elseif x isa AbstractFloat
            return Float64(x)
        end
        return x
    end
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
        centroids[i] = Float64.(coord)
    end
    return centroids
end

function _build_neural_network_fun(
    nn_model,
    model_coords::AbstractVector{<:AbstractVector{<:Real}},
    transform::Union{Nothing,Function}=nothing,
)
    centroids = _validate_centroids(model_coords)
    dim = length(first(centroids))
    model = _model_to_float64(nn_model)
    p, re = destructure(model)
    init_params = Float64.(p)

    outputs = try
        [getindex(model(c), 1) for c in centroids]
    catch err
        throw(
            ArgumentError(
                "NeuralNetworkFun: model evaluation on $(dim)-dimensional centroids failed: " *
                sprint(showerror, err),
            ),
        )
    end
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

    params_to_out = p -> getindex.(re(p).(centroids), 1)
    validate_input =
        x -> begin
            length(x) == dim || throw(
                ArgumentError(
                    "NeuralNetworkFun prediction expects $dim coordinates; got $(length(x))",
                ),
            )
            all(isfinite, x) || throw(
                ArgumentError(
                    "NeuralNetworkFun prediction coordinates contain non-finite values",
                ),
            )
            xf = Float64.(x)
            return transform === nothing ? xf : transform(xf)
        end
    in_to_out = Flux.Chain(validate_input, model)
    return NeuralNetworkFun(model, init_params, params_to_out, in_to_out, centroids)
end

function NeuralNetworkFun(nn_model, input_coords::AbstractVector{<:AbstractVector{<:Real}})
    return _build_neural_network_fun(nn_model, input_coords)
end

function NeuralNetworkFun(nn_model, problem::AbstractTopOptProblem; scale=true)
    centroids = getcentroids(problem)
    validated = _validate_centroids(centroids)
    if !scale
        return _build_neural_network_fun(nn_model, validated)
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
    transform = x -> [(x[j] - means[j]) / scales[j] for j in 1:dim]
    return _build_neural_network_fun(nn_model, scaled, transform)
end

end
