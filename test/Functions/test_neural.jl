using TopOpt
using Test
using Ferrite
using Flux
using TopOpt:
    NeuralNetworkFun,
    Coordinates,
    NNParams,
    PredictFunctionFun,
    TrainFunctionFun,
    getcentroids,
    AbstractMLModel

@testset "Neural Network Functions" begin
    @testset "NeuralNetworkFun Construction" begin
        # Create a simple NN model
        nn = Flux.Chain(Flux.Dense(2, 5, relu), Flux.Dense(5, 1, sigmoid))

        # Create input coordinates (simulating centroids)
        coords = [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]

        # Test NeuralNetworkFun constructor with coordinates
        ml = NeuralNetworkFun(nn, coords)

        @test typeof(ml) <: AbstractMLModel
        @test typeof(ml.model) <: Flux.Chain
        @test length(ml.init_params) > 0
        @test length(ml.centroids) == 3
        @test typeof(ml.params_to_out) <: Function
        @test typeof(ml.in_to_out) <: Flux.Chain
    end

    @testset "NeuralNetworkFun problem constructor" begin
        # Create a simple problem
        problem = PointLoadCantilever((4, 4), (1.0, 1.0), 1.0, 0.3, 1.0)

        # Create a simple NN model
        nn = Flux.Chain(Flux.Dense(2, 3, relu), Flux.Dense(3, 1, sigmoid))

        # Test NeuralNetworkFun constructor with problem and scale=true (default)
        ml = NeuralNetworkFun(nn, problem; scale=true)

        @test typeof(ml) <: AbstractMLModel
        @test typeof(ml.model) <: Flux.Chain
        @test length(ml.init_params) > 0
        @test length(ml.centroids) > 0
        @test typeof(ml.params_to_out) <: Function
        @test typeof(ml.in_to_out) <: Flux.Chain

        # Test with scale=false
        ml_noscale = NeuralNetworkFun(nn, problem; scale=false)
        @test typeof(ml_noscale) <: AbstractMLModel
        @test length(ml_noscale.centroids) == length(ml.centroids)

        # Test getcentroids function directly
        centroids = getcentroids(problem)
        @test length(centroids) > 0
        @test all(c -> length(c) == 2, centroids)  # 2D coordinates
    end

    @testset "PredictFunctionFun and TrainFunctionFun" begin
        # Create a simple NN model
        nn = Flux.Chain(Flux.Dense(2, 3, relu), Flux.Dense(3, 1, sigmoid))

        # Create input coordinates
        coords = [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]

        # Create NeuralNetworkFun
        ml = NeuralNetworkFun(nn, coords)

        # Test PredictFunctionFun
        pred_fn = PredictFunctionFun(ml)
        @test typeof(pred_fn) <: PredictFunctionFun

        # Test calling PredictFunctionFun with coordinates
        input_coords = [0.0, 0.0]
        result = pred_fn(input_coords)
        @test typeof(result) <: PseudoDensities

        # Test TrainFunctionFun
        train_fn = TrainFunctionFun(ml)
        @test typeof(train_fn) <: TrainFunctionFun

        # Test calling TrainFunctionFun with params
        params = ml.init_params
        result_train = train_fn(params)
        @test typeof(result_train) <: PseudoDensities
    end

    @testset "NeuralNetworkFun callable methods" begin
        # Create a simple NN model
        nn = Flux.Chain(Flux.Dense(2, 3, relu), Flux.Dense(3, 1, sigmoid))

        # Create input coordinates
        coords = [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]

        # Create NeuralNetworkFun
        ml = NeuralNetworkFun(nn, coords)

        # Test calling with Coordinates (line 49)
        coord = Coordinates([0.0, 0.0])
        result = ml(coord)
        @test typeof(result) <: PseudoDensities

        # Test calling with vector of Coordinates: one PseudoDensities over
        # all elements, matching the training function's output shape.
        coords_vec = [Coordinates([0.0, 0.0]), Coordinates([0.5, 0.5])]
        results = ml(coords_vec)
        @test results isa PseudoDensities
        @test length(results) == 2
        @test all(0 .<= results.x .<= 1)

        # Test calling with NNParams
        params = NNParams(ml.init_params)
        result_params = ml(params)
        @test typeof(result_params) <: PseudoDensities
    end
end

@testset "Neural network parameter-aware prediction API" begin
    nn = Flux.Chain(Flux.Dense(2, 3, relu), Flux.Dense(3, 1, sigmoid))
    coords = [[0.0, 0.0], [0.5, 0.5]]
    ml = NeuralNetworkFun(nn, coords)
    @test ml.params_to_single_out isa Function
    coeff = [0.0, 0.0]
    # Prediction without optimized parameters still uses the initial network.
    pred0 = PredictFunctionFun(ml)(coeff)
    @test pred0 isa PseudoDensities
    # Prediction with optimized parameters uses the parameter-aware hook.
    p_opt = ml.init_params .+ 0.1
    pred1 = PredictFunctionFun(ml, p_opt)(coeff)
    @test pred1 isa PseudoDensities
    @test all(isfinite, pred1.x)
    @test pred1.x != pred0.x
    @test all(isfinite, TrainFunctionFun(ml)(p_opt).x)
end

@testset "NeuralNetworkFun core branch coverage" begin
    params = [1.0, 2.0]
    model = x -> x
    params_to_out = p -> [p[1], p[2]]
    in_to_out = x -> x[1] + x[2]
    ml = NeuralNetworkFun(model, params, params_to_out, in_to_out, [[0.0, 0.0], [1.0, 1.0]])
    # Initial-parameter and no-parameter prediction paths.
    @test PredictFunctionFun(ml)([0.2, 0.3])[1] ≈ 0.5
    @test PredictFunctionFun(ml, params)([0.2, 0.3])[1] ≈ 0.5
    @test PredictFunctionFun(ml, NNParams(params))([0.2, 0.3])[1] ≈ 0.5
    # Optimized parameters require the extension hook.
    @test_throws ArgumentError PredictFunctionFun(ml, params .+ 1.0)([0.2, 0.3])
    @test_throws ArgumentError PredictFunctionFun(ml, NNParams(params .+ 1.0))([0.2, 0.3])
    @test TrainFunctionFun(ml)(params) == [1.0, 2.0]
    @test ml(Coordinates([0.2, 0.3]))[1] ≈ 0.5

    @test TopOpt.Functions._nn_output_scalar(1.5) == 1.5
    @test TopOpt.Functions._nn_output_scalar([2.5, 3.5]) == 2.5
    @test TopOpt.Functions._nn_output_scalar((4.5, 5.5)) == 4.5
    @test TopOpt.Functions._nn_output_scalar(:x) == :x

    p3 = PointLoadCantilever((2, 2, 2), (1.0, 1.0, 1.0), 1.0, 0.3, 1.0)
    c3 = getcentroids(p3)
    @test length(c3) == 8
    @test all(c -> length(c) == 3, c3)
    p32 = PointLoadCantilever((2, 2), (1.0f0, 1.0f0), 1.0f0, 0.3f0, 1.0f0)
    @test eltype(first(getcentroids(p32))) == Float32
end
