# Regression tests for Makie and Flux extension audit fixes. Included by the
# central test runner after loading TopOpt plus the weak-dependency packages.

using Test
using TopOpt
using Makie
using CairoMakie
using Flux
using Ferrite
using GeometryBasics: TriangleFace
using LinearAlgebra: norm
using ForwardDiff
using TopOpt: PredictFunctionFun, TrainFunctionFun, getcentroids
using TopOpt.TrussTopOptProblems

const TopOptMakie = Base.get_extension(TopOpt, :TopOptMakieExt)
@test TopOptMakie !== nothing

const _flux_batch_calls = Ref(0)

@testset "Makie hexahedron triangulation includes all faces" begin
    tris = TriangleFace{Int}[]
    cell = Ferrite.Hexahedron((1, 2, 3, 4, 5, 6, 7, 8))
    TopOptMakie.to_triangle(tris, cell)
    @test length(tris) == 12
    top_face_nodes = sort(unique([n for tri in tris for n in tri if n in 5:8]))
    @test top_face_nodes == [5, 6, 7, 8]
end

@testset "Makie constant cell_colors and validation" begin
    problem = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    ncells = Ferrite.getncells(problem.ch.dh.grid)
    topology = ones(ncells)

    fig = visualize(
        problem;
        topology=topology,
        cell_colors=fill(1.25, ncells),
        draw_legend=true,
        interactive=false,
        lighting=:none,
    )
    @test fig isa Makie.Figure

    fig = visualize(
        problem;
        topology=topology,
        cell_colors=collect(range(0.0, 1.0; length=ncells)),
        draw_legend=true,
        interactive=false,
        lighting=:none,
    )
    @test fig isa Makie.Figure

    @test_throws ArgumentError visualize(
        problem; topology=ones(ncells - 1), interactive=false
    )
    @test_throws ArgumentError visualize(
        problem; topology=topology, cell_colors=ones(ncells - 1), interactive=false
    )
    bad_colors = ones(ncells)
    bad_colors[1] = NaN
    @test_throws ArgumentError visualize(
        problem; topology=topology, cell_colors=bad_colors, interactive=false
    )
    @test_throws ArgumentError visualize(
        problem;
        topology=topology,
        surface_texture=:stripes,
        texture_period=0.0,
        interactive=false,
    )
    @test_throws ArgumentError visualize(
        problem; topology=topology, cloaddict=Dict(1 => [NaN, 0.0]), interactive=false
    )
    @test_throws ArgumentError visualize(
        problem; topology=topology, u=[NaN], interactive=false
    )
end

@testset "Makie heat visualizer keyword forwarding and validation" begin
    problem = HeatConductionProblem((4, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0)
    ncells = Ferrite.getncells(problem.ch.dh.grid)
    topology = ones(ncells)
    fig = visualize(
        problem;
        topology=topology,
        cell_colors=fill(0.8, ncells),
        draw_legend=true,
        visible=true,
    )
    @test fig isa Makie.Figure
    @test_throws ArgumentError visualize(problem; topology=ones(ncells - 1))
    bad_topology = ones(ncells)
    bad_topology[1] = NaN
    @test_throws ArgumentError visualize(problem; topology=bad_topology)
    @test_throws ArgumentError visualize(
        problem; topology=topology, cell_colors=ones(ncells - 1)
    )
end

@testset "Makie static CSS color helper preserves alpha" begin
    @test TopOptMakie.css_color(RGBAf(1.0, 0.0, 0.0, 0.5)) == "rgba(255, 0, 0, 0.5)"
    @test TopOptMakie.css_color(RGBAf(0.0, 1.0, 0.0, 1.0)) == "rgb(0, 255, 0)"
end

@testset "Makie level-set odd-dimension guards" begin
    lsm = TopOpt.OpenLSTO.LevelSet3D(4, 3, 4)
    @test_throws "even ny and nz" visualize(lsm)

    L = TopOpt.OpenLSTO
    lsm_mesh = L.LevelSetMesh(8, 5)
    level_set = L.LevelSet(
        lsm_mesh, L.LevelSetHole[L.LevelSetHole(4.0, 2.5, 1.0)], 0.5, 6, false
    )
    fea_mesh = L.FEMesh(8, 5)
    study = L.StationaryStudy(fea_mesh, L.SolidMaterial(1.0, 0.3, 1.0), Int[])
    sens = L.SensitivityAnalysis(study)
    result = L.LevelSetResult(
        level_set,
        L.LevelSetBoundary(level_set),
        study,
        sens,
        L.LevelSetBoundaryConditions(
            Tuple{Int,Vector{Float64}}[], Tuple{Int,Vector{Int}}[]
        ),
        Float64[],
        Float64[],
    )
    @test_throws "even number of y-elements" visualize(result)
end

@testset "Makie Truss styling kwargs and guards" begin
    ins_dir = joinpath(@__DIR__, "truss_topopt_problems", "instances", "ground_meshes")
    node_points, elements, mats, crosssecs, fixities, load_cases = load_truss_json(
        joinpath(ins_dir, "tim_2d.json")
    )
    truss_problem = TrussProblem(
        node_points, elements, load_cases["0"], fixities, mats, crosssecs
    )
    topology = ones(Ferrite.getncells(truss_problem))
    fig = visualize(
        truss_problem;
        topology=topology,
        load_arrow_color=RGBAf(0.0, 0.0, 1.0, 1.0),
        support_arrow_color=RGBAf(1.0, 1.0, 0.0, 1.0),
        load_arrow_linewidth=3.0,
        support_arrow_linewidth=4.0,
    )
    @test fig isa Makie.Figure
    @test_throws ArgumentError visualize(truss_problem; topology=ones(length(topology) - 1))
    node_id = first(keys(truss_problem.force))
    original_load = truss_problem.force[node_id]
    truss_problem.force[node_id] = zero(original_load)
    try
        @test_throws "zero norm" visualize(truss_problem; topology=topology)
    finally
        truss_problem.force[node_id] = original_load
    end
end

@testset "Flux NeuralNetworkFun Float64, scaling, and validation" begin
    nn = Flux.Chain(Flux.Dense(2, 3, relu), Flux.Dense(3, 1, sigmoid))
    coords = [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]
    ml = NeuralNetworkFun(nn, coords)
    @test eltype(ml.init_params) == Float64
    model_params, _ = Flux.destructure(ml.model)
    @test eltype(model_params) == Float64
    @test ml.in_to_out isa Flux.Chain
    train_out = TrainFunctionFun(ml)(ml.init_params)
    @test train_out isa PseudoDensities
    @test length(train_out) == length(coords)
    for (i, coord) in enumerate(coords)
        pred = PredictFunctionFun(ml)(coord)
        @test length(pred) == 1
        @test pred[1] ≈ train_out[i] rtol = 1e-6
    end

    # Training and prediction paths must produce the same parameter gradients.
    _, re = Flux.destructure(ml.model)
    p_test = ml.init_params .+ 0.01
    g_train = ForwardDiff.gradient(p -> sum(TrainFunctionFun(ml)(p)), p_test)
    g_predict = ForwardDiff.gradient(p -> sum(re(p)(c)[1] for c in coords), p_test)
    @test g_train ≈ g_predict rtol = 1e-6

    problem = PointLoadCantilever((4, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
    raw_centroids = getcentroids(problem)
    nn_problem = Flux.Chain(Flux.Dense(2, 3, relu), Flux.Dense(3, 1, sigmoid))
    ml_problem = NeuralNetworkFun(nn_problem, problem; scale=true)
    train_problem = TrainFunctionFun(ml_problem)(ml_problem.init_params)
    for (i, coord) in enumerate(raw_centroids)
        pred = PredictFunctionFun(ml_problem)(coord)
        @test pred[1] ≈ train_problem[i] rtol = 1e-6
    end

    # A constant centroid axis has zero standard deviation; scaling must leave
    # it finite instead of dividing by zero.
    constant_problem = PointLoadCantilever((1, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    nn_const = Flux.Chain(Flux.Dense(2, 3, relu), Flux.Dense(3, 1, sigmoid))
    ml_const = NeuralNetworkFun(nn_const, constant_problem; scale=true)
    @test all(all(isfinite, c) for c in ml_const.centroids)
    @test all(isfinite, TrainFunctionFun(ml_const)(ml_const.init_params))
    @test all(isfinite, PredictFunctionFun(ml_const)(first(getcentroids(constant_problem))))

    @test_throws ArgumentError NeuralNetworkFun(nn, Vector{Vector{Float64}}())
    @test_throws ArgumentError NeuralNetworkFun(nn, [[0.0, 0.0], [0.5]])
    @test_throws ArgumentError NeuralNetworkFun(nn, [[Inf, 0.0]])
    @test_throws ArgumentError PredictFunctionFun(ml)([0.0])
    @test_throws ArgumentError PredictFunctionFun(ml)([NaN, 0.0])
    bad_model = Flux.Chain(Flux.Dense(2, 1), x -> x .+ 2.0)
    @test_throws ArgumentError NeuralNetworkFun(bad_model, coords)
end

@testset "Flux NeuralNetworkFun scalar/tuple outputs and batched path" begin
    coords = [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]
    scalar_model = x -> Flux.sigmoid(sum(x))
    ml_scalar = NeuralNetworkFun(scalar_model, coords)
    train_scalar = TrainFunctionFun(ml_scalar)(ml_scalar.init_params)
    @test length(train_scalar) == length(coords)
    @test PredictFunctionFun(ml_scalar)(coords[1])[1] ≈ train_scalar[1] rtol = 1e-6

    tuple_model = x -> (Flux.sigmoid(sum(x)),)
    ml_tuple = NeuralNetworkFun(tuple_model, coords)
    train_tuple = TrainFunctionFun(ml_tuple)(ml_tuple.init_params)
    @test length(train_tuple) == length(coords)
    @test PredictFunctionFun(ml_tuple)(coords[1])[1] ≈ train_tuple[1] rtol = 1e-6

    nn = Flux.Chain(Flux.Dense(2, 3, relu), Flux.Dense(3, 1, sigmoid))
    ml = NeuralNetworkFun(nn, coords)
    X = hcat(coords...)
    batched = ml.in_to_out(X)
    @test batched isa AbstractMatrix
    @test vec(batched) ≈ TrainFunctionFun(ml)(ml.init_params) rtol = 1e-6

    # Training must evaluate the model once on the stacked centroid matrix
    # when the model supports matrix inputs.
    dense1 = Flux.Dense(randn(Float64, 3, 2), randn(Float64, 3), relu)
    dense2 = Flux.Dense(randn(Float64, 1, 3), randn(Float64, 1), sigmoid)
    counting_layer = x -> (_flux_batch_calls[] += 1; dense1(x))
    ml_count = NeuralNetworkFun(Flux.Chain(counting_layer, dense2), coords)
    _flux_batch_calls[] = 0
    TrainFunctionFun(ml_count)(ml_count.init_params)
    @test _flux_batch_calls[] == 1

    p_test = ml.init_params .+ 0.01
    _, re = Flux.destructure(ml.model)
    g_train = ForwardDiff.gradient(p -> sum(TrainFunctionFun(ml)(p)), p_test)
    g_ref = ForwardDiff.gradient(p -> sum(re(p)(c)[1] for c in coords), p_test)
    @test g_train ≈ g_ref rtol = 1e-6

    # Parameter-aware prediction must use the supplied optimized parameters.
    p_opt = ml.init_params .+ 0.02
    train_opt = TrainFunctionFun(ml)(p_opt)
    for (i, c) in enumerate(coords)
        @test PredictFunctionFun(ml, p_opt)(c)[1] ≈ train_opt[i] rtol = 1e-6
        @test PredictFunctionFun(ml, TopOpt.Functions.NNParams(p_opt))(c)[1] ≈ train_opt[i] rtol =
            1e-6
    end
    problem = PointLoadCantilever((4, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
    nn_scaled = Flux.Chain(Flux.Dense(2, 3, relu), Flux.Dense(3, 1, sigmoid))
    ml_scaled = NeuralNetworkFun(nn_scaled, problem; scale=true)
    p_scaled = ml_scaled.init_params .+ 0.03
    train_scaled = TrainFunctionFun(ml_scaled)(p_scaled)
    for (i, c) in enumerate(getcentroids(problem))
        @test PredictFunctionFun(ml_scaled, p_scaled)(c)[1] ≈ train_scaled[i] rtol = 1e-6
    end
end
