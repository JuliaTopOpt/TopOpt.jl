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

    # The static viewer calls every problem visualizer with this shared keyword
    # bundle; heat plots must accept it without forwarding UI/arrow keywords to
    # Makie.mesh!.
    fig = visualize(
        problem;
        topology=topology,
        interactive=false,
        undeformed_mesh_color=RGBAf(0.6, 0.6, 0.6, 0.85),
        draw_legend=false,
        load_arrow_color=RGBAf(0.72, 0.12, 0.1, 1.0),
        support_arrow_color=RGBAf(0.72, 0.5, 0.02, 1.0),
        lighting=:none,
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

@testset "Tutorial static-viewer keyword compatibility" begin
    static_kw = (;
        interactive=false,
        undeformed_mesh_color=RGBAf(0.6, 0.6, 0.6, 0.85),
        draw_legend=false,
        load_arrow_color=RGBAf(0.72, 0.12, 0.1, 1.0),
        support_arrow_color=RGBAf(0.72, 0.5, 0.02, 1.0),
        lighting=:none,
    )

    continuum_2d = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    continuum_3d = PointLoadCantilever((4, 2, 2), (1.0, 1.0, 1.0), 1.0, 0.3, 1.0)
    heat_2d = HeatConductionProblem((4, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0)

    ins_dir = joinpath(@__DIR__, "truss_topopt_problems", "instances", "ground_meshes")
    truss_problems = map(("tim_2d.json", "tim_3d.json")) do filename
        node_points, elements, mats, crosssecs, fixities, load_cases = load_truss_json(
            joinpath(ins_dir, filename)
        )
        return TrussProblem(
            node_points, elements, load_cases["0"], fixities, mats, crosssecs
        )
    end

    for problem in (continuum_2d, continuum_3d, heat_2d, truss_problems...)
        topology = ones(getncells(problem))
        fig = visualize(problem; topology, static_kw...)
        @test fig isa Makie.Figure
    end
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

const _AuditTopOptFlux = Base.get_extension(TopOpt, :TopOptFluxExt)
@testset "Flux extension internal branch coverage" begin
    @test _AuditTopOptFlux !== nothing
    EXT = _AuditTopOptFlux

    @testset "_model_to_float64 conversion branches" begin
        model64 = Flux.Chain(Flux.Dense(2, 1, sigmoid))
        p64, _ = Flux.destructure(model64)
        p64_out, _ = Flux.destructure(EXT._model_to_float64(model64))
        @test p64_out == p64
        model32 = Flux.fmap(
            x -> x isa AbstractArray ? Float32.(x) : (x isa AbstractFloat ? Float32(x) : x),
            model64,
        )
        converted = EXT._model_to_float64(model32)
        @test converted !== model32
        p, _ = Flux.destructure(converted)
        @test eltype(p) == Float64
        nt32 = (w=Float32(0.5), arr=Float32[1, 2])
        nt64 = EXT._model_to_float64(nt32)
        @test nt64.w isa Float64 && eltype(nt64.arr) == Float64
        @test EXT._model_to_float64(nt64) === nt64
        @test EXT._model_to_float64(:unchanged) === :unchanged
    end

    @testset "Centroid validation and stacking" begin
        valid = [[0.0, 0.0], [1.0, 1.0]]
        @test EXT._validate_centroids(valid) === valid
        @test_throws ArgumentError EXT._validate_centroids(Vector{Vector{Float64}}())
        @test_throws ArgumentError EXT._validate_centroids([Float64[]])
        @test_throws ArgumentError EXT._validate_centroids([[0.0, 0.0], [0.0]])
        @test_throws ArgumentError EXT._validate_centroids([[0.0, NaN]])
        @test_throws ArgumentError EXT._validate_centroids([[0.0f0, 0.0f0], [1.0f0]])
        @test_throws ArgumentError EXT._validate_centroids([[0.0f0, Inf]])
        converted = EXT._validate_centroids([[0, 1], [2, 3]])
        @test converted isa Vector{Vector{Float64}}
        @test converted == [[0.0, 1.0], [2.0, 3.0]]
        views = [view([0.0, 1.0], :), view([2.0, 3.0], :)]
        conv_views = EXT._validate_centroids(views)
        @test conv_views[1] == [0.0, 1.0]
        @test EXT._stack_centroids([[0.0f0, 1.0f0], [2.0f0, 3.0f0]], 2) ==
            [0.0 2.0; 1.0 3.0]
    end

    @testset "Scalar output and batch extraction branches" begin
        @test EXT._scalar_output(1.5) == 1.5
        @test EXT._scalar_output([2.5, 3.5]) == 2.5
        @test EXT._scalar_output((4.5, 5.5)) == 4.5
        @test EXT._scalar_output(:x) == :x

        @test EXT._extract_batch_outputs(0.5, 1) == [0.5]
        @test_throws ArgumentError EXT._extract_batch_outputs(0.5, 2)
        @test EXT._extract_batch_outputs(fill(0.25), 1) == [0.25]
        @test_throws ArgumentError EXT._extract_batch_outputs(fill(0.25), 2)
        @test EXT._extract_batch_outputs([0.1, 0.2], 2) == [0.1, 0.2]
        @test_throws ArgumentError EXT._extract_batch_outputs([0.1], 2)
        @test EXT._extract_batch_outputs(view([0.1, 0.2, 0.3], 1:2), 2) == [0.1, 0.2]
        @test EXT._extract_batch_outputs(reshape([0.1, 0.2], 1, 2), 2) == [0.1, 0.2]
        @test EXT._extract_batch_outputs(reshape([0.1, 0.2], 2, 1), 2) == [0.1, 0.2]
        @test_throws ArgumentError EXT._extract_batch_outputs(ones(2, 2), 3)
        @test EXT._extract_batch_outputs((0.1, 0.2), 2) == [0.1, 0.2]
        @test_throws ArgumentError EXT._extract_batch_outputs((0.1,), 2)
        @test_throws ArgumentError EXT._extract_batch_outputs(:bad, 1)
    end

    @testset "Model output evaluation and fallback paths" begin
        centroids = [[0.0, 0.0], [1.0, 1.0]]
        X = hcat(centroids...)
        mat_model = x -> [Flux.sigmoid(sum(x[:, j])) for j in 1:size(x, 2)]
        vals, batch_ok = EXT._evaluate_model_outputs(mat_model, centroids, X)
        @test batch_ok
        @test length(vals) == 2

        no_matrix = x -> begin
            x isa AbstractMatrix && error("matrix input unsupported")
            return Flux.sigmoid(sum(x))
        end
        vals, batch_ok = EXT._evaluate_model_outputs(no_matrix, centroids, X)
        @test !batch_ok
        @test length(vals) == 2
        @test all(v -> 0 <= v <= 1, vals)

        scalar_single = x -> 0.5
        vals, batch_ok = EXT._evaluate_model_outputs(
            scalar_single, [[0.0, 0.0]], ones(2, 1)
        )
        @test batch_ok
        @test vals == [0.5]

        bad_batch_and_scalar = x -> begin
            x isa AbstractMatrix && return [0.5]
            error("scalar call failed")
        end
        @test_throws ArgumentError EXT._evaluate_model_outputs(
            bad_batch_and_scalar, centroids, X
        )
    end

    @testset "Prediction validation and scaling transform" begin
        @test EXT._validate_prediction_input([1.0, 2.0], 2, nothing) == [1.0, 2.0]
        @test EXT._validate_prediction_input(Float32[1, 2], 2, nothing) isa Vector{Float64}
        @test EXT._validate_prediction_input(reshape([1.0, 2.0], 2, 1), 2, nothing) isa
            AbstractMatrix
        @test EXT._validate_prediction_input([1.0, 2.0], 2, x -> 2 .* x) == [2.0, 4.0]
        @test_throws ArgumentError EXT._validate_prediction_input([1.0], 2, nothing)
        @test_throws ArgumentError EXT._validate_prediction_input([NaN, 0.0], 2, nothing)
        @test_throws ArgumentError EXT._validate_prediction_input(
            reshape([1.0, 2.0], 1, 2), 2, nothing
        )
        @test_throws ArgumentError EXT._validate_prediction_input(
            zeros(2, 1) .* NaN, 2, nothing
        )
        @test_throws ArgumentError EXT._validate_prediction_input(1.0, 2, nothing)

        tr = EXT._make_scale_transform([0.5], [2.0])
        @test tr([1.5]) == [0.5]
        @test tr(Float32[1.5]) == [0.5]
        @test tr(reshape([1.5], 1, 1)) == reshape([0.5], 1, 1)
        @test_throws ArgumentError tr([1.0, 2.0])
        @test_throws ArgumentError tr(reshape([1.0, 2.0], 2, 1))
        @test_throws ArgumentError tr(Float32[1.0, 2.0])
        @test_throws ArgumentError tr(1.0)
    end

    @testset "NeuralNetworkFun fallback, validation, and coordinate batches" begin
        coords = [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]
        no_matrix = x -> begin
            x isa AbstractMatrix && error("no batched input")
            return Flux.sigmoid(sum(x))
        end
        ml = NeuralNetworkFun(no_matrix, coords)
        train = TrainFunctionFun(ml)(ml.init_params)
        @test length(train) == length(coords)
        @test PredictFunctionFun(ml)(coords[1])[1] ≈ train[1] rtol = 1e-6

        # Validation errors for model construction.
        @test_throws ArgumentError NeuralNetworkFun(x -> error("no evaluation"), coords)
        ml_3d = NeuralNetworkFun(x -> fill(0.5, size(x, 2), 1, 1), coords)
        @test length(TrainFunctionFun(ml_3d)(ml_3d.init_params)) == length(coords)
        @test_throws ArgumentError NeuralNetworkFun(x -> fill(NaN, 1, size(x, 2)), coords)
        @test_throws ArgumentError NeuralNetworkFun(x -> fill(-0.2, 1, size(x, 2)), coords)
        @test_throws ArgumentError NeuralNetworkFun(x -> fill(1.2, 1, size(x, 2)), coords)

        nn = Flux.Chain(Flux.Dense(2, 3, relu), Flux.Dense(3, 1, sigmoid))
        ml_dense = NeuralNetworkFun(nn, coords)
        # Prediction validation through the Flux.Chain wrapper.
        @test_throws ArgumentError PredictFunctionFun(ml_dense)([0.0])
        @test_throws ArgumentError PredictFunctionFun(ml_dense)([Inf, 0.0])
        @test_throws ArgumentError ml_dense.in_to_out(1.0)
        @test_throws ArgumentError ml_dense.in_to_out(reshape([0.0, 0.0], 1, 2))
        @test_throws ArgumentError ml_dense.in_to_out(reshape([NaN, 0.0], 2, 1))
        @test PredictFunctionFun(ml_dense)(Float32[0.2, 0.4])[1] isa Real
        @test ml_dense.in_to_out(hcat([0.0, 0.0], [1.0, 1.0])) isa AbstractMatrix
        @test_throws ArgumentError ml_dense.in_to_out(reshape([0.0, 0.0], 2, 1, 1))

        # Coordinate-wrapped batch prediction: empty, batched, fallback, and error.
        C = TopOpt.Functions.Coordinates
        empty_out = ml_dense(C{Vector{Float64}}[])
        @test empty_out isa PseudoDensities
        @test isempty(empty_out)
        wrapped = [C([0.0, 0.0]), C([0.5, 0.5]), C([1.0, 1.0])]
        out = ml_dense(wrapped)
        @test out isa PseudoDensities
        @test length(out) == 3
        ml_nobatch = NeuralNetworkFun(no_matrix, coords)
        out_nb = ml_nobatch(wrapped)
        @test length(out_nb) == 3
        @test out_nb.x ≈ [PredictFunctionFun(ml_nobatch)(c.coords)[1] for c in wrapped] rtol = 1e-6
        bad_dim = [C([0.0, 0.0]), C([0.5, 0.5, 0.5])]
        @test_throws ArgumentError ml_dense(bad_dim)

        # Problem constructor with scale=false and scale=true.
        problem = PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
        nn2 = Flux.Chain(Flux.Dense(2, 3, relu), Flux.Dense(3, 1, sigmoid))
        ml_noscale = NeuralNetworkFun(nn2, problem; scale=false)
        ml_scale = NeuralNetworkFun(nn2, problem; scale=true)
        @test length(TrainFunctionFun(ml_noscale)(ml_noscale.init_params)) ==
            Ferrite.getncells(problem.ch.dh.grid)
        @test length(TrainFunctionFun(ml_scale)(ml_scale.init_params)) ==
            Ferrite.getncells(problem.ch.dh.grid)
        c = first(getcentroids(problem))
        @test PredictFunctionFun(ml_scale)(Float32.(c))[1] ≈
            PredictFunctionFun(ml_scale)(c)[1] rtol = 1e-4
        Xmat = hcat(c, c)
        @test ml_scale.in_to_out(Float32.(Xmat)) isa AbstractMatrix
    end
end
