using Test
using TopOpt

const L = TopOpt.OpenLSTO
const LS = TopOpt.LevelSet

const COMPLIANCE_HOLES = L.LevelSetHole[
    L.LevelSetHole(8, 4, 2),
    L.LevelSetHole(16, 4, 2),
    L.LevelSetHole(24, 4, 2),
    L.LevelSetHole(12, 8, 2),
    L.LevelSetHole(20, 8, 2),
    L.LevelSetHole(28, 8, 2),
    L.LevelSetHole(8, 12, 2),
    L.LevelSetHole(16, 12, 2),
    L.LevelSetHole(24, 12, 2),
]
const STRESS_HOLES = L.LevelSetHole[
    L.LevelSetHole(8, 8, 4),
    L.LevelSetHole(8, 20, 4),
    L.LevelSetHole(8, 32, 4),
    L.LevelSetHole(20, 8, 4),
    L.LevelSetHole(32, 8, 4),
]

function cantilever_problem(; nelx=40, nely=20, force=0.5)
    grid = RectilinearGrid((Int(nelx), Int(nely)), (1.0, 1.0))
    return ElasticityProblem(
        grid,
        1.0,
        0.3;
        supports=[(x -> abs(x[1]) <= 1e-10, 1:2)],
        loads=[((Float64(nelx), Float64(nely ÷ 2)), (0.0, -force))],
        planestress=true,
    )
end

function lbeam_benchmark_problem(; nelx=40, nely=40, node_force=1.5)
    grid = RectilinearGrid((Int(nelx), Int(nely)), (1.0, 1.0))
    load_y = round(Int, nely * 2 / 5)
    return ElasticityProblem(
        grid,
        1.0,
        0.3;
        supports=[(x -> abs(x[2] - Float64(nely)) <= 1e-10, 1:2)],
        loads=[
            ((Float64(nelx - 1), Float64(load_y)), (0.0, -node_force)),
            ((Float64(nelx), Float64(load_y)), (0.0, -node_force)),
        ],
        planestress=true,
    )
end

function read_reference_rows(path::AbstractString, ncols::Int)
    rows = Vector{Vector{Float64}}()
    for line in eachline(path)
        tokens = split(line)
        length(tokens) == ncols || continue
        push!(rows, parse.(Float64, tokens))
    end
    return rows
end

function cantilever3d_problem(; nelx=8, nely=4, nelz=4)
    grid = RectilinearGrid((Int(nelx), Int(nely), Int(nelz)), (1.0, 1.0, 1.0))
    loads = [((Float64(nelx), Float64(y), 0.0), (0.0, 0.0, -1.0)) for y in 0:nely]
    return ElasticityProblem(
        grid,
        1.0,
        0.3;
        supports=[(x -> abs(x[1]) <= 1e-9, 1:3)],
        loads=loads,
        planestress=false,
    )
end

@testset "LevelSet shared-FEA drivers" begin
    @testset "compliance reference and faithful translation comparison" begin
        reference = get(
            ENV,
            "OPENLSTO_REFERENCE",
            joinpath(@__DIR__, "..", "OpenLSTO", "reference_40x20.txt"),
        )
        rows = read_reference_rows(reference, 3)
        @test !isempty(rows)
        problem = cantilever_problem(; nelx=40, nely=20, force=0.5)
        result = LS.compliance_minimization(
            problem; holes=COMPLIANCE_HOLES, max_iterations=length(rows), verbose=false
        )
        @test length(result.objectives) == length(rows)
        @test length(result.areas) == length(rows)
        @test result.objectives[1] ≈ rows[1][2] rtol = 1e-6
        @test result.areas[1] ≈ rows[1][3] atol = 1e-8
        @test result.areas[end] ≈ rows[end][3] atol = 1e-2
        @test result.objectives[end] ≈ rows[end][2] rtol = 1e-2
        @test length(LS.area_fractions(result)) == 40 * 20
        @test result.problem isa ElasticityProblem
        @test getplanestress(result.problem)

        old = L.compliance_minimization(;
            nelx=40, nely=20, holes=COMPLIANCE_HOLES, max_iterations=1, verbose=false
        )
        new = LS.compliance_minimization(
            problem; holes=COMPLIANCE_HOLES, max_iterations=1, verbose=false
        )
        @test new.objectives[1] ≈ old.objectives[1] rtol = 1e-8
        @test new.areas[1] ≈ old.areas[1] atol = 1e-12
    end

    @testset "stress reference and faithful translation comparison" begin
        reference = get(
            ENV,
            "OPENLSTO_STRESS_REFERENCE",
            joinpath(@__DIR__, "..", "OpenLSTO", "reference_stress_40x40.txt"),
        )
        rows = read_reference_rows(reference, 4)
        @test !isempty(rows)
        problem = lbeam_benchmark_problem(; nelx=40, nely=40)
        result = LS.stress_minimization(
            problem; holes=STRESS_HOLES, max_iterations=length(rows), verbose=false
        )
        @test length(result.objectives) == length(rows)
        @test length(result.areas) == length(rows)
        @test result.objectives[1] ≈ rows[1][2] rtol = 1e-6
        @test result.areas[1] ≈ rows[1][4] atol = 1e-8
        @test result.areas[end] ≈ rows[end][4] atol = 1e-2
        @test result.objectives[end] ≈ rows[end][2] rtol = 2e-2
        @test result.sensitivities.von_mises_max ≈ rows[end][3] rtol = 2e-2
        @test length(LS.area_fractions(result)) == 40 * 40

        holes20 = L.LevelSetHole[
            L.LevelSetHole(4, 4, 2),
            L.LevelSetHole(4, 10, 2),
            L.LevelSetHole(4, 16, 2),
            L.LevelSetHole(10, 4, 2),
            L.LevelSetHole(16, 4, 2),
        ]
        prob20 = lbeam_benchmark_problem(; nelx=20, nely=20)
        old = L.stress_minimization(;
            nelx=20, nely=20, holes=holes20, max_iterations=1, verbose=false
        )
        new = LS.stress_minimization(prob20; holes=holes20, max_iterations=1, verbose=false)
        @test new.objectives[1] ≈ old.objectives[1] rtol = 1e-6
        @test new.areas[1] ≈ old.areas[1] atol = 1e-12
        @test new.sensitivities.von_mises_max ≈ old.sensitivities.von_mises_max rtol = 1e-5
        for field in (:sensitivities, :sensitivity_component1, :sensitivity_component2)
            old_field = getfield(old.sensitivities, field)
            new_field = getfield(new.sensitivities, field)
            scale = maximum(abs, reduce(vcat, old_field))
            maxdiff = maximum(
                abs(old_field[e][j] - new_field[e][j]) for e in eachindex(old_field) for
                j in 1:4
            )
            @test maxdiff <= 1e-4 * max(scale, 1.0)
        end
    end

    @testset "3D shared-FEA compliance driver" begin
        problem = cantilever3d_problem(; nelx=8, nely=4, nelz=4)
        old = L.compliance_minimization_3d(;
            nelx=8, nely=4, nelz=4, max_iterations=2, verbose=false
        )
        new = LS.compliance_minimization_3d(problem; max_iterations=2, verbose=false)
        @test length(new.compliances) == 2
        @test length(new.areas) == 2
        @test new.level_set isa L.LevelSet3D
        @test new.problem === problem
        @test new.compliances[1] ≈ old.compliances[1] rtol = 1e-6
        @test new.areas[1] ≈ old.areas[1] atol = 1e-8
        @test new.compliances[end] ≈ old.compliances[end] rtol = 1e-3
        @test new.areas[end] ≈ old.areas[end] atol = 1e-3
    end

    @testset "hole nucleation path" begin
        problem = cantilever_problem(; nelx=40, nely=20)
        result = LS.compliance_minimization(
            problem;
            holes=COMPLIANCE_HOLES,
            hole_nucleation=true,
            max_iterations=8,
            verbose=false,
        )
        @test length(result.objectives) >= 1
        @test length(result.areas) == length(result.objectives)
        @test all(isfinite, result.objectives)
    end
end
