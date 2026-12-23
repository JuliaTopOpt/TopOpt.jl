using Test
using TopOpt
using LinearAlgebra
using Zygote
using ChainRulesCore

const LS = TopOpt.LevelSet
const L = TopOpt.OpenLSTO

struct _UnknownDesignRepresentation <: AbstractDesignRepresentation end
struct _StubProblem2Float32 <: StiffnessTopOptProblem{2,Float32} end
struct _StubProblem3Float32 <: StiffnessTopOptProblem{3,Float32} end

function api_cantilever_problem(;
    nelx=8, nely=4, sizes=(1.0, 1.0), E=1.0, ν=0.3, planestress=true
)
    T = promote_type(eltype(sizes), typeof(E), typeof(ν))
    grid = RectilinearGrid((Int(nelx), Int(nely)), T.(sizes))
    load_coord = (T(nelx * sizes[1]), T((nely ÷ 2) * sizes[2]))
    return ElasticityProblem(
        grid,
        T(E),
        T(ν);
        supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
        loads=[(load_coord, (zero(T), -T(0.5)))],
        planestress=planestress,
    )
end

function api_cantilever3d_problem(; nels=(4, 2, 2), sizes=(1.0, 1.0, 1.0), E=1.0, ν=0.3)
    T = promote_type(eltype(sizes), typeof(E), typeof(ν))
    nelx, nely, nelz = nels
    grid = RectilinearGrid((Int(nelx), Int(nely), Int(nelz)), T.(sizes))
    load_coord = (T(nelx * sizes[1]), T((nely ÷ 2) * sizes[2]), T((nelz ÷ 2) * sizes[3]))
    loads = [(load_coord, (zero(T), zero(T), -T(1.0)))]
    return ElasticityProblem(
        grid,
        T(E),
        T(ν);
        supports=[(x -> abs(x[1]) <= 1e-9, 1:3)],
        loads=loads,
        planestress=false,
    )
end

function api_lbeam_rect_problem(; nelx=12, nely=12)
    return ElasticityProblem(
        RectilinearGrid((Int(nelx), Int(nely)), (1.0, 1.0)),
        1.0,
        0.3;
        supports=[(x -> abs(x[2] - Float64(nely)) <= 1e-9, 1:2)],
        loads=[((Float64(nelx), Float64(round(Int, 2 * nely / 5))), (0.0, -1.5))],
        planestress=true,
    )
end

@testset "LevelSet API, 2D/3D maps, and error branches" begin
    @testset "DensityRepresentation branches" begin
        problem = api_cantilever_problem()
        rep = DensityRepresentation(problem)
        n = design_dimension(rep)
        x = collect(range(0.1, 0.9; length=n))
        @test occursin("element-density", sprint(show, MIME("text/plain"), rep))
        @test rep(x) isa PseudoDensities
        @test Zygote.gradient(z -> sum(rep(z).x), x)[1] ≈ ones(n)
        @test_throws DimensionMismatch rep(x[1:(end - 1)])
        @test_throws DimensionMismatch DensityRepresentation(problem; mask=falses(3))
        @test_throws ArgumentError DensityRepresentation(_UnknownDesignRepresentation())

        mask = trues(n)
        mask[end] = false
        masked = DensityRepresentation(problem; mask=mask)
        @test masked.mask == mask
        α = masked(x)
        @test α.x[end] == 0
        g = Zygote.gradient(z -> sum(masked(z).x), x)[1]
        @test g[end] == 0
        @test all(≈(1.0), g[1:(end - 1)])
    end

    @testset "2D SignedDistanceDensityMap and map errors" begin
        problem = api_cantilever_problem()
        rep = LS.SignedDistanceDensityMap(problem; interface_width=0.5)
        n = design_dimension(rep)
        @test n == 9 * 5
        @test occursin("signed-distance-to-density", sprint(show, MIME("text/plain"), rep))
        sd = LS.initial_signed_distance(problem, [(3, 2, 1)])
        @test length(sd) == n
        @test rep(sd) isa PseudoDensities
        @test_throws DimensionMismatch rep(sd[1:(end - 1)])
        @test_throws DimensionMismatch LS.SignedDistanceDensityMap(problem; mask=falses(3))
        @test_throws "phi_bound must be positive" LS.SignedDistanceDensityMap(
            problem; phi_bound=0.0
        )
        @test_throws "interface_width must be positive" LS.LevelSetAreaFractionsFun(
            problem; interface_width=0.0
        )
        @test_throws "interface_width must be positive" LS.SignedDistanceDensityMap(
            problem; interface_width=0.0
        )

        _, pb = ChainRulesCore.rrule(rep, sd)
        @test pb(ChainRulesCore.ZeroTangent())[2] == zero(sd)
        @test_throws DimensionMismatch ChainRulesCore.rrule(rep, sd[1:(end - 1)])

        mask = falses(design_dimension(DensityRepresentation(problem)))
        masked = LS.SignedDistanceDensityMap(problem; interface_width=0.5, mask=mask)
        @test all(iszero, masked(sd).x)
        @test all(iszero, Zygote.gradient(z -> sum(masked(z).x), sd)[1])

        # Finite-difference check for the unmasked map gradient.
        g = Zygote.gradient(z -> sum(rep(z).x), sd)[1]
        k = argmax(abs.(g))
        h = 1e-6
        sd2 = copy(sd)
        sd2[k] += h
        @test g[k] ≈ (sum(rep(sd2).x) - sum(rep(sd).x)) / h rtol = 1e-5 atol = 1e-8
    end

    @testset "initial signed distance branches" begin
        @test_throws "nelx and nely must be positive" LS.initial_signed_distance(0, 4)
        @test_throws "hole must be" LS.initial_signed_distance(4, 2, [(1, 2)])
        named = LS.initial_signed_distance(4, 2, [(x=1, y=2, r=1)])
        tuple = LS.initial_signed_distance(4, 2, [(1, 2, 1)])
        hole = LS.initial_signed_distance(4, 2, [L.LevelSetHole(1, 2, 1)])
        @test named == tuple == hole
    end

    @testset "2D/3D mapping and representation errors" begin
        problem = api_cantilever_problem()
        @test_throws DimensionMismatch LS.to_ferrite_cells(problem, zeros(3))
        @test_throws DimensionMismatch LS.to_level_set_cells(problem, zeros(3))

        p3 = api_cantilever3d_problem()
        @test TopOptProblems.getdim(p3) == 3
        @test !getplanestress(p3)
        @test isperm(LS.level_set_cell_permutation(p3))
        @test isperm(LS.level_set_node_permutation(p3))
        values = collect(1.0:16.0)
        @test LS.to_level_set_cells(p3, LS.to_ferrite_cells(p3, values)) ≈ values
        @test_throws "only supports 2D" LS.initial_signed_distance(p3, [(2, 1, 1, 1)])
        rep3 = LS.SignedDistanceDensityMap(p3; interface_width=0.5)
        @test_throws "only supports 2D" LS.initial_signed_distance(rep3, [(2, 1, 1, 1)])
        @test design_dimension(DensityRepresentation(p3)) == 16
    end

    @testset "3D LevelSetAreaFractionsFun and SignedDistanceDensityMap" begin
        p3 = api_cantilever3d_problem()
        af = LS.LevelSetAreaFractionsFun(p3; interface_width=0.5)
        @test af.n_nodes == 5 * 3 * 3
        @test af.n_cells == 16
        φ = [sin(0.37i) for i in 1:af.n_nodes]
        α = af(φ)
        @test α isa PseudoDensities
        @test length(α.x) == 16
        @test all(0 .<= α.x .<= 1)
        @test any(>(0.0), α.x) && any(<(1.0), α.x)
        g = Zygote.gradient(x -> sum(af(x).x), φ)[1]
        k = argmax(abs.(g))
        h = 1e-6
        φ2 = copy(φ)
        φ2[k] += h
        @test g[k] ≈ (sum(af(φ2).x) - sum(af(φ).x)) / h rtol = 1e-5 atol = 1e-8
        @test_throws DimensionMismatch af(φ[1:(end - 1)])
        @test_throws DimensionMismatch ChainRulesCore.rrule(af, φ[1:(end - 1)])

        rep3 = LS.SignedDistanceDensityMap(p3; interface_width=0.5)
        @test design_dimension(rep3) == af.n_nodes
        @test length(rep3(φ).x) == af.n_cells
        g3 = Zygote.gradient(x -> sum(rep3(x).x), φ)[1]
        k3 = argmax(abs.(g3))
        φ3 = copy(φ)
        φ3[k3] += h
        @test g3[k3] ≈ (sum(rep3(φ3).x) - sum(rep3(φ).x)) / h rtol = 1e-5 atol = 1e-8
    end

    @testset "2D/3D sensitivity analysis and boundary sampling branches" begin
        problem = api_cantilever_problem()
        p_pe = api_cantilever_problem(; planestress=false)
        p3 = api_cantilever3d_problem()
        solver2 = FEASolver(
            DirectSolver, problem; xmin=0.0, penalty=LinearPenaltyFun{Float64}()
        )
        solver_pe = FEASolver(
            DirectSolver, p_pe; xmin=0.0, penalty=LinearPenaltyFun{Float64}()
        )
        solver3 = FEASolver(DirectSolver, p3; xmin=0.0, penalty=LinearPenaltyFun{Float64}())

        @test_throws "only supports 2D" LS._level_set_B_matrices(p3)
        @test_throws "only support 2D" LS._level_set_cell_dofs(p3)
        @test_throws "requires a Float64" LS.LevelSetSensitivityAnalysis(
            _StubProblem2Float32(), solver2
        )
        @test_throws "plane-stress" LS.LevelSetSensitivityAnalysis(p_pe, solver_pe)
        @test_throws "requires a 3D problem" LS.LevelSetSensitivityAnalysis3D(
            problem, solver2
        )
        @test_throws "requires a Float64" LS.LevelSetSensitivityAnalysis3D(
            _StubProblem3Float32(), solver3
        )
        @test_throws "requires a 3D problem" LS._level_set_hex_B_matrices(problem)
        @test_throws "requires a 3D problem" LS._level_set_cell_geometry_3d(problem)
        @test_throws "require a 3D problem" LS._level_set_cell_dofs_3d(problem)

        sens = LS.LevelSetSensitivityAnalysis(problem, solver2)
        @test_throws DimensionMismatch LS.set_area_fractions!(sens, zeros(3))
        @test LS.compute_boundary_sensitivity(sens, -10.0, -10.0; indicator=1) == 0.0
        @test_throws DimensionMismatch LS.compute_boundary_sensitivity(
            sens, [1.0, 2.0, 3.0]
        )
        @test_throws SingularException LS._solve_normal_equations!(
            zeros(6, 6), zeros(6, 1), 1
        )

        sens3 = LS.LevelSetSensitivityAnalysis3D(p3, solver3)
        @test_throws DimensionMismatch LS.set_area_fractions!(sens3, zeros(3))
        @test_throws DimensionMismatch LS.hex_boundary_sensitivity(sens3, [1.0, 2.0])
        @test LS.hex_boundary_sensitivity(sens3, -10.0, -10.0, -10.0) == 0.0
    end

    @testset "driver guards, hole-free initialization, and 3D driver modes" begin
        problem = api_cantilever_problem()
        p3 = api_cantilever3d_problem()
        nonunit = api_cantilever_problem(; sizes=(2.0, 1.0))
        nonunit3 = api_cantilever3d_problem(; sizes=(2.0, 1.0, 1.0))
        lshape = LBeam(
            Float64;
            length=10,
            height=10,
            upperslab=4,
            lowerslab=4,
            force=1.0,
            planestress=true,
        )

        @test_throws "requires a problem defined on a RectilinearGrid" LS.compliance_minimization(
            lshape; max_iterations=0, verbose=false
        )
        @test_throws "only support 2D" LS.compliance_minimization(
            p3; max_iterations=0, verbose=false
        )
        @test_throws "unit cell sizes" LS.compliance_minimization(
            nonunit; max_iterations=0, verbose=false
        )
        @test_throws "only support 2D" LS.stress_minimization(
            p3; max_iterations=0, verbose=false
        )
        @test_throws "requires a 3D problem" LS.compliance_minimization_3d(
            problem; max_iterations=0, verbose=false
        )
        @test_throws "unit cell sizes" LS.compliance_minimization_3d(
            nonunit3; max_iterations=0, verbose=false
        )
        @test_throws "pin_support must be" LS.compliance_minimization_3d(
            p3; max_iterations=0, pin_support=:bad, verbose=false
        )

        no_holes = LS.compliance_minimization(
            api_cantilever_problem(; nelx=75, nely=75);
            holes=nothing,
            max_iterations=0,
            verbose=false,
        )
        @test no_holes isa LS.LevelSetResult
        @test isempty(no_holes.objectives)
        @test no_holes.boundary_conditions isa L.LevelSetBoundaryConditions

        compliance_holes = [
            L.LevelSetHole(8, 4, 2),
            L.LevelSetHole(16, 4, 2),
            L.LevelSetHole(24, 4, 2),
            L.LevelSetHole(12, 8, 2),
            L.LevelSetHole(20, 8, 2),
            L.LevelSetHole(28, 8, 2),
        ]
        converged = LS.compliance_minimization(
            api_cantilever_problem(; nelx=40, nely=20);
            holes=compliance_holes,
            max_iterations=12,
            max_diff=0.99,
            verbose=false,
        )
        @test 6 <= length(converged.objectives) < 12
        @test converged.areas[end] <= 0.501

        stress_none = LS.stress_minimization(
            api_lbeam_rect_problem(); holes=nothing, max_iterations=0, verbose=false
        )
        @test stress_none isa LS.LevelSetResult
        @test isempty(stress_none.objectives)
        stress_conv = LS.stress_minimization(
            api_lbeam_rect_problem();
            holes=nothing,
            max_iterations=12,
            max_area=0.9,
            max_diff=0.99,
            verbose=false,
        )
        @test 6 <= length(stress_conv.objectives) < 12
        @test stress_conv.areas[end] <= 0.901

        nuc_problem = api_cantilever_problem(; nelx=24, nely=12)
        nuc_holes = [
            L.LevelSetHole(5, 3, 2),
            L.LevelSetHole(10, 3, 2),
            L.LevelSetHole(15, 3, 2),
            L.LevelSetHole(8, 6, 2),
            L.LevelSetHole(16, 6, 2),
        ]
        nucleated = LS.compliance_minimization(
            nuc_problem;
            holes=nuc_holes,
            hole_nucleation=true,
            max_area=0.2,
            max_iterations=7,
            verbose=false,
        )
        @test length(nucleated.objectives) == 7
        @test all(isfinite, nucleated.objectives)

        p3_run = api_cantilever3d_problem(; nels=(8, 4, 4))
        hard = LS.compliance_minimization_3d(
            p3_run; max_iterations=1, pin_support=:hard, verbose=false
        )
        @test length(hard.compliances) == 1
        soft = LS.compliance_minimization_3d(
            p3_run; max_iterations=1, pin_support=:soft, verbose=false
        )
        @test length(soft.compliances) == 1
    end
end
