using Test
using TopOpt
using LinearAlgebra
using SparseArrays
using Zygote

include(joinpath(@__DIR__, "helpers.jl"))

const L = TopOpt.OpenLSTO
const LS = TopOpt.LevelSet

const HOLES_40x20 = L.LevelSetHole[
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
const HOLES_40x20_TUPLES = [(h.coord.x, h.coord.y, h.r) for h in HOLES_40x20]
const HOLES_20x20 = L.LevelSetHole[
    L.LevelSetHole(4, 4, 2),
    L.LevelSetHole(4, 10, 2),
    L.LevelSetHole(4, 16, 2),
    L.LevelSetHole(10, 4, 2),
    L.LevelSetHole(16, 4, 2),
]

function cantilever_problem(; nelx=40, nely=20, E=1.0, ν=0.3, force=0.5)
    grid = RectilinearGrid((Int(nelx), Int(nely)), (1.0, 1.0))
    return ElasticityProblem(
        grid,
        E,
        ν;
        supports=[(x -> abs(x[1]) <= 1e-10, 1:2)],
        loads=[((Float64(nelx), Float64(nely ÷ 2)), (0.0, -force))],
        planestress=true,
    )
end

function lbeam_benchmark_problem(; nelx=20, nely=20, E=1.0, ν=0.3, node_force=1.5)
    grid = RectilinearGrid((Int(nelx), Int(nely)), (1.0, 1.0))
    load_y = round(Int, nely * 2 / 5)
    return ElasticityProblem(
        grid,
        E,
        ν;
        supports=[(x -> abs(x[2] - Float64(nely)) <= 1e-10, 1:2)],
        loads=[
            ((Float64(nelx - 1), Float64(load_y)), (0.0, -node_force)),
            ((Float64(nelx), Float64(load_y)), (0.0, -node_force)),
        ],
        planestress=true,
    )
end

@testset "LevelSet standard formulations" begin
    @testset "problem, mapping, and shared FEA parity" begin
        nelx, nely = 40, 20
        res = L.compliance_minimization(;
            nelx, nely, holes=HOLES_40x20, max_iterations=1, verbose=false
        )
        α_ls = [e.area_fraction for e in res.study.mesh.elements]

        problem = cantilever_problem(; nelx, nely)
        @test TopOpt.TopOptProblems.getplanestress(problem)
        @test TopOpt.TopOptProblems.getdim(problem) == 2
        loads = TopOpt.TopOptProblems.getcloaddict(problem)
        @test sum(sum, values(loads)) ≈ -0.5
        @test length(loads) == 1

        perm = LS.level_set_cell_permutation(problem)
        @test isperm(perm)
        @test isperm(LS.level_set_node_permutation(problem))
        α_f = LS.to_ferrite_cells(problem, α_ls)
        @test LS.to_level_set_cells(problem, α_f) ≈ α_ls

        solver = FEASolver(
            DirectSolver, problem; xmin=0.0, penalty=LinearPenaltyFun{Float64}()
        )
        comp = ComplianceFun(solver)
        J = comp(PseudoDensities(α_f))
        @test J ≈ res.sensitivities.objective rtol = 1e-6
        @test J ≈ dot(solver.u, solver.globalinfo.f) rtol = 1e-10
        @test sum(solver.globalinfo.f) ≈ sum(res.study.f) atol = 1e-12
        @test all(iszero(solver.globalinfo.f[d]) for d in problem.ch.prescribed_dofs)

        # The shared linear-material compliance gradient is the exact cell
        # adjoint derivative.
        g = Zygote.gradient(x -> comp(PseudoDensities(x)), α_f)[1]
        k = findfirst(>(0.5), α_f)
        h = 1e-6
        α2 = copy(α_f)
        α2[k] += h
        fd = (comp(PseudoDensities(α2)) - J) / h
        @test g[k] ≈ fd rtol = 1e-4 atol = 1e-7
    end

    @testset "non-square grid permutations" begin
        problem = ElasticityProblem(
            RectilinearGrid((5, 3), (0.5, 0.7)),
            1.0,
            0.3;
            supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
            loads=[((2.5, 0.7), (0.0, -1.0))],
            planestress=true,
        )
        @test isperm(LS.level_set_cell_permutation(problem))
        @test isperm(LS.level_set_node_permutation(problem))
        values = rand(getncells(problem))
        @test LS.to_level_set_cells(problem, LS.to_ferrite_cells(problem, values)) ≈ values
    end

    @testset "initial signed distance matches OpenLSTO" begin
        holes = [L.LevelSetHole(4, 2, 1), L.LevelSetHole(10, 2, 1), L.LevelSetHole(7, 5, 1)]
        lsm = L.LevelSetMesh(16, 8)
        ls = L.LevelSet(lsm, holes, 0.5, 6, false)
        sd = LS.initial_signed_distance(16, 8, [(h.coord.x, h.coord.y, h.r) for h in holes])
        @test sd ≈ ls.signedDistance atol = 1e-12
    end

    @testset "differentiable level-set area fractions" begin
        problem = cantilever_problem(; nelx=8, nely=4)
        af = LS.LevelSetAreaFractionsFun(problem; interface_width=0.5)
        sd = LS.initial_signed_distance(8, 4, ((3, 2, 1), (6, 2, 1)))
        α = af(sd)
        @test α isa PseudoDensities
        @test all(0 .<= α.x .<= 1)
        @test all(0 .< α.x .< 1)
        @test sum(af(sd .+ 0.25).x) > sum(α.x)

        loss(x) = sum(af(x).x)
        g = Zygote.gradient(loss, sd)[1]
        k = argmax(abs.(g))
        h = 1e-6
        sd2 = copy(sd)
        sd2[k] += h
        @test g[k] ≈ (loss(sd2) - loss(sd)) / h rtol = 1e-5 atol = 1e-8
    end

    @testset "nodal and element-density compliance optimization comparison" begin
        res_ref = L.compliance_minimization(;
            nelx=40, nely=20, holes=HOLES_40x20, max_iterations=10, verbose=false
        )
        ref_final = res_ref.objectives[end]
        @test res_ref.areas[end] <= 0.51

        problem = cantilever_problem(; nelx=40, nely=20)
        solver = linear_representation_solver(problem)
        comp = ComplianceFun(solver)
        vol = VolumeFun(solver)
        constraint = rho -> vol(rho) - 0.5

        rep_d = DensityRepresentation(problem)
        n_d = design_dimension(rep_d)
        rc = solve_representation(
            rep_d,
            solver,
            comp,
            constraint,
            fill(0.5, n_d),
            zeros(n_d),
            ones(n_d);
            maxiter=10,
        )
        @test rc.volume <= 0.51
        @test rc.volume > 0.45
        @test isfinite(rc.objective) && rc.objective > 0
        @test rc.objective < ref_final
        @test rc.representation isa DensityRepresentation

        rep_ls = LS.SignedDistanceDensityMap(problem)
        x0, lower, upper = levelset_initial_design(rep_ls, solver, HOLES_40x20_TUPLES, 0.5)
        rb = solve_representation(
            rep_ls, solver, comp, constraint, x0, lower, upper; maxiter=10
        )
        @test rb.volume <= 0.51
        @test rb.volume > 0.45
        @test isfinite(rb.objective) && rb.objective > 0
        @test rb.objective < ref_final
        @test rb.representation isa LS.SignedDistanceDensityMap
        @test abs(rb.objective - rc.objective) / rc.objective < 0.05
        @test length(LS.to_level_set_cells(problem, rb.densities.x)) == 40 * 20
    end

    @testset "design representations and both LBeam meshes" begin
        lshape = LBeam(
            Float64;
            length=20,
            height=20,
            upperslab=8,
            lowerslab=8,
            force=1.0,
            planestress=true,
        )
        rect = LBeam(
            Float64;
            length=20,
            height=20,
            upperslab=8,
            lowerslab=8,
            force=1.0,
            planestress=true,
            mesh=:rectangle,
        )
        @test lshape.mesh == :lshape
        @test rect.mesh == :rectangle
        @test getdomainmask(lshape) === nothing
        mask = getdomainmask(rect)
        @test mask isa BitVector
        @test length(mask) == 20 * 20
        @test count(!, mask) == (20 - 8) * (20 - 8)
        @test getrectgrid(rect) isa RectilinearGrid
        @test getrectgrid(lshape) === nothing
        @test sum(sum, values(getcloaddict(lshape))) ≈ -1.0
        @test sum(sum, values(getcloaddict(rect))) ≈ -1.0

        rep_d = DensityRepresentation(rect)
        rep_ls = LS.SignedDistanceDensityMap(rect; interface_width=0.5)
        @test design_dimension(rep_d) == 400
        @test design_dimension(rep_ls) == 21 * 21
        @test_throws ArgumentError LS.SignedDistanceDensityMap(lshape)

        x_d = fill(0.5, design_dimension(rep_d))
        α_d = rep_d(x_d)
        @test α_d isa PseudoDensities
        @test all(iszero, α_d.x[.!mask])
        @test all(≈(0.5), α_d.x[mask])
        g_d = Zygote.gradient(x -> sum(rep_d(x).x), x_d)[1]
        @test all(iszero, g_d[.!mask])
        @test all(≈(1.0), g_d[mask])

        sd = LS.initial_signed_distance(20, 20, ((10, 10, 3),))
        @test LS.initial_signed_distance(rect, ((10, 10, 3),)) == sd
        @test LS.initial_signed_distance(rep_ls, ((10, 10, 3),)) == sd
        @test_throws "requires a problem defined on a RectilinearGrid" LS.initial_signed_distance(
            lshape, ((10, 10, 3),)
        )
        α_ls = rep_ls(sd)
        @test α_ls isa PseudoDensities
        @test all(iszero, α_ls.x[.!mask])

        solver = FEASolver(
            DirectSolver, rect; xmin=1e-3, penalty=LinearPenaltyFun{Float64}()
        )
        vf = VolumeFun(solver)
        @test vf(rep_d(x_d)) ≈ 0.5 atol = 1e-12
        @test vf(PseudoDensities(fill(1.0, design_dimension(rep_d)))) ≈ 1.0 atol = 1e-12
        @test vf(PseudoDensities(fill(1.0, design_dimension(rep_d)))) ≈
            vf(rep_d(ones(design_dimension(rep_d)))) atol = 1e-12
        comp = ComplianceFun(solver)
        @test comp(rep_d(x_d)) > 0
        @test comp(rep_ls(sd)) > 0
    end

    @testset "stress objective parity and level-set gradient" begin
        nelx, nely = 20, 20
        res = L.stress_minimization(;
            nelx, nely, holes=HOLES_20x20, max_iterations=1, verbose=false
        )
        α_ls = [e.area_fraction for e in res.study.mesh.elements]
        problem = lbeam_benchmark_problem(; nelx, nely)
        α_f = max.(LS.to_ferrite_cells(problem, α_ls), 1e-6)

        solver = FEASolver(
            DirectSolver, problem; xmin=0.0, penalty=LinearPenaltyFun{Float64}()
        )
        spf = StressPNormFun(solver; p=6.0, weight_exponent=1.0, area_threshold=0.1)
        J = spf(PseudoDensities(α_f))
        @test J ≈ res.sensitivities.objective rtol = 1e-6

        u = TopOpt.Functions.DisplacementFun(solver)(PseudoDensities(α_f))
        st = TopOpt.Functions.StressTensorFun(solver)
        stresses = st(u)
        vm_max = maximum(
            α_f[i] * TopOpt.Functions.von_mises(stresses[i]) for
            i in eachindex(stresses) if α_f[i] > 0.1
        )
        @test vm_max ≈ res.sensitivities.von_mises_max rtol = 1e-5

        # The thresholded objective is discontinuous at area_threshold; check
        # gradient accuracy with the smooth (threshold-free) p-norm.
        spf_smooth = StressPNormFun(solver; p=6.0, weight_exponent=1.0, area_threshold=0.0)
        g = Zygote.gradient(x -> spf_smooth(PseudoDensities(x)), α_f)[1]
        solid = findall(>(0.9), α_f)
        k = solid[argmax(abs.(g[solid]))]
        h = 1e-5
        α2 = copy(α_f)
        α2[k] += h
        α3 = copy(α_f)
        α3[k] -= h
        fd = (spf_smooth(PseudoDensities(α2)) - spf_smooth(PseudoDensities(α3))) / (2h)
        @test g[k] ≈ fd rtol = 1e-4 atol = 1e-8

        # Composed level-set parameterization + stress p-norm gradient on a
        # small L-beam.
        prob_s = lbeam_benchmark_problem(; nelx=10, nely=10)
        solver_s = FEASolver(
            DirectSolver, prob_s; xmin=1e-3, penalty=LinearPenaltyFun{Float64}()
        )
        spf_s = StressPNormFun(solver_s; p=6.0, weight_exponent=1.0, area_threshold=0.0)
        af_s = LS.LevelSetAreaFractionsFun(prob_s; interface_width=1.0)
        sd = LS.initial_signed_distance(10, 10, ((3, 7, 1.5), (7, 7, 1.5)))
        for iy in 0:10, ix in 0:10
            if ix > 4 && iy < 5
                sd[ix + (10 + 1) * iy + 1] = -1.0
            end
        end
        obj = x -> spf_s(af_s(x))
        g_sd = Zygote.gradient(obj, sd)[1]
        i = argmax(abs.(g_sd))
        h_sd = 1e-5
        sd2 = copy(sd)
        sd2[i] += h_sd
        fd_sd = (obj(sd2) - obj(sd)) / h_sd
        @test g_sd[i] ≈ fd_sd rtol = 1e-4 atol = 1e-7
    end

    @testset "stress minimization representation comparison" begin
        problem = LBeam(
            Float64;
            length=12,
            height=12,
            upperslab=5,
            lowerslab=5,
            force=1.0,
            planestress=true,
            mesh=:rectangle,
        )
        solver = linear_representation_solver(problem)
        stress = StressPNormFun(solver; p=6.0, weight_exponent=1.0, area_threshold=0.0)
        vol = VolumeFun(solver)
        constraint = rho -> vol(rho) - 0.4

        rep_d = DensityRepresentation(problem)
        n_d = design_dimension(rep_d)
        rd = solve_representation(
            rep_d,
            solver,
            stress,
            constraint,
            fill(0.4, n_d),
            zeros(n_d),
            ones(n_d);
            maxiter=3,
        )
        rep_ls = LS.SignedDistanceDensityMap(problem; interface_width=0.5)
        x0, lower, upper = levelset_initial_design(rep_ls, solver, ((9, 3, 1.5),), 0.4)
        rl = solve_representation(
            rep_ls, solver, stress, constraint, x0, lower, upper; maxiter=3
        )
        @test rd.representation isa DensityRepresentation
        @test rl.representation isa LS.SignedDistanceDensityMap
        @test isfinite(rd.objective) && rd.objective > 0
        @test isfinite(rl.objective) && rl.objective > 0
        @test rd.volume <= 0.41
        @test rl.volume <= 0.41
        @test length(rd.history) >= 2
        @test length(LS.to_level_set_cells(problem, rl.densities.x)) == 12 * 12
    end
end
