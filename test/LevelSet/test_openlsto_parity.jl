using Test
using TopOpt
using LinearAlgebra

include(joinpath(@__DIR__, "helpers.jl"))

const L = TopOpt.OpenLSTO
const LS = TopOpt.LevelSet

function openlsto_study_for(problem::StiffnessTopOptProblem)
    rect_grid = getrectgrid(problem)
    rect_grid === nothing &&
        throw(ArgumentError("openlsto_study_for requires a RectilinearGrid problem."))
    nelx, nely = rect_grid.nels
    node_perm = LS.level_set_node_permutation(problem)
    prescribed = Set(problem.ch.prescribed_dofs)
    fixed_dofs = Int[]
    node_dofs = problem.metadata.node_dofs
    for node_f in 1:size(node_dofs, 2)
        node_ls = node_perm[node_f]
        for comp in 1:2
            dof = node_dofs[comp, node_f]
            if dof in prescribed
                push!(fixed_dofs, 2 * (node_ls - 1) + comp)
            end
        end
    end
    study = L.StationaryStudy(
        L.FEMesh(nelx, nely),
        L.SolidMaterial(TopOptProblems.getE(problem), TopOptProblems.getν(problem)),
        fixed_dofs,
    )

    load_dofs = Int[]
    load_values = Float64[]
    for (node_f, force) in getcloaddict(problem)
        node_ls = node_perm[node_f]
        for comp in 1:2
            push!(load_dofs, 2 * (node_ls - 1) + comp)
            push!(load_values, Float64(force[comp]))
        end
    end
    L.assemble_f!(study, load_dofs, load_values)
    return study
end

function openlsto_linear_compliance(problem, densities_ferrite)
    study = openlsto_study_for(problem)
    L.set_area_fractions!(
        study, Float64.(LS.to_level_set_cells(problem, densities_ferrite))
    )
    L.assemble_K_with_area_fractions!(study)
    L.solve!(study)
    return dot(study.f, study.u)
end

function openlsto_stress_objective(problem, densities_ferrite, p_norm=6.0)
    study = openlsto_study_for(problem)
    L.set_area_fractions!(
        study, Float64.(LS.to_level_set_cells(problem, densities_ferrite))
    )
    L.assemble_K_with_area_fractions!(study)
    L.solve!(study)
    sens = L.SensitivityAnalysis(study)
    L.compute_stress_sensitivities!(sens, p_norm)
    return sens
end

function canonical_cantilever(; nelx=20, nely=10, force=0.5)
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

@testset "OpenLSTO parity for representations and unified problems" begin
    @testset "compliance representations match OpenLSTO FEA" begin
        problem = canonical_cantilever(; nelx=20, nely=10, force=0.5)
        rep_d = DensityRepresentation(problem)
        rep_ls = LS.SignedDistanceDensityMap(problem; interface_width=0.5)
        n = design_dimension(rep_d)
        x_d = [0.2 + 0.6 * sin(i)^2 for i in 1:n]
        sd = LS.initial_signed_distance(20, 10, ((7, 5, 2.0), (14, 5, 2.0)))

        for (label, densities) in (("density", rep_d(x_d).x), ("level-set", rep_ls(sd).x))
            solver = FEASolver(
                DirectSolver, problem; xmin=0.0, penalty=LinearPenaltyFun{Float64}()
            )
            comp = ComplianceFun(solver)
            shared = comp(PseudoDensities(densities))
            old = openlsto_linear_compliance(problem, densities)
            @test shared ≈ old rtol = 1e-4
        end

        small = canonical_cantilever(; nelx=12, nely=6, force=0.5)
        solver = linear_representation_solver(small)
        comp = ComplianceFun(solver)
        vol = VolumeFun(solver)
        constraint = rho -> vol(rho) - 0.5
        rep_d = DensityRepresentation(small)
        n_d = design_dimension(rep_d)
        rd = solve_representation(
            rep_d,
            solver,
            comp,
            constraint,
            fill(0.5, n_d),
            zeros(n_d),
            ones(n_d);
            maxiter=2,
        )
        rep_ls = LS.SignedDistanceDensityMap(small; interface_width=0.5)
        x0, lower, upper = levelset_initial_design(rep_ls, solver, ((4, 3, 1.5),), 0.5)
        rl = solve_representation(
            rep_ls, solver, comp, constraint, x0, lower, upper; maxiter=2
        )
        for result in (rd, rl)
            physical = result.densities.x .* (1 - 1e-3) .+ 1e-3
            old = openlsto_linear_compliance(small, physical)
            @test result.objective ≈ old rtol = 1e-4
        end
    end

    @testset "LBeam rectangle mask and stress representations match OpenLSTO" begin
        problem = LBeam(
            Float64;
            length=20,
            height=20,
            upperslab=8,
            lowerslab=8,
            force=1.0,
            planestress=true,
            mesh=:rectangle,
        )
        mask = getdomainmask(problem)
        rep_d = DensityRepresentation(problem)
        rep_ls = LS.SignedDistanceDensityMap(problem; interface_width=0.5)
        x_d = [0.3 + 0.5 * sin(i)^2 for i in 1:design_dimension(rep_d)]
        sd = LS.initial_signed_distance(20, 20, ((10, 10, 3.0),))
        for densities in (rep_d(x_d).x, rep_ls(sd).x)
            α = max.(densities, 1e-3)
            @test all(iszero, densities[.!mask])
            solver = FEASolver(
                DirectSolver, problem; xmin=0.0, penalty=LinearPenaltyFun{Float64}()
            )
            spf = StressPNormFun(solver; p=6.0, weight_exponent=1.0, area_threshold=0.1)
            shared_obj = spf(PseudoDensities(α))
            shared_u = TopOpt.Functions.DisplacementFun(solver)(PseudoDensities(α))
            st = TopOpt.Functions.StressTensorFun(solver)
            stresses = st(shared_u)
            shared_vm = maximum(
                α[i] * TopOpt.Functions.von_mises(stresses[i]) for
                i in eachindex(stresses) if α[i] > 0.1
            )
            old = openlsto_stress_objective(problem, α, 6.0)
            @test shared_obj ≈ old.objective rtol = 1e-4
            @test shared_vm ≈ old.von_mises_max rtol = 1e-4
            @test openlsto_linear_compliance(problem, α) > 0.0
        end
    end

    @testset "stress minimization results evaluated with OpenLSTO FEA" begin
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
        for result in (rd, rl)
            physical = result.densities.x .* (1 - 1e-3) .+ 1e-3
            old = openlsto_stress_objective(problem, physical, 6.0)
            @test result.objective ≈ old.objective rtol = 5e-2
        end
    end

    @testset "BESO and GESO results evaluated with OpenLSTO FEA" begin
        grid = RectilinearGrid((8, 4), (1.0, 1.0))
        mask = trues(8 * 4)
        for e in eachindex(mask)
            iy = (e - 1) ÷ 8
            ix = (e - 1) % 8
            if ix >= 6 && iy >= 2
                mask[e] = false
            end
        end
        problem = ElasticityProblem(
            grid,
            1.0,
            0.3;
            supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
            loads=[((8.0, 2.0), (0.0, -1.0))],
            domain_mask=mask,
            planestress=true,
        )
        solver = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=PowerPenaltyFun(1.0))
        comp = ComplianceFun(solver)
        vol = VolumeFun(solver)
        filter = DensityFilterFun(solver; rmin=1.5)
        x0 = fill(0.5, getncells(problem))
        rep = DensityRepresentation(problem)

        beso = BESO(comp, vol, 0.5, filter; maxiter=3, tol=0.1, p=1.0)
        bres = beso(x0)
        geso = GESO(comp, vol, 0.5, filter; maxiter=2, tol=0.1, p=1.0)
        gres = geso(x0; seed=1)

        for result in (bres, gres)
            filtered = filter(PseudoDensities(result.topology))
            densities = rep(filtered.x)
            shared = comp(densities)
            # PowerPenaltyFun(1.0) with xmin=1e-3 gives physical density
            # x*(1-1e-3) + 1e-3.
            physical = densities.x .* (1 - 1e-3) .+ 1e-3
            old = openlsto_linear_compliance(problem, physical)
            @test shared ≈ old rtol = 1e-4
            @test result.objval ≈ shared rtol = 1e-8
        end
    end
end
