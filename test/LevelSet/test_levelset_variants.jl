using Test
using TopOpt
using LinearAlgebra

const L = TopOpt.OpenLSTO
const LS = TopOpt.LevelSet

function variant_cantilever(; nelx=12, nely=6)
    grid = RectilinearGrid((Int(nelx), Int(nely)), (1.0, 1.0))
    return ElasticityProblem(
        grid,
        1.0,
        0.3;
        supports=[(x -> abs(x[1]) <= 1e-10, 1:2)],
        loads=[((Float64(nelx), Float64(nely ÷ 2)), (0.0, -0.5))],
        planestress=true,
    )
end

function variant_lbeam(; nelx=12, nely=12)
    return ElasticityProblem(
        RectilinearGrid((Int(nelx), Int(nely)), (1.0, 1.0)),
        1.0,
        0.3;
        supports=[(x -> abs(x[2] - Float64(nely)) <= 1e-9, 1:2)],
        loads=[((Float64(nelx), Float64(round(Int, 2 * nely / 5))), (0.0, -1.5))],
        planestress=true,
    )
end

function variant_cantilever_3d(; nels=(8, 4, 4))
    nelx, nely, nelz = nels
    grid = RectilinearGrid((Int(nelx), Int(nely), Int(nelz)), (1.0, 1.0, 1.0))
    loads = [((Float64(nelx), Float64(y), 0.0), (0.0, 0.0, -1.45)) for y in 0:nely]
    return ElasticityProblem(
        grid,
        1.0,
        0.3;
        supports=[(x -> abs(x[1]) <= 1e-9, 1:3)],
        loads=loads,
        planestress=false,
    )
end

function variant_finite_difference_objective(sens, objective!, alpha, e; h=1e-6)
    alpha_plus = copy(alpha)
    alpha_minus = copy(alpha)
    alpha_plus[e] += h
    alpha_minus[e] -= h
    LS.set_area_fractions!(sens, alpha_plus)
    LS._solve_forward!(sens)
    J_plus = objective!(sens)
    LS.set_area_fractions!(sens, alpha_minus)
    LS._solve_forward!(sens)
    J_minus = objective!(sens)
    return (J_plus - J_minus) / (2h)
end

@testset "Level-set sensitivity and stress variants" begin
    @testset "option validation" begin
        @test_throws ArgumentError LS._validate_sensitivity_mapping(:unknown)
        @test_throws ArgumentError LS._validate_stress_aggregation(:unknown)
        @test_throws ArgumentError LS._validate_perturbation(0.0)
        @test_throws ArgumentError LS._validate_perturbation(-0.1)
        @test_throws ArgumentError LS._validate_perturbation(Inf)
        @test_throws "sensitivity_mapping must be" LS.compliance_minimization(
            variant_cantilever(); sensitivity_mapping=:unknown, verbose=false
        )
        @test_throws "sensitivity_mapping must be" LS.stress_minimization(
            variant_lbeam(); sensitivity_mapping=:unknown, verbose=false
        )
        @test_throws "stress_aggregation must be" LS.stress_minimization(
            variant_lbeam(); stress_aggregation=:unknown, verbose=false
        )
        @test_throws "hole_nucleation is not supported" LS.compliance_minimization(
            variant_cantilever();
            sensitivity_mapping=:local_perturbation,
            hole_nucleation=true,
            max_iterations=1,
            verbose=false,
        )
    end

    @testset "2D element-density sensitivities" begin
        problem = variant_cantilever(; nelx=6, nely=3)
        solver = FEASolver(
            DirectSolver, problem; xmin=0.0, penalty=LinearPenaltyFun{Float64}()
        )
        sens = LS.LevelSetSensitivityAnalysis(problem, solver)
        n = length(sens.alpha)
        alpha = clamp.([0.15 + 0.75 * ((37i) % 101) / 100 for i in 1:n], 0.02, 0.98)

        LS.set_area_fractions!(sens, alpha)
        LS._solve_forward!(sens)
        Jc = LS.compute_compliance_sensitivities!(sens)
        gc = copy(sens.element_sensitivities)
        for e in (1, 5, n ÷ 2, n)
            fd = variant_finite_difference_objective(
                sens, s -> begin
                    c = dot(s.solver.globalinfo.f, s.solver.u)
                    return c
                end, alpha, e
            )
            @test gc[e] ≈ fd rtol = 1e-4 atol = 1e-8
        end
        @test isfinite(Jc)

        LS.set_area_fractions!(sens, alpha)
        LS._solve_forward!(sens)
        Je = LS.compute_stress_sensitivities!(sens, 6.0)
        ge = copy(sens.element_sensitivities)
        for e in (1, 5, n ÷ 2, n)
            fd = variant_finite_difference_objective(
                sens, s -> LS.compute_stress_sensitivities!(s, 6.0), alpha, e
            )
            @test ge[e] ≈ fd rtol = 2e-3 atol = 1e-8
        end
        @test isfinite(Je) && Je > 0

        # ParaLeSTO VDB-LSTO stress relaxation uses the density power qnorm=2
        # inside the p-norm, i.e. weight exponent qnorm/pnorm on the stress.
        for (weight_exponent, threshold) in ((1.0, 0.0), (2.0 / 6.0, 0.0))
            LS.set_area_fractions!(sens, alpha)
            LS._solve_forward!(sens)
            Jg = LS.compute_gauss_point_stress_sensitivities!(
                sens, 6.0; weight_exponent, area_threshold=threshold
            )
            gg = copy(sens.element_sensitivities)
            expected =
                (sum(
                    sens.gauss_detJ * (alpha[e]^weight_exponent * sens.von_mises[e][j])^6
                    for e in 1:n for j in 1:4
                ))^(1 / 6)
            @test Jg ≈ expected rtol = 1e-12
            for e in (1, 5, n ÷ 2, n)
                fd = variant_finite_difference_objective(
                    sens,
                    s -> LS.compute_gauss_point_stress_sensitivities!(
                        s, 6.0; weight_exponent, area_threshold=threshold
                    ),
                    alpha,
                    e,
                )
                @test gg[e] ≈ fd rtol = 2e-3 atol = 1e-7
            end
        end
    end

    @testset "2D local perturbation mapping reference" begin
        mesh = L.LevelSetMesh(12, 8)
        holes = L.LevelSetHole[L.LevelSetHole(4.0, 4.0, 1.5), L.LevelSetHole(9.0, 4.0, 1.2)]
        level_set = L.LevelSet(mesh, holes, 0.5, 6, false)
        L.reinitialise!(level_set)
        boundary = L.LevelSetBoundary(level_set)
        L.discretise!(boundary, 2)
        L.compute_area_fractions!(boundary)
        before_fractions = [element.area for element in mesh.elements]
        element_sensitivities = [sin(0.37i) + 0.2 for i in 1:(mesh.nElements)]
        perturbation = 0.15

        bsens, vsens = LS._local_perturbation_sensitivities_2d(
            level_set, boundary, element_sensitivities, 1e-3, perturbation; support=1.5
        )
        @test length(bsens) == length(boundary.points)
        @test all(isfinite, bsens)
        @test all(-1.5 .<= vsens .<= -0.5)

        # Independent full-grid reference of the ParaLeSTO discrete-adjoint
        # mapping: perturb every node within 1.5 cells, re-discretize the whole
        # grid, and apply Eq. (3.8)-(3.9) directly.
        for ip in (1, length(boundary.points) ÷ 2, length(boundary.points))
            bp = boundary.points[ip].coord
            reference_mesh = L.LevelSetMesh(12, 8)
            reference_ls = L.LevelSet(reference_mesh, holes, 0.5, 6, false)
            reference_ls.signedDistance .= level_set.signedDistance
            for node_index in 1:(reference_mesh.nNodes)
                node = reference_mesh.nodes[node_index]
                node.isFixed && continue
                distance = hypot(bp.x - node.coord.x, bp.y - node.coord.y)
                weight = max(0.0, 1.5 - distance)
                weight == 0.0 && continue
                reference_ls.signedDistance[node_index] -= perturbation * weight
            end
            reference_boundary = L.LevelSetBoundary(reference_ls)
            L.discretise!(reference_boundary, 2)
            L.compute_area_fractions!(reference_boundary)
            ref_bsens = 0.0
            ref_vsens = 0.0
            for e in 1:(reference_mesh.nElements)
                a_before = max(before_fractions[e], 1e-3)
                a_after = max(reference_mesh.elements[e].area, 1e-3)
                delta = a_after - a_before
                abs(delta) <= 1e-3 * perturbation && continue
                q = delta / perturbation
                ref_bsens += element_sensitivities[e] * q
                ref_vsens += q
            end
            @test bsens[ip] ≈ ref_bsens rtol = 1e-12 atol = 1e-12
            @test vsens[ip] ≈ clamp(ref_vsens, -1.5, -0.5) atol = 1e-12
        end
    end

    @testset "2D driver local perturbation variants" begin
        holes = L.LevelSetHole[
            L.LevelSetHole(3.0, 2.0, 1.0),
            L.LevelSetHole(8.0, 2.0, 1.0),
            L.LevelSetHole(5.0, 4.0, 1.0),
        ]
        comp = LS.compliance_minimization(
            variant_cantilever();
            holes=holes,
            max_iterations=2,
            sensitivity_mapping=:local_perturbation,
            perturbation=0.15,
            verbose=false,
        )
        @test length(comp.objectives) == 2
        @test all(isfinite, comp.objectives)
        @test comp.areas[end] < comp.areas[1]

        stress_gauss = LS.stress_minimization(
            variant_lbeam();
            holes=nothing,
            max_iterations=2,
            max_area=0.9,
            sensitivity_mapping=:local_perturbation,
            stress_aggregation=:gauss_point,
            verbose=false,
        )
        @test length(stress_gauss.objectives) == 2
        @test all(isfinite, stress_gauss.objectives)
        @test stress_gauss.sensitivities.von_mises_max > 0

        stress_elem = LS.stress_minimization(
            variant_lbeam();
            holes=nothing,
            max_iterations=2,
            max_area=0.9,
            sensitivity_mapping=:local_perturbation,
            stress_aggregation=:element_average,
            verbose=false,
        )
        @test length(stress_elem.objectives) == 2
        @test all(isfinite, stress_elem.objectives)
        # Element-average and Gauss-point p-norm objectives are distinct.
        @test stress_gauss.objectives[1] != stress_elem.objectives[1]
    end

    @testset "3D compliance element sensitivity and local perturbation" begin
        problem = variant_cantilever_3d(; nels=(4, 2, 2))
        solver = FEASolver(
            DirectSolver, problem; xmin=0.0, penalty=LinearPenaltyFun{Float64}()
        )
        sens = LS.LevelSetSensitivityAnalysis3D(problem, solver)
        n = length(sens.alpha)
        alpha = clamp.([0.2 + 0.7 * ((29i) % 97) / 96 for i in 1:n], 0.02, 0.98)
        LS.set_area_fractions!(sens, alpha)
        LS._solve_forward!(sens)
        J = LS.compute_compliance_sensitivities!(sens)
        g = copy(sens.element_sensitivities)
        @test isfinite(J)
        for e in (1, n ÷ 2, n)
            fd = variant_finite_difference_objective(
                sens, s -> begin
                    c = dot(s.solver.globalinfo.f, s.solver.u)
                    return c
                end, alpha, e
            )
            @test g[e] ≈ fd rtol = 1e-4 atol = 1e-7
        end

        lsm = L.LevelSet3D(5, 4, 4; holes=[[2.5, 2.0, 2.0, 0.8]])
        L.marching_cubes_wrapper!(lsm)
        L.setup_narrow_band!(lsm)
        L.calculate_volume_fractions!(lsm)
        before_fractions = copy(lsm.volumefraction_vector)
        element_sensitivities = [cos(0.23i) + 0.3 for i in 1:(lsm.num_cells)]
        perturbation = 0.15
        bsens, vsens = LS._local_perturbation_sensitivities_3d(
            lsm, element_sensitivities, 1e-3, perturbation; support=1.5
        )
        @test length(bsens) == lsm.num_boundary_pts
        @test all(isfinite, bsens)
        @test all(-1.5 .<= vsens .<= -0.5)

        for ip in (1, max(1, lsm.num_boundary_pts ÷ 2), lsm.num_boundary_pts)
            offset = 3 * (ip - 1)
            px = lsm.boundary_pts_one_vector[offset + 1]
            py = lsm.boundary_pts_one_vector[offset + 2]
            pz = lsm.boundary_pts_one_vector[offset + 3]
            reference = L.LevelSet3D(5, 4, 4)
            reference.phi .= lsm.phi
            fixed_solid = Set(lsm.fixed_solid)
            for z in 0:(lsm.nz), y in 0:(lsm.ny), x in 0:(lsm.nx)
                node = L._idx3(reference, x, y, z)
                node in fixed_solid && continue
                distance = sqrt((px - x)^2 + (py - y)^2 + (pz - z)^2)
                weight = max(0.0, 1.5 - distance)
                weight == 0.0 && continue
                reference.phi[node] -= perturbation * weight
            end
            L.calculate_volume_fractions!(reference)
            ref_bsens = 0.0
            ref_vsens = 0.0
            for cell in 1:(lsm.num_cells)
                a_before = max(before_fractions[cell], 1e-3)
                a_after = max(reference.volumefraction_vector[cell], 1e-3)
                delta = a_after - a_before
                abs(delta) <= 1e-3 * perturbation && continue
                q = delta / perturbation
                ref_bsens += element_sensitivities[cell] * q
                ref_vsens += q
            end
            @test bsens[ip] ≈ ref_bsens rtol = 1e-12 atol = 1e-12
            @test vsens[ip] ≈ clamp(ref_vsens, -1.5, -0.5) atol = 1e-12
        end

        result = LS.compliance_minimization_3d(
            variant_cantilever_3d(; nels=(8, 4, 4));
            max_iterations=2,
            sensitivity_mapping=:local_perturbation,
            verbose=false,
        )
        @test length(result.compliances) == 2
        @test all(isfinite, result.compliances)
        @test all(isfinite, result.areas)
    end
end
