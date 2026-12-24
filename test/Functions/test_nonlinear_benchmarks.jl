using Test
using TopOpt
using LinearAlgebra
using Zygote
using StaticArrays

"""
Build the half-domain compliant force inverter of Budzyń, Zare-Behtash, Cowley
and Cammarano (19th European Space Mechanisms and Tribology Symposium, 2021):
a width × height rectangle representing the lower half of the inverter, roller
symmetry on the top edge, a fixed bottom-left corner, a horizontal input force
on the top-left corner, and horizontal input/output springs. The published
study uses a 200 × 100 mesh; here `nelx, nely` default to a coarser mesh for a
fast regression test while keeping the published material and load data.
"""
function _force_inverter_problem(;
    nelx=24,
    nely=12,
    width=100.0,
    height=50.0,
    E=2930.0,
    nu=0.35,
    force=10.0,
    spring_stiffness=330.0,
)
    grid = RectilinearGrid((nelx, nely), (width / nelx, height / nely))
    tol = 1e-8 * max(width, height)
    supports = [
        (x -> abs(x[2] - height) <= tol, 2),
        (x -> abs(x[1]) <= tol && abs(x[2]) <= tol, 1:2),
    ]
    loads = [((0.0, height), (force, 0.0))]
    problem = ElasticityProblem(grid, E, nu; supports, loads, planestress=true)
    gridf = problem.ch.dh.grid
    node_dofs = problem.metadata.node_dofs
    in_node = findmin(
        n -> gridf.nodes[n].x[1]^2 + (gridf.nodes[n].x[2] - height)^2, 1:length(gridf.nodes)
    )[2]
    out_node = findmin(
        n -> (gridf.nodes[n].x[1] - width)^2 + (gridf.nodes[n].x[2] - height)^2,
        1:length(gridf.nodes),
    )[2]
    in_dof = node_dofs[1, in_node]
    out_dof = node_dofs[1, out_node]
    solver = NonlinearFEASolver(
        problem;
        model=StVenantKirchhoff(E, nu; planestress=true),
        penalty=PowerPenaltyFun(3.0),
        xmin=1e-3,
        load_steps=2,
        newton_tol=1e-8,
        max_cutbacks=10,
        strain_energy_interpolation=true,
        springs=[(in_dof, spring_stiffness), (out_dof, spring_stiffness)],
    )
    return problem, solver, in_dof, out_dof
end

@testset "Compliant force inverter benchmark" begin
    problem, solver, in_dof, out_dof = _force_inverter_problem()
    @test solver.converged == false
    # Solid response: input and output move in the same direction, so a
    # compliant mechanism must be synthesized to invert the output.
    fill!(solver.vars, 1.0)
    solver()
    @test solver.converged
    @test solver.u[in_dof] > 0
    @test solver.u[out_dof] > 0
    @test norm(solver.residual[solver.free_dofs]) < 1e-6

    filter = DensityFilterFun(solver; rmin=2.0 * (100.0 / 24))
    vol = VolumeFun(solver)
    # Desired output displacement is opposite to the input force (+x), so
    # maximize -u_out by minimizing +u_out with sign=+1.
    outfun = OutputDisplacementFun(solver; output_dofs=out_dof, sign=1)
    N = length(solver.vars)
    V = 0.3
    x0 = fill(V, N)
    phys = x -> filter(PseudoDensities(x))
    obj0 = outfun(phys(x0))
    scale = 10.0 / max(abs(obj0), 1e-12)
    obj = x -> scale * outfun(phys(x))
    constr = x -> vol(phys(x)) - V

    # Adjoint gradient through the nonlinear equilibrium and springs.
    g = Zygote.gradient(obj, x0)[1]
    @test length(g) == N
    @test all(isfinite, g)
    d = [sin(0.37i) + 0.5cos(0.11i) for i in 1:N]
    h = 1e-5
    fd = (obj(x0 .+ h .* d) - obj(x0 .- h .* d)) / (2h)
    @test dot(g, d) ≈ fd rtol = 1e-5

    model = Model(obj)
    addvar!(model, zeros(N), ones(N))
    add_ineq_constraint!(model, constr)
    # A moderate initial move limit avoids a first-step collapse into the
    # near-void penalty floor under PENALTY_BEFORE_INTERPOLATION=false.
    options = MMAOptions(
        verbose=false,
        maxiter=20,
        s_init=0.1,
        tol=Tolerance(; kkt=1e-3, f=1e-4, x=1e-4),
    )
    result = optimize(model, MMA87(), x0; options)
    x = result.minimizer
    @test result.fcalls > 10
    @test all(0 .<= x .<= 1)
    @test abs(vol(phys(x)) - V) < 2e-3

    rho = phys(x).x
    solver.vars .= x
    solver()
    @test solver.converged
    @test norm(solver.residual[solver.free_dofs]) < 1e-6
    @test solver.u[in_dof] > 0
    @test solver.u[out_dof] < 0
    @test abs(solver.u[out_dof]) > 5e-4
    @test grayness(rho) < 0.55
    # The optimized force inverter is an elastic, nearly binary structure.
    @test count(>(0.5), rho) > 0
    @test count(<(0.1), rho) > 0
end

@testset "Threshold projection in force-inverter pipeline" begin
    # Ensure the smooth projection used for crisp compliant-mechanism designs
    # composes with the built-in filter and volume functions.
    problem, solver, in_dof, out_dof = _force_inverter_problem(nelx=8, nely=4)
    projection = ThresholdProjectionFun(; beta=4.0, eta=0.5)
    filter = ProjectedDensityFilterFun(solver; rmin=1.5 * (100.0 / 8), projection)
    vol = VolumeFun(solver)
    x = fill(0.3, length(solver.vars))
    rho = filter(PseudoDensities(x))
    @test all(v -> 0 <= v <= 1, rho.x)
    @test vol(rho) <= 0.3 + 1e-6
end
