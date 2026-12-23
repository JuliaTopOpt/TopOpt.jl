using TopOpt
using TopOpt.TopOptProblems
using Test
using Random

using Ferrite
using SparseArrays
using LinearAlgebra
using Distributions

# Import internal functions for testing
using TopOpt.TopOptProblems:
    find_nearest_dofs,
    RandomMagnitudeFun,
    random_direction,
    generate_random_loads,
    get_surface_dofs,
    get_node_first_cells,
    get_node_dofs,
    get_node_cells,
    getcloaddict,
    getfacesets,
    getE,
    getν

# Helper function to get node coordinates for testing
function get_node_coords(problem, node_idx)
    return problem.ch.dh.grid.nodes[node_idx].x.data
end

@testset "Multiload and Metadata Functions" begin
    # Create a simple test problem
    nels = (10, 6)
    sizes = (1.0, 1.0)
    E = 1.0
    ν = 0.3
    force = 1.0

    @testset "find_nearest_dofs" begin
        problem = PointLoadCantilever(nels, sizes, E, ν, force)

        # Test finding nearest dofs to a point inside the domain
        # The point should be somewhere within the grid bounds [0, 10] x [0, 6]
        p = (5.0, 3.0)
        nearest_dofs = find_nearest_dofs(problem, p)

        # Should return a 2-element vector (2D problem has 2 DOFs per node)
        @test length(nearest_dofs) == 2
        @test all(nearest_dofs .> 0)

        # Verify these are valid DOF indices
        ndofs = Ferrite.ndofs(problem.ch.dh)
        @test all(d -> 1 <= d <= ndofs, nearest_dofs)

        # Test with corner point
        p_corner = (0.0, 0.0)
        corner_dofs = find_nearest_dofs(problem, p_corner)
        @test length(corner_dofs) == 2
        @test all(corner_dofs .> 0)

        # Test with point near boundary
        p_boundary = (10.0, 6.0)
        boundary_dofs = find_nearest_dofs(problem, p_boundary)
        @test length(boundary_dofs) == 2
    end

    @testset "RandomMagnitudeFun" begin
        # Test RandomMagnitudeFun struct with Normal distribution
        rm = RandomMagnitudeFun(1.0, Normal(0.0, 1.0))
        @test rm.f == 1.0
        @test rm.dist isa Normal

        # Test calling the RandomMagnitudeFun function
        # Should return a value that's scaled by f
        val = rm()
        @test isa(val, Float64)

        # Test with scalar multiplier
        rm2 = RandomMagnitudeFun(2.5, Normal(5.0, 1.0))
        val2 = rm2()
        # The result should be 2.5 * (5.0 + rand), so roughly around 12.5
        @test val2 isa Float64

        # Test with array multiplier
        rm3 = RandomMagnitudeFun([1.0, 2.0, 3.0], Normal(0.0, 1.0))
        val3 = rm3()
        @test length(val3) == 3
        @test val3 isa Vector{Float64}
    end

    @testset "random_direction" begin
        # random_direction returns a 2D unit vector (hardcoded)
        for _ in 1:10
            dir = random_direction()
            @test length(dir) == 2
            @test eltype(dir) == Float64

            # Direction should be approximately unit length
            norm_dir = norm(dir)
            @test isapprox(norm_dir, 1.0; atol=1e-10)
        end

        # Test that we get different directions (probabilistic test)
        dirs = [random_direction() for _ in 1:10]
        @test length(unique(dirs)) > 1  # Very unlikely to get identical random directions
    end

    @testset "get_node_first_cells" begin
        problem = PointLoadCantilever(nels, sizes, E, ν, force)
        dh = problem.ch.dh

        # Call get_node_first_cells directly
        node_first_cells = get_node_first_cells(dh)

        # Should return one entry per node
        nnodes = Ferrite.getnnodes(dh.grid)
        @test length(node_first_cells) == nnodes

        # Each entry should be a tuple of (cell_idx, local_node_idx)
        for (cell_idx, local_node_idx) in node_first_cells
            @test cell_idx > 0
            @test local_node_idx > 0
            # Check that the local_node_idx is valid for the cell
            cell = dh.grid.cells[cell_idx]
            @test local_node_idx <= length(cell.nodes)
        end

        # Verify that the first occurrence of each node is captured
        visited = falses(nnodes)
        for cellidx in 1:Ferrite.getncells(dh.grid)
            for (local_node_idx, global_node_idx) in enumerate(dh.grid.cells[cellidx].nodes)
                if !visited[global_node_idx]
                    visited[global_node_idx] = true
                    @test node_first_cells[global_node_idx] == (cellidx, local_node_idx)
                end
            end
        end
    end

    @testset "get_node_dofs" begin
        problem = PointLoadCantilever(nels, sizes, E, ν, force)
        dh = problem.ch.dh

        # Get node DOFs using the DofHandler (get_node_dofs takes DofHandler, not Metadata)
        node_dofs = get_node_dofs(dh)

        # Returns a matrix (ndofs_per_node x nnodes) - check dimensions
        nnodes = Ferrite.getnnodes(dh.grid)
        @test node_dofs isa Matrix{Int}
        @test size(node_dofs, 2) == nnodes  # one column per node
        ndofs_per_node = Ferrite.ndofs_per_cell(dh) > 0 ? div(Ferrite.ndofs(dh), nnodes) : 2
        @test size(node_dofs, 1) > 0  # at least one DOF per node

        # Verify that DOFs are valid
        ndofs_total = Ferrite.ndofs(dh)
        for dof in node_dofs
            @test 1 <= dof <= ndofs_total
        end
    end

    @testset "get_node_cells" begin
        problem = PointLoadCantilever(nels, sizes, E, ν, force)
        dh = problem.ch.dh

        # Get node cells from DofHandler (get_node_cells takes DofHandler, not Metadata)
        node_cells = get_node_cells(dh)

        # Returns a RaggedArray that supports indexing by node
        nnodes = Ferrite.getnnodes(dh.grid)

        # Each entry should be a vector of (cell_id, local_node_id) tuples
        for node_idx in 1:nnodes
            cells_for_node = node_cells[node_idx]
            @test cells_for_node isa AbstractVector{<:Tuple{<:Integer,<:Integer}}
            for (cell_id, local_node_id) in cells_for_node
                @test cell_id > 0
                @test local_node_id > 0
                cell = dh.grid.cells[cell_id]
                @test local_node_id <= length(cell.nodes)
                # Verify the node is actually in that cell
                @test cell.nodes[local_node_id] == node_idx
            end
        end
    end

    @testset "get_surface_dofs" begin
        # Create problem
        problem = PointLoadCantilever(nels, sizes, E, ν, force)

        # Get surface DOFs - no string argument needed
        surface_dofs = get_surface_dofs(problem)
        @test surface_dofs isa Vector{Int}

        # Verify these are valid DOFs if any exist
        if !isempty(surface_dofs)
            ndofs = Ferrite.ndofs(problem.ch.dh)
            @test all(d -> d > 0 && d <= ndofs, surface_dofs)
        end
    end

    @testset "getcloaddict default implementation" begin
        # Test with TieBeam which uses the default StiffnessTopOptProblem fallback:
        # getcloaddict(p::StiffnessTopOptProblem{dim,T}) where {dim,T} = Dict{Int,Vector{T}}()
        problem = TieBeam(Float64; refine=1, force=1.0, E=1.0, ν=0.3)

        cload_dict = getcloaddict(problem)

        # The default implementation returns an empty Dict{Int,Vector{T}}
        @test cload_dict isa Dict
        @test isempty(cload_dict)
        @test eltype(keys(cload_dict)) == Int
        @test eltype(values(cload_dict)) == Vector{Float64}
    end

    @testset "getcloaddict with custom implementation" begin
        # Create a basic StiffnessTopOptProblem with custom getcloaddict
        problem = PointLoadCantilever(nels, sizes, E, ν, force)

        # Test getcloaddict - returns a dict with load info
        cload_dict = getcloaddict(problem)
        # The dict could be empty or have entries, just verify it's a Dict
        @test cload_dict isa Dict

        # Verify keys and values have reasonable types if not empty
        if !isempty(cload_dict)
            # Check that all values are vectors
            @test all(v -> v isa Vector, values(cload_dict))
        end
    end

    @testset "getfacesets default implementation" begin
        problem = PointLoadCantilever(nels, sizes, E, ν, force)

        # Test getfacesets
        facesets = getfacesets(problem)
        @test facesets isa Dict{String,Set{Ferrite.FacetIndex}}
        @test isempty(facesets)
    end

    @testset "MultiLoad type" begin
        # Test that MultiLoad is exported and can be referenced
        @test isdefined(TopOptProblems, :MultiLoad)

        # Create a basic problem
        problem = PointLoadCantilever(nels, sizes, E, ν, force)

        # Create MultiLoad using load rules constructor with explicit positions
        # This bypasses the buggy generate_random_loads function
        nloads = 3
        # Define load rules with specific positions and RandomMagnitudeFun functions
        load_rules = [
            (5.0, 3.0) => RandomMagnitudeFun([0.0, -1.0], Uniform(0.5, 1.0)),
            (2.0, 1.0) => RandomMagnitudeFun([1.0, 0.0], Uniform(0.5, 1.0)),
        ]
        multiload = MultiLoad(problem, nloads, load_rules)

        # Verify it's a MultiLoad type
        @test multiload isa MultiLoad
        @test size(multiload.F, 2) == nloads

        # Test the property forwarding
        @test getE(multiload) == E
        @test getν(multiload) == ν
    end

    @testset "generate_random_loads" begin
        problem = PointLoadCantilever(nels, sizes, E, ν, force)

        # Test generating random loads with a distribution
        nloads = 5
        dist = Normal(0.0, 1.0)

        # This should work correctly now (bug has been fixed)
        F = generate_random_loads(problem, nloads, dist)

        # Verify the result is a sparse matrix with full DOF rows (no truncation)
        @test F isa SparseMatrixCSC
        @test size(F) == (Ferrite.ndofs(problem.ch.dh), nloads)
        @test size(F, 1) == Ferrite.ndofs(problem.ch.dh)

        # Each column should have some non-zero entries (loads applied)
        for i in 1:nloads
            @test nnz(F[:, i]) > 0
        end

        # Test with uniform distribution as well
        dist2 = Uniform(-1.0, 1.0)
        F2 = generate_random_loads(problem, 3, dist2)
        @test F2 isa SparseMatrixCSC
        @test size(F2) == (Ferrite.ndofs(problem.ch.dh), 3)

        # 3D loads also have full DOF rows and 3-component directions.
        problem3d = PointLoadCantilever((4, 2, 2), (1.0, 1.0, 1.0), 1.0, 0.3, 1.0)
        F3 = generate_random_loads(problem3d, 4, dist2)
        @test size(F3) == (Ferrite.ndofs(problem3d.ch.dh), 4)
        for j in 1:4
            @test count(!iszero, F3[:, j]) == 3
        end
        dir3 = random_direction(3)
        @test length(dir3) == 3
        @test norm(dir3) ≈ 1.0 atol = 1e-10
        @test_throws ArgumentError random_direction(1)
    end

    @testset "find_nearest_dofs avoids constrained DOFs" begin
        problem = PointLoadCantilever(nels, sizes, E, ν, force)
        prescribed = Set(problem.ch.prescribed_dofs)
        # The constrained left edge is skipped in favor of the nearest
        # unconstrained node.
        dofs = find_nearest_dofs(problem, (0.0, 0.0))
        @test length(dofs) == 2
        @test all(d -> d ∉ prescribed, dofs)
        @test all(d -> 1 <= d <= Ferrite.ndofs(problem.ch.dh), dofs)
        @test_throws DimensionMismatch find_nearest_dofs(problem, (0.0,))
    end

    @testset "RandomMagnitudeFun and MultiLoad validation" begin
        @test_throws ArgumentError RandomMagnitudeFun("bad", Normal(0.0, 1.0))
        problem = PointLoadCantilever(nels, sizes, E, ν, force)
        scalar_sampler = RandomMagnitudeFun(1.0, Normal(0.0, 1.0))
        @test_throws ArgumentError MultiLoad(problem, 2, [(5.0, 3.0) => scalar_sampler])
        bad_len_sampler = RandomMagnitudeFun([0.0, -1.0, 0.0], Normal(0.0, 1.0))
        @test_throws DimensionMismatch MultiLoad(
            problem, 2, [(5.0, 3.0) => bad_len_sampler]
        )
        @test_throws ArgumentError MultiLoad(problem, 0)
    end

    @testset "Integration test: Full multiload workflow" begin
        # Create a problem
        problem = PointLoadCantilever(nels, sizes, E, ν, force)

        # Create load rules for specific positions
        f1 = RandomMagnitudeFun([0.0, -1.0], Uniform(0.5, 1.5))
        f2 = RandomMagnitudeFun(normalize([1.0, -1.0]), Uniform(0.5, 1.5))

        # Create MultiLoad with specific load positions
        nloads = 10
        load_rules = [(5.0, 3.0) => f1, (2.0, 1.0) => f2]
        multiload = MultiLoad(problem, nloads, load_rules)

        # Verify load matrix properties
        @test multiload isa MultiLoad
        @test size(multiload.F, 2) == nloads

        # Each column should represent a load case
        for i in 1:nloads
            load_case = multiload.F[:, i]
            @test length(load_case) == Ferrite.ndofs(problem.ch.dh)
        end

        # Test finding DOFs for a specific load location
        load_point = (5.0, 3.0)
        nearest_dofs = find_nearest_dofs(problem, load_point)

        # The DOFs should be valid indices
        @test all(d -> 1 <= d <= Ferrite.ndofs(problem.ch.dh), nearest_dofs)
    end
end

@testset "get_surface_dofs grouping" begin
    # HalfMBB constrains the whole bottom edge; the surface DOF list must
    # drop whole *nodes* (not individual DOFs), so that the per-node grouping
    # in `generate_random_loads` never slices across node boundaries.
    problem = HalfMBB((8, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
    ndofs_per_node = size(problem.metadata.node_dofs, 1)
    dofs = TopOpt.TopOptProblems.get_surface_dofs(problem)
    @test length(dofs) % ndofs_per_node == 0

    # Each contiguous group of `ndofs_per_node` DOFs belongs to a single node
    node_dofs = problem.metadata.node_dofs
    for i in 1:(length(dofs) ÷ ndofs_per_node)
        group = dofs[(ndofs_per_node * (i - 1) + 1):(ndofs_per_node * i)]
        matching_nodes = [n for n in axes(node_dofs, 2) if node_dofs[:, n] == group]
        @test length(matching_nodes) == 1
    end

    # No constrained DOF appears in the list
    @test all(d -> d ∉ problem.ch.prescribed_dofs, dofs)

    # The load matrix built from these DOFs only touches full nodes
    Random.seed!(1)
    F = TopOpt.TopOptProblems.generate_random_loads(problem, 10)
    for j in axes(F, 2)
        inds = findall(!iszero, F[:, j])
        @test length(inds) % ndofs_per_node == 0
        for i in 1:(length(inds) ÷ ndofs_per_node)
            group = inds[(ndofs_per_node * (i - 1) + 1):(ndofs_per_node * i)]
            matching_nodes = [n for n in axes(node_dofs, 2) if node_dofs[:, n] == group]
            @test length(matching_nodes) == 1
        end
    end
end
