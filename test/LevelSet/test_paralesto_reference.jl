# Compare the production 3D local-perturbation mapping against the Apache-2.0
# ParaLeSTO 3D level-set core. The external driver
# `test/ParaLeSTO/local_perturbation_driver.cpp` builds ParaLeSTO's
# `para_lsm::Boundary` and `para_lsm::LevelSet3D` and writes the reference
# values. The production Julia helper is exercised with ParaLeSTO's
# nodal-ratio volume-fraction map through the internal `fraction_map` hook;
# this isolates the local perturbation and adjoint chain rule from the
# OpenLSTO-specific geometric area-fraction map used by the shared drivers.

using Test
using TopOpt

const L = TopOpt.OpenLSTO
const LS = TopOpt.LevelSet

function read_paralesto_local_reference(path::AbstractString)
    ntri = 0
    ncell = 0
    points = NTuple{3,Float64}[]
    bsens = Float64[]
    vsens = Float64[]
    for line in eachline(path)
        tokens = split(line)
        isempty(tokens) && continue
        if tokens[1] == "nTri"
            ntri = parse(Int, tokens[2])
        elseif tokens[1] == "nCells"
            ncell = parse(Int, tokens[2])
        elseif tokens[1] == "bp"
            push!(
                points,
                (
                    parse(Float64, tokens[3]),
                    parse(Float64, tokens[4]),
                    parse(Float64, tokens[5]),
                ),
            )
        elseif tokens[1] == "bs"
            push!(bsens, parse(Float64, tokens[3]))
        elseif tokens[1] == "vs"
            push!(vsens, parse(Float64, tokens[3]))
        end
    end
    return ntri, ncell, points, bsens, vsens
end

function paralesto_volume_fraction(phi)
    numerator = 0.0
    denominator = 0.0
    for value in phi
        numerator += max(0.0, value)
        denominator += abs(value)
    end
    return denominator == 0.0 ? 0.0 : numerator / denominator
end

@testset "ParaLeSTO local perturbation reference" begin
    reference = get(
        ENV,
        "PARALESTO_REFERENCE",
        joinpath(@__DIR__, "..", "ParaLeSTO", "reference_local_perturbation.txt"),
    )
    ntri, ncell, ref_points, ref_bsens, ref_vsens = read_paralesto_local_reference(
        reference
    )
    @test ntri > 0
    @test ncell == 5 * 4 * 4
    @test length(ref_points) == ntri
    @test length(ref_bsens) == ntri
    @test length(ref_vsens) == ntri

    lsm = L.LevelSet3D(5, 4, 4)
    for x in 0:5, y in 0:4, z in 0:4
        dx = x - 2.5
        dy = y - 2.0
        dz = z - 2.0
        lsm.phi[L._idx3(lsm, x, y, z)] = 0.8 - sqrt(dx * dx + dy * dy + dz * dz)
    end
    L.marching_cubes_wrapper!(lsm)
    @test lsm.num_boundary_pts == ntri

    for i in 1:ntri
        offset = 3 * (i - 1)
        point = (
            lsm.boundary_pts_one_vector[offset + 1],
            lsm.boundary_pts_one_vector[offset + 2],
            lsm.boundary_pts_one_vector[offset + 3],
        )
        for d in 1:3
            @test point[d] ≈ ref_points[i][d] rtol = 1e-12 atol = 1e-12
        end
    end

    element_sensitivities = [cos(0.23i) + 0.3 for i in 1:(lsm.num_cells)]
    perturbation = 0.15
    bsens, vsens = LS._local_perturbation_sensitivities_3d(
        lsm,
        element_sensitivities,
        0.0,
        perturbation;
        support=1.5,
        fraction_map=paralesto_volume_fraction,
    )
    @test length(bsens) == ntri
    @test length(vsens) == ntri

    # ParaLeSTO stores delta_volume = before - after; the production mapping
    # uses q = (after - before) / perturbation, so the objective sensitivity
    # has the opposite sign. The production volume sensitivity uses the
    # OpenLSTO driver's negative-shrink convention and clamp [-1.5, -0.5].
    for i in 1:ntri
        @test bsens[i] ≈ -ref_bsens[i] rtol = 1e-10 atol = 1e-10
        @test vsens[i] ≈ clamp(-ref_vsens[i], -1.5, -0.5) rtol = 1e-10 atol = 1e-10
    end
end
