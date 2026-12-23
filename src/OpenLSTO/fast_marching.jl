# Fast Marching Method (a port of `M2DO_LSM/src/fast_marching_method.cpp`,
# adapted from Scikit-FMM). Solves the Eikonal equation to reinitialise a
# signed-distance function, or to extend boundary velocities through the
# narrow band. The `0` neighbour sentinel marks out-of-domain directions.

const doubleEpsilon = eps(Float64)
const maxDouble = floatmax(Float64)

"""
    FastMarchingMethod(mesh)

Solves the Eikonal equation by the fast marching method to reinitialise a
signed-distance function or to extend boundary velocities through the narrow
band. A port of `M2DO_LSM/src/fast_marching_method.cpp`, adapted from
Scikit-FMM. Use [`march!`](@ref) to run it.
"""
mutable struct FastMarchingMethod
    mesh::LevelSetMesh
    heap::Heap
    heapPtr::Vector{Int}
    nodeStatus::Vector{Int}
    signedDistanceCopy::Vector{Float64}
    sd::Vector{Float64}
    vel::Vector{Float64}
    isVelocity::Bool
    toFreeze::Vector{Int}

    function FastMarchingMethod(mesh::LevelSetMesh)
        n = mesh.nNodes
        return new(
            mesh,
            Heap(n),
            zeros(Int, n),
            zeros(Int, n),
            zeros(n),
            zeros(n),
            zeros(n),
            false,
            Vector{Int}(undef, n),
        )
    end
end

"""
    march!(fmm, signedDistance)
    march!(fmm, signedDistance, velocity)

Run the fast marching method to reinitialize `signedDistance` to a signed
distance function, or (with `velocity`) to extend boundary velocities through
the narrow band without changing the signed distance.
"""
function march!(fmm::FastMarchingMethod, signedDistance::Vector{Float64})
    fmm.sd = signedDistance
    fmm.isVelocity = false
    copyto!(fmm.signedDistanceCopy, signedDistance)
    try
        initialise_frozen!(fmm)
        initialise_heap!(fmm)
        initialise_trial!(fmm)
        solve!(fmm)
    catch
        copyto!(signedDistance, fmm.signedDistanceCopy)
        rethrow()
    end
    return signedDistance
end

# Extend boundary velocities through the narrow band without changing the
# signed distance.
function march!(
    fmm::FastMarchingMethod, signedDistance::Vector{Float64}, velocity::Vector{Float64}
)
    fmm.sd = signedDistance
    fmm.vel = velocity
    fmm.isVelocity = true
    copyto!(fmm.signedDistanceCopy, signedDistance)
    try
        initialise_frozen!(fmm)
        initialise_heap!(fmm)
        initialise_trial!(fmm)
        solve!(fmm)
    finally
        copyto!(signedDistance, fmm.signedDistanceCopy)
    end
    return velocity
end

function initialise_frozen!(fmm::FastMarchingMethod)
    mesh = fmm.mesh
    sd = fmm.sd
    sdcopy = fmm.signedDistanceCopy
    fill!(fmm.nodeStatus, FMM_NONE)
    copyto!(sdcopy, sd)
    nodes = mesh.nodes
    for i in eachindex(nodes)
        if sd[i] == 0
            fmm.nodeStatus[i] = FMM_FROZEN
        end
    end
    nfrozen = 0
    for i in eachindex(nodes)
        if fmm.nodeStatus[i] == FMM_FROZEN
            nfrozen += 1
            continue
        end
        if fmm.nodeStatus[i] == FMM_NONE
            dist_x = 0.0
            dist_y = 0.0
            isBorder = false
            nbs = nodes[i].neighbours
            for j in 1:4
                neighbour = nbs[j]
                if neighbour != 0 && sdcopy[i] * sdcopy[neighbour] < 0
                    isBorder = true
                    d = sdcopy[i] / (sdcopy[i] - sdcopy[neighbour])
                    if j < 3
                        if dist_x == 0.0 || dist_x > d
                            dist_x = d
                        end
                    else
                        if dist_y == 0.0 || dist_y > d
                            dist_y = d
                        end
                    end
                end
            end
            if isBorder
                distSum = 0.0
                if dist_x > 0.0
                    distSum += 1.0 / (dist_x * dist_x)
                end
                if dist_y > 0.0
                    distSum += 1.0 / (dist_y * dist_y)
                end
                sd[i] = sdcopy[i] < 0 ? -sqrt(1.0 / distSum) : sqrt(1.0 / distSum)
                fmm.nodeStatus[i] = FMM_FROZEN
                nfrozen += 1
            end
        end
    end
    # Upstream (`initialiseFrozen`) aborts when the level set has no zero
    # crossings (`lsm_check(nFrozen > 0, "There are no frozen nodes!")`).
    # Without this check a degenerate input (e.g. all-inside or all-outside)
    # silently skips reinitialisation and returns the input unchanged.
    nfrozen > 0 || error("There are no frozen nodes!")
    return nothing
end

function initialise_heap!(fmm::FastMarchingMethod)
    reset!(fmm.heap)
    return nothing
end

function initialise_trial!(fmm::FastMarchingMethod)
    mesh = fmm.mesh
    for i in eachindex(mesh.nodes)
        if fmm.nodeStatus[i] == FMM_NONE
            for j in 1:4
                neighbour = mesh.nodes[i].neighbours[j]
                if neighbour != 0 && (fmm.nodeStatus[neighbour] & FMM_FROZEN) != 0
                    if fmm.nodeStatus[i] == FMM_NONE
                        if fmm.isVelocity
                            if mesh.nodes[i].isActive
                                fmm.nodeStatus[i] = FMM_TRIAL
                                fmm.sd[i] = update_node(fmm, i)
                                fmm.heapPtr[i] = push!(fmm.heap, i, abs(fmm.sd[i]))
                            end
                        else
                            fmm.nodeStatus[i] = FMM_TRIAL
                            fmm.sd[i] = update_node(fmm, i)
                            fmm.heapPtr[i] = push!(fmm.heap, i, abs(fmm.sd[i]))
                        end
                    end
                end
            end
        end
    end
    return nothing
end

function solve!(fmm::FastMarchingMethod)
    mesh = fmm.mesh
    toFreeze = fmm.toFreeze
    while !isempty(fmm.heap)
        addr, value = pop!(fmm.heap)
        fmm.nodeStatus[addr] = FMM_FROZEN
        fmm.isVelocity && finalise_velocity!(fmm, addr)
        toFreeze[1] = addr
        nFrozen = 1

        while !isempty(fmm.heap) && value == peek(fmm.heap)
            laddr, _ = pop!(fmm.heap)
            fmm.nodeStatus[laddr] = FMM_FROZEN
            fmm.isVelocity && finalise_velocity!(fmm, laddr)
            nFrozen += 1
            toFreeze[nFrozen] = laddr
        end

        for k in 1:nFrozen
            addr = toFreeze[k]
            for j in 1:4
                naddr = mesh.nodes[addr].neighbours[j]
                if naddr != 0 && fmm.nodeStatus[naddr] != FMM_FROZEN
                    d = update_node(fmm, naddr)
                    fmm.sd[naddr] = d
                    if (fmm.nodeStatus[naddr] & FMM_TRIAL) != 0
                        set_distance!(fmm.heap, fmm.heapPtr[naddr], abs(d))
                    elseif fmm.nodeStatus[naddr] == FMM_NONE
                        if !fmm.isVelocity || mesh.nodes[naddr].isActive
                            fmm.nodeStatus[naddr] = FMM_TRIAL
                            fmm.heapPtr[naddr] = push!(fmm.heap, naddr, abs(d))
                        end
                    end
                    naddr2 = mesh.nodes[naddr].neighbours[j]
                    if naddr2 != 0 && (fmm.nodeStatus[naddr2] & FMM_TRIAL) != 0
                        d = update_node(fmm, naddr2)
                        fmm.sd[naddr2] = d
                        set_distance!(fmm.heap, fmm.heapPtr[naddr2], abs(d))
                    end
                end
            end
        end
    end
    return nothing
end

function update_node(fmm::FastMarchingMethod, node::Int)
    mesh = fmm.mesh
    sd = fmm.sd
    nodes = mesh.nodes
    aa = 9.0 / 4.0
    oneThird = 1.0 / 3.0
    a = 0.0
    b = 0.0
    c = 0.0
    node_neighbours = nodes[node].neighbours

    for i in 0:1
        dist1 = maxDouble
        dist2 = maxDouble
        for j in 0:1
            index = 2 * i + j + 1
            n1 = node_neighbours[index]
            if n1 != 0 && (fmm.nodeStatus[n1] & FMM_FROZEN) != 0
                if abs(sd[n1]) < abs(dist1)
                    dist1 = sd[n1]
                    n2 = nodes[n1].neighbours[index]
                    if n2 != 0 && (fmm.nodeStatus[n2] & FMM_FROZEN) != 0
                        if abs(sd[n2]) <= abs(dist1)
                            dist2 = sd[n2]
                        end
                    end
                end
            end
        end
        if dist2 < maxDouble
            tp = oneThird * (4 * dist1 - dist2)
            a += aa
            b -= 2 * aa * tp
            c += aa * tp * tp
        elseif dist1 < maxDouble
            a += 1
            b -= 2 * dist1
            c += dist1 * dist1
        end
    end
    c -= 1
    return solve_quadratic(fmm, node, a, b, c)
end

function finalise_velocity!(fmm::FastMarchingMethod, node::Int)
    mesh = fmm.mesh
    sd = fmm.sd
    vel = fmm.vel
    frontDist_x = 0.0
    frontDist_y = 0.0
    dist_x = 0.0
    dist_y = 0.0
    veld_x = 0.0
    veld_y = 0.0
    nbs = mesh.nodes[node].neighbours
    for i in 1:4
        neighbour = nbs[i]
        if neighbour != 0 && (fmm.nodeStatus[neighbour] & FMM_FROZEN) != 0
            d = abs(sd[neighbour])
            if i < 3
                if frontDist_x == 0.0 || frontDist_x > d
                    frontDist_x = d
                    dist_x = abs(sd[node] - sd[neighbour])
                    veld_x = vel[neighbour]
                end
            else
                if frontDist_y == 0.0 || frontDist_y > d
                    frontDist_y = d
                    dist_y = abs(sd[node] - sd[neighbour])
                    veld_y = vel[neighbour]
                end
            end
        end
    end
    numerator = dist_x * veld_x + dist_y * veld_y
    denominator = dist_x + dist_y
    denominator != 0 || error("Divide by zero error.")
    vel[node] = numerator / denominator
    return nothing
end

function solve_quadratic(
    fmm::FastMarchingMethod, node::Int, a::Float64, b::Float64, c::Float64
)
    discrim = b * b - 4 * a * c
    if discrim > 0
        r0 = (-b + sqrt(discrim)) / (2 * a)
        r1 = (-b - sqrt(discrim)) / (2 * a)
    else
        return fmm.sd[node]
    end
    return fmm.signedDistanceCopy[node] > doubleEpsilon ? r0 : r1
end
