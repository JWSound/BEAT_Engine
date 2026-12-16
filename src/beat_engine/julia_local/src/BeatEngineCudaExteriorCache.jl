# Included inside BeatEngineCoupled. Only the serial compiled worker owns this
# cache. Each frequency system borrows H until release_coupled_system!.
using SHA: sha256

mutable struct CudaExteriorCache
    budget::Int
    bytes::Int
    entries::Dict{Any,Any}
    order::Vector{Any}
    candidate::Any
end

CudaExteriorCache(budget=512 * 1024^2) = CudaExteriorCache(budget, 0, Dict(), Any[], nothing)

function clear_candidate!(cache)
    candidate = cache.candidate
    cache.candidate = nothing
    candidate === nothing || release_coupled_cache!(candidate.coupled_cache)
end

function _evict_exterior!(cache)
    h = pop!(cache.entries, popfirst!(cache.order))
    cache.bytes -= sizeof(h)
    BeatEngineCore.cuda_module().unsafe_free!(h)
end

function clear_exterior!(cache)
    clear_candidate!(cache)
    while !isempty(cache.order)
        _evict_exterior!(cache)
    end
end

# Match the actual ordered BEM discretization, signed DP0 projection and trace.
# FEM vertex numbers, file paths and source amplitudes do not define this map.
function exterior_digest(mesh, operators)
    io = IOBuffer()
    for values in (mesh.vertices, mesh.faces, mesh.physical_tags, mesh.normals, mesh.areas)
        write(io, length(values), reinterpret(UInt8, values))
    end
    for matrix in (operators.bem_flux, operators.bem_trace)
        write(io, size(matrix, 1), size(matrix, 2), nnz(matrix),
              matrix.colptr, matrix.rowval, matrix.nzval)
    end
    return bytes2hex(sha256(take!(io)))
end

function _lookup_exterior!(cache, key)
    h = get(cache.entries, key, nothing)
    if h !== nothing
        deleteat!(cache.order, findfirst(isequal(key), cache.order))
        push!(cache.order, key)
    end
    return h
end

# Solve A H = -B in one multi-RHS solve. Reuse the interface block as
# storage. The caller frees A, while the cache takes ownership of H.
function _store_exterior!(cache, key, a, b)
    cuda = BeatEngineCore.cuda_module()
    lu_a = lu!(a)
    try
        b .*= -one(eltype(b))
        ldiv!(lu_a, b)
        all(isfinite, b) || error("Non-finite exterior response.")
    finally
        cuda.unsafe_free!(lu_a.ipiv)
    end
    sizeof(b) <= cache.budget || error("Exterior response exceeds worker cache capacity.")
    while cache.bytes + sizeof(b) > cache.budget
        _evict_exterior!(cache)
    end
    cache.entries[key] = b
    push!(cache.order, key)
    cache.bytes += sizeof(b)
    return b
end

# Add mechanical velocity to the sparse system as a retained unknown. cuDSS
# then eliminates the diaphragm pressure vertices with the rest of the FEM,
# including their reaction force and the effect of the prescribed source RHS.
function _augment_cuda_motion(fem, operators, scale, impedance)
    motion = -scale .* operators.fem_surface
    force = -transpose(operators.fem_force)
    return [fem motion; force spdiagm(impedance)]
end

# Fixed sparse layout for a single screening request. Only scalar coefficients
# change with frequency. Keep the original CPU arithmetic and verify the
# destination CSR pattern against cuDSS before using the gather permutation.
function screening_layout(prepared, operators)
    k, m, l = prepared.stiffness, prepared.mass, prepared.bulk_loss_mass
    isempty(prepared.wall_impedance_operators) && isnothing(prepared.thermoviscous_operator) ||
        error("Sparse screening needs a rigid lossless wall model.")
    for matrix in (m, l)
        matrix.colptr == k.colptr && matrix.rowval == k.rowval ||
            error("Sparse screening needs identical FEM coefficient patterns.")
    end
    n = size(k, 1)
    T = eltype(k)
    b = operators.fem_surface
    system = _augment_cuda_motion(complex.(k), operators, -one(Complex{T}),
        ones(Complex{T}, size(b, 2)))
    fem = findall(<=(n), view(system.rowval, 1:system.colptr[n+1]-1))
    motion = Int[]
    diagonal = Int[]
    for col in n+1:size(system, 2)
        for i in nzrange(system, col)
            push!(system.rowval[i] == col ? diagonal : motion, i)
        end
    end
    system.rowval[fem] == k.rowval && system.rowval[motion] == b.rowval &&
        length(diagonal) == size(b, 2) || error("Invalid sparse screening structure.")
    return (; system, fem, motion, diagonal, k=k.nzval, m=m.nzval, l=l.nzval,
            b=b.nzval, gather=Ref(Int[]), buffer=similar(system.nzval))
end

function update_screening_matrix!(layout, k::T, scale, impedance) where {T}
    values = layout.system.nzval
    k2 = k^2
    loss = Complex{T}(0, propagation_sign() * k2)
    @inbounds for i in eachindex(layout.fem)
        values[layout.fem[i]] = (complex(layout.k[i]) - k2 * layout.m[i]) - loss * layout.l[i]
    end
    @inbounds for i in eachindex(layout.motion)
        values[layout.motion[i]] = -scale * layout.b[i]
    end
    values[layout.diagonal] = impedance
    return layout.system
end

function update_screening_csr!(layout, condensation)
    device = condensation.device_system
    if isempty(layout.gather[])
        a = layout.system
        p = condensation.permutation
        indices = SparseMatrixCSC(size(a)..., a.colptr, a.rowval, collect(1:nnz(a)))
        csr = copy(transpose(indices[p, p]))
        Array(device.rowPtr) == csr.colptr && Array(device.colVal) == csr.rowval ||
            error("Unexpected CSR ordering on CUDA.")
        layout.gather[] = csr.nzval
    end
    gather = layout.gather[]
    @inbounds for i in eachindex(gather)
        layout.buffer[i] = layout.system.nzval[gather[i]]
    end
    copyto!(device.nzVal, layout.buffer)
end
