# Regular pairs of the coupled Burton-Miller assembly, summed per pair of element patches.
#
# The elements are ordered into patches of METAL_PATCH neighbours. The pair kernel writes the 24
# values of each pair into a block per patch pair; the fold kernel then adds a block up per vertex
# pair (A) and per vertex and trial element (C), reading only those 24 KB. Rows and columns of the
# sums are numbered by patch vertex ("slots"): a vertex on a patch border has a slot in each patch,
# and a last gather adds its slots into A and C. Every cell has one writer, so results are
# reproducible. Folding in threadgroup memory instead was slower: the groups wait at its barriers.

const METAL_PATCH = 16
const _METAL_PATCH = Int32(METAL_PATCH)
# Floats per patch pair: 24 components (9 re, 9 im of the A block, 3 re, 3 im of -C) of 256 pairs.
const METAL_PATCH_BLOCK = 24 * METAL_PATCH^2
const _METAL_PATCH_BLOCK = Int32(METAL_PATCH_BLOCK)
const _METAL_PATCH_PAIRS = Int32(METAL_PATCH^2)

struct MetalPatchTables
    elements::Vector{Int}          # host: position -> global element
    slot_offsets::Vector{Int}      # host: patch -> its first slot, 0-based; patch_count + 1 long
    chunks::Vector{UnitRange{Int}} # host: trial patches per launch
    chunk_nodes::Vector{UnitRange{Int}}
    device_elements                # MtlArray{Int32}
    device_slot_offsets            # MtlArray{Int32}
    incidence_offsets              # MtlArray{Int32}: slot -> first entry of incidence, 1-based
    incidence                      # MtlArray{Int32}: 4 * element in patch + local vertex, 0-based
    row_offsets                    # MtlArray{Int32}: P1 dof -> first entry of row_slots
    row_slots                      # MtlArray{Int32}: 0-based
    nodes                          # MtlArray{Int32}: per chunk, the P1 dofs its trial elements touch
    column_offsets                 # MtlArray{Int32}: node position -> first entry of column_slots
    column_slots                   # MtlArray{Int32}: 0-based within the chunk
    touching                       # MtlArray{UInt8}: test patch, trial patch -> bit i set when transform i has singular pairs
end

# Split at a multiple of METAL_PATCH across the longest axis until one patch is left, so every patch
# but the last is full.
function _metal_patch_order!(order::AbstractVector{Int}, centers)
    length(order) <= METAL_PATCH && return order
    axis = argmax(maximum(c -> c[d], view(centers, order)) - minimum(c -> c[d], view(centers, order)) for d in 1:3)
    sort!(order; by=i -> (centers[i][axis], i))
    half = METAL_PATCH * cld(cld(length(order), METAL_PATCH), 2)
    _metal_patch_order!(view(order, 1:half), centers)
    _metal_patch_order!(view(order, (half+1):length(order)), centers)
    return order
end

function _metal_patch_chunk_patches(element_count::Int)
    budget = parse(Float64, get(ENV, "BLAB_METAL_GATHER_BUDGET_MB", "512")) * 1e6
    patch_count = cld(element_count, METAL_PATCH)
    override = strip(get(ENV, "BLAB_METAL_GATHER_CHUNK", ""))
    wanted = isempty(override) ? budget / (patch_count * METAL_PATCH_BLOCK * sizeof(Float32)) :
             cld(parse(Int, override), METAL_PATCH)
    # The kernels index the pair buffer with Int32.
    return clamp(floor(Int, min(wanted, typemax(Int32) ÷ (patch_count * METAL_PATCH_BLOCK))), 1, patch_count)
end

# Patch pairs with a singular pair, one bit per transform. Only these look their pairs up one by one.
function _metal_touching_patches(cache::MetalRegularAssemblyCache, elements)
    patch_of = zeros(Int, cache.face_count)
    foreach(((position, element),) -> patch_of[element] = cld(position, METAL_PATCH), enumerate(elements))
    patch_count = cld(length(elements), METAL_PATCH)
    touching = zeros(UInt8, patch_count, patch_count)
    faces = reshape(Array(cache.faces), cache.face_count, 3)
    patches_at = Dict{Int,Vector{Int}}()
    for element in elements, corner in 1:3
        list = get!(() -> Int[], patches_at, faces[element, corner])
        patch_of[element] in list || push!(list, patch_of[element])
    end
    for list in values(patches_at), a in list, b in list
        touching[a, b] |= 0x01
    end
    for (image, singular) in enumerate(cache.image_singular_caches)
        offsets, trials = Array(singular.pair_offsets), Array(singular.trial_indices)
        for element in elements, position in offsets[element]:(offsets[element+1]-1)
            trial = patch_of[trials[position]]
            trial == 0 || (touching[patch_of[element], trial] |= 0x01 << image)
        end
    end
    return touching
end

function _build_metal_patch_tables(cache::MetalRegularAssemblyCache)
    R, F = cache.rule_count, cache.face_count
    points = Array(cache.element_rule_points)
    centers = [ntuple(d -> sum(points[f+F*(q-1)+F*R*(d-1)] for q in 1:R) / R, 3) for f in 1:F]
    elements = _metal_patch_order!(Vector{Int}(cache.element_indices), centers)
    p1_dofs = Array(cache.p1_dofs)
    patches = collect(Iterators.partition(eachindex(elements), METAL_PATCH))
    slot_offsets, slot_nodes = [0], Int[]
    incidence_offsets, incidence = Int32[1], Int32[]
    for patch in patches
        touching = Dict{Int,Vector{Int32}}()
        for (local_element, position) in enumerate(patch), corner in 1:3
            push!(get!(() -> Int32[], touching, p1_dofs[elements[position], corner]), 4 * (local_element - 1) + corner - 1)
        end
        for node in sort!(collect(keys(touching)))
            push!(slot_nodes, node)
            append!(incidence, touching[node])
            push!(incidence_offsets, length(incidence) + 1)
        end
        push!(slot_offsets, length(slot_nodes))
    end
    slots_of = [Int32[] for _ in 1:cache.p1_dof_count]
    foreach(((slot, node),) -> push!(slots_of[node], slot - 1), enumerate(slot_nodes))
    chunks = collect(Iterators.partition(eachindex(patches), _metal_patch_chunk_patches(length(elements))))
    nodes, chunk_nodes, column_offsets, column_slots = Int32[], UnitRange{Int}[], Int32[1], Int32[]
    for chunk in chunks
        first_slot, last_slot = slot_offsets[first(chunk)], slot_offsets[last(chunk)+1]
        first_node = length(nodes) + 1
        for node in sort!(unique(view(slot_nodes, (first_slot+1):last_slot)))
            push!(nodes, node)
            append!(column_slots, (slot - first_slot for slot in slots_of[node] if first_slot <= slot < last_slot))
            push!(column_offsets, length(column_slots) + 1)
        end
        push!(chunk_nodes, first_node:length(nodes))
    end
    row_offsets = Int32.(cumsum([1; length.(slots_of)]))
    device(x) = MtlArray(Int32.(x))
    return MetalPatchTables(elements, slot_offsets, chunks, chunk_nodes, device(elements), device(slot_offsets),
        device(incidence_offsets), device(incidence), device(row_offsets), device(reduce(vcat, slots_of; init=Int32[])),
        device(nodes), device(column_offsets), device(column_slots), MtlArray(vec(_metal_touching_patches(cache, elements))))
end

# Like the packed tables: keyed by a mutable field, so an entry lives as long as its cache.
const _metal_patch_tables = WeakKeyDict{Any,MetalPatchTables}()

_metal_patch_tables_for(cache::MetalRegularAssemblyCache) = lock(_metal_packed_cache_lock) do
    get!(() -> _build_metal_patch_tables(cache), _metal_patch_tables, cache.gather_tables)
end

function _release_metal_patch_tables!(cache::MetalRegularAssemblyCache)
    tables = lock(() -> pop!(_metal_patch_tables, cache.gather_tables, nothing), _metal_packed_cache_lock)
    tables === nothing && return nothing
    for name in fieldnames(MetalPatchTables)
        field = getfield(tables, name)
        field isa Metal.MtlArray && Metal.unsafe_free!(field)
    end
    return nothing
end

# One thread per element pair of a patch pair; component c of pair p goes to base + 256 c + p.
function _metal_coupled_patch_pairs_kernel!(
    blocks, points4, normals4, areas, curls4, faces, elements, touching, rule_points, rule_weights,
    element_count::Int32, patch_count::Int32, first_patch::Int32,
    k::Float32, inverse_k::Float32, face_count::Int32, rc, rv::Val{R}, images::Val{IMAGES},
    offsets1, trials1, offsets2, trials2, offsets3, trials3, offsets4, trials4,
) where {R,IMAGES}
    group = Metal.threadgroup_position_in_grid_2d()
    thread = Metal.thread_index_in_threadgroup() % Int32 - Int32(1)
    test_patch, chunk_patch = group.x % Int32 - Int32(1), group.y % Int32 - Int32(1)
    test_position = test_patch * _METAL_PATCH + thread % _METAL_PATCH + Int32(1)
    trial_position = (first_patch + chunk_patch) * _METAL_PATCH + thread ÷ _METAL_PATCH + Int32(1)
    test_position <= element_count && trial_position <= element_count || return nothing
    base = (chunk_patch * patch_count + test_patch) * _METAL_PATCH_BLOCK + thread + Int32(1)
    @inbounds begin
        near = touching[(first_patch+chunk_patch)*patch_count+test_patch+Int32(1)]
        lhs_re, lhs_im, rhs_re, rhs_im = _metal_image_pair_blocks(
            Int32(elements[test_position]), Int32(elements[trial_position]), points4, normals4, areas, curls4, faces,
            rule_points, rule_weights, k, inverse_k, face_count, rc, rv, images, near,
            offsets1, trials1, offsets2, trials2, offsets3, trials3, offsets4, trials4)
        Base.Cartesian.@nexprs 9 i -> (
            blocks[base+_METAL_PATCH_PAIRS*Int32(i-1)] = lhs_re[i]; blocks[base+_METAL_PATCH_PAIRS*Int32(i+8)] = lhs_im[i])
        Base.Cartesian.@nexprs 3 i -> (blocks[base+_METAL_PATCH_PAIRS*Int32(i+17)] = rhs_re[i]; blocks[base+_METAL_PATCH_PAIRS*Int32(i+20)] = rhs_im[i])
    end
    return nothing
end

# The blocks of one patch pair, added up into its slots. No barriers: each thread owns its sums.
function _metal_coupled_patch_fold_kernel!(a_sums, c_sums, blocks, slot_offsets, incidence_offsets, incidence, patch_count::Int32, first_patch::Int32, slot_count::Int32)
    group = Metal.threadgroup_position_in_grid_2d()
    entry = Metal.thread_index_in_threadgroup() % Int32 - Int32(1)
    test_patch, chunk_patch = group.x % Int32 - Int32(1), group.y % Int32 - Int32(1)
    trial_patch = first_patch + chunk_patch
    blockbase = (chunk_patch * patch_count + test_patch) * _METAL_PATCH_BLOCK + Int32(1)
    @inbounds begin
        first_row, first_column = Int32(slot_offsets[test_patch+Int32(1)]), Int32(slot_offsets[trial_patch+Int32(1)])
        rows = Int32(slot_offsets[test_patch+Int32(2)]) - first_row
        columns = Int32(slot_offsets[trial_patch+Int32(2)]) - first_column
        chunk_column = first_column - Int32(slot_offsets[first_patch+Int32(1)])
        while entry < rows * (columns + _METAL_PATCH)
            row, column = entry % rows, entry ÷ rows
            sum_re = sum_im = 0.0f0
            p_start, p_stop = Int32(incidence_offsets[first_row+row+Int32(1)]), Int32(incidence_offsets[first_row+row+Int32(2)])
            if column < columns
                q, q_stop = Int32(incidence_offsets[first_column+column+Int32(1)]), Int32(incidence_offsets[first_column+column+Int32(2)])
                while q < q_stop
                    trial = Int32(incidence[q])
                    base = blockbase + _METAL_PATCH * (trial >> 2) + Int32(3) * _METAL_PATCH_PAIRS * (trial & Int32(3))
                    p = p_start
                    while p < p_stop
                        test = Int32(incidence[p])
                        cell = base + (test >> 2) + _METAL_PATCH_PAIRS * (test & Int32(3))
                        sum_re += blocks[cell]
                        sum_im += blocks[cell+Int32(9)*_METAL_PATCH_PAIRS]
                        p += Int32(1)
                    end
                    q += Int32(1)
                end
                a_sums[(chunk_column+column)*slot_count+first_row+row+Int32(1)] = ComplexF32(sum_re, sum_im)
            else
                trial = column - columns
                p = p_start
                while p < p_stop
                    test = Int32(incidence[p])
                    cell = blockbase + Int32(18) * _METAL_PATCH_PAIRS + _METAL_PATCH * trial + (test >> 2) + _METAL_PATCH_PAIRS * (test & Int32(3))
                    sum_re += blocks[cell]
                    sum_im += blocks[cell+Int32(3)*_METAL_PATCH_PAIRS]
                    p += Int32(1)
                end
                c_sums[(chunk_patch*_METAL_PATCH+trial)*slot_count+first_row+row+Int32(1)] = ComplexF32(sum_re, sum_im)
            end
            entry += Metal.threads_per_threadgroup_1d() % Int32
        end
    end
    return nothing
end

# A[row, node] += the sums of the row's slots and the node's column slots.
function _metal_patch_lhs_gather_kernel!(lhs, sums, row_offsets, row_slots, nodes, column_offsets, column_slots,
    first_node::Int32, node_count::Int32, p1_count::Int32, slot_count::Int32)
    index = Int32(thread_position_in_grid_1d()) - Int32(1)
    index < p1_count * node_count || return nothing
    row, position = index % p1_count + Int32(1), index ÷ p1_count + first_node
    total = zero(ComplexF32)
    @inbounds begin
        p_start, p_stop = Int32(row_offsets[row]), Int32(row_offsets[row+Int32(1)])
        q, q_stop = Int32(column_offsets[position]), Int32(column_offsets[position+Int32(1)])
        while q < q_stop
            base = Int32(column_slots[q]) * slot_count + Int32(1)
            p = p_start
            while p < p_stop
                total += sums[base+Int32(row_slots[p])]
                p += Int32(1)
            end
            q += Int32(1)
        end
        lhs[(Int32(nodes[position])-Int32(1))*p1_count+row] += total
    end
    return nothing
end

# C[row, trial element] += the sums of the row's slots.
function _metal_patch_flux_gather_kernel!(rhs_operator, sums, row_offsets, row_slots, elements, element_dp0_dofs,
    first_position::Int32, trial_count::Int32, p1_count::Int32, slot_count::Int32)
    index = Int32(thread_position_in_grid_1d()) - Int32(1)
    index < p1_count * trial_count || return nothing
    row, trial = index % p1_count + Int32(1), index ÷ p1_count
    total = zero(ComplexF32)
    @inbounds begin
        p, p_stop = Int32(row_offsets[row]), Int32(row_offsets[row+Int32(1)])
        while p < p_stop
            total += sums[trial*slot_count+Int32(row_slots[p])+Int32(1)]
            p += Int32(1)
        end
        column = Int32(element_dp0_dofs[elements[first_position+trial]])
        rhs_operator[(column-Int32(1))*p1_count+row] += total
    end
    return nothing
end

# The pair blocks and the two sum buffers of the largest chunk, in complex numbers but the first.
function _metal_patch_scratch_lengths(tables::MetalPatchTables)
    slots, patches = tables.slot_offsets, maximum(length, tables.chunks)
    columns = maximum(chunk -> slots[last(chunk)+1] - slots[first(chunk)], tables.chunks)
    return (length(slots) - 1) * patches * METAL_PATCH_BLOCK, slots[end] * columns, slots[end] * METAL_PATCH * patches
end

# All three share one Float32 buffer, the spare of `_take_metal_pair_scratch`.
_metal_patch_scratch_length(tables::MetalPatchTables) = sum(_metal_patch_scratch_lengths(tables) .* (1, 2, 2))

function _metal_patch_scratch_parts(scratch, tables::MetalPatchTables)
    blocks, a_sums, c_sums = _metal_patch_scratch_lengths(tables)
    function part(first, count)
        piece = view(scratch, first+1:first+2*count)
        # Without this a garbage collection here may finalize `piece`, which frees the reference being read.
        return GC.@preserve piece reinterpret(ComplexF32, piece)
    end
    return view(scratch, 1:blocks), part(blocks, a_sums), part(blocks + 2 * a_sums, c_sums)
end

function _launch_metal_coupled_patch_kernels!(lhs, rhs_operator, scratch, cache::MetalRegularAssemblyCache, k)
    tables = _metal_patch_tables_for(cache)
    cache.rule_count in (1, 3, 6) || error("Metal coupled assembly expects a 1-, 3-, or 6-point triangle rule; got $(cache.rule_count).")
    packed = _metal_packed_pair_tables_for(cache)
    element_count, slot_count, p1_count = length(tables.elements), tables.slot_offsets[end], cache.p1_dof_count
    image_signs = [Float32.((t.signs[1], t.signs[2], t.signs[3], t.determinant)) for t in cache.image_transforms]
    length(image_signs) <= 3 || error("The coupled pair kernel takes at most three symmetry images.")
    images = Val(((1.0f0, 1.0f0, 1.0f0, 1.0f0), image_signs...))
    skips = Any[(cache.vertex_offsets, cache.incident_elements)]
    append!(skips, ((c.pair_offsets, c.trial_indices) for c in cache.image_singular_caches))
    while length(skips) < 4
        push!(skips, first(skips))   # never read: the kernel stops at its image count
    end
    blocks, a_sums, c_sums = _metal_patch_scratch_parts(scratch, tables)
    patch_count = cld(element_count, METAL_PATCH)
    for (chunk, nodes) in zip(tables.chunks, tables.chunk_nodes)
        first_patch = Int32(first(chunk) - 1)
        Metal.@metal threads=(METAL_PATCH, METAL_PATCH) groups=(patch_count, length(chunk)) _metal_coupled_patch_pairs_kernel!(
            blocks, packed.points4, packed.normals4, cache.areas, packed.curls4, cache.faces,
            tables.device_elements, tables.touching, cache.rule_points, cache.rule_weights,
            Int32(element_count), Int32(patch_count), first_patch,
            k, inv(k), Int32(cache.face_count), Val(packed.rule), Val(cache.rule_count), images,
            skips[1]..., skips[2]..., skips[3]..., skips[4]...)
        Metal.@metal threads=(256, 1) groups=(patch_count, length(chunk)) _metal_coupled_patch_fold_kernel!(
            a_sums, c_sums, blocks, tables.device_slot_offsets, tables.incidence_offsets, tables.incidence,
            Int32(patch_count), first_patch, Int32(slot_count))
        first_position = (first(chunk) - 1) * METAL_PATCH + 1
        trial_count = min(last(chunk) * METAL_PATCH, element_count) - first_position + 1
        _metal_launch(_metal_patch_lhs_gather_kernel!, p1_count * length(nodes), lhs, a_sums, tables.row_offsets,
            tables.row_slots, tables.nodes, tables.column_offsets, tables.column_slots,
            Int32(first(nodes)), Int32(length(nodes)), Int32(p1_count), Int32(slot_count))
        _metal_launch(_metal_patch_flux_gather_kernel!, p1_count * trial_count, rhs_operator, c_sums, tables.row_offsets,
            tables.row_slots, tables.device_elements, cache.element_dp0_dofs,
            Int32(first_position), Int32(trial_count), Int32(p1_count), Int32(slot_count))
        metal_give_way()
    end
    return nothing
end
