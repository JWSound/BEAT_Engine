# Pure policy/projection checks: no Metal import, GPU, mesh or solver required.
module MetalCoupledHostTests
using Test, LinearAlgebra, SparseArrays
include(joinpath(@__DIR__, "..", "src", "BeatEngineMetalCoupledHost.jl"))

@testset "coupled Metal assembly policy" begin
    @test resolve_metal_coupled_bem_assembly("auto").mode == :combined
    @test resolve_metal_coupled_bem_assembly(" COMBINED ").mode == :combined
    @test resolve_metal_coupled_bem_assembly(:operators, "host singular mode").fallback_reason === nothing
    for reason in ("host singular mode", "unsupported quadrature", "diagnostics")
        @test resolve_metal_coupled_bem_assembly(:auto, reason) == (mode=:operators, fallback_reason=reason)
        @test_throws ErrorException resolve_metal_coupled_bem_assembly(:combined, reason)
    end
    @test_throws ErrorException resolve_metal_coupled_bem_assembly(:typo)
end

@testset "retained C host projection and ownership" begin
    a = ComplexF32[1+im 2; 3im 4-im]
    c = ComplexF32[1+2im -3im 2; -1 4+im .5im]
    q = sparse(Float32[1 0; 0 -.5; .25 1])
    motion = ComplexF32[1+im; -2im; .5;;]
    prescribed = hcat(motion, conj.(motion))
    blocks = project_metal_coupled_host_blocks((; a, c), q, motion, prescribed)
    @test blocks.bem_lhs == a
    @test blocks.bem_lhs !== a
    @test blocks.bem_interface_block ≈ c * Matrix(q)
    @test blocks.bem_motion_block ≈ c * motion
    @test blocks.bem_prescribed_rhs ≈ -c * prescribed
    # The baseline returns rhs_operator = -C; check all three sign conventions.
    rhs_operator = -c
    @test blocks.bem_interface_block ≈ -(rhs_operator * q)
    @test blocks.bem_motion_block ≈ -(rhs_operator * motion)
    @test blocks.bem_prescribed_rhs ≈ rhs_operator * prescribed
    fill!(a, 0); fill!(c, 0)
    @test !iszero(norm(blocks.bem_lhs))
    @test !iszero(norm(blocks.bem_interface_block))
    empty_blocks = project_metal_coupled_host_blocks((a=a, c=c), spzeros(Float32, 3, 0),
        zeros(ComplexF32, 3, 0), zeros(ComplexF32, 3, 0))
    @test size(empty_blocks.bem_interface_block) == (2, 0)
    @test empty_blocks.bem_motion_block === nothing
    @test size(empty_blocks.bem_prescribed_rhs) == (2, 0)
    @test_throws ErrorException project_metal_coupled_host_blocks((; a, c), spzeros(Float32, 2, 1), motion, prescribed)
end

# The patch kernels of the combined assembly, on ordinary arrays: a stand-in Metal module supplies the
# thread positions, and the file's GPU launches expand to nothing.
module PatchKernels
using StaticArrays
module Metal
const group = Ref((x=1, y=1)); const thread = Ref(1); const group_size = Ref(1)
threadgroup_position_in_grid_2d() = group[]
thread_index_in_threadgroup() = thread[]
threads_per_threadgroup_1d() = group_size[]
macro metal(args...) end
end
const MetalRegularAssemblyCache = NamedTuple
const MtlArray = Array
const _metal_packed_cache_lock = ReentrantLock()
thread_position_in_grid_1d() = Metal.thread[]
include(joinpath(@__DIR__, "..", "src", "BeatEngineMetalPatchPairs.jl"))
end

@testset "patch sums and gathers match a scatter over the element pairs" begin
    P = PatchKernels
    # A 6 x 5 grid of split squares: 60 triangles, so three full patches and one of 12.
    vertex(i, j) = i + 7 * (j - 1)
    triangles = [t for j in 1:5 for i in 1:6 for t in (
        (vertex(i, j), vertex(i + 1, j), vertex(i, j + 1)), (vertex(i + 1, j), vertex(i + 1, j + 1), vertex(i, j + 1)))]
    faces = [t[c] for t in triangles, c in 1:3]
    place(v) = (mod1(v, 7), cld(v, 7), 0)
    centers = [sum(place(v)[d] for v in t) / 3 for t in triangles, d in 1:3]
    dp0 = Int32.(reverse(1:60))
    image = (pair_offsets=Int32[1; fill(2, 60)], trial_indices=Int32[60])   # element 1 is singular to the image of 60
    cache = (rule_count=1, face_count=60, element_rule_points=vec(centers), element_indices=collect(1:60),
        p1_dofs=faces, p1_dof_count=42, faces=vec(faces), image_singular_caches=[image])
    tables = withenv(() -> P._build_metal_patch_tables(cache), "BLAB_METAL_GATHER_BUDGET_MB" => "0.2")
    @test sort(tables.elements) == 1:60
    @test tables.chunks == [1:2, 3:4]

    patch_of = [cld(findfirst(==(e), tables.elements), 16) for e in 1:60]
    touching = reshape(tables.touching, 4, 4)
    for a in 1:60, b in 1:60
        isempty(intersect(triangles[a], triangles[b])) || @test touching[patch_of[a], patch_of[b]] & 0x01 != 0
    end
    @test findall(x -> x & 0x02 != 0, touching) == [CartesianIndex(patch_of[1], patch_of[60])]

    values = rand(Float32, 24, 60, 60)   # component, test element, trial element
    a, c = zeros(ComplexF32, 42, 42), zeros(ComplexF32, 42, 60)
    slots = tables.slot_offsets[end]
    blocks, a_sums, c_sums = P._metal_patch_scratch_parts(fill(NaN32, P._metal_patch_scratch_length(tables)), tables)
    for (chunk, nodes) in zip(tables.chunks, tables.chunk_nodes)
        first_position, trial_count = 16 * (first(chunk) - 1) + 1, min(16 * last(chunk), 60) - 16 * (first(chunk) - 1)
        fill!(blocks, NaN32)   # a pair that does not exist must not be read
        for trial in 1:trial_count, test in 1:60, component in 1:24
            patch_pair = (trial - 1) ÷ 16 * 4 + (test - 1) ÷ 16
            blocks[patch_pair*6144+256*(component-1)+16*((trial-1)%16)+(test-1)%16+1] =
                values[component, tables.elements[test], tables.elements[first_position+trial-1]]
        end
        P.Metal.group_size[] = 64
        for y in eachindex(chunk), x in 1:4, thread in 1:64
            P.Metal.group[], P.Metal.thread[] = (; x, y), thread
            P._metal_coupled_patch_fold_kernel!(a_sums, c_sums, blocks, tables.device_slot_offsets, tables.incidence_offsets,
                tables.incidence, Int32(4), Int32(first(chunk) - 1), Int32(slots))
        end
        for index in 1:42*length(nodes)
            P.Metal.thread[] = index
            P._metal_patch_lhs_gather_kernel!(a, a_sums, tables.row_offsets, tables.row_slots, tables.nodes,
                tables.column_offsets, tables.column_slots, Int32(first(nodes)), Int32(length(nodes)), Int32(42), Int32(slots))
        end
        for index in 1:42*trial_count
            P.Metal.thread[] = index
            P._metal_patch_flux_gather_kernel!(c, c_sums, tables.row_offsets, tables.row_slots, tables.device_elements, dp0,
                Int32(first_position), Int32(trial_count), Int32(42), Int32(slots))
        end
    end
    expected_a, expected_c = zero(a), zero(c)
    for trial in 1:60, test in 1:60, row in 1:3
        v = view(values, :, test, trial)
        expected_c[triangles[test][row], dp0[trial]] += complex(v[18+row], v[21+row])
        for column in 1:3
            expected_a[triangles[test][row], triangles[trial][column]] += complex(v[row+3*(column-1)], v[9+row+3*(column-1)])
        end
    end
    @test a ≈ expected_a
    @test c ≈ expected_c
end

end
