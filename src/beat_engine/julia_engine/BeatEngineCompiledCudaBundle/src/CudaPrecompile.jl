# Float32 CUDA/cuDSS path with static condensation and cached BEM assembly.
# These are concrete types from the worker call sites. Constructing the types
# requires neither device memory nor a live solver. NamedTuple order matters.
_cuda_record(fields::NamedTuple) = NamedTuple{keys(fields),Tuple{values(fields)...}}

function cuda_coupled_signatures()
    core = BeatEngineCore
    coupled = BeatEngineCoupled
    cu = CUDA.CUDACore
    complex1 = cu.CuArray{ComplexF32,1,cu.DeviceMemory}
    complex2 = cu.CuArray{ComplexF32,2,cu.DeviceMemory}
    index1 = cu.CuArray{Int32,1,cu.DeviceMemory}
    sparse = SparseMatrixCSC{Float32,Int}
    scatter = core.CudaSparseScatterCache{index1, index1, cu.CuArray{Float32,1,cu.DeviceMemory}}
    factor = LinearAlgebra.LU{ComplexF32, complex2, index1}
    points = Vector{SVector{3,Float32}}
    operators = _cuda_record((;
        fem_surface=sparse,
        fem_force=sparse,
        bem_surface=sparse,
        bem_force=sparse,
        bem_normal_velocity=sparse,
    ))
    blocks = _cuda_record((;
        stiffness=scatter,
        mass=scatter,
        bulk_loss_mass=scatter,
        wall_impedance=Vector{scatter},
        thermoviscous=Vector{Any},
        fem_load=scatter,
        fem_trace=scatter,
        bem_trace=scatter,
        condensed_fem_load=scatter,
        condensed_fem_trace=scatter,
    ))
    cache_times = _cuda_record((;
        fem_matrix_cache_s=Float64,
        interface_operator_cache_s=Float64,
        bem_space_cache_s=Float64,
        bem_singular_cache_s=Float64,
        bem_cpu_assembly_cache_s=Float64,
        bem_device_regular_cache_s=Float64,
        bem_device_singular_cache_s=Float64,
        bem_device_image_cache_s=Float64,
        bem_identity_cache_s=Float64,
        device_block_cache_s=Float64,
        field_cache_s=Float64,
    ))
    cache = _cuda_record((;
        bem_backend=Symbol,
        symmetry_mode=Symbol,
        retained_fem_vertices=Vector{Int},
        stiffness=sparse,
        mass=sparse,
        bulk_loss_mass=sparse,
        bulk_loss_factor_by_vertex=Vector{Float32},
        fem_regions=Nothing,
        region_operator=Nothing,
        wall_impedance_operators=Vector{@NamedTuple{matrix::sparse, thickness_m::Float32,
                                                    flow_resistivity_pa_s_per_m2::Float32}},
        thermoviscous_operator=Nothing,
        interface_operators=coupled.InterfaceOperators{Float32},
        p1=core.P1Space,
        dp0=core.DP0Space,
        rule=core.TriangleRule{Float32},
        cpu_assembly_cache=Nothing,
        device_cache=core.CudaRegularAssemblyCache{Float32},
        device_singular_cache=core.CudaSingularCorrectionCache{Float32},
        device_image_singular_cache=core.CudaImageSingularCorrectionCache{Float32},
        singular_cache=core.SingularCorrectionCache{Float32},
        identity_p1_p1=Matrix{Float32},
        identity_p1_dp0=Matrix{Float32},
        device_identity_cache=core.CudaBurtonMillerIdentityCache{complex2, complex2},
        device_bem_flux=Nothing,
        device_bem_flux_sparse=NamedTuple{(:colptr, :rowval, :nzval, :ncols), Tuple{index1, index1, complex1, Int}},
        device_sparse_blocks=blocks,
        field_cache=core.CudaFieldEvaluationCache{Float32},
        cuda_fem_analysis=Base.RefValue{Any},
        timings=cache_times,
    ))
    options = _cuda_record((;
        quadrature_order=Int,
        singular_order=Int,
        cache=cache,
        validation_diagnostics=Bool,
        retain_interface_radiation=Bool,
        bem_backend=Symbol,
        symmetry_mode=Symbol,
        static_condensation=Bool,
        transducer_condensation=Bool,
        coupled_bem_assembly=Symbol,
        coupled_bem_image_fusion=Bool,
        coupled_bem_max_registers=Int,
        bulk_loss_factor_by_vertex=Vector{Float32},
        wall_impedances=Vector{NamedTuple},
        thermoviscous_walls=Vector{NamedTuple},
        transducers=Vector{coupled.ElectrodynamicTransducer{Float32}},
        transducer_operators=operators,
        prescribed_bem_normal_velocity=sparse,
        fem_regions=Nothing,
    ))
    schur_times = _cuda_record((;
        analysis_s=Float64,
        factorization_s=Float64,
        schur_extraction_s=Float64,
    ))
    condensation = _cuda_record((;
        backend=Symbol,
        solver=CUDSS.CudssSolver{ComplexF32, Int32},
        device_system=CUDA.cuSPARSE.CuSparseMatrixCSR{ComplexF32, Int32},
        device_schur=complex2,
        schur_descriptor=CUDSS.CudssMatrix{ComplexF32, Int32},
        permutation=Vector{Int},
        interior_count=Int,
        retained_count=Int,
        timings=schur_times,
        analysis_reused=Bool,
        borrowed=Base.RefValue{Bool},
    ))
    times = _cuda_record((;
        fem_system_s=Float64,
        bem_operator_s=Float64,
        bem_matrix_s=Float64,
        fem_condensation_s=Float64,
        block_assembly_s=Float64,
        coupled_factorization_s=Float64,
        replay_factorization_s=Float64,
    ))
    solution = _cuda_record((;
        fem_pressure=Vector{ComplexF32},
        bem_pressure=Vector{ComplexF32},
        interface_flux=Vector{ComplexF32},
        bem_neumann=Vector{ComplexF32},
        diaphragm_velocity=Vector{ComplexF32},
        voice_coil_current=Vector{ComplexF32},
        fem_rhs_condensation_s=Nothing,
        fem_reconstruction_s=Nothing,
        relative_residual=Nothing,
        pressure_continuity_error=Float32,
        flux_conservation_error=Float32,
        all_bem_replay_error=Nothing,
        interface_map=coupled.ConformingInterfaceMap,
        interface_operators=coupled.InterfaceOperators{Float32},
    ))
    replay = _cuda_record((; backend=Symbol, factorization=factor, interface_block=complex2))
    system_type(replay_type) = _cuda_record((;
        fem_mesh=coupled.VolumeMesh{Float32},
        bem_mesh=core.BoundaryMesh{Float32},
        interface_map=coupled.ConformingInterfaceMap,
        interface_operators=coupled.InterfaceOperators{Float32},
        transducers=Vector{coupled.ElectrodynamicTransducer{Float32}},
        transducer_operators=operators,
        density=Float32,
        bulk_loss_factor=Float32,
        bulk_loss_factor_by_vertex=Vector{Float32},
        wall_admittances=Vector{ComplexF32},
        omega=Float32,
        wavenumber=Float32,
        field_cache=core.CudaFieldEvaluationCache{Float32},
        coupled=Nothing,
        factorization=factor,
        formulation=Symbol,
        condensation=condensation,
        condensation_timings=schur_times,
        transducer_condensation=Bool,
        fem_range=UnitRange{Int},
        gamma_range=UnitRange{Int},
        retained_fem_vertices=Vector{Int},
        bem_range=UnitRange{Int},
        flux_range=UnitRange{Int},
        mechanical_range=UnitRange{Int},
        electrical_range=UnitRange{Int},
        bem_lhs=Nothing,
        bem_factorization=Nothing,
        bem_rhs_operator=Nothing,
        interface_radiation_replay=replay_type,
        prescribed_bem_rhs=Matrix{ComplexF32},
        prescribed_bem_neumann=SparseArrays.SparseMatrixCSC{ComplexF32, Int},
        bem_backend=Symbol,
        coupled_bem_assembly=Symbol,
        coupled_bem_image_fusion=Bool,
        coupled_bem_max_registers=Int,
        linear_backend=Symbol,
        symmetry_mode=Symbol,
        cache=cache,
        owns_cache=Bool,
        validation_diagnostics=Bool,
        scalar_type=DataType,
        full_system_order=Int,
        solved_system_order=Int,
        timings=times,
    ))
    signatures = Type[
        Tuple{typeof(Core.kwcall), options, typeof(coupled.build_coupled_system),
              coupled.VolumeMesh{Float32}, core.BoundaryMesh{Float32},
              coupled.ConformingInterfaceMap, Float32, Float32, Float32},
        Tuple{typeof(coupled._build_interface_radiation_replay), complex2, complex2, Symbol},
        Tuple{typeof(\), factor, complex2},
        Tuple{typeof(core.load_gmsh22_with_tags), String, Float32},
        Tuple{typeof(Core.kwcall), @NamedTuple{cpu_kernel::Symbol, metal_field_points::Nothing},
              typeof(exterior_output_fields!), Dict{String,Any}, String, Dict{String,points},
              core.BoundaryMesh{Float32}, Vector{ComplexF32}, Vector{ComplexF32}, Float32,
              core.CudaFieldEvaluationCache{Float32}, Symbol,
              @NamedTuple{points::points, ranges::Dict{String,UnitRange{Int}}}, Nothing},
        Tuple{typeof(Core.kwcall), @NamedTuple{include_other::Bool},
              typeof(BeatEngineInterfaceRadiation.interface_radiation_traces),
              system_type(replay), solution, Vector{UnitRange{Int}}},
    ]
    for system in (system_type(replay), system_type(Nothing))
        push!(signatures,
            Tuple{typeof(coupled.solve_coupled_excitations), system, Vector{NamedTuple}},
            Tuple{typeof(coupled.release_coupled_system!), system},
            Tuple{typeof(BeatEngineCoupledCondensed.interface_mass_diagnostics), system},
            Tuple{typeof(BeatEngineCoupledCondensed.dense_solver_diagnostics), system},
        )
    end
    return signatures
end

# Cache specialization of CUDA.jl's host launch wrappers. Never call a kernel
# during package generation. CUDA selects the device architecture at runtime.
function cuda_launch_signatures()
    core = BeatEngineCore
    cu = CUDA.CUDACore
    real1 = cu.CuArray{Float32,1,cu.DeviceMemory}
    real2 = cu.CuArray{Float32,2,cu.DeviceMemory}
    real3 = cu.CuArray{Float32,3,cu.DeviceMemory}
    complex1 = cu.CuArray{ComplexF32,1,cu.DeviceMemory}
    complex2 = cu.CuArray{ComplexF32,2,cu.DeviceMemory}
    index1 = cu.CuArray{Int32,1,cu.DeviceMemory}
    index2 = cu.CuArray{Int32,2,cu.DeviceMemory}
    axis = Base.Slice{Base.OneTo{Int}}
    plane = SubArray{Float32,2,real3,Tuple{Int,axis,axis},true}
    launch(f, args) = Tuple{typeof(cu.compile_and_launch), cu.LLVMBackend, typeof(f), args,
                            Val{true}, @NamedTuple{threads::Int, blocks::Int}, @NamedTuple{}}
    return Type[
        launch(core._cuda_combined_kernel!,
            Tuple{plane, plane, plane, plane, real2, real2, real1, index2, real2, index1, index1, real2,
                  real1, Float32, Int, Int, Int, Int, Int, Bool, Vararg{Float32, 6}}),
        launch(core._cuda_combined_fused_kernel!,
            Tuple{plane, plane, plane, plane, real2, real2, real1, index2, real2, index1, index1, real2,
                  real1, Float32, Int, Int, Int, Int, Int, Bool, NTuple{3,NTuple{6,Float32}}}),
        launch(core._cuda_combined_correction_kernel!,
            Tuple{plane, plane, plane, plane, index2, index2, index1, complex2, complex2, complex2,
                  complex2, Float32, Int, Int}),
        launch(core._cuda_image_singular_delta_blocks_kernel!,
            Tuple{complex2, complex2, complex2, complex2, index1, index1, index1, real1, real1, index1,
                  real2, real2, real1, real2, real1, real2, real2, real2, real2, real2, Float32, Int,
                  Int, Int}),
        launch(core._cuda_duffy_blocks_kernel!,
            Tuple{complex2, complex2, complex2, complex2, index1, index1, index1, real1, real1, index1,
                  real2, real2, real1, real2, real2, real2, Float32, Int, Int}),
        launch(core._cuda_field_eval_kernel!,
            Tuple{real1, real1, real2, real2, real2, real1, real1, real1, real1, Float32, Int, Int}),
        launch(core._cuda_weighted_field_sources_kernel!,
            Tuple{real1, real1, real1, real1, complex1, complex1, real1, index2, index1, real2, Int}),
    ]
end

function precompile_cuda_signatures()
    for inventory in (cuda_coupled_signatures, cuda_launch_signatures)
        # Keep the host workload usable if a dependency changes an internal type.
        try
            for (index, signature) in enumerate(inventory())
                precompile(signature) || @warn "CUDA signature unavailable" inventory index
            end
        catch exception
            @warn "CUDA precompile inventory failed" inventory exception=(exception, catch_backtrace())
        end
    end
end
