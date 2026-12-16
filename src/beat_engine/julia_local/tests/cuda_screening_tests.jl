# Also run standalone with julia --project=../julia_cuda tests/cuda_screening_tests.jl
using Test, LinearAlgebra, StaticArrays, SparseArrays
isdefined(@__MODULE__, :BeatEngineCore) || include(joinpath(@__DIR__, "..", "src", "BeatEngineCore.jl"))
using .BeatEngineCore
isdefined(@__MODULE__, :BeatEngineCoupled) || include(joinpath(@__DIR__, "..", "src", "BeatEngineCoupled.jl"))
using .BeatEngineCoupled

@testset "CUDA exterior response, sparse motion and worker lifetime" begin
    fixtures = joinpath(@__DIR__, "fixtures")
    fem = load_gmsh41_volume(joinpath(fixtures, "femvolume.msh"), 0.001)
    bem = load_gmsh22_with_tags(joinpath(fixtures, "exterior_conforming.msh"), 0.001)
    mapping = build_conforming_interface_map(fem, bem, physical_tag(fem, 2, "Interface"), 2)
    tag = physical_tag(fem, 2, "Radiator")
    driver = ElectrodynamicTransducer{Float64}(
        "test", [tag], Float64[1], Int[], Float64[], SVector(0.0,0.0,1.0),
        2.0, 1, 6.0, 0.0005, 7.0, 0.015, 0.0005, 1.0)
    drives = [(kind=:normal_velocity, fem_boundary_tags=[tag], amplitude=ComplexF64(.2,.3)),
              (kind=:voltage, transducer_index=1, amplitude=ComplexF64(.9,-.5))]
    moving = unique(findnz(assemble_transducer_operators(fem, bem, [driver]).fem_surface)[1])
    mouth = sort(mapping.fem_vertex_indices)
    full = sort(union(mouth, moving))
    prepare(vertices) = prepare_coupled_cache(fem, bem, mapping; bem_backend=:cuda,
        quadrature_order=1, singular_order=1, retained_fem_vertices=vertices,
        bulk_loss_factor_by_vertex=fill(0.01, length(fem.vertices)))
    regular = prepare(full)
    reduced = prepare(mouth)
    capacity = length(bem.vertices) * length(mouth) * sizeof(ComplexF64)
    store = BeatEngineCoupled.CudaExteriorCache(capacity)
    key = BeatEngineCoupled.exterior_digest(bem, regular.interface_operators)
    exterior = (cache=store, key=key)
    transducer_ops = assemble_transducer_operators(fem, bem, [driver])
    layout = BeatEngineCoupled.screening_layout(reduced, transducer_ops)
    fast = merge(reduced, (screening_layout=layout,))
    run(cache, reduction, hit; reconstruct_interior=true) = begin
        sys = build_coupled_system(fem, bem, mapping, 500.0, 343.0, 1.21;
            cache, bem_backend=:cuda, static_condensation=true, validation_diagnostics=false,
            quadrature_order=1, singular_order=1, transducers=[driver],
            exterior=reduction, condense_motion=cache !== regular)
        try
            @test sys.exterior_hit == hit
            solve_coupled_excitations(sys, drives; reconstruct_interior)
        finally
            release_coupled_system!(sys)
        end
    end
    try
        for sign in (POSITIVE_TIME_PHASOR, NEGATIVE_TIME_PHASOR)
            with_phasor_convention(sign) do
                expected = run(regular, nothing, false)
                interior = setdiff(eachindex(fem.vertices), mouth)
                for results in (run(regular, exterior, false), run(reduced, exterior, true), run(fast, exterior, true))
                    @test length(store.entries) == 1
                    @test store.bytes == capacity
                    for (reference, candidate) in zip(expected, results)
                        for name in (:fem_pressure, :bem_pressure, :bem_neumann, :interface_flux, :diaphragm_velocity, :voice_coil_current)
                            @test isapprox(getproperty(candidate,name), getproperty(reference,name);
                                rtol=1e-7, atol=1e-10)
                        end
                        @test candidate.pressure_continuity_error < 1e-9
                    end
                end
                skipped = run(fast, exterior, true; reconstruct_interior=false)
                for (reference, candidate) in zip(expected, skipped)
                    @test all(isnan, candidate.fem_pressure[interior])
                    @test isapprox(candidate.fem_pressure[mouth], reference.fem_pressure[mouth]; rtol=1e-7)
                    @test isapprox(candidate.bem_pressure, reference.bem_pressure; rtol=1e-7)
                    @test candidate.pressure_continuity_error < 1e-9
                end
            end
        end
    finally
        BeatEngineCoupled.clear_exterior!(store)
        release_coupled_cache!(regular)
        release_coupled_cache!(reduced)
    end
    @test isempty(store.entries) && store.bytes == 0
end
