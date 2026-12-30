# julia --project=src/beat_engine/julia_cuda src/beat_engine/julia_local/tests/compiled_cuda_worker_tests.jl
using Test, JSON
import BeatEngineCompiledCudaBundle as Bundle
import CUDA, CUDSS

@testset "CUDA compiled worker starts with fresh state" begin
    @test Bundle.BeatEngineCore.BEAT_ACCELERATOR_HINT == "cuda"
    @test Bundle.BeatEngineCore.CUDA_MODULE === CUDA
    @test Bundle.BeatEngineCoupled.CUDSS_MODULE === CUDSS
    @test Bundle.COMPILED_WORKER_LOAD[] === nothing
    @test isempty(Bundle.RUN_MESH_PROVENANCE[])
    @test Bundle.BeatEngineContract.BeatEngineProvenance.IDENTITY[] === nothing
    @test Bundle.BeatEngineContract.BeatEngineProvenance.RUNTIME[] === nothing

    project = dirname(Base.active_project())
    script = joinpath(@__DIR__, "..", "coupled_solver.jl")
    command = addenv(`$(Base.julia_cmd()) --startup-file=no --project=$project $script --worker`,
        "BLAB_BEAT_ENGINE_GPU_BACKEND" => "cuda", "BLAB_BEAT_ENGINE_BUNDLE" => "1")
    ready = JSON.parse(first(split(read(pipeline(command; stdin=devnull), String), '\n')))
    @test ready["type"] == "ready"
    @test ready["compiled_worker"]["loaded_bundle"] == "BeatEngineCompiledCudaBundle"
    @test ready["compiled_worker"]["fallback_reason"] === nothing
end

@testset "CUDA compiled signatures resolve without a device" begin
    host = Bundle.cuda_coupled_signatures()
    launches = Bundle.cuda_launch_signatures()
    @test length(host) == 14
    @test length(launches) == 7
    for signature in (host..., launches...)
        @test isconcretetype(signature)
        @test which(signature) isa Method
    end
    # The two most expensive keyword calls must agree on the cache layout.
    build = only(filter(t -> t.parameters[1] === typeof(Core.kwcall) &&
        t.parameters[3] === typeof(Bundle.BeatEngineCoupled.build_coupled_system), host))
    radiation = only(filter(t -> t.parameters[1] === typeof(Core.kwcall) &&
        t.parameters[3] === typeof(Bundle.BeatEngineInterfaceRadiation.interface_radiation_traces), host))
    system = radiation.parameters[4]
    @test fieldtype(system, :cache) === fieldtype(build.parameters[2], :cache)
    @test fieldtype(fieldtype(system, :condensation), :solver) === CUDSS.CudssSolver{ComplexF32,Int32}
    @test fieldtype(system, :interface_radiation_replay) !== Nothing
end
