"""CUDA compiled-system worker. Cache host code without requiring a device at build time."""
module BeatEngineCompiledCudaBundle

using PrecompileTools: @compile_workload
import CUDA, CUDSS

const BEAT_ENGINE_BACKEND = "cuda"
const ENGINE_DIR = let root = normpath(joinpath(@__DIR__, "..", "..", ".."))
    local_dir = joinpath(root, "julia_local")
    isfile(joinpath(local_dir, "BeatEngineCompiledDriver.jl")) ? local_dir : joinpath(root, "julia")
end

include(joinpath(ENGINE_DIR, "BeatEngineCompiledDriver.jl"))
include(joinpath(@__DIR__, "..", "..", "CompiledCoupledWorkload.jl"))

include("CudaPrecompile.jl")

function __init__()
    provenance = BeatEngineContract.BeatEngineProvenance
    provenance.IDENTITY[] = nothing
    provenance.RUNTIME[] = nothing
    RUN_MESH_PROVENANCE[] = Any[]
    COMPILED_WORKER_LOAD[] = nothing
end

@compile_workload begin
    # Exercise the JSON event path and CUDA's condensation choices using host
    # assembly. Device allocations and cuDSS handles must stay out of the image.
    for radiation in (false, true)
        try
            request = JSON.parse(JSON.json(coupled_workload_request(; tiny=true, radiation)))
            withenv(coupled_workload_environment(; mumps=false, defaults=:cuda)...) do
                run = solve_coupled_workload(request)
                @assert !run.outcome.cancelled && run.outcome.solved_count == 2
                @assert length(run.results) == 2
            end
        finally
            reset_compiled_workload_state!()
        end
    end
    precompile_cuda_signatures()
    precompile_worker_startup()
    precompile(run_worker, ())
end

end
