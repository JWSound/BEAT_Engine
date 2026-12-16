module CudaScreeningWorkerTests
using Test
include(joinpath(@__DIR__, "..", "BeatEngineCompiledDriver.jl"))
const ENGINE_DIR = normpath(joinpath(@__DIR__, ".."))
include(joinpath(ENGINE_DIR, "..", "julia_engine", "CompiledCoupledWorkload.jl"))

@testset "CUDA screening survives successive batches until full cleanup" begin
    request = coupled_workload_request(; bem_backend="cuda")
    filter!(o -> o["quantity"] == "exterior_pressure", request["outputs"])
    options = request["solver_options"]
    options["cuda_screening"] = "sparse"
    options["cuda_continue"] = true
    options["worker_cleanup"] = Dict("policy"=>"cuda_reuse", "max_requests"=>3, "min_free_fraction"=>0.001)
    command = Dict("protocol_version"=>1, "operation"=>"solve", "result_schema_version"=>2,
                   "request_inline"=>request)
    events = mktempdir() do dir
        input, output = joinpath(dir, "requests"), joinpath(dir, "events")
        open(input, "w") do io
            for frequency in (500, 600, 500, 500)
                request["frequencies_hz"] = [frequency]
                println(io, JSON.json(command))
            end
        end
        redirect_stdio(run_worker; stdin=input, stdout=output)
        JSON.parse.(readlines(output))
    end
    for event in events
        event["type"] == "failed" && error(event["error"])
    end
    diagnostics = [e["result"]["diagnostics"] for e in events if e["type"] == "result"]
    @test [d["cuda_continuation"] for d in diagnostics] == [false, true, true, false]
    @test [d["exterior_cache_hit"] for d in diagnostics] == [false, false, true, false]
    @test [e["worker_cleanup"]["reason"] for e in events if e["type"] == "completed"] ==
        ["reuse", "reuse", "interval", "reuse"]
end
end
