# The GPU runs command buffers from all tasks side by side and knows nothing of their order in a
# sweep, so a BEM assembly for a later frequency can slow the field passes of the current one
# several times over. Short stages the sweep waits for run in `metal_urgent`; the assembly calls
# `metal_give_way` between chunks and resumes when none is left.
const METAL_URGENT_LOCK = Threads.Condition()
const METAL_URGENT_COUNT = Ref(0)

"""
    metal_urgent(f, args...; kwargs...)

Run `f(args...; kwargs...)`, which launches GPU work and waits for it, ahead of assemblies that `metal_give_way`.
`f` must not wait for such an assembly.
"""
function metal_urgent(f, args...; kwargs...)
    @lock METAL_URGENT_LOCK METAL_URGENT_COUNT[] += 1
    try
        return f(args...; kwargs...)
    finally
        @lock METAL_URGENT_LOCK begin
            METAL_URGENT_COUNT[] -= 1
            METAL_URGENT_COUNT[] == 0 && notify(METAL_URGENT_LOCK)
        end
    end
end

"""Finish this task's queued GPU work, then wait until no `metal_urgent` stage runs."""
function metal_give_way()
    Metal.synchronize()
    @lock METAL_URGENT_LOCK while METAL_URGENT_COUNT[] > 0
        wait(METAL_URGENT_LOCK)
    end
    return nothing
end
