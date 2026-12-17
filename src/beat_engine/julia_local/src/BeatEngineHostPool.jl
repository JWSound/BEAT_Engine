# Large host matrices reused between the frequencies of a sweep.
#
# A coupled frequency fills about 450 MB of host matrices. Left to the garbage collector they set
# off several collections per frequency, and each one stops every thread of the sweep, waiting first
# for the longest native call in progress. `take_host_matrix` returns a matrix with undefined
# contents; `give_host_matrix!` hands it back once nothing reads it. A matrix that is never handed
# back is collected as usual.
const _HOST_MATRIX_POOL = Dict{Tuple{DataType,Int,Int},Vector{Matrix}}()
const _HOST_MATRIX_LOCK = ReentrantLock()
# Frequencies in flight: one solving and, at the default lane depth, two built ahead.
const HOST_MATRIX_POOL_LIMIT = 4

function take_host_matrix(::Type{T}, rows::Integer, columns::Integer) where {T}
    lock(_HOST_MATRIX_LOCK) do
        held = get(_HOST_MATRIX_POOL, (T, Int(rows), Int(columns)), nothing)
        (held === nothing || isempty(held)) ? Matrix{T}(undef, rows, columns) : pop!(held)::Matrix{T}
    end
end

function give_host_matrix!(matrix::Matrix{T}) where {T}
    lock(_HOST_MATRIX_LOCK) do
        held = get!(() -> Matrix[], _HOST_MATRIX_POOL, (T, size(matrix)...))
        any(other -> other === matrix, held) || length(held) >= HOST_MATRIX_POOL_LIMIT || push!(held, matrix)
    end
    return nothing
end

empty_host_matrix_pool!() = (lock(() -> empty!(_HOST_MATRIX_POOL), _HOST_MATRIX_LOCK); nothing)
