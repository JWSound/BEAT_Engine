# Included by runtests.jl; needs only BeatEngineCore.
@testset "host matrix pool" begin
    Core = BeatEngineCore
    Core.empty_host_matrix_pool!()
    a = Core.take_host_matrix(ComplexF32, 4, 3)
    @test a isa Matrix{ComplexF32} && size(a) == (4, 3)
    Core.give_host_matrix!(a)
    Core.give_host_matrix!(a)                                   # handing back twice keeps one
    @test Core.take_host_matrix(ComplexF64, 4, 3) !== a         # another type or shape never matches
    @test Core.take_host_matrix(ComplexF32, 3, 4) !== a
    @test Core.take_host_matrix(ComplexF32, 4, 3) === a
    @test Core.take_host_matrix(ComplexF32, 4, 3) !== a
    foreach(_ -> Core.give_host_matrix!(zeros(ComplexF32, 4, 3)), 1:10)
    @test length(Core._HOST_MATRIX_POOL[(ComplexF32, 4, 3)]) == Core.HOST_MATRIX_POOL_LIMIT
    Core.give_host_matrix!(a)
    Core.empty_host_matrix_pool!()
    @test Core.take_host_matrix(ComplexF32, 4, 3) !== a
end
