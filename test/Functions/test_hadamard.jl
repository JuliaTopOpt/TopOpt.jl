# Test file for hadamard functions
using Test
using LinearAlgebra
using TopOpt

# Import the hadamard functions from Functions
# hadamard! is exported from TopOpt, but hadamard2! and hadamard3! are internal
import TopOpt: hadamard!
using TopOpt.Functions: hadamard2!, hadamard3!

@testset "hadamard3! tests" begin
    @testset "Basic functionality" begin
        # Test 2x2 matrix (power of 2)
        V = zeros(2, 2)
        hadamard3!(V)
        @test V == [1 1; 1 -1]

        # Test 4x4 matrix
        V = zeros(4, 4)
        hadamard3!(V)
        @test V == [1 1 1 1; 1 -1 1 -1; 1 1 -1 -1; 1 -1 -1 1]
    end

    @testset "Rejects non-power-of-two and rectangular matrices" begin
        for n in (3, 5, 6)
            @test_throws ArgumentError hadamard3!(zeros(n, n))
        end
        @test_throws ArgumentError hadamard3!(zeros(6, 4))
        @test_throws ArgumentError hadamard3!(zeros(4, 2))
        @test_throws ArgumentError hadamard3!(zeros(1, 4))
        @test_throws ArgumentError hadamard3!(zeros(4, 1))
    end

    @testset "Edge cases" begin
        V = zeros(1, 1)
        hadamard3!(V)
        @test V ≈ [1.0]
    end
end

@testset "hadamard2! tests" begin
    @testset "Basic functionality" begin
        # Test 2x2 matrix
        V = zeros(2, 2)
        hadamard2!(V)
        @test V == [1 1; 1 -1]

        # Test 4x4 matrix
        V = zeros(4, 4)
        hadamard2!(V)
        expected = [
            1 1 1 1
            1 -1 1 -1
            1 1 -1 -1
            1 -1 -1 1
        ]
        @test V == expected
    end

    @testset "Rejects non-power-of-two and rectangular matrices" begin
        for n in (3, 5, 6)
            @test_throws ArgumentError hadamard2!(zeros(n, n))
        end
        @test_throws ArgumentError hadamard2!(zeros(6, 4))
        @test_throws ArgumentError hadamard2!(zeros(8, 4))
        @test_throws ArgumentError hadamard2!(zeros(1, 4))
        @test_throws ArgumentError hadamard2!(zeros(4, 1))
    end

    @testset "Edge cases" begin
        V = zeros(1, 1)
        hadamard2!(V)
        @test V ≈ [1.0]
    end
end

@testset "Comparison between hadamard! variants" begin
    @testset "Square power-of-2 matrices" begin
        for n in (1, 2, 4, 8)
            V1 = zeros(n, n)
            V2 = zeros(n, n)
            V3 = zeros(n, n)
            hadamard!(V1)
            hadamard2!(V2)
            hadamard3!(V3)

            @test all(x -> x == 1 || x == -1, V1)
            @test all(x -> x == 1 || x == -1, V2)
            @test all(x -> x == 1 || x == -1, V3)
        end
    end

    @testset "In-place modification" begin
        V1 = zeros(4, 4)
        V2 = copy(V1)
        result = hadamard3!(V1)
        @test result === V1
        @test V1 != V2
    end
end

@testset "Hadamard matrix properties" begin
    @testset "Orthogonality (for square matrices)" begin
        for n in (1, 2, 4, 8)
            V = zeros(n, n)
            hadamard3!(V)
            @test isapprox(V * V', n * I, atol=1e-10)
        end
    end

    @testset "Determinant (for power-of-2)" begin
        for n in (1, 2, 4, 8)
            V = zeros(n, n)
            hadamard3!(V)
            @test abs(det(V)) ≈ n^(n / 2)
        end
    end
end
