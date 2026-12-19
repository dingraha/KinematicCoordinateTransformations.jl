using LinearAlgebra: norm, normalize, cross, det, I
using StaticArrays: SVector
using ForwardDiff: ForwardDiff

Test.@testset "Steady arbitrary-axis rotation" begin
    x = SVector(0.2, -0.7, 1.1)
    v = SVector(-0.4, 0.3, 0.2)
    a = SVector(0.1, 0.6, -0.2)
    j = SVector(0.8, -0.5, 0.4)
    inputs = (x, v, a, j)
    axes = (SVector(1., 0., 0.), SVector(0., 1., 0.),
            SVector(0., 0., 1.), SVector(-1., 0., 0.),
            SVector(1., 2., 3.), SVector(1., 1e-12, 0.))

    Test.@testset "Axis validation and copying" begin
        for axis in ([0, 0, 0], [1, 2], [1, 2, 3, 4], [Inf, 0, 0],
                     [NaN, 1, 0], [1+im, 0, 0])
            Test.@test_throws ArgumentError SteadyRotAxisTransformation(0., 1., 0., axis)
        end
        source = [1., 2., 3.]
        trans = SteadyRotAxisTransformation(0., 1., 0., source)
        source .= 0
        Test.@test trans.axis ≈ normalize(SVector(1., 2., 3.))
        for scale in (1e-300, 1e300)
            Test.@test SteadyRotAxisTransformation(0., 1., 0., scale*SVector(1., 2., 3.)).axis ≈ trans.axis
        end
        Test.@test SteadyRotAxisTransformation(0, 1, 0, [1, 2, 3]).axis ≈ trans.axis
        single = SteadyRotAxisTransformation(0f0, 1f0, 0f0, Float32[1, 2, 3])
        Test.@test eltype(single(0.2f0, Float32[1, 2, 3])) == Float32
    end

    Test.@testset "Cartesian agreement and independent composition" begin
        for (index, axis) in enumerate(axes), omega in (-7.3, 0., 4.2), t in (-0.1, 0.4, 1.2)
            trans = SteadyRotAxisTransformation(0.4, omega, 0.31, axis)
            out = Test.@inferred trans(t, inputs...)
            n = normalize(axis)
            # A proper orthogonal basis with first column along the requested axis.
            helper = SVector(ntuple(i -> i == argmin(abs.(n)) ? 1. : 0., 3))
            b = normalize(cross(n, helper))
            Q = hcat(n, b, cross(n, b))
            reference = compose(t, ConstantLinearMap(Q),
                SteadyRotXTransformation(0.4, omega, 0.31), ConstantLinearMap(transpose(Q)))
            for (actual, expected) in zip(out, reference(t, inputs...))
                Test.@test actual ≈ expected atol=1e-11
            end
            if index <= 3
                cartesian = (SteadyRotXTransformation, SteadyRotYTransformation,
                             SteadyRotZTransformation)[index](0.4, omega, 0.31)
                for (actual, expected) in zip(out, cartesian(t, inputs...))
                    Test.@test actual ≈ expected atol=1e-11
                end
            end
            R = ConstantAffineMap(t, trans).x_Mx
            Test.@test transpose(R)*R ≈ I atol=1e-12
            Test.@test det(R) ≈ 1
            Test.@test trans(t, n) ≈ n atol=1e-12
            Test.@test norm(out[1]) ≈ norm(x)
            reversed = SteadyRotAxisTransformation(0.4, -omega, -0.31, -axis)
            Test.@test reversed(t, x) ≈ out[1]

            for count in 1:4, linear_only in (false, true)
                args = inputs[1:count]
                expected = count == 1 ? (out[1],) : out[1:count]
                actual = trans(t, args..., linear_only)
                values = count == 1 ? (actual,) : actual
                for (value, target) in zip(values, expected)
                    Test.@test value ≈ target
                end
                buffers = ntuple(_ -> zeros(3), count)
                transform!(buffers..., trans, t, args..., linear_only)
                for (buffer, target) in zip(buffers, expected)
                    Test.@test buffer ≈ target
                end
            end

            translation = ConstantVelocityTransformation(0.4, SVector(2., 3., 4.), SVector(0.1, -0.2, 0.3))
            combined = compose(t, translation, trans)
            sequential = translation(t, out...)
            for (actual, expected) in zip(combined(t, inputs...), sequential)
                Test.@test actual ≈ expected atol=1e-11
            end
            for (actual, expected) in zip(combined(t, inputs..., true), out)
                Test.@test actual ≈ expected atol=1e-11
            end
        end
    end

    Test.@testset "Identity and zero-speed fixed rotation" begin
        for axis in axes
            trans = SteadyRotAxisTransformation(0.4, 0., 0., axis)
            for (actual, expected) in zip(trans(1.2, inputs...), inputs)
                Test.@test actual ≈ expected
            end
            fixed = SteadyRotAxisTransformation(0.4, 0., 0.31, axis)
            R = ConstantAffineMap(1.2, fixed).x_Mx
            for (actual, input) in zip(fixed(1.2, inputs...), inputs)
                Test.@test actual ≈ R*input
            end
        end
    end

    Test.@testset "Time derivatives of a moving input" begin
        trans = SteadyRotAxisTransformation(0.4, -7.3, 0.31, [1., 2., 3.])
        position(t) = x + t*v + t^2/2*a + t^3/6*j
        velocity(t) = v + t*a + t^2/2*j
        acceleration(t) = a + t*j
        state(t) = trans(t, position(t), velocity(t), acceleration(t), j)
        for t in (-0.1, 0.4, 1.2), order in 1:3
            derivative = ForwardDiff.jacobian(ts -> state(only(ts))[order], [t])[:, 1]
            Test.@test derivative ≈ state(t)[order+1] atol=1e-11
        end
        # Axis and rate differentiation must not discard dual-number components.
        axis_jac = ForwardDiff.jacobian(n -> SteadyRotAxisTransformation(0.4, -7.3, 0.31, n)(0.7, x), [1., 2., 3.])
        Test.@test all(isfinite, axis_jac)
        Test.@test norm(axis_jac) > 0
        rate_jac = ForwardDiff.jacobian(w -> SteadyRotAxisTransformation(0.4, only(w), 0.31, [1., 2., 3.])(0.7, x), [-7.3])[:, 1]
        Test.@test rate_jac ≈ 0.3*cross(trans.axis, trans(0.7, x))
    end
end
