"""Numerical gradient check for conv2D im2col implementation."""
import numpy as np
import mynn as nn

# Set random seed for reproducibility
np.random.seed(42)


def numerical_gradient(layer, X, eps=1e-6):
    """Compute numerical gradient of layer.params w.r.t. output at position (0,0,0,0)."""
    grads = {}
    for key in layer.params:
        param = layer.params[key]
        grad = np.zeros_like(param)
        it = np.nditer(param, flags=['multi_index'])
        while not it.finished:
            idx = it.multi_index
            old_val = param.flat[it.iterindex]

            param.flat[it.iterindex] = old_val + eps
            out_plus = layer.forward(X.copy())[0, 0, 0, 0]

            param.flat[it.iterindex] = old_val - eps
            out_minus = layer.forward(X.copy())[0, 0, 0, 0]

            param.flat[it.iterindex] = old_val
            grad.flat[it.iterindex] = (out_plus - out_minus) / (2 * eps)
            it.iternext()
        grads[key] = grad
    return grads


def test_conv_forward():
    """Test conv2D forward against manual computation."""
    print("=" * 60)
    print("Test 1: conv2D forward correctness")
    print("=" * 60)

    X = np.arange(1, 26, dtype=np.float64).reshape(1, 1, 5, 5)
    W = np.ones((1, 1, 3, 3), dtype=np.float64)
    b = np.zeros((1, 1, 1, 1), dtype=np.float64)

    layer = nn.op.conv2D(in_channels=1, out_channels=1, kernel_size=3, stride=1, padding=0)
    layer.W = W.copy()
    layer.b = b.copy()
    layer.params = {'W': layer.W, 'b': layer.b}

    out = layer.forward(X)
    print(f"Input shape: {X.shape}")
    print(f"Output shape: {out.shape}")

    # Manual check: first output should be sum of first 3x3 block
    expected_00 = X[0, 0, 0:3, 0:3].sum()
    print(f"out[0,0,0,0] = {out[0, 0, 0, 0]:.6f}, expected = {expected_00:.6f}")
    assert abs(out[0, 0, 0, 0] - expected_00) < 1e-10, f"Mismatch! {out[0, 0, 0, 0]} != {expected_00}"

    # Check with padding
    layer_pad = nn.op.conv2D(in_channels=1, out_channels=1, kernel_size=3, stride=1, padding=1)
    layer_pad.W = W.copy()
    layer_pad.b = b.copy()
    layer_pad.params = {'W': layer_pad.W, 'b': layer_pad.b}

    out_pad = layer_pad.forward(X)
    print(f"With padding=1, output shape: {out_pad.shape}")
    assert out_pad.shape == (1, 1, 5, 5), f"Expected (1,1,5,5), got {out_pad.shape}"

    print("conv2D forward: PASSED\n")


def test_conv_backward():
    """Test conv2D backward via gradient check."""
    print("=" * 60)
    print("Test 2: conv2D backward gradient check")
    print("=" * 60)

    np.random.seed(123)
    X = np.random.randn(2, 3, 8, 8).astype(np.float64)

    layer = nn.op.conv2D(in_channels=3, out_channels=4, kernel_size=3, stride=1, padding=1)

    # Forward pass
    out = layer.forward(X)

    # Create random upstream gradient
    grad_out = np.random.randn(*out.shape).astype(np.float64) * 0.1

    # Analytical backward
    grad_input = layer.backward(grad_out)
    grad_W = layer.grads['W'].copy()
    grad_b = layer.grads['b'].copy()

    # Numerical gradient check for W (first few elements)
    print("Checking grad_W (first 5 elements):")
    eps = 1e-5
    W_flat = layer.W.ravel()
    grad_W_flat = grad_W.ravel()
    all_pass = True
    for i in range(min(5, W_flat.size)):
        old = W_flat[i]
        W_flat[i] = old + eps
        layer.params['W'] = layer.W
        out_plus = layer.forward(X.copy())
        loss_plus = np.sum(out_plus * grad_out)

        W_flat[i] = old - eps
        layer.params['W'] = layer.W
        out_minus = layer.forward(X.copy())
        loss_minus = np.sum(out_minus * grad_out)

        W_flat[i] = old
        layer.params['W'] = layer.W

        num_grad = (loss_plus - loss_minus) / (2 * eps)
        rel_err = abs(num_grad - grad_W_flat[i]) / max(abs(num_grad), abs(grad_W_flat[i]), 1e-8)
        status = "OK" if rel_err < 1e-4 else "FAIL"
        if rel_err >= 1e-4:
            all_pass = False
        print(f"  W[{i}]: analytical={grad_W_flat[i]:.8f}, numerical={num_grad:.8f}, rel_err={rel_err:.2e} [{status}]")

    # Check grad_b
    print("Checking grad_b:")
    b_flat = layer.b.ravel()
    grad_b_flat = grad_b.ravel()
    for i in range(min(3, b_flat.size)):
        old = b_flat[i]
        b_flat[i] = old + eps
        layer.params['b'] = layer.b
        out_plus = layer.forward(X.copy())
        loss_plus = np.sum(out_plus * grad_out)

        b_flat[i] = old - eps
        layer.params['b'] = layer.b
        out_minus = layer.forward(X.copy())
        loss_minus = np.sum(out_minus * grad_out)

        b_flat[i] = old
        layer.params['b'] = layer.b

        num_grad = (loss_plus - loss_minus) / (2 * eps)
        rel_err = abs(num_grad - grad_b_flat[i]) / max(abs(num_grad), abs(grad_b_flat[i]), 1e-8)
        status = "OK" if rel_err < 1e-4 else "FAIL"
        if rel_err >= 1e-4:
            all_pass = False
        print(f"  b[{i}]: analytical={grad_b_flat[i]:.8f}, numerical={num_grad:.8f}, rel_err={rel_err:.2e} [{status}]")

    # Check grad_input (first few spatial positions)
    print("Checking grad_input (first 3 spatial elements):")
    gi_flat = grad_input.ravel()
    X_flat = X.ravel()
    for i in range(min(3, gi_flat.size)):
        old = X_flat[i]
        X_flat[i] = old + eps
        out_plus = layer.forward(X.reshape(2, 3, 8, 8))
        loss_plus = np.sum(out_plus * grad_out)

        X_flat[i] = old - eps
        out_minus = layer.forward(X.reshape(2, 3, 8, 8))
        loss_minus = np.sum(out_minus * grad_out)

        X_flat[i] = old
        X = X.reshape(2, 3, 8, 8)

        num_grad = (loss_plus - loss_minus) / (2 * eps)
        rel_err = abs(num_grad - gi_flat[i]) / max(abs(num_grad), abs(gi_flat[i]), 1e-8)
        status = "OK" if rel_err < 1e-4 else "FAIL"
        if rel_err >= 1e-4:
            all_pass = False
        print(f"  X[{i}]: analytical={gi_flat[i]:.8f}, numerical={num_grad:.8f}, rel_err={rel_err:.2e} [{status}]")

    if all_pass:
        print("conv2D backward: ALL PASSED\n")
    else:
        print("conv2D backward: SOME CHECKS FAILED\n")


def test_stride():
    """Test conv2D with stride > 1."""
    print("=" * 60)
    print("Test 3: conv2D stride=2 gradient check")
    print("=" * 60)

    np.random.seed(456)
    X = np.random.randn(2, 2, 7, 7).astype(np.float64)

    layer = nn.op.conv2D(in_channels=2, out_channels=3, kernel_size=3, stride=2, padding=1)

    out = layer.forward(X)
    print(f"Input: {X.shape} -> Output: {out.shape}")
    assert out.shape == (2, 3, 4, 4), f"Expected (2,3,4,4), got {out.shape}"

    grad_out = np.random.randn(*out.shape).astype(np.float64) * 0.1
    layer.backward(grad_out)
    grad_W = layer.grads['W'].copy()

    eps = 1e-5
    all_pass = True
    W_flat = layer.W.ravel()
    grad_W_flat = grad_W.ravel()
    for i in range(min(5, W_flat.size)):
        old = W_flat[i]
        W_flat[i] = old + eps
        layer.params['W'] = layer.W
        out_plus = layer.forward(X.copy())
        loss_plus = np.sum(out_plus * grad_out)

        W_flat[i] = old - eps
        layer.params['W'] = layer.W
        out_minus = layer.forward(X.copy())
        loss_minus = np.sum(out_minus * grad_out)

        W_flat[i] = old
        layer.params['W'] = layer.W

        num_grad = (loss_plus - loss_minus) / (2 * eps)
        rel_err = abs(num_grad - grad_W_flat[i]) / max(abs(num_grad), abs(grad_W_flat[i]), 1e-8)
        status = "OK" if rel_err < 1e-4 else "FAIL"
        if rel_err >= 1e-4:
            all_pass = False
        print(f"  W[{i}]: analytical={grad_W_flat[i]:.8f}, numerical={num_grad:.8f}, rel_err={rel_err:.2e} [{status}]")

    if all_pass:
        print("conv2D stride=2: PASSED\n")
    else:
        print("conv2D stride=2: SOME CHECKS FAILED\n")


def test_mnist_scale():
    """Test with MNIST-like dimensions."""
    print("=" * 60)
    print("Test 4: MNIST-scale forward/backward")
    print("=" * 60)

    np.random.seed(789)
    X = np.random.randn(32, 1, 28, 28).astype(np.float64)

    layer = nn.op.conv2D(in_channels=1, out_channels=8, kernel_size=3, stride=1, padding=1)

    out = layer.forward(X)
    print(f"MNIST conv: {X.shape} -> {out.shape}")
    assert out.shape == (32, 8, 28, 28), f"Expected (32,8,28,28), got {out.shape}"

    grad_out = np.random.randn(*out.shape).astype(np.float64) * 0.1
    grad_input = layer.backward(grad_out)
    print(f"Backward grad_input shape: {grad_input.shape}")
    assert grad_input.shape == X.shape, f"Expected {X.shape}, got {grad_input.shape}"
    assert layer.grads['W'].shape == layer.W.shape
    assert layer.grads['b'].shape == layer.b.shape

    print("MNIST-scale: PASSED\n")


if __name__ == '__main__':
    test_conv_forward()
    test_conv_backward()
    test_stride()
    test_mnist_scale()
    print("=" * 60)
    print("All gradient checks completed!")
    print("=" * 60)
