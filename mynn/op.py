from abc import abstractmethod
import numpy as np


def he_normal(size):
    """He (Kaiming) normal initialization: N(0, sqrt(2/fan_in)).
    For Linear: size = (in_dim, out_dim), fan_in = in_dim.
    For conv2D: size = (out_c, in_c, k, k), fan_in = in_c * k * k.
    """
    if len(size) == 4:
        fan_in = size[1] * size[2] * size[3]
    else:
        fan_in = size[0]
    std = np.sqrt(2.0 / fan_in)
    return np.random.normal(0, std, size=size)


def he_normal_bias(size):
    return np.zeros(size)

class Layer():
    def __init__(self) -> None:
        self.optimizable = True
    
    @abstractmethod
    def forward():
        pass

    @abstractmethod
    def backward():
        pass


class Linear(Layer):
    """
    The linear layer for a neural network. You need to implement the forward function and the backward function.
    """
    def __init__(self, in_dim, out_dim, initialize_method=he_normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.W = initialize_method(size=(in_dim, out_dim))
        self.b = np.zeros((1, out_dim))
        self.grads = {'W' : None, 'b' : None}
        self.input = None # Record the input for backward process.

        self.params = {'W' : self.W, 'b' : self.b}

        self.weight_decay = weight_decay # whether using weight decay
        self.weight_decay_lambda = weight_decay_lambda # control the intensity of weight decay
            
    
    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        """
        input: [batch_size, in_dim]
        out: [batch_size, out_dim]
        """
        self.input = X
        return X @ self.W + self.b

    def backward(self, grad : np.ndarray):
        """
        input: [batch_size, out_dim] the grad passed by the next layer.
        output: [batch_size, in_dim] the grad to be passed to the previous layer.
        This function also calculates the grads for W and b.
        """
        self.grads['W'] = self.input.T @ grad
        self.grads['b'] = np.sum(grad, axis=0, keepdims=True)
        return grad @ self.W.T
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}

class conv2D(Layer):
    """
    The 2D convolutional layer implemented via im2col + matmul for efficiency.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, initialize_method=he_normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        self.W = initialize_method(size=(out_channels, in_channels, kernel_size, kernel_size))
        self.b = np.zeros((1, out_channels, 1, 1))
        self.grads = {'W' : None, 'b' : None}
        self.input = None
        self.padded_input = None
        self._patches = None

        self.params = {'W' : self.W, 'b' : self.b}

        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def _im2col(self, padded_input):
        batch, C, H, W = padded_input.shape
        k = self.kernel_size
        s = self.stride
        out_h = (H - k) // s + 1
        out_w = (W - k) // s + 1

        shape = (batch, C, out_h, out_w, k, k)
        strides = (
            padded_input.strides[0],
            padded_input.strides[1],
            s * padded_input.strides[2],
            s * padded_input.strides[3],
            padded_input.strides[2],
            padded_input.strides[3],
        )
        patches = np.lib.stride_tricks.as_strided(padded_input, shape=shape, strides=strides)
        patches = np.ascontiguousarray(patches.transpose(0, 2, 3, 1, 4, 5))
        patches = patches.reshape(batch * out_h * out_w, C * k * k)
        return patches, out_h, out_w

    def _col2im(self, col_grad, padded_shape, out_h, out_w):
        batch, C, H, W = padded_shape
        k = self.kernel_size
        s = self.stride

        col_grad = col_grad.reshape(batch, out_h, out_w, C, k, k)
        col_grad = col_grad.transpose(0, 3, 1, 2, 4, 5)
        padded_grad = np.zeros(padded_shape)

        for oh in range(out_h):
            h_s = oh * s
            for ow in range(out_w):
                w_s = ow * s
                padded_grad[:, :, h_s:h_s + k, w_s:w_s + k] += col_grad[:, :, oh, ow, :, :]

        return padded_grad

    def forward(self, X):
        self.input = X
        if self.padding > 0:
            self.padded_input = np.pad(
                X,
                ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)),
                mode='constant'
            )
        else:
            self.padded_input = X

        batch_size = X.shape[0]
        patches, out_h, out_w = self._im2col(self.padded_input)
        self._patches = patches

        W_col = self.W.reshape(self.out_channels, -1)
        out_cols = patches @ W_col.T + self.b.reshape(self.out_channels)
        out = out_cols.reshape(batch_size, out_h, out_w, self.out_channels)
        out = out.transpose(0, 3, 1, 2)
        return out

    def backward(self, grads):
        batch_size, _, out_h, out_w = grads.shape

        grads_col = grads.transpose(0, 2, 3, 1).reshape(-1, self.out_channels)

        self.grads['W'] = (grads_col.T @ self._patches).reshape(self.W.shape)
        self.grads['b'] = grads_col.sum(axis=0).reshape(1, self.out_channels, 1, 1)

        W_col = self.W.reshape(self.out_channels, -1)
        grad_patches = grads_col @ W_col

        padded_grad = self._col2im(grad_patches, self.padded_input.shape, out_h, out_w)

        if self.padding > 0:
            p = self.padding
            return padded_grad[:, :, p:-p, p:-p]
        return padded_grad

    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}
        
class ReLU(Layer):
    """
    An activation layer.
    """
    def __init__(self) -> None:
        super().__init__()
        self.input = None

        self.optimizable =False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        output = np.where(X<0, 0, X)
        return output
    
    def backward(self, grads):
        assert self.input.shape == grads.shape
        output = np.where(self.input < 0, 0, grads)
        return output

class MultiCrossEntropyLoss(Layer):
    """
    A multi-cross-entropy loss layer, with Softmax layer in it, which could be cancelled by method cancel_softmax
    """
    def __init__(self, model = None, max_classes = 10) -> None:
        super().__init__()
        self.model = model
        self.max_classes = max_classes
        self.has_softmax = True
        self.predicts = None
        self.labels = None
        self.grads = None
        self.optimizable = False

    def __call__(self, predicts, labels):
        return self.forward(predicts, labels)
    
    def forward(self, predicts, labels):
        """
        predicts: [batch_size, D]
        labels : [batch_size, ]
        This function generates the loss.
        """
        self.labels = labels.astype(np.int64)
        if self.has_softmax:
            self.predicts = softmax(predicts)
        else:
            self.predicts = predicts

        batch_indices = np.arange(self.predicts.shape[0])
        clipped_predicts = np.clip(self.predicts, 1e-12, 1.0)
        return -np.mean(np.log(clipped_predicts[batch_indices, self.labels]))
    
    def backward(self):
        # first compute the grads from the loss to the input
        batch_size = self.predicts.shape[0]
        self.grads = self.predicts.copy()
        self.grads[np.arange(batch_size), self.labels] -= 1
        self.grads /= batch_size
        # Then send the grads to model for back propagation
        self.model.backward(self.grads)

    def cancel_soft_max(self):
        self.has_softmax = False
        return self
    
class L2Regularization(Layer):
    """
    L2 Reg can act as weight decay that can be implemented in class Linear.
    """
    pass
       
def softmax(X):
    x_max = np.max(X, axis=1, keepdims=True)
    x_exp = np.exp(X - x_max)
    partition = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / partition