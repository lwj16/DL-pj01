from .op import *
import pickle

class Model_MLP(Layer):
    """
    A model with linear layers. We provied you with this example about a structure of a model.
    """
    def __init__(self, size_list=None, act_func=None, lambda_list=None):
        self.size_list = size_list
        self.act_func = act_func

        if size_list is not None and act_func is not None:
            self.layers = []
            for i in range(len(size_list) - 1):
                layer = Linear(in_dim=size_list[i], out_dim=size_list[i + 1])
                if lambda_list is not None:
                    layer.weight_decay = True
                    layer.weight_decay_lambda = lambda_list[i]
                if act_func == 'Logistic':
                    raise NotImplementedError
                elif act_func == 'ReLU':
                    layer_f = ReLU()
                self.layers.append(layer)
                if i < len(size_list) - 2:
                    self.layers.append(layer_f)

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        assert self.size_list is not None and self.act_func is not None, 'Model has not initialized yet. Use model.load_model to load a model or create a new model with size_list and act_func offered.'
        outputs = X
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def load_model(self, load_path):
        with open(load_path, 'rb') as f:
            param_list = pickle.load(f)
        self.size_list = param_list[0]
        self.act_func = param_list[1]

        self.layers = []
        for i in range(len(self.size_list) - 1):
            layer = Linear(in_dim=self.size_list[i], out_dim=self.size_list[i + 1])
            layer.W = param_list[i + 2]['W']
            layer.b = param_list[i + 2]['b']
            layer.params['W'] = layer.W
            layer.params['b'] = layer.b
            layer.weight_decay = param_list[i + 2]['weight_decay']
            layer.weight_decay_lambda = param_list[i + 2]['lambda']
            if self.act_func == 'Logistic':
                raise NotImplementedError
            elif self.act_func == 'ReLU':
                layer_f = ReLU()
            self.layers.append(layer)
            if i < len(self.size_list) - 2:
                self.layers.append(layer_f)
        
    def save_model(self, save_path):
        param_list = [self.size_list, self.act_func]
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({'W' : layer.params['W'], 'b' : layer.params['b'], 'weight_decay' : layer.weight_decay, 'lambda' : layer.weight_decay_lambda})

        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)


class Model_CNN(Layer):
    """
    A model with conv2D layers. Implement it using the operators you have written in op.py
    """
    def __init__(self, size_list=None, act_func='ReLU', lambda_list=None):
        self.size_list = size_list
        self.act_func = act_func
        self.feature_shape = None
        self.input_shape = (1, 28, 28)
        self.conv_layer_count = 0

        default_config = {
            'input_shape': (1, 28, 28),
            'conv_channels': [8],
            'kernel_sizes': [3],
            'strides': [1],
            'paddings': [1],
            'hidden_dims': [128],
            'num_classes': 10,
        }
        self.cnn_config = default_config if size_list is None else size_list.copy()
        self.input_shape = tuple(self.cnn_config['input_shape'])

        conv_channels = self.cnn_config['conv_channels']
        kernel_sizes = self.cnn_config['kernel_sizes']
        strides = self.cnn_config['strides']
        paddings = self.cnn_config['paddings']
        hidden_dims = self.cnn_config['hidden_dims']
        num_classes = self.cnn_config['num_classes']

        if not (len(conv_channels) == len(kernel_sizes) == len(strides) == len(paddings)):
            raise ValueError('CNN config lists must have the same length.')

        conv_lambdas = [0] * len(conv_channels)
        if lambda_list is not None:
            conv_lambdas = list(lambda_list[:len(conv_channels)])
            if len(conv_lambdas) < len(conv_channels):
                conv_lambdas.extend([conv_lambdas[-1]] * (len(conv_channels) - len(conv_lambdas)))
        dense_layer_count = len(hidden_dims) + 1
        dense_lambdas = [0] * dense_layer_count
        if lambda_list is not None:
            dense_lambdas = list(lambda_list[len(conv_channels):len(conv_channels) + dense_layer_count])
            if len(dense_lambdas) < dense_layer_count:
                fill_value = dense_lambdas[-1] if len(dense_lambdas) > 0 else 0
                dense_lambdas.extend([fill_value] * (dense_layer_count - len(dense_lambdas)))

        self.layers = []
        in_channels = self.input_shape[0]
        current_h, current_w = self.input_shape[1], self.input_shape[2]
        for index, out_channels in enumerate(conv_channels):
            conv_layer = conv2D(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_sizes[index],
                stride=strides[index],
                padding=paddings[index]
            )
            self.layers.append(conv_layer)
            self.layers.append(ReLU())
            current_h = (current_h + 2 * paddings[index] - kernel_sizes[index]) // strides[index] + 1
            current_w = (current_w + 2 * paddings[index] - kernel_sizes[index]) // strides[index] + 1
            in_channels = out_channels
        self.conv_layer_count = len(self.layers)

        dense_input_dim = in_channels * current_h * current_w
        for hidden_dim in hidden_dims:
            self.layers.append(Linear(in_dim=dense_input_dim, out_dim=hidden_dim))
            self.layers.append(ReLU())
            dense_input_dim = hidden_dim

        self.layers.append(Linear(in_dim=dense_input_dim, out_dim=num_classes))

        conv_index = 0
        dense_index = 0
        for layer in self.layers:
            if isinstance(layer, conv2D):
                layer.weight_decay = lambda_list is not None
                layer.weight_decay_lambda = conv_lambdas[conv_index]
                conv_index += 1
            if isinstance(layer, Linear):
                layer.weight_decay = lambda_list is not None
                layer.weight_decay_lambda = dense_lambdas[dense_index]
                dense_index += 1

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        outputs = X
        if outputs.ndim == 2:
            outputs = outputs.reshape(outputs.shape[0], *self.input_shape)

        for layer in self.layers[:self.conv_layer_count]:
            outputs = layer(outputs)

        self.feature_shape = outputs.shape
        outputs = outputs.reshape(outputs.shape[0], -1)
        for layer in self.layers[self.conv_layer_count:]:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers[self.conv_layer_count:]):
            grads = layer.backward(grads)

        grads = grads.reshape(self.feature_shape)

        for layer in reversed(self.layers[:self.conv_layer_count]):
            grads = layer.backward(grads)
        return grads
    
    def load_model(self, load_path):
        with open(load_path, 'rb') as f:
            param_list = pickle.load(f)

        self.size_list = param_list[0]
        self.act_func = param_list[1]
        self.__init__(self.size_list, self.act_func)

        param_index = 2
        for layer in self.layers:
            if layer.optimizable:
                layer.W = param_list[param_index]['W']
                layer.b = param_list[param_index]['b']
                layer.params['W'] = layer.W
                layer.params['b'] = layer.b
                layer.weight_decay = param_list[param_index]['weight_decay']
                layer.weight_decay_lambda = param_list[param_index]['lambda']
                param_index += 1
        
    def save_model(self, save_path):
        param_list = [self.size_list, self.act_func]
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({'W' : layer.params['W'], 'b' : layer.params['b'], 'weight_decay' : layer.weight_decay, 'lambda' : layer.weight_decay_lambda})

        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)