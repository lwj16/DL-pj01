import mynn as nn
import numpy as np
from struct import unpack
import gzip
import os


def load_mnist(data_dir=r'.\dataset\MNIST'):
    train_images_path = os.path.join(data_dir, 'train-images-idx3-ubyte.gz')
    train_labels_path = os.path.join(data_dir, 'train-labels-idx1-ubyte.gz')
    test_images_path = os.path.join(data_dir, 't10k-images-idx3-ubyte.gz')
    test_labels_path = os.path.join(data_dir, 't10k-labels-idx1-ubyte.gz')

    with gzip.open(train_images_path, 'rb') as f:
        magic, num, rows, cols = unpack('>4I', f.read(16))
        train_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28 * 28)

    with gzip.open(train_labels_path, 'rb') as f:
        magic, num = unpack('>2I', f.read(8))
        train_labs = np.frombuffer(f.read(), dtype=np.uint8)

    with gzip.open(test_images_path, 'rb') as f:
        magic, num, rows, cols = unpack('>4I', f.read(16))
        test_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28 * 28)

    with gzip.open(test_labels_path, 'rb') as f:
        magic, num = unpack('>2I', f.read(8))
        test_labs = np.frombuffer(f.read(), dtype=np.uint8)

    train_imgs = train_imgs.astype(np.float64) / 255.0
    test_imgs = test_imgs.astype(np.float64) / 255.0

    return (train_imgs, train_labs), (test_imgs, test_labs)


def count_params(model):
    total = 0
    for layer in model.layers:
        if layer.optimizable:
            total += layer.params['W'].size + layer.params['b'].size
    return total


def train_one_model(model_cls, config, optimizer_cls, opt_kwargs,
                    train_set, test_set, num_epochs, batch_size, save_dir, label):
    print("\n" + "=" * 50)
    print(f"Training {label}")
    print("=" * 50)

    model = model_cls(size_list=config[0], act_func='ReLU', lambda_list=config[1])
    print(f"Param count: {count_params(model):,}")

    loss_fn = nn.op.MultiCrossEntropyLoss(model=model, max_classes=10)
    optimizer = optimizer_cls(model=model, **opt_kwargs)

    runner = nn.runner.RunnerM(
        model=model,
        optimizer=optimizer,
        metric=nn.metric.accuracy,
        loss_fn=loss_fn,
        batch_size=batch_size,
    )

    runner.train(
        train_set, test_set,
        num_epochs=num_epochs,
        log_iters=400,
        save_dir=save_dir,
    )
    return runner


def main():
    print("Loading MNIST dataset...")
    train_set, test_set = load_mnist()

    num_epochs = 10
    batch_size = 32
    lr = 0.01

    # ---- Configs ----
    mlp_config = ([784, 128, 10], [0.0001, 0.0001])
    cnn_config = (
        {
            'input_shape': (1, 28, 28),
            'conv_channels': [8],
            'kernel_sizes': [3],
            'strides': [1],
            'paddings': [1],
            'hidden_dims': [128],
            'num_classes': 10,
        },
        [0.0001, 0.0001, 0.0001],
    )

    runners = {}

    # ---- MLP + SGD ----
    runners['MLP+SGD'] = train_one_model(
        nn.models.Model_MLP, mlp_config, nn.optimizer.SGD, {'init_lr': lr},
        train_set, test_set, num_epochs, batch_size,
        './saved_models/mlp_sgd', 'MLP + SGD',
    )

    # ---- MLP + Momentum ----
    runners['MLP+Momentum'] = train_one_model(
        nn.models.Model_MLP, mlp_config, nn.optimizer.MomentGD, {'init_lr': lr, 'mu': 0.9},
        train_set, test_set, num_epochs, batch_size,
        './saved_models/mlp_momentum', 'MLP + Momentum',
    )

    # ---- CNN + SGD ----
    runners['CNN+SGD'] = train_one_model(
        nn.models.Model_CNN, cnn_config, nn.optimizer.SGD, {'init_lr': lr},
        train_set, test_set, num_epochs, batch_size,
        './saved_models/cnn_sgd', 'CNN + SGD',
    )

    # ---- CNN + Momentum ----
    runners['CNN+Momentum'] = train_one_model(
        nn.models.Model_CNN, cnn_config, nn.optimizer.MomentGD, {'init_lr': lr, 'mu': 0.9},
        train_set, test_set, num_epochs, batch_size,
        './saved_models/cnn_momentum', 'CNN + Momentum',
    )

    # ---- Results ----
    print("\n" + "=" * 60)
    print("Final Results")
    print("=" * 60)
    for name, r in runners.items():
        print(f"{name:>16s}: best dev acc = {r.best_score:.4f}")

    # ---- Comparison plots ----
    os.makedirs('./figs', exist_ok=True)

    # MLP: SGD vs Momentum
    nn.runner.RunnerM.compare_plots(
        [runners['MLP+SGD'], runners['MLP+Momentum']],
        ['MLP+SGD', 'MLP+Momentum'],
        save_path='./figs/mlp_optimizer_compare.png',
        title='MLP: SGD vs Momentum',
    )

    # CNN: SGD vs Momentum
    nn.runner.RunnerM.compare_plots(
        [runners['CNN+SGD'], runners['CNN+Momentum']],
        ['CNN+SGD', 'CNN+Momentum'],
        save_path='./figs/cnn_optimizer_compare.png',
        title='CNN: SGD vs Momentum',
    )

    # CNN vs MLP (both with momentum, best config)
    nn.runner.RunnerM.compare_plots(
        [runners['MLP+Momentum'], runners['CNN+Momentum']],
        ['MLP', 'CNN'],
        save_path='./figs/mlp_vs_cnn.png',
        title='MLP vs CNN on MNIST (Momentum)',
    )


if __name__ == '__main__':
    main()
