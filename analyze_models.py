"""
Model analysis:
  1. Confusion matrix for MLP and CNN
  2. Misclassified examples
  3. CNN convolution kernel visualization
  4. MLP weight visualization
"""
import mynn as nn
import numpy as np
from struct import unpack
import gzip
import os
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.size'] = 10
rcParams['axes.unicode_minus'] = False


def load_mnist(data_dir=r'.\dataset\MNIST'):
    test_images_path = os.path.join(data_dir, 't10k-images-idx3-ubyte.gz')
    test_labels_path = os.path.join(data_dir, 't10k-labels-idx1-ubyte.gz')

    with gzip.open(test_images_path, 'rb') as f:
        magic, num, rows, cols = unpack('>4I', f.read(16))
        test_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28 * 28)

    with gzip.open(test_labels_path, 'rb') as f:
        magic, num = unpack('>2I', f.read(8))
        test_labs = np.frombuffer(f.read(), dtype=np.uint8)

    test_imgs = test_imgs.astype(np.float64) / 255.0
    return test_imgs, test_labs


def load_model(model_cls, path):
    model = model_cls()
    model.load_model(path)
    return model


def plot_confusion_matrix(y_true, y_pred, title, save_path=None):
    cm = np.zeros((10, 10), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    cm_norm = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    im1 = ax1.matshow(cm, cmap='Blues')
    for i in range(10):
        for j in range(10):
            ax1.text(j, i, str(cm[i, j]), ha='center', va='center',
                     fontsize=7, color='gray' if cm[i, j] < cm.max() / 2 else 'white')
    ax1.set_xlabel('Predicted')
    ax1.set_ylabel('True')
    ax1.set_title(f'{title} — Counts')
    ax1.set_xticks(range(10))
    ax1.set_yticks(range(10))
    plt.colorbar(im1, ax=ax1, fraction=0.046)

    im2 = ax2.matshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            ax2.text(j, i, f'{cm_norm[i,j]:.2f}', ha='center', va='center',
                     fontsize=7, color='gray' if cm_norm[i, j] < 0.5 else 'white')
    ax2.set_xlabel('Predicted')
    ax2.set_ylabel('True')
    ax2.set_title(f'{title} — Normalized')
    ax2.set_xticks(range(10))
    ax2.set_yticks(range(10))
    plt.colorbar(im2, ax=ax2, fraction=0.046)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_misclassified(imgs, true_labels, pred_labels, num_examples=20, save_path=None):
    mis_idx = np.where(true_labels != pred_labels)[0]
    if len(mis_idx) == 0:
        print("No misclassified examples found.")
        return

    n = min(num_examples, len(mis_idx))
    np.random.seed(42)
    chosen = np.random.choice(mis_idx, size=n, replace=False)

    cols = 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = axes.reshape(-1) if n > 1 else [axes]

    for i, idx in enumerate(chosen):
        ax = axes[i]
        ax.imshow(imgs[idx].reshape(28, 28), cmap='gray')
        ax.set_title(f'True:{true_labels[idx]} Pred:{pred_labels[idx]}',
                     fontsize=8, color='red')
        ax.set_xticks([])
        ax.set_yticks([])

    for i in range(n, len(axes)):
        axes[i].axis('off')

    fig.suptitle('Misclassified Examples', fontsize=12, y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_conv_kernels(model, save_path=None):
    conv_layers = [l for l in model.layers if isinstance(l, nn.op.conv2D)]
    if not conv_layers:
        print("No convolution layers found.")
        return

    for li, conv in enumerate(conv_layers):
        W = conv.params['W']  # (out_c, in_c, k, k)
        out_c, in_c, k, _ = W.shape
        cols = out_c
        rows = in_c
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.2))
        fig.suptitle(f'Conv Layer {li+1}: {out_c} kernels ({in_c}→{out_c}, {k}×{k})',
                     fontsize=12)

        if rows == 1 and cols == 1:
            axes = np.array([[axes]])
        elif rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)

        for oc in range(out_c):
            for ic in range(in_c):
                ax = axes[ic, oc] if in_c > 1 else axes[0, oc]
                kernel = W[oc, ic]
                vmax = max(abs(kernel.max()), abs(kernel.min()))
                im = ax.matshow(kernel, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
                ax.set_xticks([])
                ax.set_yticks([])
                if ic == 0:
                    ax.set_title(f'ch {oc}', fontsize=8)
                if oc == 0:
                    ax.set_ylabel(f'in {ic}', fontsize=8)

        plt.tight_layout()
        if save_path:
            p = save_path.replace('.png', f'_conv{li+1}.png')
            plt.savefig(p, dpi=150, bbox_inches='tight')
        plt.show()


def plot_mlp_weights(model, save_path=None):
    linear_layers = [l for l in model.layers if isinstance(l, nn.op.Linear)]
    if not linear_layers:
        return

    # First layer: visualize as 28x28 images
    first_W = linear_layers[0].params['W']  # (784, hidden)
    hidden_dim = first_W.shape[1]
    n_cols = min(16, hidden_dim)
    n_rows = int(np.ceil(min(hidden_dim, 64) / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.2, n_rows * 1.2))
    fig.suptitle('MLP First Layer Weights (as 28×28 images)', fontsize=12)

    for i in range(min(hidden_dim, n_rows * n_cols)):
        ax = axes.flat[i]
        w = first_W[:, i].reshape(28, 28)
        vmax = max(abs(w.max()), abs(w.min()))
        ax.matshow(w, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f'n{i}', fontsize=7)

    for i in range(min(hidden_dim, n_rows * n_cols), n_rows * n_cols):
        axes.flat[i].axis('off')

    plt.tight_layout()
    if save_path:
        p = save_path.replace('.png', '_mlp_w1.png')
        plt.savefig(p, dpi=150, bbox_inches='tight')
    plt.show()

    # Second layer: Hinton-style
    if len(linear_layers) >= 2:
        second_W = linear_layers[1].params['W']  # (hidden, 10)
        fig, ax = plt.subplots(figsize=(8, second_W.shape[0] * 0.3 + 1))
        im = ax.matshow(second_W.T, cmap='RdBu_r')
        ax.set_xlabel('Hidden neuron index')
        ax.set_ylabel('Output class')
        ax.set_yticks(range(10))
        ax.set_yticklabels(range(10))
        ax.set_title('MLP Second Layer Weights (class × hidden)')
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        if save_path:
            p = save_path.replace('.png', '_mlp_w2.png')
            plt.savefig(p, dpi=150, bbox_inches='tight')
        plt.show()


def main():
    os.makedirs('./figs', exist_ok=True)

    test_imgs, test_labs = load_mnist()
    print(f"Test set: {test_imgs.shape[0]} images")

    model_files = {
        'MLP+Momentum': (nn.models.Model_MLP, './saved_models/mlp_momentum/best_model.pickle'),
        'CNN+Momentum': (nn.models.Model_CNN, './saved_models/cnn_momentum/best_model.pickle'),
    }

    for name, (model_cls, path) in model_files.items():
        if not os.path.exists(path):
            print(f"\nSkipping {name}: model not found at {path}")
            continue

        print(f"\n{'='*60}")
        print(f"Analyzing: {name}")
        print(f"{'='*60}")

        model = load_model(model_cls, path)
        logits = model(test_imgs)
        pred_labs = np.argmax(logits, axis=1)
        acc = (pred_labs == test_labs).sum() / test_labs.shape[0]
        print(f"Test accuracy: {acc:.4f}")

        # 1. Confusion matrix
        plot_confusion_matrix(test_labs, pred_labs, name,
                              save_path=f'./figs/confusion_{name.replace("+", "_")}.png')

        # 2. Misclassified examples
        plot_misclassified(test_imgs, test_labs, pred_labs,
                           save_path=f'./figs/misclassified_{name.replace("+", "_")}.png')

        # 3. Weight visualization
        if name.startswith('CNN'):
            plot_conv_kernels(model,
                              save_path=f'./figs/kernels_{name.replace("+", "_")}.png')
        elif name.startswith('MLP'):
            plot_mlp_weights(model,
                             save_path=f'./figs/weights_{name.replace("+", "_")}.png')

    print(f"\nAll figures saved to ./figs/")


if __name__ == '__main__':
    main()
