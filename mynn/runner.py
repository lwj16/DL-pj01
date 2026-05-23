import numpy as np
import os
import matplotlib.pyplot as plt
from tqdm import tqdm

class RunnerM():
    """
    This is an exmaple to train, evaluate, save, load the model. However, some of the function calling may not be correct 
    due to the different implementation of those models.
    """
    def __init__(self, model, optimizer, metric, loss_fn, batch_size=32, scheduler=None):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.metric = metric
        self.scheduler = scheduler
        self.batch_size = batch_size

        self.train_scores = []
        self.dev_scores = []
        self.train_loss = []
        self.dev_loss = []

    def train(self, train_set, dev_set, **kwargs):

        num_epochs = kwargs.get("num_epochs", 0)
        log_iters = kwargs.get("log_iters", 100)
        save_dir = kwargs.get("save_dir", "best_model")

        if not os.path.exists(save_dir):
            os.mkdir(save_dir)

        best_score = 0

        for epoch in range(num_epochs):
            X, y = train_set

            assert X.shape[0] == y.shape[0]

            idx = np.random.permutation(range(X.shape[0]))

            X = X[idx]
            y = y[idx]

            num_iters = int(np.ceil(X.shape[0] / self.batch_size))
            epoch_train_loss = 0.0
            epoch_train_score = 0.0

            for iteration in range(num_iters):
                train_X = X[iteration * self.batch_size : (iteration+1) * self.batch_size]
                train_y = y[iteration * self.batch_size : (iteration+1) * self.batch_size]

                logits = self.model(train_X)
                trn_loss = self.loss_fn(logits, train_y)

                trn_score = self.metric(logits, train_y)

                self.loss_fn.backward()

                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()

                epoch_train_loss += trn_loss
                epoch_train_score += trn_score

                if iteration % log_iters == 0 or iteration == num_iters - 1:
                    print(f"epoch: {epoch}, iteration: {iteration}")
                    print(f"[Train] loss: {trn_loss}, score: {trn_score}")

            epoch_train_loss /= num_iters
            epoch_train_score /= num_iters
            self.train_loss.append(epoch_train_loss)
            self.train_scores.append(epoch_train_score)

            dev_score, dev_loss = self.evaluate(dev_set)
            self.dev_scores.append(dev_score)
            self.dev_loss.append(dev_loss)

            print(f"===== Epoch {epoch} Summary =====")
            print(f"[Train] avg_loss: {epoch_train_loss:.5f}, avg_score: {epoch_train_score:.5f}")
            print(f"[Dev]   loss: {dev_loss:.5f}, score: {dev_score:.5f}")

            if dev_score > best_score:
                save_path = os.path.join(save_dir, 'best_model.pickle')
                self.save_model(save_path)
                print(f"best accuracy performance has been updated: {best_score:.5f} --> {dev_score:.5f}")
                best_score = dev_score
        self.best_score = best_score

    def evaluate(self, data_set):
        X, y = data_set
        logits = self.model(X)
        loss = self.loss_fn(logits, y)
        score = self.metric(logits, y)
        return score, loss
    
    def save_model(self, save_path):
        self.model.save_model(save_path)

    def plot_history(self, save_path=None, title=None):
        epochs = range(len(self.train_loss))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        ax1.plot(epochs, self.train_loss, 'b-', label='Train Loss')
        ax1.plot(epochs, self.dev_loss, 'r-', label='Dev Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Loss Curve')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot(epochs, self.train_scores, 'b-', label='Train Acc')
        ax2.plot(epochs, self.dev_scores, 'r-', label='Dev Acc')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Accuracy Curve')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        if title:
            fig.suptitle(title, fontsize=14)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Figure saved to {save_path}")
        plt.show()
        return fig

    @staticmethod
    def compare_plots(runners, labels, save_path=None, title=None):
        n = len(runners)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        colors = ['b', 'r', 'g', 'orange', 'purple', 'brown']
        for i, (runner, label) in enumerate(zip(runners, labels)):
            color = colors[i % len(colors)]
            epochs = range(len(runner.train_loss))
            ax1.plot(epochs, runner.train_loss, color=color, linestyle='-', label=f'{label} Train')
            ax1.plot(epochs, runner.dev_loss, color=color, linestyle='--', label=f'{label} Dev')
            ax2.plot(epochs, runner.train_scores, color=color, linestyle='-', label=f'{label} Train')
            ax2.plot(epochs, runner.dev_scores, color=color, linestyle='--', label=f'{label} Dev')

        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Loss Comparison')
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)

        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Accuracy Comparison')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)

        if title:
            fig.suptitle(title, fontsize=14)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Figure saved to {save_path}")
        plt.show()
        return fig