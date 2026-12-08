import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

# Варіант 23: Д5 (PathMNIST), Ш2
NAME, K, C = "pathmnist", 9, 3
C1, C2, H = 32, 64, 256
B, P_MAX, N_EP, LR0 = 192, 4, 3, 0.02
N_TRAIN = 7000
N_TH = 2  # floor(10 / 4)


def load_split(path, split, n=None):
    d = np.load(path)
    x = d[f"{split}_images"][:n]
    y = d[f"{split}_labels"][:n].reshape(-1)
    if x.ndim == 3:
        x = x[:, None, :, :]
    else:
        x = x.transpose(0, 3, 1, 2)
    x = torch.from_numpy(np.ascontiguousarray(x)).float()
    x = (x / 255 - 0.5) / 0.5
    return TensorDataset(x, torch.from_numpy(y.astype(np.int64)))


class Net(nn.Module):
    def __init__(self, C, c1, c2, h, K):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(C, c1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(7 * 7 * c2, h), nn.ReLU(), nn.Linear(h, K),
        )

    def forward(self, x):
        return self.head(self.features(x))


def n_params_formula(C, c1, c2, h, K):
    return 9 * C * c1 + c1 + 9 * c1 * c2 + c2 + 49 * c2 * h + h + h * K + K


def make_model():
    torch.manual_seed(0)
    return Net(C, C1, C2, H, K)


@torch.no_grad()
def evaluate(model, test):
    from sklearn.metrics import roc_auc_score
    model.eval()
    x, y = test.tensors
    logits = torch.cat([model(x[i:i + 500]) for i in range(0, len(x), 500)])
    prob = torch.softmax(logits, dim=1).numpy()
    acc = (prob.argmax(1) == y.numpy()).mean()
    auc = roc_auc_score(y.numpy(), prob, multi_class="ovr", average="macro")
    model.train()
    return float(acc), float(auc)