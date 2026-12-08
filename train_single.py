# Крок 1: навчання в одному процесі (без torch.distributed)
import time, statistics
import torch
from torch import nn
from torch.utils.data import DataLoader
from common import *

torch.set_num_threads(N_TH)
path = f"data/{NAME}.npz"
train = load_split(path, "train", n=N_TRAIN)
test = load_split(path, "test")

model = make_model()
n_params = sum(p.numel() for p in model.parameters())
assert n_params == n_params_formula(C, C1, C2, H, K)
print(f"n_params = {n_params}, M = {4*n_params} байт = {4*n_params/2**20:.3f} МіБ")
print(f"N = {len(train)}, test = {len(test)}, n_th = {torch.get_num_threads()}")

# --- навчання n_ep епох, батч B, lr = eta0 ---
g = torch.Generator().manual_seed(0)
loader = DataLoader(train, batch_size=B, shuffle=True, drop_last=True, generator=g)
opt = torch.optim.SGD(model.parameters(), lr=LR0, momentum=0.9)
lossf = nn.CrossEntropyLoss()
step = 0
for ep in range(N_EP):
    for xb, yb in loader:
        opt.zero_grad()
        loss = lossf(model(xb), yb)
        loss.backward()
        opt.step()
        step += 1
    print(f"епоха {ep+1}/{N_EP}, кроків всього {step}, остання втрата {loss.item():.4f}")
acc, auc = evaluate(model, test)
print(f"ACC = {acc:.4f}, AUC = {auc:.4f}")

# --- вимір швидкості: 10 кроків прогріву + 50 вимірюваних ---
model = make_model()
opt = torch.optim.SGD(model.parameters(), lr=LR0, momentum=0.9)
loader = DataLoader(train, batch_size=B, shuffle=True, drop_last=True,
                    generator=torch.Generator().manual_seed(0))
batches = []
while len(batches) < 60:
    batches += list(loader)
times = []
for i, (xb, yb) in enumerate(batches[:60]):
    t0 = time.perf_counter()
    opt.zero_grad()
    lossf(model(xb), yb).backward()
    opt.step()
    dt = time.perf_counter() - t0
    if i >= 10:
        times.append(dt)
t_total = sum(times)
t_step = statistics.median(times)
X = 50 * B / t_total
print(f"t_step (медіана) = {t_step*1000:.2f} мс")
print(f"X(1) = {X:.1f} прикл./с")