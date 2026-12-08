# Кроки 2-4: розподілене навчання за даними (torchrun, gloo)
# Запуск: torchrun --standalone --nproc_per_node=P ddp_train.py --task <task> --b <батч процесу> [--lr 0.02]
import argparse, json, os, statistics, time
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True,
                choices=["equiv", "time_manual", "time_ddp", "time_nosync", "train"])
ap.add_argument("--b", type=int, required=True, help="батч одного процесу")
ap.add_argument("--lr", type=float, default=LR0)
ap.add_argument("--epochs", type=int, default=N_EP)
args = ap.parse_args()

torch.set_num_threads(N_TH)
dist.init_process_group(backend="gloo")
rank, P = dist.get_rank(), dist.get_world_size()
b = args.b
BP = b * P  # глобальний батч
os.makedirs("results", exist_ok=True)


def log(*a):
    if rank == 0:
        print(*a, flush=True)


train = load_split(f"data/{NAME}.npz", "train", n=N_TRAIN)
sampler = DistributedSampler(train, num_replicas=P, rank=rank, shuffle=True, seed=0)
loader = DataLoader(train, batch_size=b, sampler=sampler, drop_last=True)
lossf = nn.CrossEntropyLoss()


def take(n):
    """Перші n батчів процесу з урахуванням змінних епох."""
    out, ep = [], 0
    while len(out) < n:
        sampler.set_epoch(ep)
        ep += 1
        out += list(loader)
    return out[:n]


def broadcast_weights(model):
    for p in model.parameters():
        dist.broadcast(p.data, src=0)


def manual_sync(params):
    for p in params:
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad /= P


def save(name, obj):
    if rank == 0:
        with open(f"results/{name}.json", "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- equiv
if args.task == "equiv":
    model = make_model()
    broadcast_weights(model)
    params = list(model.parameters())
    x_all, y_all = train.tensors[0][:BP], train.tensors[1][:BP]
    # градієнт одного процесу на всьому батчі
    model.zero_grad()
    lossf(model(x_all), y_all).backward()
    g = [p.grad.clone() for p in params]
    # градієнт P процесів: процес r бере приклади r, r+P, ...
    idx = torch.arange(rank, BP, P)
    model.zero_grad()
    lossf(model(x_all[idx]), y_all[idx]).backward()
    manual_sync(params)
    ratios = [((gi - p.grad).abs().max() / gi.abs().max()).item() for gi, p in zip(g, params)]
    log(f"P = {P}, B = {BP}, b = {b}")
    log("відношення max|g-gbar|/max|g| за тензорами:", ["%.2e" % r for r in ratios])
    log(f"найбільше відношення = {max(ratios):.3e}")

    # 50 кроків з ручною синхронізацією
    model = make_model()
    broadcast_weights(model)
    params = list(model.parameters())
    opt = torch.optim.SGD(params, lr=LR0, momentum=0.9)
    for x, y in take(50):
        opt.zero_grad()
        lossf(model(x), y).backward()
        manual_sync(params)
        opt.step()
    s = torch.tensor(sum(p.detach().double().sum().item() for p in params), dtype=torch.float64)
    gathered = [torch.zeros_like(s) for _ in range(P)]
    dist.all_gather(gathered, s)
    sums = [t.item() for t in gathered]
    diff = max(sums) - min(sums)
    log("суми ваг (float64) за процесами:", sums)
    log(f"різниця між найбільшою і найменшою сумою = {diff:.3e}")
    save("equiv", {"P": P, "B": BP, "max_ratio": max(ratios), "ratios": ratios,
                   "sums": sums, "sum_diff": diff})

# ---------------------------------------------------------------- timing
elif args.task.startswith("time_"):
    model = make_model()
    if args.task == "time_manual":
        broadcast_weights(model)
        net = model
    else:
        net = DDP(model)  # типовий bucket_cap_mb = 25
    params = list(model.parameters())
    opt = torch.optim.SGD(params, lr=LR0, momentum=0.9)
    batches = take(60)
    dist.barrier()
    times, syncs = [], []
    for i, (x, y) in enumerate(batches):
        t0 = time.perf_counter()
        opt.zero_grad()
        loss = lossf(net(x), y)
        if args.task == "time_ddp":
            loss.backward()
        elif args.task == "time_nosync":
            with net.no_sync():
                loss.backward()
        else:  # time_manual
            loss.backward()
            ts = time.perf_counter()
            manual_sync(params)
            te = time.perf_counter()
        opt.step()
        dt = time.perf_counter() - t0
        if i >= 10:
            times.append(dt)
            if args.task == "time_manual":
                syncs.append(te - ts)
    t_total = sum(times)
    res = {"task": args.task, "P": P, "b": b, "B": BP,
           "t_step_ms": statistics.median(times) * 1000,
           "t_step_mean_ms": t_total / 50 * 1000,
           "X": 50 * BP / t_total}
    if syncs:
        res["t_sync_ms"] = statistics.median(syncs) * 1000
        res["c_sync"] = res["t_sync_ms"] / res["t_step_ms"]
    log(json.dumps(res, ensure_ascii=False, indent=1))
    save(f"{args.task}_P{P}_b{b}", res)

# ---------------------------------------------------------------- train
elif args.task == "train":
    model = make_model()
    net = DDP(model)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    n_e = len(loader)
    log(f"P = {P}, b = {b}, B = {BP}, lr = {args.lr}, кроків за епоху n_e = {n_e}")
    losses = []
    for ep in range(args.epochs):
        sampler.set_epoch(ep)
        for x, y in loader:
            opt.zero_grad()
            loss = lossf(net(x), y)
            loss.backward()
            opt.step()
            lg = loss.detach().clone()
            dist.all_reduce(lg)
            losses.append(lg.item() / P)  # середня за процесами втрата кроку
        log(f"епоха {ep+1}/{args.epochs}, кроків {len(losses)}, втрата {losses[-1]:.4f}")
    if rank == 0:
        test = load_split(f"data/{NAME}.npz", "test")
        acc, auc = evaluate(model, test)
        last = losses[-n_e:]
        print(f"ACC = {acc:.4f}, AUC = {auc:.4f}")
        print(f"кроків оптимізатора = {len(losses)}, найбільша втрата за останню епоху = {max(last):.4f}")
        save(f"train_P{P}_b{b}_lr{args.lr}", {"P": P, "b": b, "B": BP, "lr": args.lr,
             "steps": len(losses), "acc": acc, "auc": auc, "max_loss_last_epoch": max(last),
             "losses": losses})
    dist.barrier()

dist.destroy_process_group()