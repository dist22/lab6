# Крок 5: DDP з контрольними точками, імітацією відмови і відновленням
# Запуск: run_step5.bat (torchrun з --max-restarts=1 і статичною адресою групи)
import json, os, time
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from common import *

K_C, S_F = 10, 25  # варіант 23
b = B // P_MAX

torch.set_num_threads(N_TH)
dist.init_process_group(backend="gloo")
rank, P = dist.get_rank(), dist.get_world_size()
attempt = int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"))
os.makedirs("results", exist_ok=True)

train = load_split(f"data/{NAME}.npz", "train", n=N_TRAIN)
sampler = DistributedSampler(train, num_replicas=P, rank=rank, shuffle=True, seed=0)
loader = DataLoader(train, batch_size=b, sampler=sampler, drop_last=True)
n_e = len(loader)

model = make_model()
opt = torch.optim.SGD(model.parameters(), lr=LR0, momentum=0.9)
lossf = nn.CrossEntropyLoss()

start_ep, skip, step, t_c, ckpt_step = 0, 0, 0, None, 0
if os.path.exists("ckpt.pt"):
    st = torch.load("ckpt.pt", weights_only=False)
    model.load_state_dict(st["model"])
    opt.load_state_dict(st["opt"])
    start_ep, skip, step = st["epoch"], st["step_in_epoch"], st["step"]
    t_c, ckpt_step = st["t_save"], st["step"]
net = DDP(model)
resumed = t_c is not None
if rank == 0:
    print(f"attempt = {attempt}, відновлення = {resumed}, початок з кроку {step}, "
          f"епоха {start_ep}, пропуск {skip} батчів", flush=True)

t_done = None
for ep in range(start_ep, N_EP):
    sampler.set_epoch(ep)
    for i, (x, y) in enumerate(loader):
        if ep == start_ep and i < skip:
            continue
        # імітація відмови на початку кроку S_F
        if rank == P - 1 and step + 1 == S_F and not os.path.exists("failed.flag"):
            with open("failed.flag", "w") as f:
                json.dump({"t_f": time.time(), "step": step + 1}, f)
            os._exit(1)
        opt.zero_grad()
        loss = lossf(net(x), y)
        loss.backward()
        opt.step()
        step += 1
        lg = loss.detach().clone()
        dist.all_reduce(lg)
        lg = lg.item() / P
        if rank == 0:
            with open("results/fail_steps.log", "a") as f:
                f.write(f"{attempt} {step} {lg:.10f}\n")
            if resumed and t_done is None:
                t_done = time.time()
        if step % K_C == 0:
            if rank == 0:
                state = {"model": net.module.state_dict(), "opt": opt.state_dict(),
                         "epoch": ep, "step_in_epoch": i + 1, "step": step,
                         "t_save": time.time()}
                torch.save(state, "ckpt.tmp")
                os.replace("ckpt.tmp", "ckpt.pt")
            dist.barrier()

if rank == 0:
    fl = json.load(open("failed.flag"))
    t_lost = t_done - t_c
    done_before = fl["step"] - 1
    print(f"остання контрольна точка перед відмовою: крок {ckpt_step}")
    print(f"відмова на початку кроку {fl['step']}, повторно виконано кроків: {done_before - ckpt_step}")
    print(f"t_lost = {t_lost:.2f} с  (t_f - t_c = {fl['t_f'] - t_c:.2f} с, t_r = {t_done - fl['t_f']:.2f} с)")
    # втрати за журналом: остання запис для кожного кроку
    first, last = {}, {}
    for line in open("results/fail_steps.log"):
        a, s, l = line.split()
        s = int(s)
        if int(a) == 0:
            first[s] = float(l)
        last[s] = float(l)
    ref = json.load(open("results/train_P4_b48_lr0.02.json"))
    ref_losses = ref["losses"]
    rng = range(S_F - 2, S_F + 3)
    print("крок:                ", [s for s in rng])
    print("втрата, з відмовою:  ", [round(last[s], 4) for s in rng])
    print("втрата, без відмови: ", [round(ref_losses[s - 1], 4) for s in rng])
    diff = max(abs(last[s] - ref_losses[s - 1]) for s in last)
    print(f"найбільша різниця втрат за всі кроки з відмовою/без: {diff:.3e}")
    rep = [s for s in first if s in last and s > ckpt_step]
    print(f"перевірка: повторно пораховані кроки {rep}, найбільша різниця до відмови/після: "
          f"{max(abs(first[s] - last[s]) for s in rep):.3e}")
    test = load_split(f"data/{NAME}.npz", "test")
    acc, auc = evaluate(net.module, test)
    print(f"ACC = {acc:.4f}, AUC = {auc:.4f}  (без відмови: ACC = {ref['acc']:.4f}, AUC = {ref['auc']:.4f})")
    with open("results/fail_P4.json", "w") as f:
        json.dump({"ckpt_step": ckpt_step, "repeated": done_before - ckpt_step, "t_lost": t_lost,
                   "acc": acc, "auc": auc, "loss_fail": {s: last[s] for s in rng}}, f, indent=1)
dist.barrier()
dist.destroy_process_group()