# Запуск кроку 5 на Windows: мінімальний аналог
#   torchrun --nnodes=1 --nproc_per_node=4 --max-restarts=1 --rdzv-backend=static
#            --master-addr=127.0.0.1 --master-port=29500 --node-rank=0 train_ft.py
# Причина: перезапуск групи в torchrun зупиняє процеси сигналом CTRL_C_EVENT, який на Windows
# потрапляє і в сам torchrun (він падає з "Unsupported signal: 2"). Тут та сама логіка:
# змінні RANK/WORLD_SIZE/LOCAL_RANK/MASTER_ADDR/MASTER_PORT, завершення будь-якого процесу
# з ненульовим кодом зупиняє решту, і всі P процесів запускаються повторно (не більше 1 разу).
import os, subprocess, sys, time

P, MAX_RESTARTS = 4, 1
SCRIPT = "train_ft.py"

for f in ("ckpt.pt", "ckpt.tmp", "failed.flag", os.path.join("results", "fail_steps.log")):
    if os.path.exists(f):
        os.remove(f)


def start(attempt):
    procs = []
    for r in range(P):
        env = os.environ.copy()
        env.update(RANK=str(r), LOCAL_RANK=str(r), WORLD_SIZE=str(P), LOCAL_WORLD_SIZE=str(P),
                   MASTER_ADDR="127.0.0.1", MASTER_PORT="29500",
                   TORCHELASTIC_RESTART_COUNT=str(attempt), OMP_NUM_THREADS="1")
        procs.append(subprocess.Popen([sys.executable, SCRIPT], env=env))
    return procs


attempt = 0
procs = start(attempt)
while True:
    time.sleep(0.2)
    codes = [p.poll() for p in procs]
    if all(c == 0 for c in codes):
        print("[launcher] усі процеси завершились успішно", flush=True)
        break
    if any(c not in (None, 0) for c in codes):
        print(f"[launcher] процес завершився з ненульовим кодом, коди = {codes}; зупиняю групу", flush=True)
        for p in procs:
            if p.poll() is None:
                p.kill()
        for p in procs:
            p.wait()
        if attempt >= MAX_RESTARTS:
            print("[launcher] спроб перезапуску не лишилось", flush=True)
            sys.exit(1)
        attempt += 1
        print(f"[launcher] перезапуск групи, спроба {attempt} з {MAX_RESTARTS}", flush=True)
        time.sleep(1.0)
        procs = start(attempt)