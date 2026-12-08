@echo off
if exist ckpt.pt del ckpt.pt
if exist ckpt.tmp del ckpt.tmp
if exist failed.flag del failed.flag
if exist results\fail_steps.log del results\fail_steps.log
torchrun --nnodes=1 --nproc_per_node=4 --max-restarts=1 --rdzv-backend=static --master-addr=127.0.0.1 --master-port=29500 --node-rank=0 train_ft.py