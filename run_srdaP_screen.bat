@echo off
chcp 65001 >nul
title SRDA+ 七臂筛选 (CUB/PACS/AWA2, 断点续跑)
cd /d F:\CLIP-OOD
D:\anaconda3\envs\trl4060\python.exe -u run_srda_plus.py --dataset CUB  >> logs\srdaP_screen_CUB.log  2>&1
D:\anaconda3\envs\trl4060\python.exe -u run_srda_plus.py --dataset PACS >> logs\srdaP_screen_PACS.log 2>&1
D:\anaconda3\envs\trl4060\python.exe -u run_srda_plus.py --dataset AWA2 >> logs\srdaP_screen_AWA2.log 2>&1
echo.
echo ===== 筛选已结束, 结果在 logs\results\*_srdaP_screen_seed1.json =====
pause
