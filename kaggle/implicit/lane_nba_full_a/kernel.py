"""Kernel kgu-nba-full-a (làn GPU): NBAtransactions test (438 tin), LLM trích thay đổi trực tiếp từ tin (e2e2_train).
Thực thể tìm trong tin theo tập thực thể của tập train (cộng KG-trước của tin). Bước trích chia danh sách cạnh thành nhiều lệnh gọi khi
tin nhắc nhiều thực thể, ghi thêm chiều ngược cho quan hệ mà KG lưu theo cả hai chiều, prompt có thêm quy tắc và ví dụ về trao đổi.
Điều phối: kaggle/night/run_lane.py (runner "implicit" → kaggle/implicit/run_implicit.py, IMPLICIT_JOB=nba)."""
import json
import os
import subprocess

os.environ["LANE_STAGES"] = json.dumps([
    {
        "name": "nba_e2e",
        "runner": "implicit",
        "env": {
            "IMPLICIT_JOB": "nba",
            "IMPLICIT_NBA_CFGS": "e2e2_train",
            "IMPLICIT_NBA_SCALE": "1"
        }
    }
])
SRC = "/tmp/kltn_lane"
subprocess.run(f"git clone -q --depth 1 -b feat/core-pipeline https://github.com/HgNam123456/kltn.git {SRC}",
               shell=True, check=True)
exec(open(f"{SRC}/kaggle/night/run_lane.py", encoding="utf-8").read())
