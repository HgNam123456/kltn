"""Kernel kgu-addfix-a (làn GPU): ChainUpdate, cấu hình llm_gate_add, K = 3, mã của nhánh chainupdate-addfix (vế sinh lấy mọi
hàng xóm của b, bước xét duyệt bỏ ứng viên mà a đã có mọi lựa chọn hợp lệ). Chỉ chạy lại các tin có danh sách prompt đổi so với
lượt cũ, nửa đầu của nhóm đổi từ lần gọi 2 trở đi (57 tin): lần gọi 1 lấy từ lượt cũ (tệp seed), chạy lại lần gọi 2 và 3.
Điều phối: kaggle/night/run_lane.py (runner "implicit" → kaggle/implicit/run_implicit.py, IMPLICIT_JOB=synth)."""
import json
import os
import subprocess

BRANCH = "chainupdate-addfix"
os.environ["KGU_BRANCH"] = BRANCH
os.environ["LANE_STAGES"] = json.dumps([
    {
        "name": "addfix_seeded_a",
        "runner": "implicit",
        "env": {
            "IMPLICIT_JOB": "synth",
            "IMPLICIT_SYNTH_SYM": "0",
            "IMPLICIT_SYNTH_CFGS": "llm_gate_add",
            "IMPLICIT_SYNTH_K": "3",
            "IMPLICIT_SYNTH_SCALE": "3",
            "IMPLICIT_SYNTH_SEED_CALL1": "kaggle/implicit/addfix/seed_call1.jsonl",
            "IMPLICIT_SYNTH_ONLY": "kaggle/implicit/addfix/only_seeded_a.txt"
        }
    }
])
SRC = "/tmp/kltn_lane"
subprocess.run(f"git clone -q --depth 1 -b {BRANCH} https://github.com/HgNam123456/kltn.git {SRC}",
               shell=True, check=True)
exec(open(f"{SRC}/kaggle/night/run_lane.py", encoding="utf-8").read())
