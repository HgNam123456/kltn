"""Kernel kgu-noev (làn GPU): ChainUpdate, K = 1, mã của nhánh chainupdate-noev. Thí nghiệm bỏ bước lọc theo ngưỡng 0.5 ở vế
sinh: CHỈ gửi LLM các nhóm của vế sinh mà bước lọc bỏ vì không có lựa chọn hợp lệ (cấu hình llm_add_rejected), prompt không kèm
bằng chứng đếm, trên cả 1000 tin. Kết quả được ghép với lượt llm_gate_add K = 1 đã có (scripts/score_chainupdate.py --plus).
Điều phối: kaggle/night/run_lane.py (runner "implicit" → kaggle/implicit/run_implicit.py, IMPLICIT_JOB=synth)."""
import json
import os
import subprocess

BRANCH = "chainupdate-noev"
os.environ["KGU_BRANCH"] = BRANCH
os.environ["LANE_STAGES"] = json.dumps([
    {
        "name": "noev_add_rejected",
        "runner": "implicit",
        "env": {
            "IMPLICIT_JOB": "synth",
            "IMPLICIT_SYNTH_SYM": "0",
            "IMPLICIT_SYNTH_CFGS": "llm_add_rejected",
            "IMPLICIT_SYNTH_SCALE": "3"
        }
    }
])
SRC = "/tmp/kltn_lane"
subprocess.run(f"git clone -q --depth 1 -b {BRANCH} https://github.com/HgNam123456/kltn.git {SRC}",
               shell=True, check=True)
exec(open(f"{SRC}/kaggle/night/run_lane.py", encoding="utf-8").read())
