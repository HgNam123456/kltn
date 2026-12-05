"""ChainUpdate, vế sinh hai chiều: chạy lại phần cần thêm trên nhiều kernel Kaggle (4 tài khoản, mỗi tài khoản 2 phiên GPU).

Hai giai đoạn:
  k1      lần gọi 1, CHỈ các mẫu thêm theo chiều ngược, chia 4 kernel (mỗi tài khoản một kernel)
  merge   (trên máy) ghép lần gọi 1 một chiều đã có (addfix_k3.jsonl) với các tệp symrev_k1_* thành seed hai chiều
          kaggle/implicit/symrev/seed_sym_call1.jsonl, in kết quả K = 1 hai chiều
  seeded  lần gọi 2..3 từ seed hai chiều, chia 8 kernel (mỗi tài khoản hai kernel)
Mỗi kernel dùng cả hai GPU (hai llama-server, lát tin chia đôi), xem job symrev_* trong run_implicit.py.

Dùng (trên máy, thư mục gốc repo):
  python kaggle/implicit/symrev/symrev.py make k1|seeded     sinh thư mục kernel trong kaggle/implicit/symrev/lanes/
  python kaggle/implicit/symrev/symrev.py push k1|seeded     đẩy các kernel (token theo tài khoản)
  python kaggle/implicit/symrev/symrev.py track k1|seeded    trạng thái + dòng [tiến độ] mới nhất của từng kernel
  python kaggle/implicit/symrev/symrev.py fetch k1|seeded    tải output của các kernel đã xong về results/kaggle/implicit/symrev/
  python kaggle/implicit/symrev/symrev.py merge              ghép seed sau giai đoạn k1
Token: ngocnam2005 dùng biến môi trường KAGGLE_API_TOKEN sẵn có, các tài khoản khác đọc từ tệp trong thư mục người dùng
(không nằm trong repo)."""
import json
import re
import os
import subprocess
import sys
from pathlib import Path

HOME = Path.home()
ACCOUNTS = {                                   # tài khoản -> tệp token (None: dùng KAGGLE_API_TOKEN của môi trường)
    "ngocnam2005": None,
    "hunghoang111445121": HOME / ".kaggle_alt" / "access_token",
    "quockhanhh05": HOME / ".kaggle_acc3" / "access_token",
    "luucuong": HOME / ".kaggle_acc4" / "access_token",
    "spamornahemail": HOME / ".kaggle_acc5" / "access_token",
    "tqkhanh05": HOME / ".kaggle_acc6" / "access_token",
}
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LANES = HERE / "lanes"
RESULTS = REPO / "results" / "kaggle" / "implicit" / "symrev"
BRANCH = "chainupdate-sym"
N = 1000
SEED = "kaggle/implicit/symrev/seed_sym_call1.jsonl"


def plan(phase: str) -> list[dict]:
    accts = list(ACCOUNTS)
    if phase == "k1":
        n_k, job = 4, "symrev_k1"
        owners = accts
    else:
        n_k, job = 8, "symrev_seeded"
        # s3..s6 (tin 250..750) đẩy trước, mỗi tài khoản một kernel, khi lượt 1 của các tin này đã có; s1, s2, s7, s8 sau
        owners = [accts[4], accts[4], accts[0], accts[1], accts[0], accts[3], accts[5], accts[5]]
    out = []
    for j in range(n_k):
        off, lim = N * j // n_k, N * (j + 1) // n_k
        env = {"IMPLICIT_JOB": job, "SYMREV_OFFSET": str(off), "SYMREV_LIMIT": str(lim)}
        if phase == "seeded":
            env.update({"SYMREV_SEED": SEED, "SYMREV_K": "3"})
        slug = f"kgu-symrev-{'k1-' if phase == 'k1' else 's'}{j + 1}"
        out.append({"owner": owners[j], "slug": slug, "ref": f"{owners[j]}/{slug}", "env": env, "range": (off, lim)})
    return out


# Kernel dự phòng (cùng lát tin, tài khoản khác) khi kernel chính nằm lâu ở QUEUED: thư mục <slug>b, <slug>c trong lanes/.
BACKUP = {"kgu-symrev-k1-1": ["hunghoang111445121", "spamornahemail"], "kgu-symrev-k1-4": ["quockhanhh05", "tqkhanh05"],
          "kgu-symrev-s4": ["quockhanhh05"], "kgu-symrev-s7": ["luucuong", "hunghoang111445121"], "kgu-symrev-s8": ["ngocnam2005"], "kgu-symrev-s5": ["quockhanhh05"],
          "kgu-symrev-s1": ["luucuong"], "kgu-symrev-s2": ["luucuong", "ngocnam2005"]}


def entries(phase: str) -> list[dict]:
    out = []
    for k in plan(phase):
        out.append(k)
        for o, suf in zip(BACKUP.get(k["slug"], []), "bcd"):
            out.append({**k, "owner": o, "slug": k["slug"] + suf, "ref": f"{o}/{k['slug']}{suf}"})
    return out


STUB = '''"""Kernel {slug}: ChainUpdate, vế sinh hai chiều, job {job}, tin [{off}, {lim}). Sinh bởi kaggle/implicit/symrev/symrev.py."""
import json
import re
import os
import subprocess

BRANCH = "{branch}"
os.environ["KGU_BRANCH"] = BRANCH
os.environ["LANE_STAGES"] = json.dumps([{{"name": "{slug}", "runner": "implicit", "env": {env}}}])
SRC = "/tmp/kltn_lane"
subprocess.run(f"git clone -q --depth 1 -b {{BRANCH}} https://github.com/HgNam123456/kltn.git {{SRC}}", shell=True, check=True)
exec(open(f"{{SRC}}/kaggle/night/run_lane.py", encoding="utf-8").read())
'''


def env_for(owner: str) -> dict:
    env = {**os.environ, "PYTHONUTF8": "1"}
    tok = ACCOUNTS[owner]
    if tok is not None:
        env["KAGGLE_API_TOKEN"] = tok.read_text(encoding="utf8").strip()
    return env


def kaggle(owner: str, *args: str) -> str:
    p = subprocess.run(["kaggle", *args], env=env_for(owner), capture_output=True, text=True, encoding="utf8")
    return (p.stdout + p.stderr).strip()


def make(phase: str) -> None:
    for k in entries(phase):
        d = LANES / k["slug"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "kernel.py").write_text(STUB.format(slug=k["slug"], job=k["env"]["IMPLICIT_JOB"], off=k["range"][0],
                                                 lim=k["range"][1], branch=BRANCH, env=json.dumps(k["env"])),
                                     encoding="utf8", newline="\n")
        meta = {"id": k["ref"], "title": k["slug"], "code_file": "kernel.py", "language": "python", "kernel_type": "script",
                "is_private": True, "enable_gpu": True, "enable_internet": True,
                "dataset_sources": [f"{k['owner']}/llama-server-cuda"], "competition_sources": [], "kernel_sources": []}
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8", newline="\n")
        print("made", d)


ZIP_CELL = '''# Gói kết quả thành một tệp để tải về (Output -> ketqua_{slug}.zip), bỏ binary llama-server và model.
import zipfile, pathlib
root = pathlib.Path("/kaggle/working/out")
with zipfile.ZipFile("/kaggle/working/ketqua_{slug}.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in root.rglob("*"):
        if p.is_file() and p.suffix in (".jsonl", ".json", ".txt", ".log") and "llama-bin" not in p.parts:
            z.write(p, p.relative_to(root))
print("xong:", "/kaggle/working/ketqua_{slug}.zip")
'''


def share(phase: str) -> None:
    """Notebook .ipynb chạy độc lập để gửi người khác: Import vào Kaggle, bật GPU T4 x2 + Internet, Save & Run All."""
    only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
    d = HERE / "share"
    d.mkdir(exist_ok=True)
    for k in plan(phase):
        if only and k["slug"].rsplit("-", 1)[-1] not in only:
            continue
        code = STUB.format(slug=k["slug"], job=k["env"]["IMPLICIT_JOB"], off=k["range"][0], lim=k["range"][1],
                           branch=BRANCH, env=json.dumps(k["env"]))
        cells = [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": src.splitlines(keepends=True)} for src in (code, ZIP_CELL.format(slug=k["slug"]))]
        nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                           "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
        p = d / f"{k['slug']}.ipynb"
        p.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf8")
        print("made", p)


def push(phase: str) -> None:
    only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None     # vd: push seeded s3,s4
    for k in entries(phase):
        if only and k["slug"].rsplit("-", 1)[-1] not in only:
            continue
        print(k["ref"], "->", kaggle(k["owner"], "kernels", "push", "-p", str(LANES / k["slug"])).splitlines()[-1])


def last_progress(owner: str, ref: str) -> str:
    code = ("from kaggle import api\n"
            "from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest\n"
            f"u, s = {ref!r}.split('/')\n"
            "with api.build_kaggle_client() as k:\n"
            "    r = ApiListKernelSessionOutputRequest(); r.user_name, r.kernel_slug = u, s\n"
            "    out = k.kernels.kernels_api_client.list_kernel_session_output(r)\n"
            "print(''.join(getattr(e, 'data', str(e)) for e in out.log))\n")
    p = subprocess.run([sys.executable, "-c", code], env=env_for(owner), capture_output=True, text=True, encoding="utf8")
    if p.returncode != 0:
        err = p.stderr.strip().splitlines()
        return f"(không đọc được log: {err[-1][:120] if err else 'không rõ'})"
    raw = p.stdout
    # log trả về dạng chuỗi JSON [{"stream_name":..,"data":".."}, ...]: lấy lại phần "data"
    datas = [json.loads('"' + m + '"') for m in re.findall(r'"data":"((?:[^"\\]|\\.)*)"', raw)]
    log = "".join(datas) if datas else raw
    lines = [ln for ln in log.splitlines() if "[tiến độ]" in ln or ln.startswith("###")]
    return "\n".join(lines[-3:]) if lines else "(chưa có dòng tiến độ)"


def track(phase: str) -> None:
    for k in entries(phase):
        st = kaggle(k["owner"], "kernels", "status", k["ref"]).splitlines()[-1]
        st = st.split("status")[-1].strip(' "') if "status" in st else st
        print(f"== {k['ref']}  tin {k['range'][0]}-{k['range'][1]}: {st}")
        print("   " + last_progress(k["owner"], k["ref"]).replace("\n", "\n   "))


def fetch(phase: str) -> None:
    got = set()
    for k in entries(phase):
        if k["range"] in got:
            continue
        if any((RESULTS / k["slug"]).glob("out/*/*/summary.json")):   # đã tải
            got.add(k["range"])
            continue
        st = kaggle(k["owner"], "kernels", "status", k["ref"])
        if "COMPLETE" not in st:
            print(k["ref"], "chưa xong:", st.splitlines()[-1])
            continue
        got.add(k["range"])
        d = RESULTS / k["slug"]
        d.mkdir(parents=True, exist_ok=True)
        kaggle(k["owner"], "kernels", "output", k["ref"], "-p", str(d), "-o")
        print(k["ref"], "->", d)


def merge() -> None:
    files = sorted(RESULTS.glob("kgu-symrev-k1-*/**/symrev_k1_*_*.jsonl"))
    files = [f for f in files if ".part" not in f.name]
    rows = {}
    for f in files:
        for line in f.read_text(encoding="utf8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["idx"]] = line
    if "--partial" not in sys.argv:          # --partial: ghi seed cho các tin đã có (lượt 2..3 của chúng chạy được ngay)
        assert len(rows) == N, f"chỉ có {len(rows)}/{N} tin từ {len(files)} tệp"
    print(f"{len(rows)}/{N} tin")
    allrev = RESULTS / "symrev_k1_all.jsonl"
    allrev.write_text("\n".join(rows[i] for i in sorted(rows)) + "\n", encoding="utf8", newline="\n")
    base = Path(os.environ.get("SYMREV_BASE", r"C:\Users\ADMIN\Desktop\kltn\results\kaggle\implicit\chainupdate_addfix\addfix_k3.jsonl"))
    subprocess.run([sys.executable, "scripts/score_chainupdate.py", "--data", "data/chainupdate/chainupdate.jsonl", str(base),
                    "--plus", str(allrev), "--write-seed", str(REPO / SEED), "--max-round", "1",
                    "--json", str(RESULTS / "score_k1_sym.json")],
                   cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO), "PYTHONIOENCODING": "utf-8"}, check=True)
    print("seed ->", REPO / SEED)


def watch(_: str) -> None:
    """Bảng trạng thái mọi kernel symrev đã đẩy (cả hai giai đoạn, cả dự phòng), hỏi song song, in lại mỗi 5 giây.
    Kernel chưa đẩy lên (thư mục lanes/ có nhưng Kaggle chưa có) hiện "chưa đẩy". --once: in một lần rồi thôi."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    ks = entries("k1") + entries("seeded")

    def status(k: dict) -> str:
        out = kaggle(k["owner"], "kernels", "status", k["ref"])
        m = re.search(r"KernelWorkerStatus\.(\w+)", out)
        return m.group(1) if m else ("chưa đẩy" if "404" in out or "403" in out or "not found" in out.lower() else out.splitlines()[-1][:40])

    while True:
        with ThreadPoolExecutor(len(ks)) as pool:
            sts = list(pool.map(status, ks))
        lines = [time.strftime("%H:%M:%S")]
        for k, st in zip(ks, sts):
            phase = "K=1 chiều ngược" if "-k1-" in k["slug"] else "lượt 2-3"
            lines.append(f"  {st:<10} {phase:<16} tin {k['range'][0]:>4}-{k['range'][1]:<5} {k['ref']}")
        print("\n".join(lines), flush=True)
        if "--once" in sys.argv:
            break
        time.sleep(5)


if __name__ == "__main__":
    cmd, phase = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "")
    {"make": make, "share": share, "push": push, "track": track, "fetch": fetch, "watch": watch}.get(cmd, lambda _: merge())(phase)
