"""ChainUpdate, K = 1, không gọi LLM: quét ngưỡng lọc của vế sinh (tỉ lệ thực thể cùng vai đang có quan hệ với X).
Với mỗi ngưỡng: số nhóm ứng viên được gửi cho LLM, số cặp ứng viên, số cạnh nằm trong lựa chọn hợp lệ, và trong đó
bao nhiêu cạnh là cạnh cần thêm của nhãn. Chạy trong worktree của nhánh có sửa vế sinh:
    python theta_sweep.py <thư mục worktree> <out.json>"""
import json
import sys
import types
from pathlib import Path

repo = Path(sys.argv[1])
sys.path.insert(0, str(repo))
sys.path.insert(0, str(repo / "scripts"))

# Bản sao của kgu/judge/llm.py với ngưỡng 0.5 đổi thành "có ít nhất một trường hợp", để lấy tỉ lệ của mọi quan hệ.
src = (repo / "kgu/judge/llm.py").read_text(encoding="utf-8")
for old, new in (("if hit * 2 >= total:", "if hit > 0:"), ("if hit * 2 >= n_bx:", "if hit > 0:")):
    assert src.count(old) == 1, old
    src = src.replace(old, new)
mod = types.ModuleType("llm_theta")
mod.__file__ = str(repo / "kgu/judge/llm.py")
sys.modules["llm_theta"] = mod
exec(compile(src, mod.__file__, "exec"), mod.__dict__)

from kgu.data.jsonl import GivenKGDataset, load_jsonl  # noqa: E402
from kgu.extract.gold import GoldExplicitExtractor  # noqa: E402
from kgu.graph import BiTemporalGraph  # noqa: E402
from kgu.pipeline import run_example  # noqa: E402
from score_chainupdate import load_gold  # noqa: E402

LLMJudge, group_add = mod.LLMJudge, mod.group_add
THETAS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]          # phần trăm

data = repo / "data/chainupdate/chainupdate.jsonl"
examples, relations, _ = load_jsonl(data)
assert isinstance(examples, GivenKGDataset)
gold = load_gold(data)


class Probe(LLMJudge):
    def __init__(self):
        super().__init__(client=None, gate=0.5, gate_sides="add")
        self.rows = None

    @property
    def n_calls(self):
        return 0

    def judge(self, ctx):
        rows = []
        linked_cache = {}
        for p in group_add(ctx.loc):
            opts = self._analogy_pairs(p, ctx) or []            # [(r, direction, phần trăm làm tròn xuống)], mọi tỉ lệ > 0
            role = self._role(p, ctx)
            host = (role or (None, 0, 0, "unclear"))[3] == "host"
            if p.subject not in linked_cache:
                linked_cache[p.subject] = ctx.graph.neighbors(p.subject, ctx.at)
            linked = linked_cache[p.subject]
            members = []
            for c in p.members:
                active = {}
                for r, d, _ in opts:
                    tr = (c.subject, r, c.neighbor) if d == "subject_first" else (c.neighbor, r, c.subject)
                    active[(r, d)] = (tr, ctx.graph.is_active(tr, ctx.at))
                members.append((c.neighbor in linked, active))
            rows.append((host, opts, members))
        self.rows = rows
        return []


probe = Probe()
extractor = GoldExplicitExtractor()
g = BiTemporalGraph.from_triples(examples.base, valid_from=0)
tot = {t: {"groups": 0, "pairs": 0, "edges": 0, "gold": 0} for t in THETAS}
n = len(examples)
n_gold = 0
for i in range(n):
    cp = g.checkpoint()
    try:
        examples.apply_before(g, i)
        probe.rows = None
        run_example(examples[i], extractor, probe, relations, graph=g, max_calls=1)
    finally:
        g.rollback(cp)
    gold_add = {op[1:] for op in gold[i]["indirect"] if op[0] == "ADD"}
    n_gold += len(gold_add)
    for t in THETAS:
        edges = set()
        cell = tot[t]
        for host, opts, members in probe.rows or []:
            menu = [(r, d) for r, d, pct in opts if pct >= t]
            if not menu or host:
                continue
            kept = 0
            for is_linked, active in members:
                if is_linked and all(active[m][1] for m in menu):      # a đã có mọi lựa chọn hợp lệ với X
                    continue
                kept += 1
                for m in menu:
                    tr, on = active[m]
                    if not on:
                        edges.add(tr)
            if kept:
                cell["groups"] += 1
                cell["pairs"] += kept
        cell["edges"] += len(edges)
        cell["gold"] += len(edges & gold_add)
    if i % 100 == 99:
        print("done", i + 1, flush=True)

out = {"n_items": n, "n_gold_add": n_gold, "by_theta": tot}
Path(sys.argv[2]).write_text(json.dumps(out, indent=1), encoding="utf-8")
print("gold add", n_gold)
for t in THETAS:
    c = tot[t]
    p = c["gold"] / c["edges"] if c["edges"] else 0
    print(f"theta {t / 100:.1f}: groups {c['groups']} pairs {c['pairs']} edges {c['edges']} gold {c['gold']} "
          f"recall<= {c['gold'] / n_gold:.4f} precision(all options) {p:.4f}")
