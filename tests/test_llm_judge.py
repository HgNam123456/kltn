from kgu.judge import JudgeContext
from kgu.judge.llm import LLMJudge, group_add, group_cut
from kgu.llm import FakeLLMClient
from kgu.localize import Localization, localize
from kgu.ops import apply_ops
from kgu.types import Op, OpKind
from tests.conftest import FRIEND, PLAYS, TEAM

EXPLICIT = [
    Op(OpKind.INVALIDATE, "Messi", PLAYS, "Barca"),
    Op(OpKind.ADD, "Messi", PLAYS, "Inter"),
]


def _ctx(graph):
    apply_ops(graph, EXPLICIT, at=1)
    loc = localize(graph, EXPLICIT, at=1)
    return JudgeContext("Messi leaves Barca and joins Inter.", EXPLICIT, loc, graph, 1, [PLAYS, TEAM, FRIEND])


def _cut_key(p):
    return (p.participant, p.r, p.direction)


def test_group_cut_by_participant_relation_direction(graph):
    ctx = _ctx(graph)
    cut = group_cut(ctx.loc)
    keys = {_cut_key(p) for p in cut}
    # hub Pedri nối Messi (teammate 2 chiều, close_friend) và Barca (plays_for)
    assert ("Messi", TEAM, "subject_first") in keys       # (Messi, teammate, X)
    assert ("Messi", TEAM, "neighbor_first") in keys      # (X, teammate, Messi)
    assert ("Barca", PLAYS, "neighbor_first") in keys     # (X, plays_for, Barca)
    assert ("Messi", FRIEND, "neighbor_first") in keys    # (X, close_friend, Messi)
    assert sum(len(p.members) for p in cut) == len(ctx.loc.cut)   # không mất, không trùng
    p = next(p for p in cut if _cut_key(p) == ("Messi", TEAM, "subject_first"))
    assert p.hubs == ["Pedri"] and p.co_anchors == {"Barca"}


def test_group_add_by_subject_and_evidence(graph):
    ctx = _ctx(graph)
    add = group_add(ctx.loc)
    assert sum(len(p.members) for p in add) == len(ctx.loc.add)
    p = next(p for p in add if p.via_r == PLAYS)
    assert p.subject == "Messi" and p.other == "Inter" and p.via_direction == "neighbor_first"
    assert "Lautaro" in p.neighbors


def test_judge_skips_llm_when_no_candidates(graph):
    client = FakeLLMClient([])
    ctx = JudgeContext("", [], Localization(), graph, 1, [PLAYS])
    assert LLMJudge(client).judge(ctx) == [] and client.n_calls == 0


def test_judge_maps_pattern_verdicts_to_all_member_edges(graph):
    ctx = _ctx(graph)
    cut, add = group_cut(ctx.loc), group_add(ctx.loc)
    cut_idx = {_cut_key(p): i for i, p in enumerate(cut)}
    add_idx = {(p.subject, p.via_r): i for i, p in enumerate(add)}
    client = FakeLLMClient([
        {"invalidate": [cut_idx[("Messi", TEAM, "subject_first")], cut_idx[("Messi", TEAM, "neighbor_first")], 99]},  # pha CẮT
        {"add": [                                                                                                # pha SINH
            {"idx": add_idx[("Messi", PLAYS)], "r": TEAM, "direction": "neighbor_first"},
            {"idx": add_idx[("Messi", PLAYS)], "r": TEAM, "direction": "subject_first"},   # đối xứng → 2 chiều
            {"idx": 99, "r": TEAM, "direction": "subject_first"},                          # ngoài phạm vi → bỏ
        ]},
    ])
    ops = LLMJudge(client, batch_size=None).judge(ctx)
    assert set(ops) == {
        Op(OpKind.INVALIDATE, "Pedri", TEAM, "Messi"),
        Op(OpKind.INVALIDATE, "Messi", TEAM, "Pedri"),
        Op(OpKind.ADD, "Lautaro", TEAM, "Messi"),
        Op(OpKind.ADD, "Messi", TEAM, "Lautaro"),
    }
    assert all(o.source == "llm_judge" for o in ops)
    assert client.n_calls == 2                                          # 2 pha = 2 lệnh gọi


def test_pattern_verdict_fans_out_to_every_hub():
    """Nhiều hub cùng mẫu → 1 phán quyết áp cho tất cả (điểm cốt lõi của cách gom)."""
    from kgu.graph import BiTemporalGraph
    before = {("Messi", PLAYS, "Barca"), ("Messi", TEAM, "Pedri"), ("Messi", TEAM, "Gavi"),
              ("Pedri", PLAYS, "Barca"), ("Gavi", PLAYS, "Barca"), ("Lautaro", PLAYS, "Inter")}
    g = BiTemporalGraph.from_triples(before, valid_from=0)
    apply_ops(g, EXPLICIT, at=1)
    loc = localize(g, EXPLICIT, at=1)
    ctx = JudgeContext("", EXPLICIT, loc, g, 1, [PLAYS, TEAM])
    cut = group_cut(loc)
    i = next(i for i, p in enumerate(cut) if _cut_key(p) == ("Messi", TEAM, "subject_first"))
    assert len(cut[i].members) == 2
    client = FakeLLMClient([{"invalidate": [i]}, {"add": []}])
    ops = LLMJudge(client, batch_size=None).judge(ctx)
    assert set(ops) == {Op(OpKind.INVALIDATE, "Messi", TEAM, "Pedri"), Op(OpKind.INVALIDATE, "Messi", TEAM, "Gavi")}


def test_two_phase_prompts_list_patterns_not_edges(graph):
    ctx = _ctx(graph)
    client = FakeLLMClient([{"invalidate": []}, {"add": []}])
    LLMJudge(client, batch_size=None).judge(ctx)                        # cả pha trong 1 lệnh gọi
    (sys_cut, cut_user), (sys_add, add_user) = client.calls
    # pha CẮT: chỉ có mẫu cắt
    assert "[C0]" in cut_user and "[A0]" not in cut_user
    assert f'"Messi {TEAM} Pedri" — đại diện cho nhóm 1 X: Pedri' in cut_user
    assert "  - X = Pedri: không tham gia, không rời đi" in cut_user
    assert f"  - Messi vừa tách khỏi Barca (qua {PLAYS})" in cut_user
    assert f"  - trong KG: 100% cặp {TEAM} cùng chung hàng xóm qua {PLAYS}" in cut_user
    assert f"  - trong KG: 0% cặp {PLAYS} cùng chung hàng xóm qua {PLAYS}" in cut_user
    import re
    assert len(re.findall(r"\[C\d+\]", cut_user)) == len(group_cut(ctx.loc))   # một dòng một mẫu
    assert "PHA CẮT" in sys_cut and "PHA SINH" not in sys_cut
    # pha SINH: chỉ có mẫu thêm
    assert "[A0]" in add_user and "[C0]" not in add_user
    assert f"fact KG: (X, {PLAYS}, Inter)" in add_user
    assert "PHA SINH" in sys_add and "PHA CẮT" not in sys_add
    for u in (cut_user, add_user):
        assert u.count("ENTITY THAM GIA") == 1 and "BẢN TIN" in u


def test_phase_skipped_when_it_has_no_patterns(graph):
    """Không có mẫu thêm → chỉ gọi pha CẮT."""
    from kgu.localize import Localization
    ctx = _ctx(graph)
    loc = Localization(cut=list(ctx.loc.cut), add=[])
    ctx2 = JudgeContext(ctx.text, ctx.explicit_ops, loc, ctx.graph, ctx.at, ctx.relations)
    client = FakeLLMClient([{"invalidate": []}])
    LLMJudge(client, batch_size=None).judge(ctx2)
    assert client.n_calls == 1 and "PHA CẮT" in client.calls[0][0]


def test_batch_size_one_calls_per_pattern_with_local_indices(graph):
    """batch_size=1 (mặc định): mỗi mẫu một lệnh gọi, chỉ số trong output là cục bộ (luôn 0)."""
    ctx = _ctx(graph)
    cut, add = group_cut(ctx.loc), group_add(ctx.loc)
    i_team = next(i for i, p in enumerate(cut) if _cut_key(p) == ("Messi", TEAM, "subject_first"))
    i_plays = next(i for i, p in enumerate(add) if p.via_r == PLAYS)
    responses = [{"invalidate": [0] if i == i_team else []} for i in range(len(cut))]
    responses += [{"add": [{"idx": 0, "r": TEAM, "direction": "subject_first"}] if i == i_plays else []}
                  for i in range(len(add))]
    client = FakeLLMClient(responses)
    ops = LLMJudge(client).judge(ctx)
    assert client.n_calls == len(cut) + len(add)
    assert set(ops) == {Op(OpKind.INVALIDATE, "Messi", TEAM, "Pedri"), Op(OpKind.ADD, "Messi", TEAM, "Lautaro")}
    assert all(u.count("[C0]") == 1 and "[C1]" not in u for _, u in client.calls[:len(cut)])


def test_add_line_carries_structural_analogy():
    """Mẫu thêm kèm 'tương tự': các S cùng vai với subject đang có quan hệ gì với X (đếm cạnh KG, không luật miền)."""
    from kgu.graph import BiTemporalGraph
    before = {("Messi", PLAYS, "Barca"), ("Lautaro", PLAYS, "Inter"), ("Barella", PLAYS, "Inter"),
              ("Lautaro", TEAM, "Barella"), ("Barella", TEAM, "Lautaro"), ("Inzaghi", "head_coach", "Inter")}
    g = BiTemporalGraph.from_triples(before, valid_from=0)
    apply_ops(g, EXPLICIT, at=1)
    loc = localize(g, EXPLICIT, at=1)
    ctx = JudgeContext("", EXPLICIT, loc, g, 1, [PLAYS, TEAM, "head_coach"])
    client = FakeLLMClient([{"invalidate": []}, {"add": []}])
    LLMJudge(client, batch_size=None).judge(ctx)
    add_user = client.calls[-1][1]
    # Messi ~ {Lautaro, Barella} qua (X, plays_for, Inter): S = cầu thủ Inter (chính là các X), cặp (Lautaro, Barella)
    # và ngược lại đều có teammate 2 chiều → 100%
    assert f"tương tự: (S, {TEAM}, X) 100%, (X, {TEAM}, S) 100%" in add_user
    # mẫu qua head_coach: X = Inzaghi, S = {Lautaro, Barella} → không có cạnh S–X
    assert "tương tự: không có cạnh S–X nào" in add_user
    # thực đơn {r, direction} LLM được chọn = đúng các dòng "tương tự"; mẫu không có bằng chứng → không có thực đơn
    assert f'lựa chọn hợp lệ: {{"r": "{TEAM}", "direction": "subject_first"}}; {{"r": "{TEAM}", "direction": "neighbor_first"}}' in add_user
    assert add_user.count("  - lựa chọn hợp lệ") == 1


def test_off_menu_verdicts_are_counted_and_dropped():
    """LLM trả (r, direction) ngoài thực đơn của mẫu CÓ bằng chứng → n_off_menu tăng và mục đó bị bỏ; mục trong thực đơn áp."""
    from kgu.graph import BiTemporalGraph
    before = {("Messi", PLAYS, "Barca"), ("Lautaro", PLAYS, "Inter"), ("Barella", PLAYS, "Inter"),
              ("Lautaro", TEAM, "Barella"), ("Barella", TEAM, "Lautaro")}
    g = BiTemporalGraph.from_triples(before, valid_from=0)
    apply_ops(g, EXPLICIT, at=1)
    loc = localize(g, EXPLICIT, at=1)
    ctx = JudgeContext("", EXPLICIT, loc, g, 1, [PLAYS, TEAM])
    client = FakeLLMClient([{"add": [{"idx": 0, "r": TEAM, "direction": "subject_first"},     # không có mẫu cắt → chỉ 1 lệnh gọi
                                     {"idx": 0, "r": PLAYS, "direction": "subject_first"}]}])
    j = LLMJudge(client, batch_size=None)
    ops = j.judge(ctx)
    assert j.n_off_menu == 1
    assert Op(OpKind.ADD, "Messi", TEAM, "Lautaro") in ops and not any(o.r == PLAYS for o in ops)


def test_prompt_truncates_examples():
    from kgu.judge.llm import _examples
    assert _examples(["a", "b", "c"], 2) == "a, b, ..."
    assert _examples(["a"], 2) == "a"


def test_add_schema_restricts_relation_to_enum():
    import json
    from kgu.judge.llm import make_add_schema, make_cut_schema
    s = json.dumps(make_add_schema([PLAYS, TEAM]).model_json_schema())
    assert f'"enum": ["{PLAYS}", "{TEAM}"]' in s
    assert list(make_cut_schema().model_fields) == ["reasoning", "invalidate"]   # reasoning đứng trước quyết định


def test_structural_gate_skips_independent_patterns_without_llm():
    """gate: mẫu cắt có đồng xuất hiện < ngưỡng → KEEP không hỏi LLM; mẫu thêm không có 'tương tự' → bỏ qua."""
    from kgu.graph import BiTemporalGraph
    before = {("Messi", PLAYS, "Barca"), ("Pedri", PLAYS, "Barca"), ("Gavi", PLAYS, "Barca"),
              ("Messi", TEAM, "Pedri"), ("Pedri", TEAM, "Messi"), ("Messi", TEAM, "Gavi"), ("Gavi", TEAM, "Messi"),
              ("Pedri", TEAM, "Gavi"), ("Gavi", TEAM, "Pedri"),
              ("Lautaro", PLAYS, "Inter"), ("Barella", PLAYS, "Inter"), ("Lautaro", TEAM, "Barella"), ("Barella", TEAM, "Lautaro"),
              ("Inzaghi", "head_coach", "Inter")}
    g = BiTemporalGraph.from_triples(before, valid_from=0)
    apply_ops(g, EXPLICIT, at=1)
    loc = localize(g, EXPLICIT, at=1)
    ctx = JudgeContext("", EXPLICIT, loc, g, 1, [PLAYS, TEAM, "head_coach"])
    cut, add = group_cut(loc), group_add(loc)
    assert len(cut) == 3 and len(add) == 2            # (X plays_for Barca), (Messi tm X), (X tm Messi); Messi~cầu thủ, Messi~HLV
    client = FakeLLMClient([{"invalidate": [0]}, {"invalidate": [0]},
                            {"add": [{"idx": 0, "r": TEAM, "direction": "subject_first"}]}])
    j = LLMJudge(client, gate=0.5)
    ops = j.judge(ctx)
    assert client.n_calls == 3 and j.n_gated == 2      # plays_for (0% đồng xuất hiện) và mẫu HLV bị cổng chặn
    assert all(u.count(PLAYS + " Barca") == 0 for _, u in client.calls)   # mẫu plays_for không bao giờ tới LLM
    assert Op(OpKind.INVALIDATE, "Messi", TEAM, "Pedri") in ops and Op(OpKind.ADD, "Messi", TEAM, "Lautaro") in ops
    assert not any(o.r == PLAYS for o in ops)

    # gate_sides="add": bước lọc chỉ áp ở vế sinh → mẫu plays_for của vế cắt cũng tới LLM, mẫu HLV của vế sinh vẫn bị chặn
    client = FakeLLMClient([{"invalidate": []}] * 3 + [{"add": []}])
    j = LLMJudge(client, gate=0.5, gate_sides="add")
    j.judge(ctx)
    assert client.n_calls == 4 and j.n_gated == 1
    assert any(u.count(PLAYS + " Barca") > 0 for _, u in client.calls)
    # gate_sides="cut": ngược lại, mọi mẫu của vế sinh tới LLM
    keep_cut, keep_add = LLMJudge(FakeLLMClient([]), gate=0.5, gate_sides="cut")._gated(cut, add, ctx)
    assert len(keep_cut) == 2 and len(keep_add) == 2
    # gate_sides="cut_rejected": chỉ mẫu cắt mà bước lọc giữ nguyên (plays_for) tới LLM; không mẫu thêm nào
    client = FakeLLMClient([{"invalidate": [0]}])
    ops = LLMJudge(client, gate=0.5, gate_sides="cut_rejected").judge(ctx)
    assert client.n_calls == 1 and ops and all(o.kind == OpKind.INVALIDATE and o.r == PLAYS for o in ops)
    # gate_sides="add_rejected": chỉ mẫu thêm mà bước lọc bỏ (Messi ~ HLV, không có lựa chọn hợp lệ) tới LLM, prompt không
    # kèm bằng chứng đếm; không mẫu cắt nào, mẫu Messi ~ cầu thủ (có lựa chọn hợp lệ) không được hỏi lại
    from kgu.judge.llm import SYSTEM_ADD_NOEV
    client = FakeLLMClient([{"add": [{"idx": 0, "r": "head_coach", "direction": "neighbor_first"}]}])
    ops = LLMJudge(client, gate=0.5, gate_sides="add_rejected").judge(ctx)
    assert client.n_calls == 1 and ops == [Op(OpKind.ADD, "Inzaghi", "head_coach", "Messi")]
    system, user = client.calls[0]
    assert system == SYSTEM_ADD_NOEV and "Inzaghi" in user and "Lautaro" not in user.split("MẪU THÊM")[1]
    assert "tương tự" not in user and "lựa chọn hợp lệ" not in user and "fact KG: (X, head_coach, Inter)" in user


def test_global_rule_fallback_when_other_has_no_sibling():
    """`other` chưa có S cùng vai → bằng chứng đo trên TOÀN KG: mọi cặp (A, acq, B) đã có cho thấy B thừa hưởng
    (A, board, X) → mẫu có lựa chọn hợp lệ (board, subject_first) và qua cổng; quan hệ không thừa hưởng (hq) thì không."""
    from kgu.graph import BiTemporalGraph
    before = {("Alpha", "acq", "A1"), ("Alpha", "board", "p1"), ("A1", "board", "p1"), ("Alpha", "hq", "NY"),
              ("Beta", "acq", "B1"), ("Beta", "board", "p2"), ("B1", "board", "p2"), ("Beta", "hq", "SF"),
              ("Gamma", "board", "p3"), ("Gamma", "hq", "LA")}                      # Gamma chưa mua ai
    explicit = [Op(OpKind.ADD, "Gamma", "acq", "Target")]
    g = BiTemporalGraph.from_triples(before, valid_from=0)
    apply_ops(g, explicit, at=1)
    loc = localize(g, explicit, at=1, symmetric_add=True)
    ctx = JudgeContext("", explicit, loc, g, 1, ["acq", "board", "hq"])
    pats = {p.via_r: p for p in group_add(loc) if p.subject == "Target"}
    assert LLMJudge._menu(pats["board"], ctx) == [("board", "subject_first")]
    assert LLMJudge._menu(pats["hq"], ctx) == []
    j = LLMJudge(FakeLLMClient([{"add": [{"idx": 0, "r": "board", "direction": "subject_first"}]}]), gate=0.5)
    ops = j.judge(ctx)
    assert Op(OpKind.ADD, "Target", "board", "p3") in ops and not any(o.r == "hq" for o in ops)


def test_gate_drops_patterns_whose_subject_is_clearly_the_host():
    """Cổng: mẫu "Inter ~ X" (Inter nhiều cạnh = bên tiếp nhận, X = đồng đội cũ của Messi) bị bỏ KHÔNG hỏi LLM dù có
    "tương tự"; mẫu "Messi ~ X" (Messi ít cạnh = bên gia nhập) vẫn tới LLM."""
    from kgu.graph import BiTemporalGraph
    inter = {(p, PLAYS, "Inter") for p in ("Lautaro", "Barella", "Bastoni", "Dimarco", "Calhanoglu", "Thuram",
                                           "Sommer", "Acerbi", "Pavard", "Dumfries", "Mkhitaryan", "Frattesi",
                                           "Arnautovic", "Bisseck", "Carlos", "Darmian")}   # Inter >= 5× cạnh của Messi (3)
    players = sorted({h for h, _, _ in inter})
    inter |= {(a, TEAM, b) for a in players for b in players if a != b}        # đồng đội 2 chiều đủ → "tương tự" 100%
    barca = {("Messi", PLAYS, "Barca"), ("Pedri", PLAYS, "Barca"), ("Messi", TEAM, "Pedri"), ("Pedri", TEAM, "Messi")}
    g = BiTemporalGraph.from_triples(inter | barca, valid_from=0)
    apply_ops(g, EXPLICIT, at=1)
    loc = localize(g, EXPLICIT, at=1, symmetric_add=True)
    ctx = JudgeContext("", EXPLICIT, loc, g, 1, [PLAYS, TEAM])
    pats = group_add(loc)
    host = [p for p in pats if p.subject == "Inter"]
    assert host and LLMJudge._menu(host[0], ctx)                      # Inter ~ Pedri qua (X, teammate, Messi) CÓ bằng chứng
    assert LLMJudge._role(host[0], ctx)[3] == "host"
    j = LLMJudge(FakeLLMClient([{"add": []}] * 10), gate=0.5)
    _, keep = j._gated([], pats, ctx)
    assert all(p.subject == "Messi" for p in keep) and keep           # chỉ mẫu của bên gia nhập được hỏi


# ---- khoanh vùng đệ quy: phần đầu prompt theo lần gọi ------------------------------------------------------

def _old_header(ctx):
    """Phần đầu prompt đúng như trước khi có tham số K (lần gọi 1 phải giữ nguyên từng byte)."""
    participants = sorted({e for op in ctx.explicit_ops for e in (op.h, op.t)})
    lines = ["BẢN TIN:", ctx.text, "", "THAY ĐỔI TƯỜNG MINH ĐÃ ÁP:"]
    lines += [f"  {o.kind.value} ({o.h}, {o.r}, {o.t})" for o in ctx.explicit_ops]
    lines += ["ENTITY THAM GIA: " + ", ".join(participants),
              "QUAN HỆ CHO PHÉP: " + ", ".join(ctx.relations), ""]
    return lines


def test_first_call_prompt_is_unchanged(graph):
    ctx = _ctx(graph)
    assert ctx.call == 1 and ctx.direct_ops is None                       # mặc định của JudgeContext
    j = LLMJudge(FakeLLMClient([]))
    assert j._header(ctx) == _old_header(ctx)
    with_direct = JudgeContext(ctx.text, ctx.explicit_ops, ctx.loc, ctx.graph, ctx.at, ctx.relations,
                               direct_ops=ctx.explicit_ops, call=1)       # pipeline truyền direct_ops ở lần gọi 1
    assert j._header(with_direct) == _old_header(ctx)
    cut, add = group_cut(ctx.loc), group_add(ctx.loc)
    assert j._prompt_cut(with_direct, cut) == j._prompt_cut(ctx, cut)
    assert j._prompt_cut(ctx, cut).startswith("\n".join(_old_header(ctx)) + "\nMẪU CẮT")
    assert j._prompt_add(with_direct, add) == j._prompt_add(ctx, add)
    assert j._prompt_add(ctx, add).startswith("\n".join(_old_header(ctx)) + "\nMẪU THÊM")


def test_later_call_prompt_lists_direct_then_previous_indirect_changes(graph):
    ctx = _ctx(graph)
    prev = [Op(OpKind.INVALIDATE, "Messi", TEAM, "Pedri"), Op(OpKind.ADD, "Messi", TEAM, "Lautaro")]
    apply_ops(graph, prev, at=1)
    loc = localize(graph, prev, at=1)
    ctx2 = JudgeContext(ctx.text, prev, loc, graph, 1, ctx.relations, direct_ops=EXPLICIT, call=2)
    head = LLMJudge(FakeLLMClient([]))._header(ctx2)
    text = "\n".join(head)
    assert "THAY ĐỔI TƯỜNG MINH ĐÃ ÁP:" not in text
    i_direct = head.index("THAY ĐỔI TRỰC TIẾP ĐÃ ÁP:")
    i_prev = head.index("THAY ĐỔI GIÁN TIẾP VỪA GHI Ở LẦN GỌI TRƯỚC (đầu vào của lần gọi này):")
    assert head[:3] == ["BẢN TIN:", ctx.text, ""] and i_direct == 3
    assert head[i_direct + 1:i_prev] == [f"  INVALIDATE (Messi, {PLAYS}, Barca)", f"  ADD (Messi, {PLAYS}, Inter)"]
    assert head[i_prev + 1:i_prev + 3] == [f"  INVALIDATE (Messi, {TEAM}, Pedri)", f"  ADD (Messi, {TEAM}, Lautaro)"]
    assert head[i_prev + 3] == "ENTITY THAM GIA: Lautaro, Messi, Pedri"     # tính trên tập thay đổi đang xét
    assert head[-2].startswith("QUAN HỆ CHO PHÉP: ") and head[-1] == ""


def test_later_call_prompt_truncates_long_previous_list(graph):
    prev = [Op(OpKind.ADD, "Messi", TEAM, f"P{i:03d}") for i in range(75)]
    ctx2 = JudgeContext("t", prev, Localization(), graph, 1, [TEAM], direct_ops=EXPLICIT, call=3)
    head = LLMJudge(FakeLLMClient([]))._header(ctx2)
    i_prev = head.index("THAY ĐỔI GIÁN TIẾP VỪA GHI Ở LẦN GỌI TRƯỚC (đầu vào của lần gọi này):")
    body = head[i_prev + 1:-3]                                             # bỏ ENTITY THAM GIA, QUAN HỆ, dòng trống
    assert len(body) == 61 and body[59] == f"  ADD (Messi, {TEAM}, P059)"
    assert body[60] == "  ... (còn 15 thay đổi cùng dạng)"
    short = JudgeContext("t", prev[:60], Localization(), graph, 1, [TEAM], direct_ops=EXPLICIT, call=2)
    assert not any("còn" in line for line in LLMJudge(FakeLLMClient([]))._header(short))


def test_evidence_at_later_call_reads_the_changes_under_consideration():
    """Lần gọi 2: bằng chứng "vừa tách khỏi" và mức phụ thuộc tính trên O_1 (ctx.explicit_ops), không phải thay đổi trực tiếp."""
    from kgu.graph import BiTemporalGraph
    before = {("e", "works_for", "C1"), ("x", "works_for", "C1"), ("e", "based_in", "A"), ("x", "based_in", "A"),
              ("C1", "based_in", "A")}
    g = BiTemporalGraph.from_triples(before, valid_from=0)
    direct = [Op(OpKind.INVALIDATE, "e", "member_of", "D1")]
    prev = apply_ops(g, [Op(OpKind.INVALIDATE, "e", "works_for", "C1")], at=1)
    loc = localize(g, prev, at=1)
    ctx = JudgeContext("e leaves D1.", prev, loc, g, 1, ["works_for", "based_in"], direct_ops=direct, call=2)
    cut = group_cut(loc)
    p = next(p for p in cut if (p.participant, p.r, p.direction) == ("e", "based_in", "subject_first"))
    j = LLMJudge(FakeLLMClient([{"invalidate": []}]), batch_size=None, gate=None)
    assert j._detached(p, ctx) == [("C1", "works_for")]
    j.judge(ctx)
    user = j.client.calls[0][1]
    assert "  - e vừa tách khỏi C1 (qua works_for)" in user and "INVALIDATE (e, member_of, D1)" in user


def _inter_graph(extra=()):
    from kgu.graph import BiTemporalGraph
    before = {("Messi", PLAYS, "Barca"), ("Lautaro", PLAYS, "Inter"), ("Barella", PLAYS, "Inter"),
              ("Dimarco", PLAYS, "Inter"),
              ("Lautaro", TEAM, "Barella"), ("Barella", TEAM, "Lautaro"),
              ("Lautaro", TEAM, "Dimarco"), ("Dimarco", TEAM, "Lautaro"),
              ("Barella", TEAM, "Dimarco"), ("Dimarco", TEAM, "Barella"), *extra}
    g = BiTemporalGraph.from_triples(before, valid_from=0)
    apply_ops(g, EXPLICIT, at=1)
    return g, JudgeContext("", EXPLICIT, localize(g, EXPLICIT, at=1), g, 1, [PLAYS, TEAM, FRIEND])


def test_neighbour_linked_by_another_relation_still_gets_the_valid_option():
    """Messi đã là bạn của Lautaro: cặp vẫn tới bước xét duyệt và nhận cạnh đồng đội như Barella, Dimarco."""
    g, ctx = _inter_graph({("Messi", FRIEND, "Lautaro")})
    client = FakeLLMClient([{"invalidate": []}, {"add": [{"idx": 0, "r": TEAM, "direction": "subject_first"}]}])
    j = LLMJudge(client, batch_size=None)
    kept = j._drop_held(group_add(ctx.loc), ctx)
    assert sorted(kept[0].neighbors) == ["Barella", "Dimarco", "Lautaro"]
    ops = j.judge(ctx)
    assert Op(OpKind.ADD, "Messi", TEAM, "Lautaro") in ops


def test_neighbour_that_already_holds_every_valid_option_is_dropped():
    """Messi đã là đồng đội hai chiều của Lautaro: không còn gì để thêm cho cặp này, mẫu chỉ còn Barella và Dimarco,
    đúng như khi bước khoanh vùng loại cặp đã nối."""
    g, ctx = _inter_graph({("Messi", TEAM, "Lautaro"), ("Lautaro", TEAM, "Messi")})
    j = LLMJudge(FakeLLMClient([]), batch_size=None)
    assert frozenset({"Messi", "Lautaro"}) in ctx.loc.add_pairs
    kept = j._drop_held(group_add(ctx.loc), ctx)
    assert [sorted(p.neighbors) for p in kept] == [["Barella", "Dimarco"]]
