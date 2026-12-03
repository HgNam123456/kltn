from kgu.data.nba import Example
from kgu.extract.llm import LLMExtractor
from kgu.graph import BiTemporalGraph
from kgu.llm import FakeLLMClient
from kgu.types import Op, OpKind
from tests.conftest import PLAYS, TEAM


def _ex(before, after):
    return Example(0, "trade", "2021", "Messi leaves Barca and joins Inter.", ["Messi", "Barca", "Inter"], before, after)


def test_extractor_parses_and_filters(before, after):
    client = FakeLLMClient([{"ops": [
        {"kind": "INVALIDATE", "h": "Messi", "r": PLAYS, "t": "Barca", "quote": "leaves Barca"},
        {"kind": "ADD", "h": "Messi", "r": PLAYS, "t": "Inter", "quote": "joins Inter"},
        {"kind": "ADD", "h": "Messi", "r": PLAYS, "t": "Mars FC"},          # entity lạ → bỏ
        {"kind": "INVALIDATE", "h": "Messi", "r": PLAYS, "t": "Inter"},     # không active → bỏ
        {"kind": "ADD", "h": "Pedri", "r": PLAYS, "t": "Barca"},            # đã active → bỏ
    ]}])
    ext = LLMExtractor(client, relations=[PLAYS, TEAM])
    ops = ext.extract(_ex(before, after), BiTemporalGraph.from_triples(before), 0)
    assert ops == [
        Op(OpKind.INVALIDATE, "Messi", PLAYS, "Barca"),
        Op(OpKind.ADD, "Messi", PLAYS, "Inter"),
    ]
    assert ops[0].source == "llm" and ops[0].quote == "leaves Barca"
    assert ext.n_dropped == 3 and ext.n_calls == 1


def test_prompt_contains_text_relations_and_mentioned_edges(before, after):
    client = FakeLLMClient([{"ops": []}])
    LLMExtractor(client, relations=[PLAYS, TEAM]).extract(_ex(before, after), BiTemporalGraph.from_triples(before), 0)
    system, user = client.calls[0]
    assert "Messi leaves Barca" in user
    assert PLAYS in user and TEAM in user
    assert "(Messi, plays_for, Barca)" in user
    assert "ADD" in system and "INVALIDATE" in system


import json


def test_schema_restricts_relation_to_enum():
    ext = LLMExtractor(FakeLLMClient([]), relations=[PLAYS, TEAM])
    s = json.dumps(ext.schema.model_json_schema())
    assert f'"enum": ["{PLAYS}", "{TEAM}"]' in s


def test_prompt_has_few_shot_and_direction_rule(before, after):
    client = FakeLLMClient([{"ops": []}])
    LLMExtractor(client, relations=[PLAYS, TEAM]).extract(_ex(before, after), BiTemporalGraph.from_triples(before), 0)
    system, user = client.calls[0]
    assert "VÍ DỤ" in user and '"kind": "INVALIDATE"' in user
    assert "cùng chiều" in system


def test_long_edge_list_is_split_into_several_calls(before, after):
    """Số dòng cạnh vượt ngưỡng của một lệnh gọi → mỗi phần một lệnh gọi, kết quả gộp lại và bỏ trùng."""
    add = {"kind": "ADD", "h": "Messi", "r": PLAYS, "t": "Inter", "quote": "joins Inter"}
    cut = {"kind": "INVALIDATE", "h": "Messi", "r": PLAYS, "t": "Barca", "quote": "leaves Barca"}
    client = FakeLLMClient([{"ops": [cut, add]}, {"ops": [cut]}, {"ops": [add]}])
    ext = LLMExtractor(client, relations=[PLAYS, TEAM], max_edges_per_call=4)
    ops = ext.extract(_ex(before, after), BiTemporalGraph.from_triples(before), 0)
    assert ops == [Op(OpKind.INVALIDATE, "Messi", PLAYS, "Barca"), Op(OpKind.ADD, "Messi", PLAYS, "Inter")]
    assert ext.n_calls == 3 and ext.n_dropped == 0
    users = [user for _, user in client.calls]
    assert all("Messi leaves Barca" in u and "Messi, Barca, Inter" in u for u in users)      # phần nào cũng có tin và đủ tên
    assert "phần 1" in users[0] and "- Messi:" in users[0] and "- Barca:" not in users[0]
    assert "phần 2" in users[1] and "- Barca:" in users[1] and "- Messi:" not in users[1]


def test_short_edge_list_stays_one_call(before, after):
    client = FakeLLMClient([{"ops": []}])
    LLMExtractor(client, relations=[PLAYS, TEAM]).extract(_ex(before, after), BiTemporalGraph.from_triples(before), 0)
    assert len(client.calls) == 1 and "phần 1" not in client.calls[0][1]


def test_two_way_adds_the_reverse_edge_only_for_relations_stored_both_ways():
    """TEAM được lưu hai chiều trong KG → op TEAM được ghi thêm chiều ngược; PLAYS lưu một chiều → giữ nguyên."""
    kg = {("Messi", PLAYS, "Barca"), ("Pedri", PLAYS, "Barca"), ("Pedri", TEAM, "Messi"), ("Messi", TEAM, "Pedri"),
          ("Lautaro", PLAYS, "Inter")}
    ex = Example(0, "trade", "2021", "Messi leaves Barca and joins Inter with Lautaro.", ["Messi", "Barca", "Inter", "Lautaro"],
                 kg, kg)
    answer = {"ops": [{"kind": "INVALIDATE", "h": "Messi", "r": PLAYS, "t": "Barca"},
                      {"kind": "INVALIDATE", "h": "Pedri", "r": TEAM, "t": "Messi"},
                      {"kind": "ADD", "h": "Messi", "r": TEAM, "t": "Lautaro"}]}
    graph = BiTemporalGraph.from_triples(kg)
    plain = LLMExtractor(FakeLLMClient([answer]), relations=[PLAYS, TEAM]).extract(ex, graph, 0)
    assert len(plain) == 3
    ops = LLMExtractor(FakeLLMClient([answer]), relations=[PLAYS, TEAM], two_way=True).extract(ex, graph, 0)
    assert set(ops) == set(plain) | {Op(OpKind.INVALIDATE, "Messi", TEAM, "Pedri"), Op(OpKind.ADD, "Lautaro", TEAM, "Messi")}


def test_prompt_asks_for_both_changes_when_an_entity_moves(before, after):
    client = FakeLLMClient([{"ops": []}])
    LLMExtractor(client, relations=[PLAYS, TEAM]).extract(_ex(before, after), BiTemporalGraph.from_triples(before), 0)
    system, user = client.calls[0]
    assert "nơi cũ" in system and "nơi mới" in system
    assert "VÍ DỤ 2" in user and "đổi lại Barca nhận Lautaro" in user
