from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, create_model

from kgu.data import Example
from kgu.graph import BiTemporalGraph
from kgu.llm import LLMClient
from kgu.types import Op, OpKind


def make_ops_schema(relations: list[str]) -> type[BaseModel]:
    """Schema output với `r` là enum quan hệ → constrained decoding ép model chọn đúng ô quan hệ."""
    rel_type = Literal[tuple(relations)] if relations else str  # type: ignore[valid-type]
    op_out = create_model(
        "OpOut",
        kind=(Literal["ADD", "INVALIDATE"], ...),
        h=(str, ...), r=(rel_type, ...), t=(str, ...), quote=(str, ""),
    )
    return create_model("OpsOut", ops=(list[op_out], ...))


SYSTEM = """Bạn là bộ trích xuất thay đổi cho knowledge graph.
Cho một bản tin và các cạnh hiện có của những entity được nhắc tới, hãy liệt kê CHỈ những thay đổi
mà văn bản KHẲNG ĐỊNH TRỰC TIẾP:
- INVALIDATE (h, r, t): một cạnh ĐANG CÓ trong danh sách trở nên không còn đúng → chép nguyên cạnh đó.
- ADD (h, r, t): một cạnh mới được văn bản khẳng định.
Quy tắc:
- h và t PHẢI là tên entity y hệt trong danh sách entity. r PHẢI là một trong QUAN HỆ CHO PHÉP.
- Giữ cùng chiều (h, r, t) như các cạnh hiện có cùng loại quan hệ (vd nếu cạnh có dạng (Đội, <player>, Cầu_thủ)
  thì cạnh mới cũng là (Đội, <player>, Cầu_thủ)).
- Khi văn bản nói một entity chuyển từ nơi cũ sang nơi mới (rời đi, được nhận về, được trao đổi, bị thay thế), ghi ĐỦ CẢ HAI
  thay đổi: INVALIDATE cạnh đang có giữa entity đó với nơi cũ (xem trong danh sách cạnh hiện có của entity đó) và ADD cạnh
  với nơi mới. Trong một vụ trao đổi, entity đi theo chiều ngược lại cũng được ghi đủ hai thay đổi như vậy.
- Không bịa entity mới. Không suy diễn hệ quả gián tiếp (đồng đội, HLV...). Việc đó do bước sau làm.
- Với mỗi op, chép nguyên văn đoạn text làm căn cứ vào "quote".
- Nếu không có thay đổi nào được khẳng định, trả về ops rỗng."""

FEW_SHOT = """VÍ DỤ 1 (miền khác, chỉ minh họa định dạng):
Bản tin: Messi rời Barca để gia nhập Inter.
Entity: Messi, Barca, Inter. Cạnh hiện có của Messi: (Messi, plays_for, Barca)
Kết quả đúng:
{"ops": [
  {"kind": "INVALIDATE", "h": "Messi", "r": "plays_for", "t": "Barca", "quote": "Messi rời Barca"},
  {"kind": "ADD", "h": "Messi", "r": "plays_for", "t": "Inter", "quote": "gia nhập Inter"}
]}
VÍ DỤ 2 (một vụ trao đổi):
Bản tin: Inter nhận Pedri từ Barca, đổi lại Barca nhận Lautaro.
Entity: Inter, Pedri, Barca, Lautaro. Cạnh hiện có: (Pedri, plays_for, Barca), (Lautaro, plays_for, Inter)
Kết quả đúng:
{"ops": [
  {"kind": "INVALIDATE", "h": "Pedri", "r": "plays_for", "t": "Barca", "quote": "nhận Pedri từ Barca"},
  {"kind": "ADD", "h": "Pedri", "r": "plays_for", "t": "Inter", "quote": "Inter nhận Pedri"},
  {"kind": "INVALIDATE", "h": "Lautaro", "r": "plays_for", "t": "Inter", "quote": "đổi lại Barca nhận Lautaro"},
  {"kind": "ADD", "h": "Lautaro", "r": "plays_for", "t": "Barca", "quote": "Barca nhận Lautaro"}
]}
"""


class LLMExtractor:
    """LLM #1: text + ngữ cảnh entity → ops tường minh."""

    def __init__(self, client: LLMClient, relations: list[str], max_edges_per_entity: int = 40,
                 max_edges_per_call: int = 120, two_way: bool = False) -> None:
        """max_edges_per_call: tin nhắc nhiều entity thì danh sách cạnh được chia thành nhiều lệnh gọi, mỗi lệnh gọi
        tối đa chừng này dòng cạnh (một dòng cạnh của NBA khoảng 30 token, khe ngữ cảnh 8192 token).
        two_way: quan hệ mà KG lưu theo cả hai chiều thì op được ghi thêm chiều ngược."""
        self.client, self.relations, self.max_edges = client, relations, max_edges_per_entity
        self.max_call_edges, self.two_way = max_edges_per_call, two_way
        self.schema = make_ops_schema(relations)
        self.n_dropped = 0

    @property
    def n_calls(self) -> int:
        return self.client.n_calls

    def _parts(self, ex: Example, graph: BiTemporalGraph, at: int) -> list[list[tuple[str, list]]]:
        """Chia các entity được nhắc thành từng phần sao cho số dòng cạnh của mỗi phần không vượt max_edges_per_call."""
        parts: list[list[tuple[str, list]]] = [[]]
        n = 0
        for e in ex.mentioned:
            edges = sorted(graph.edges_of(e, at))[: self.max_edges]
            if parts[-1] and n + len(edges) > self.max_call_edges:
                parts.append([])
                n = 0
            parts[-1].append((e, edges))
            n += len(edges)
        return parts

    def _prompt(self, ex: Example, part: list[tuple[str, list]], i: int, n_parts: int) -> str:
        lines = [FEW_SHOT, "BẢN TIN:", ex.text, "", "QUAN HỆ CHO PHÉP: " + ", ".join(self.relations),
                 "ENTITY (chỉ được dùng các tên này): " + ", ".join(ex.mentioned), ""]
        if n_parts > 1:
            lines += [f"Bản tin nhắc nhiều entity nên các cạnh hiện có được chia thành {n_parts} phần. Đây là phần {i + 1}: "
                      "chỉ liệt kê những thay đổi có dính tới ít nhất một entity: " + ", ".join(e for e, _ in part), ""]
        lines.append("CẠNH HIỆN CÓ CỦA TỪNG ENTITY:")
        for e, edges in part:
            lines.append(f"- {e}:")
            lines.extend(f"    ({h}, {r}, {t})" for h, r, t in edges)
            if not edges:
                lines.append("    (chưa có cạnh nào)")
        lines += ["", "Liệt kê các op ADD / INVALIDATE được văn bản khẳng định trực tiếp."]
        return "\n".join(lines)

    def _two_way_relations(self, ex: Example, graph: BiTemporalGraph, at: int) -> set[str]:
        """Quan hệ mà mọi cạnh đang có của các entity được nhắc đều có cạnh ngược lại trong KG."""
        seen: dict[str, bool] = {}
        for e in ex.mentioned:
            for h, r, t in graph.edges_of(e, at):
                seen[r] = seen.get(r, True) and graph.is_active((t, r, h), at)
        return {r for r, ok in seen.items() if ok}

    def extract(self, ex: Example, graph: BiTemporalGraph, at: int) -> list[Op]:
        parts = self._parts(ex, graph, at)
        known = graph.entities(at) | set(ex.mentioned)
        ops: list[Op] = []
        for i, part in enumerate(parts):
            out = self.client.complete_json(SYSTEM, self._prompt(ex, part, i, len(parts)), self.schema)
            for o in out.ops:
                triple = (o.h, o.r, o.t)
                active = graph.is_active(triple, at)
                valid = (
                    o.r in self.relations and o.h in known and o.t in known  # r vẫn kiểm tra: đường json_object không ép enum
                    and ((o.kind == "INVALIDATE" and active) or (o.kind == "ADD" and not active))
                )
                op = Op(OpKind(o.kind), o.h, o.r, o.t, source="llm", quote=o.quote) if valid else None
                if op is None:
                    self.n_dropped += 1
                elif op not in ops:
                    ops.append(op)
        if self.two_way:
            both = self._two_way_relations(ex, graph, at)
            for op in list(ops):
                active = graph.is_active((op.t, op.r, op.h), at)
                if op.r in both and op.h != op.t and active == (op.kind is OpKind.INVALIDATE):
                    rev = Op(op.kind, op.t, op.r, op.h, source="llm", quote=op.quote)
                    if rev not in ops:
                        ops.append(rev)
        return ops
