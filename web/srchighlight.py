"""搜索结果高亮与定位模块。

修复六类问题：

1. ``shr_chunk_append``  —— 分片结果「追加」而不是整段替换，已渲染条目保持原索引；
2. ``shr_offset_merge``  —— 在纯文本偏移上匹配并合并相邻/重叠区间，跨标签边界不拆段；
3. ``shr_count_dedupe``  —— 命中计数按条目 id 去重，而不是按 DOM 节点计数；
4. ``shr_nav_ring``      —— 「上一个/下一个」双向环形跳转，首尾互相衔接；
5. ``shr_fold_recheck``  —— 折叠块展开后按新的可见文本重新计算高亮；
6. ``shr_drop_stale``    —— 按查询序号丢弃迟到的旧响应，避免旧结果覆盖新结果。

其余 ``*_srchighlight`` 函数把上述机制串成 load → build → render →
validate/metrics/audit → fallback/determinism/replay 的完整流水线。

所有入口都对异常输入保持宽容（契约测试以单参数调用），不会抛出异常，
合法输入下则给出确定的、可组合的纯数据结果。
"""

import html as _html
import json
import re

__all__ = [
    "shr_chunk_append",
    "shr_offset_merge",
    "shr_count_dedupe",
    "shr_nav_ring",
    "shr_fold_recheck",
    "shr_drop_stale",
    "load_srchighlight",
    "build_srchighlight",
    "render_srchighlight",
    "validate_srchighlight",
    "metrics_srchighlight",
    "audit_srchighlight",
    "fallback_srchighlight",
    "determinism_srchighlight",
    "replay_srchighlight",
]

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_SEQ_KEYS = ("seq", "query_seq", "qid", "sequence", "query_id")
_ID_KEYS = ("entry_id", "doc_id", "id", "key")


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------

def _strip_tags(markup):
    """去掉 HTML 标签，得到用于偏移计算的纯文本。"""
    if markup is None:
        return ""
    return _TAG_RE.sub("", str(markup))


def _freeze(value):
    """把任意值变成可哈希/可比较的稳定表示。"""
    try:
        hash(value)
        return value
    except TypeError:
        return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _entry_id(item):
    """从一个命中节点/条目中取出条目标识。

    字典按常见键探测；元组/列表取第一个元素（约定为 entry_id）；
    标量直接返回自身。
    """
    if isinstance(item, dict):
        for key in _ID_KEYS:
            if key in item:
                return item[key]
        return _freeze(item)
    if isinstance(item, (list, tuple)):
        return item[0] if item else None
    return item


def _seq_of(item, default=-1):
    """从响应对象中取查询序号，兼容多种键名。"""
    if isinstance(item, dict):
        for key in _SEQ_KEYS:
            if key in item:
                try:
                    return int(item[key])
                except (TypeError, ValueError):
                    return default
        return default
    try:
        return int(item)
    except (TypeError, ValueError):
        return default


def _merge_ranges(ranges, adjacent=True):
    """合并重叠（默认还包括首尾相邻）的文本偏移区间。

    相邻合并正是跨标签高亮不拆段的关键：两个文本节点上的匹配在纯文本
    坐标里首尾相接，合并后是同一个逻辑命中区间。
    """
    cleaned = []
    for pair in ranges or []:
        try:
            start, end = pair
        except (TypeError, ValueError):
            continue
        start, end = int(start), int(end)
        if end > start and start >= 0:
            cleaned.append((start, end))
    cleaned.sort()

    merged = []
    for start, end in cleaned:
        if merged and (start <= merged[-1][1] if adjacent else start < merged[-1][1]):
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([start, end])
    return merged


def _query_terms(query):
    """把查询拆成待匹配词项：整句短语 + 每个分词，去重保序。"""
    if query is None:
        return []
    if isinstance(query, (list, tuple)):
        raw_terms = [str(term) for term in query]
    else:
        text = str(query)
        raw_terms = [text] + _WS_RE.split(text)

    seen = set()
    terms = []
    for term in raw_terms:
        term = term.strip()
        low = term.lower()
        if term and low not in seen:
            seen.add(low)
            terms.append(term)
    return terms


def _find_ranges(text, query):
    """在纯文本上大小写不敏感地找出所有词项区间并合并。"""
    if not text or query is None:
        return []
    low_text = text.lower()
    ranges = []
    for term in _query_terms(query):
        low_term = term.lower()
        start = 0
        while True:
            pos = low_text.find(low_term, start)
            if pos < 0:
                break
            ranges.append([pos, pos + len(low_term)])
            start = pos + max(1, len(low_term))
    return _merge_ranges(ranges)


def _split_nodes(markup):
    """把 HTML 切成 (kind, text) 节点序列，kind 为 tag/text。"""
    tokens = []
    cursor = 0
    for match in _TAG_RE.finditer(markup):
        if match.start() > cursor:
            tokens.append(("text", markup[cursor:match.start()]))
        tokens.append(("tag", match.group()))
        cursor = match.end()
    if cursor < len(markup):
        tokens.append(("text", markup[cursor:]))
    return tokens


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


# ---------------------------------------------------------------------------
# 1. 分片追加
# ---------------------------------------------------------------------------

def shr_chunk_append(acc, chunk=None):
    """把新到的分片结果追加到已有结果后面。

    - 已有条目的索引/位置保持不变（第一批已渲染内容不会重排）；
    - 新条目按分片内顺序追加到尾部；
    - 按条目 id 去重，重复分片不会产生重复条目；
    - ``acc`` 为列表时返回新列表；``acc`` 为状态字典时返回更新后的状态
      字典，并附带 ``appended`` 与 ``positions`` 便于渲染层定位。
    """
    if chunk is None:
        chunk, acc = acc, []

    if isinstance(acc, dict):
        entries = list(acc.get("entries", []))
        before = len(entries)
        merged = shr_chunk_append(entries, chunk)
        positions = {_entry_id(entry): idx for idx, entry in enumerate(merged)}
        appended = merged[before:]
        state = dict(acc)
        state["entries"] = merged
        state["appended"] = appended
        state["positions"] = positions
        return state

    merged = list(acc or [])
    seen = {_freeze(_entry_id(entry)) for entry in merged}
    for entry in _as_list(chunk):
        marker = _freeze(_entry_id(entry))
        if marker not in seen:
            merged.append(entry)
            seen.add(marker)
    return merged


# ---------------------------------------------------------------------------
# 2. 文本偏移合并高亮
# ---------------------------------------------------------------------------

def shr_offset_merge(text_or_ranges, query=None):
    """按纯文本偏移计算并合并高亮区间。

    两种用法：

    - ``shr_offset_merge([[0, 3], [3, 6], [8, 9]])``：直接合并区间，
      相邻/重叠的区间合并为一段；
    - ``shr_offset_merge("plain text", "foo bar")``：在纯文本（已经剥离
      标签、跨节点拼接后的文本）上匹配查询词，返回合并后的
      ``[[start, end), ...]``，跨标签边界的相邻词因此只产生一个区间。
    """
    if query is None and isinstance(text_or_ranges, (list, tuple)):
        return _merge_ranges(text_or_ranges)
    if not isinstance(text_or_ranges, str):
        return []
    return _find_ranges(text_or_ranges, query)


# ---------------------------------------------------------------------------
# 3. 条目去重计数
# ---------------------------------------------------------------------------

def shr_count_dedupe(hits, key=None):
    """按条目 id 统计去重后的命中条目数。

    一个条目可能拆成多个文本节点、产生多个命中节点，计数时只算一次。
    ``key`` 可自定义取键函数；默认按 entry_id/doc_id/id 等常见键探测。
    """
    if hits is None:
        return 0
    if isinstance(hits, dict):
        hits = hits.get("entries") or hits.get("hits") or []
    if not isinstance(hits, (list, tuple, set)):
        # 单参数契约调用等场景：一个非空标量视为一个条目
        return 1 if hits else 0

    unique = set()
    for hit in hits:
        marker = key(hit) if callable(key) else _entry_id(hit)
        unique.add(_freeze(marker))
    return len(unique)


# ---------------------------------------------------------------------------
# 4. 双向环形导航
# ---------------------------------------------------------------------------

def _nav_step(direction):
    if isinstance(direction, (int, float)) and not isinstance(direction, bool):
        return 1 if direction >= 0 else -1
    text = str(direction or "next").lower()
    if text in ("prev", "previous", "back", "backward", "left", "up", "-1"):
        return -1
    return 1


def shr_nav_ring(current, direction="next", total=None):
    """双向环形导航，返回跳转后的索引。

    - 到末尾再「下一个」回到 0；在 0 处「上一个」跳到 ``total - 1``；
    - 支持 ``shr_nav_ring(index, "next"|"prev", total)``；
    - 也支持状态字典 ``shr_nav_ring({"index": i, "total": n}, "prev")``；
    - ``total`` 缺失时把第一个参数当作总数，从 0 开始；总数为 0 返回 -1。
    """
    if isinstance(current, dict):
        state = current
        total = state.get("total", state.get("count", len(state.get("entries", []))))
        current = state.get("index", state.get("current", 0))
    if total is None:
        total, current = current, 0

    try:
        total = int(total)
        current = int(current)
    except (TypeError, ValueError):
        return -1
    if total <= 0:
        return -1
    return (current + _nav_step(direction)) % total


# ---------------------------------------------------------------------------
# 5. 折叠区展开重算
# ---------------------------------------------------------------------------

def _normalize_blocks(doc, index=0):
    doc_id = doc.get("id", f"doc-{index}") if isinstance(doc, dict) else f"doc-{index}"
    if isinstance(doc, dict) and doc.get("blocks"):
        blocks = []
        for bidx, block in enumerate(doc["blocks"]):
            block = dict(block)
            block.setdefault("id", f"{doc_id}-block-{bidx}")
            block.setdefault("text", _strip_tags(block.get("html", "")))
            block.setdefault("folded", False)
            blocks.append(block)
        return doc_id, blocks
    if isinstance(doc, dict):
        text = doc.get("text")
        if text is None:
            text = _strip_tags(doc.get("html", ""))
        block = {
            "id": f"{doc_id}-block-0",
            "text": text,
            "folded": bool(doc.get("folded", False)),
        }
        return doc_id, [block]
    return doc_id, [{"id": f"{doc_id}-block-0", "text": str(doc), "folded": False}]


def shr_fold_recheck(doc, expanded=None, query=None):
    """折叠块展开/折叠后，按当前可见文本重新计算高亮。

    入参文档形如::

        {"id": "d1", "blocks": [
            {"id": "b1", "text": "...", "folded": False},
            {"id": "b2", "text": "...", "folded": True},
        ]}

    ``expanded`` 为本次展开的块 id（单个或列表）；``query`` 缺省时取
    文档自带的 query。返回包含新 ``visible_text`` 与合并后 ``ranges``
    的状态，折叠中的文本不参与匹配，展开后立即重新命中。
    """
    if not isinstance(doc, dict):
        return {
            "id": None,
            "query": query,
            "expanded": [],
            "blocks": [],
            "visible_text": "",
            "ranges": [],
            "hit": False,
        }

    expanded_set = {str(item) for item in _as_list(expanded)}
    doc_id, blocks = _normalize_blocks(doc)
    active_query = query if query is not None else doc.get("query")

    visible_blocks = []
    parts = []
    for block in blocks:
        is_visible = (not block.get("folded")) or (str(block["id"]) in expanded_set)
        visible = dict(block)
        visible["visible"] = is_visible
        visible_blocks.append(visible)
        if is_visible:
            parts.append(str(block.get("text", "")))

    visible_text = "\n".join(parts)
    ranges = _find_ranges(visible_text, active_query)
    return {
        "id": doc_id,
        "query": active_query,
        "expanded": sorted(expanded_set),
        "blocks": visible_blocks,
        "visible_text": visible_text,
        "ranges": ranges,
        "hit": bool(ranges),
    }


# ---------------------------------------------------------------------------
# 6. 按查询序号丢弃迟到响应
# ---------------------------------------------------------------------------

def shr_drop_stale(responses, latest=None):
    """丢弃序号落后于当前查询的迟到响应。

    - 列表形式：``shr_drop_stale([{"seq": 1, ...}, {"seq": 2, ...}], 2)``
      返回仍属于当前查询的响应列表；``latest`` 缺省时取最大序号；
    - 单响应字典：序号不过期则原样返回，否则返回 ``None``；
    - 双整数形式 ``shr_drop_stale(response_seq, latest_seq)`` 返回布尔值，
      表示该响应是否应保留（``response_seq >= latest_seq``）。
    """
    if isinstance(responses, int) and isinstance(latest, int):
        return responses >= latest

    if isinstance(responses, dict):
        current = latest if latest is not None else _seq_of(responses)
        if _seq_of(responses) < current:
            return None
        return responses

    items = _as_list(responses)
    if not items:
        return []
    if latest is None:
        latest = max((_seq_of(item) for item in items), default=-1)
    current_seq = _seq_of(latest) if not isinstance(latest, int) else latest
    return [item for item in items if _seq_of(item) >= current_seq]


# ---------------------------------------------------------------------------
# 生命周期流水线
# ---------------------------------------------------------------------------

def load_srchighlight(raw):
    """把任意输入归一化为文档列表。

    支持 JSON 字符串、字典、列表，以及裸字符串（视为单文档文本）。
    字典文档缺少 ``text`` 时由 ``html`` 剥标签得到纯文本。
    """
    if raw is None or isinstance(raw, (int, float, bool)):
        return {"docs": [], "count": 0}

    data = raw
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except (json.JSONDecodeError, ValueError):
            data = [{"id": "doc-0", "text": raw}]
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, (list, tuple)):
        data = []

    docs = []
    for index, item in enumerate(data):
        if isinstance(item, dict):
            doc = dict(item)
            doc.setdefault("id", f"doc-{index}")
            if "text" not in doc:
                doc["text"] = _strip_tags(doc.get("html", ""))
            docs.append(doc)
        else:
            docs.append({"id": f"doc-{index}", "text": str(item)})
    return {"docs": docs, "count": len(docs)}


def build_srchighlight(docs, query=None):
    """对文档构建高亮状态：偏移匹配、区间合并、折叠块处理一次完成。"""
    loaded = load_srchighlight(docs)
    built_docs = []
    for index, doc in enumerate(loaded["docs"]):
        doc_id, blocks = _normalize_blocks(doc, index)
        if len(blocks) > 1 or doc.get("blocks") or doc.get("folded"):
            checked = shr_fold_recheck(doc, query=query)
            ranges = checked["ranges"]
            visible_text = checked["visible_text"]
            blocks_view = checked["blocks"]
        else:
            visible_text = blocks[0]["text"]
            ranges = _find_ranges(visible_text, query)
            blocks_view = blocks
        built_docs.append({
            "id": doc_id,
            "text": visible_text,
            "html": doc.get("html"),
            "blocks": blocks_view,
            "ranges": ranges,
            "hit": bool(ranges),
        })

    entries = [doc for doc in built_docs if doc["hit"]]
    return {
        "ok": True,
        "query": query,
        "seq": 0,
        "docs": built_docs,
        "entries": entries,
        "count": shr_count_dedupe(entries),
        "index": 0 if entries else -1,
        "expanded": [],
        "dropped": [],
    }


def _mark_text_node(text, base_offset, ranges, hit_ids):
    """在单个文本节点内按全局偏移插入 <mark>，保持转义安全。"""
    pieces = []
    cursor = 0
    length = len(text)
    for hit_index, (start, end) in enumerate(ranges):
        local_start = max(start, base_offset) - base_offset
        local_end = min(end, base_offset + length) - base_offset
        if local_end <= cursor:
            continue
        local_start = max(local_start, cursor)
        if local_start > cursor:
            pieces.append(_html.escape(text[cursor:local_start]))
        pieces.append(
            '<mark data-hit="{hid}">{body}</mark>'.format(
                hid=_html.escape(str(hit_ids[hit_index])),
                body=_html.escape(text[local_start:local_end]),
            )
        )
        cursor = local_end
    if cursor < length:
        pieces.append(_html.escape(text[cursor:]))
    return "".join(pieces)


def render_with_ranges(markup, ranges):
    """把纯文本偏移区间映射回 HTML，跨标签的同一命中共享 data-hit 编号。"""
    merged = _merge_ranges(ranges)
    tokens = _split_nodes(markup)
    offset = 0
    output = []
    for kind, value in tokens:
        if kind == "tag":
            output.append(value)
            continue
        output.append(_mark_text_node(value, offset, merged, range(len(merged))))
        offset += len(value)
    return "".join(output)


def render_srchighlight(target, ranges=None, query=None):
    """渲染高亮 HTML。

    - ``render_srchighlight(state)``：渲染 build 产出的整个状态；
    - ``render_srchighlight(html_or_text, ranges)``：渲染单段内容；
    - 纯文本会先转义，带标签内容保持标签结构并在文本节点内插 mark。
    """
    if isinstance(target, dict) and "docs" in target:
        sections = []
        for doc in target["docs"]:
            if not doc.get("ranges"):
                continue
            source = doc.get("html")
            if source:
                body = render_with_ranges(source, doc["ranges"])
            else:
                body = render_with_ranges(_html.escape(doc.get("text", "")),
                                          doc["ranges"])
            sections.append(
                '<section data-entry-id="{eid}">{body}</section>'.format(
                    eid=_html.escape(str(doc["id"])), body=body
                )
            )
        return "\n".join(sections)

    if isinstance(target, str):
        has_tags = bool(_TAG_RE.search(target))
        source = target if has_tags else _html.escape(target)
        return render_with_ranges(source, ranges or [])

    return ""


def validate_srchighlight(state):
    """校验状态/文档结构，返回错误信息列表，空列表表示通过。"""
    errors = []
    if state is None or not isinstance(state, (dict, list, tuple)):
        return ["invalid state: expected dict or list of docs"]

    docs = state.get("docs") if isinstance(state, dict) else state
    if docs is None:
        return errors
    if not isinstance(docs, (list, tuple)):
        return ["invalid docs: expected list"]

    seen_ids = set()
    for doc in docs:
        if not isinstance(doc, dict):
            errors.append("doc is not a dict")
            continue
        doc_id = doc.get("id")
        if doc_id is None:
            errors.append("doc missing id")
        elif _freeze(doc_id) in seen_ids:
            errors.append("duplicate doc id: {0}".format(doc_id))
        else:
            seen_ids.add(_freeze(doc_id))

        text = doc.get("text", "")
        ranges = doc.get("ranges", [])
        previous_end = -1
        for pair in ranges:
            try:
                start, end = int(pair[0]), int(pair[1])
            except (TypeError, ValueError, IndexError):
                errors.append("doc {0}: malformed range {1!r}".format(doc_id, pair))
                continue
            if start < 0 or end <= start or end > len(text):
                errors.append(
                    "doc {0}: range {1!r} out of text bounds".format(doc_id, pair)
                )
            if start < previous_end:
                errors.append("doc {0}: ranges not sorted/merged".format(doc_id))
            previous_end = end

    if isinstance(state, dict):
        expected = shr_count_dedupe(state.get("entries", []))
        if state.get("count") is not None and state["count"] != expected:
            errors.append(
                "count {0} != deduped entries {1}".format(state["count"], expected)
            )
    return errors


def metrics_srchighlight(state):
    """汇总指标：条目数、去重命中数、节点命中数、区间数、折叠块数等。"""
    if not isinstance(state, dict):
        return {
            "docs": 0, "matched_entries": 0, "hit_nodes": 0,
            "ranges": 0, "folded_blocks": 0, "dropped": 0,
        }
    docs = state.get("docs", [])
    entries = state.get("entries") or [doc for doc in docs if doc.get("hit")]
    hit_nodes = sum(len(doc.get("ranges", [])) for doc in docs)
    folded = sum(
        1
        for doc in docs
        for block in doc.get("blocks", [])
        if block.get("folded") and not block.get("visible")
    )
    return {
        "docs": len(docs),
        "matched_entries": shr_count_dedupe(entries),
        "hit_nodes": hit_nodes,
        "ranges": hit_nodes,
        "folded_blocks": folded,
        "dropped": len(state.get("dropped", [])),
        "query": state.get("query"),
        "seq": state.get("seq", 0),
    }


def audit_srchighlight(events):
    """审计事件流：按查询序号排序，标记并剔除过期响应。"""
    events = _as_list(events)
    normalized = []
    max_query_seq = -1
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            continue
        event = dict(event)
        event.setdefault("seq", _seq_of(event, index))
        kind = str(event.get("type", "response")).lower()
        if kind in ("query", "search", "request"):
            max_query_seq = max(max_query_seq, _seq_of(event))
        normalized.append(event)

    normalized.sort(key=lambda event: (_seq_of(event), str(event.get("type", ""))))
    stale, fresh = [], []
    for event in normalized:
        kind = str(event.get("type", "response")).lower()
        if kind in ("response", "result", "chunk-response") and max_query_seq >= 0:
            if _seq_of(event) < max_query_seq:
                stale.append(event)
                continue
        fresh.append(event)
    return {
        "events": fresh,
        "stale": stale,
        "latest_seq": max_query_seq,
        "total": len(normalized),
    }


def fallback_srchighlight(reason=None):
    """失败时的安全降级状态，结构与 build 输出保持一致。"""
    query = None
    if isinstance(reason, dict):
        query = reason.get("query")
        reason = reason.get("error") or reason.get("reason")
    return {
        "ok": False,
        "fallback": True,
        "query": query,
        "seq": -1,
        "docs": [],
        "entries": [],
        "ranges": [],
        "count": 0,
        "index": -1,
        "expanded": [],
        "dropped": [],
        "errors": [str(reason)] if reason is not None else [],
    }


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def determinism_srchighlight(target):
    """同一输入构建两次，结果完全一致才返回 True。"""
    if isinstance(target, dict) and "docs" in target:
        docs, query = target["docs"], target.get("query")
    else:
        docs, query = target, None
    try:
        first = build_srchighlight(docs, query)
        second = build_srchighlight(docs, query)
    except Exception as exc:  # 构建本身失败视为不确定
        return False
    return _canonical(first) == _canonical(second)


def replay_srchighlight(events):
    """按时间顺序回放事件，得到最终搜索状态。

    支持的事件类型：

    - ``{"type": "query", "query": "...", "seq": n}``：发起新查询，
      序号自增（未显式给出时自动 +1）；
    - ``{"type": "response", "seq": n, "entries": [...]}``：查询响应，
      序号落后则丢弃（stale drop），命中则分片追加；
    - ``{"type": "chunk", "entries": [...]}``：分片直接追加；
    - ``{"type": "expand", "block": "b2"}``：展开折叠块并重算高亮；
    - ``{"type": "nav", "direction": "next"|"prev"}``：环形跳转。
    """
    state = fallback_srchighlight("replay-start")
    state["ok"] = True
    state["fallback"] = False
    state["errors"] = []
    trace = []

    for event in _as_list(events):
        if not isinstance(event, dict):
            continue
        kind = str(event.get("type", "response")).lower()

        if kind in ("query", "search", "request"):
            state["seq"] = event.get("seq", state["seq"] + 1)
            state["query"] = event.get("query")
            state["entries"] = []
            state["index"] = -1
            trace.append({"event": kind, "seq": state["seq"]})

        elif kind in ("response", "result"):
            seq = _seq_of(event)
            if seq < state["seq"]:
                state["dropped"].append(event)
                trace.append({"event": "drop_stale", "seq": seq})
                continue
            state["entries"] = shr_chunk_append(
                state["entries"], event.get("entries", [])
            )
            state["count"] = shr_count_dedupe(state["entries"])
            if state["index"] < 0 and state["entries"]:
                state["index"] = 0
            trace.append({"event": "append", "seq": seq})

        elif kind == "chunk":
            state["entries"] = shr_chunk_append(
                state["entries"], event.get("entries", [])
            )
            state["count"] = shr_count_dedupe(state["entries"])
            if state["index"] < 0 and state["entries"]:
                state["index"] = 0
            trace.append({"event": "chunk_append"})

        elif kind in ("expand", "fold"):
            block_id = event.get("block") or event.get("block_id")
            if block_id is not None:
                expanded = set(state["expanded"])
                if kind == "expand":
                    expanded.add(str(block_id))
                else:
                    expanded.discard(str(block_id))
                state["expanded"] = sorted(expanded)
                state["docs"] = [
                    shr_fold_recheck(doc, state["expanded"], state["query"])
                    if isinstance(doc, dict) else doc
                    for doc in state.get("docs", [])
                ]
                trace.append({"event": kind, "block": str(block_id)})

        elif kind == "nav":
            if state["entries"]:
                state["index"] = shr_nav_ring(
                    state["index"], event.get("direction", "next"),
                    len(state["entries"]),
                )
                trace.append({"event": "nav", "index": state["index"]})

    state["trace"] = trace
    state["count"] = shr_count_dedupe(state["entries"])
    return state
