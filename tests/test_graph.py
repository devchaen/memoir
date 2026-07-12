"""그래프 파이프라인(Phase 4) 테스트 — 노드 해소, 충돌 무효화, 격리, 이중 검색."""

import pytest

from memoir.graph.networkx_store import NetworkXGraphStore
from memoir.graph.pipeline import GraphMemory
from tests.fakes import FakeEmbedder, ScriptedLLM


def make_graph(llm, embedder=None):
    emb = embedder or FakeEmbedder()
    return GraphMemory(NetworkXGraphStore(path=None), llm, emb, triplet_threshold=0.0)


TRIPLET_커피 = {
    "source": "사용자", "source_type": "Person",
    "relation": "prefers", "target": "디카페인", "target_type": "Concept",
}


async def test_add_triplet_creates_nodes_and_edge():
    llm = ScriptedLLM(
        json_responses=[
            {"entities": [{"name": "사용자", "type": "Person"}, {"name": "디카페인", "type": "Concept"}]},
            {"triplets": [TRIPLET_커피]},
            # 신규 노드라 기존 엣지 없음 → 충돌 검사 스킵
        ]
    )
    g = make_graph(llm)
    events = await g.process_facts(["사용자는 디카페인을 선호한다"], "u1", "2026-07-12")

    assert [e.kind for e in events] == ["add"]
    edges = g.get_all("u1")
    assert len(edges) == 1
    assert edges[0].text() == "(사용자)-[prefers]->(디카페인)"


async def test_node_resolution_reuses_existing_node():
    """같은 이름의 엔티티는 새 노드를 만들지 않고 재사용 (노드 해소)."""
    llm = ScriptedLLM(
        json_responses=[
            {"entities": [{"name": "사용자", "type": "Person"}, {"name": "수영", "type": "Concept"}]},
            {"triplets": [{"source": "사용자", "source_type": "Person", "relation": "learns", "target": "수영", "target_type": "Concept"}]},
            {"entities": [{"name": "사용자", "type": "Person"}, {"name": "한강", "type": "Location"}]},
            {"triplets": [{"source": "사용자", "source_type": "Person", "relation": "runs_at", "target": "한강", "target_type": "Location"}]},
            {"invalidate": []},  # 두 번째 트리플릿: 기존 엣지 있으므로 충돌 검사 발생
        ]
    )
    g = make_graph(llm)
    await g.process_facts(["사용자는 수영을 배운다"], "u1", "2026-07-01")
    await g.process_facts(["사용자는 한강에서 달린다"], "u1", "2026-07-05")

    nodes = g.store.nodes("u1")
    assert len(nodes) == 3  # 사용자(재사용), 수영, 한강 — 사용자 중복 생성 없음
    assert len(g.get_all("u1")) == 2


async def test_conflict_invalidates_old_edge():
    """모순 관계 도착 → 기존 엣지 valid=false, 새 엣지 추가 (temporal reasoning 보존)."""
    llm = ScriptedLLM(
        json_responses=[
            {"entities": [{"name": "사용자", "type": "Person"}, {"name": "서울", "type": "Location"}]},
            {"triplets": [{"source": "사용자", "source_type": "Person", "relation": "lives_in", "target": "서울", "target_type": "Location"}]},
        ]
    )
    g = make_graph(llm)
    await g.process_facts(["사용자는 서울에 산다"], "u1", "2026-05-01")
    old_edge_id = g.get_all("u1")[0].id

    llm.json_responses.extend(
        [
            {"entities": [{"name": "사용자", "type": "Person"}, {"name": "부산", "type": "Location"}]},
            {"triplets": [{"source": "사용자", "source_type": "Person", "relation": "lives_in", "target": "부산", "target_type": "Location"}]},
            {"invalidate": [old_edge_id]},
        ]
    )
    events = await g.process_facts(["사용자는 부산으로 이사했다"], "u1", "2026-07-01")

    assert [e.kind for e in events] == ["invalidate", "add"]
    valid = g.get_all("u1")
    assert len(valid) == 1 and valid[0].target == "부산"
    # 무효화된 엣지도 이력으로 보존되어야 함
    all_edges = g.get_all("u1", valid_only=False)
    assert len(all_edges) == 2


async def test_graph_user_isolation():
    llm = ScriptedLLM(
        json_responses=[
            {"entities": [{"name": "사용자", "type": "Person"}, {"name": "등산", "type": "Concept"}]},
            {"triplets": [{"source": "사용자", "source_type": "Person", "relation": "prefers", "target": "등산", "target_type": "Concept"}]},
        ]
    )
    g = make_graph(llm)
    await g.process_facts(["사용자는 등산을 좋아한다"], "alice", "2026-07-01")

    assert g.get_all("bob") == []
    assert g.store.nodes("bob") == []


async def test_semantic_search_finds_triplet():
    embedder = FakeEmbedder(
        similar_groups=[{"사용자 prefers 디카페인", "요즘 커피 어떻게 마셔?"}]
    )
    llm = ScriptedLLM(
        json_responses=[
            {"entities": [{"name": "사용자", "type": "Person"}, {"name": "디카페인", "type": "Concept"}]},
            {"triplets": [TRIPLET_커피]},
            {"entities": []},  # 쿼리 엔티티 추출 (entity-centric은 매칭 없음)
        ]
    )
    g = GraphMemory(NetworkXGraphStore(path=None), llm, embedder, triplet_threshold=0.99)
    await g.process_facts(["사용자는 디카페인을 선호한다"], "u1", "2026-07-12")

    edges = await g.search("요즘 커피 어떻게 마셔?", "u1")
    assert len(edges) == 1 and edges[0].target == "디카페인"


async def test_duplicate_triplet_not_added():
    responses = [
        {"entities": [{"name": "사용자", "type": "Person"}, {"name": "디카페인", "type": "Concept"}]},
        {"triplets": [TRIPLET_커피]},
    ]
    llm = ScriptedLLM(json_responses=responses.copy())
    g = make_graph(llm)
    await g.process_facts(["사용자는 디카페인을 선호한다"], "u1", "2026-07-12")

    llm.json_responses.extend(responses + [{"invalidate": []}])
    events = await g.process_facts(["사용자는 디카페인을 선호한다"], "u1", "2026-07-13")

    assert events == []  # 중복 추가 없음
    assert len(g.get_all("u1")) == 1
