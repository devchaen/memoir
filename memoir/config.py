"""설정. .env 및 MEMOIR_ 접두사 환경변수에서 로드한다."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="MEMOIR_", extra="ignore"
    )

    # 모델
    llm_model: str = "gpt-4o-mini"          # 논문 설정
    embed_model: str = "BAAI/bge-m3"        # 한국어 강점의 로컬 임베딩 (dim=1024)
    embed_dim: int = 1024

    # 저장 경로
    data_dir: Path = Path("data")

    # 논문 하이퍼파라미터
    recent_window: int = 10   # m: 추출 시 참조할 최근 메시지 수
    top_similar: int = 10     # s: 갱신 시 비교할 유사 메모리 수

    # 요약 갱신 주기 (턴 수)
    summary_refresh_every: int = 6

    # 검색 기본값
    search_limit: int = 10

    # Phase 3: 쓰기 경로 (True면 백그라운드 큐에서 추출·갱신)
    async_write: bool = False

    # Phase 4: 그래프 메모리 (Mem0^g)
    graph_enabled: bool = True
    graph_backend: str = "networkx"        # "networkx" | "neo4j"
    node_threshold: float = 0.85           # 논문의 t: 노드 해소 유사도
    triplet_threshold: float = 0.45        # 의미적 트리플릿 검색 임계값
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "memoir-dev"


settings = Settings()
