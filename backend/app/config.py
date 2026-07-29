"""应用配置

优先从环境变量读取，兼容从项目根目录或 backend/ 目录启动。
所有数据路径默认相对于 project_root/data/，可通过 RAG_DATA_DIR 覆盖。
"""
import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


def _find_and_load_env() -> bool:
    """尝试从项目根目录加载 .env，兼容 backend/ 子目录启动

    搜索顺序：当前文件所在目录的父目录的父目录 → 当前工作目录
    """
    start = Path(__file__).resolve().parent.parent.parent  # backend/../.. → 项目根
    for candidate in [start, Path.cwd()]:
        env_path = candidate / ".env"
        if env_path.exists():
            from dotenv import load_dotenv
            load_dotenv(str(env_path), override=False)
            return True
    return False


def _clean_socks_proxy():
    """清理会阻塞 httpx 的 socks4/socks5 代理环境变量"""
    for key in list(os.environ):
        if key.lower() in ("all_proxy", "http_proxy", "https_proxy"):
            val = os.environ[key]
            if val and "socks" in val.lower():
                print(f"[Config] Removing socks proxy env: {key}={val}")
                del os.environ[key]


_clean_socks_proxy()
_env_loaded = _find_and_load_env()


class Settings(BaseSettings):
    """应用设置，所有值可通过环境变量覆盖"""

    model_config = SettingsConfigDict(
        env_file=".env" if not _env_loaded else None,
        extra="ignore",
    )

    # ── DeepSeek API ──
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"

    # ── 数据目录（默认：项目根目录下的 data/）──
    # 通过环境变量 RAG_DATA_DIR 覆盖，传入绝对路径或相对路径
    rag_data_dir: str = str(
        Path(__file__).resolve().parent.parent.parent / "data"
    )

    # ── 模型（名称或本地路径）──
    embedding_model_name: str = "BAAI/bge-large-zh-v1.5"
    reranker_model_name: str = "BAAI/bge-reranker-large"

    # ── 各数据文件路径（留空则自动基于 rag_data_dir 生成）──
    sqlite_path: str = ""
    faiss_index_path: str = ""
    faiss_id_map_path: str = ""
    knowledge_base_dir: str = ""

    # ── 切片参数 ──
    parent_chunk_size: int = 500
    parent_chunk_overlap: int = 50
    child_chunk_size: int = 200
    child_chunk_overlap: int = 30

    # ── 检索参数 ──
    vector_top_k: int = 15
    bm25_top_k: int = 15
    fusion_top_k: int = 25
    reranker_top_k: int = 10
    final_parent_top_k: int = 5
    vector_weight: float = 0.6
    bm25_weight: float = 0.4

    # ── 降级与限流 ──
    rate_limit_per_minute: int = 10

    # ── CORS ──
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:3000"]

    # ── 管理员 ──
    admin_key: str = "admin123"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 自动补全各文件路径
        data_dir = Path(self.rag_data_dir)
        if not self.sqlite_path:
            self.sqlite_path = str(data_dir / "rag.db")
        if not self.faiss_index_path:
            self.faiss_index_path = str(data_dir / "faiss_index.bin")
        if not self.faiss_id_map_path:
            self.faiss_id_map_path = str(data_dir / "faiss_id_map.json")
        if not self.knowledge_base_dir:
            self.knowledge_base_dir = str(data_dir / "knowledge_base")


settings = Settings()
