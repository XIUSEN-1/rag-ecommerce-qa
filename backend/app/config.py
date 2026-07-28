from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # DeepSeek API
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"

    # 模型路径（本地部署）
    embedding_model_name: str = "BAAI/bge-large-zh-v1.5"
    reranker_model_name: str = "BAAI/bge-reranker-large"

    # 数据库
    sqlite_path: str = "data/rag.db"

    # FAISS 索引路径
    faiss_index_path: str = "data/faiss_index.bin"
    faiss_id_map_path: str = "data/faiss_id_map.json"

    # 切片参数
    parent_chunk_size: int = 500
    parent_chunk_overlap: int = 50
    child_chunk_size: int = 200
    child_chunk_overlap: int = 30

    # 检索参数
    vector_top_k: int = 15
    bm25_top_k: int = 15
    fusion_top_k: int = 25
    reranker_top_k: int = 10
    final_parent_top_k: int = 5
    vector_weight: float = 0.6
    bm25_weight: float = 0.4

    # 降级与限流
    rate_limit_per_minute: int = 10

    # CORS
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:3000"]

    # 知识库数据目录
    knowledge_base_dir: str = "data/knowledge_base"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
