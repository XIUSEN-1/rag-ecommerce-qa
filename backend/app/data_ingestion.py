"""知识库数据导入

从 markdown 文件读取知识库内容，切片、嵌入、建立 FAISS 索引。
"""
import json
import logging
import numpy as np
import faiss
from pathlib import Path

from .config import settings
from .database import get_db, init_db
from .chunking import create_parent_chunks, create_child_chunks, parse_markdown_docs
from .embedding import EmbeddingModel

logger = logging.getLogger(__name__)


class FaissIndexManager:
    """FAISS 向量索引管理器

    构建、保存、加载和搜索 FAISS 索引（IndexFlatIP，内积 + 归一化 = 余弦相似度）。
    """

    def __init__(self):
        self.index: Optional[faiss.Index] = None
        self.id_map: dict[int, int] = {}  # faiss_id → child_chunk_id

    def build(self, embeddings: np.ndarray, child_ids: list[int]):
        """构建 FAISS 索引"""
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        self.id_map = {i: child_ids[i] for i in range(len(child_ids))}
        logger.info("FAISS index built: %d vectors, dim=%d", self.index.ntotal, dim)

    def save(self):
        """保存索引到磁盘"""
        path = Path(settings.faiss_index_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path))
        with open(settings.faiss_id_map_path, "w") as f:
            json.dump(self.id_map, f)
        logger.info("FAISS index saved to %s", path)

    def load(self):
        """从磁盘加载索引"""
        if not Path(settings.faiss_index_path).exists():
            raise FileNotFoundError("FAISS index not found. Run data ingestion first.")
        self.index = faiss.read_index(str(settings.faiss_index_path))
        with open(settings.faiss_id_map_path, "r") as f:
            self.id_map = {int(k): v for k, v in json.load(f).items()}
        logger.info("FAISS index loaded: %d vectors", self.index.ntotal)
        return self.index

    def search(self, query_emb: np.ndarray, k: int = 15) -> tuple[list[int], list[float]]:
        """检索 top-k 相似向量（配对过滤，确保分数与 ID 一一对应）"""
        scores, indices = self.index.search(query_emb, k)
        valid = [
            (self.id_map[idx], float(sc))
            for idx, sc in zip(indices[0], scores[0])
            if idx != -1
        ]
        child_ids = [v[0] for v in valid]
        scores = [v[1] for v in valid]
        return child_ids, scores


def ingest_knowledge_base():
    """主导入函数：解析 markdown → 切片 → 嵌入 → 构建 FAISS 索引"""
    logger.info("Starting knowledge base ingestion...")
    init_db()

    # 清空旧数据，防止重复导入
    with get_db() as db:
        db.execute("DELETE FROM child_chunks")
        db.execute("DELETE FROM parent_chunks")
        db.execute("DELETE FROM feedback")
        db.execute("DELETE FROM messages")
        db.execute("DELETE FROM sessions")
    logger.info("Cleared old data")

    embedder = EmbeddingModel()
    kb_dir = Path(settings.knowledge_base_dir)
    if not kb_dir.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_dir}")

    all_parents = []

    for md_file in sorted(kb_dir.glob("*.md")):
        logger.info("Processing: %s", md_file.name)
        docs = parse_markdown_docs(str(md_file))
        for doc in docs:
            parents = create_parent_chunks(
                doc["content"], doc["source_doc"],
                max_size=settings.parent_chunk_size,
                overlap=settings.parent_chunk_overlap,
            )
            all_parents.extend(parents)

    # 插入父块和子块到数据库
    with get_db() as db:
        for p in all_parents:
            cursor = db.execute(
                "INSERT INTO parent_chunks (content, source_doc) VALUES (?, ?)",
                (p["content"], p["source_doc"]),
            )
            parent_id = cursor.lastrowid

            children = create_child_chunks(
                p["content"], parent_id,
                chunk_size=settings.child_chunk_size,
                overlap=settings.child_chunk_overlap,
            )
            for c in children:
                db.execute(
                    "INSERT INTO child_chunks (parent_id, content, seq_order) VALUES (?, ?, ?)",
                    (c["parent_id"], c["content"], c["seq_order"]),
                )

    logger.info("Inserted %d parent chunks", len(all_parents))

    # 获取所有子块
    with get_db() as db:
        rows = db.execute(
            "SELECT id, content FROM child_chunks ORDER BY id"
        ).fetchall()
    child_ids = [r["id"] for r in rows]
    child_texts = [r["content"] for r in rows]
    logger.info("Created %d child chunks", len(child_ids))

    # 批量生成嵌入
    embeddings = embedder.encode(child_texts)
    logger.info("Generated embeddings, shape: %s", embeddings.shape)

    # 建立并保存 FAISS 索引
    index_mgr = FaissIndexManager()
    index_mgr.build(embeddings, child_ids)
    index_mgr.save()
    logger.info("Ingestion complete!")


if __name__ == "__main__":
    ingest_knowledge_base()
