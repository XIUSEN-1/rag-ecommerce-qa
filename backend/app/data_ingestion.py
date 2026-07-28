import json
import os
import pickle
import numpy as np
import faiss
from pathlib import Path
from typing import Optional

from .config import settings
from .database import get_db, init_db
from .chunking import create_parent_chunks, create_child_chunks, parse_markdown_docs
from .embedding import EmbeddingModel


class FaissIndexManager:
    def __init__(self):
        self.index: Optional[faiss.Index] = None
        self.id_map: dict[int, int] = {}  # faiss_id -> child_chunk_id

    def build(self, embeddings: np.ndarray, child_ids: list[int]):
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        self.id_map = {i: child_ids[i] for i in range(len(child_ids))}

    def save(self):
        path = Path(settings.faiss_index_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path))
        with open(settings.faiss_id_map_path, 'w') as f:
            json.dump(self.id_map, f)
        print(f"[FAISS] Index saved to {path}")

    def load(self):
        if not Path(settings.faiss_index_path).exists():
            raise FileNotFoundError("FAISS index not found. Run data ingestion first.")
        self.index = faiss.read_index(str(settings.faiss_index_path))
        with open(settings.faiss_id_map_path, 'r') as f:
            self.id_map = {int(k): v for k, v in json.load(f).items()}
        print(f"[FAISS] Index loaded, size: {self.index.ntotal}")
        return self.index

    def search(self, query_emb: np.ndarray, k: int = 15) -> tuple[list[int], list[float]]:
        scores, indices = self.index.search(query_emb, k)
        child_ids = [self.id_map[idx] for idx in indices[0] if idx != -1]
        return child_ids, scores[0].tolist()


def ingest_knowledge_base():
    """将知识库文档切片、嵌入、存入 FAISS 和 SQLite"""
    print("[Ingest] Starting knowledge base ingestion...")
    init_db()

    embedder = EmbeddingModel()
    kb_dir = Path(settings.knowledge_base_dir)
    if not kb_dir.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_dir}")

    all_parents = []

    for md_file in sorted(kb_dir.glob("*.md")):
        print(f"[Ingest] Processing: {md_file.name}")
        docs = parse_markdown_docs(str(md_file))
        for doc in docs:
            parents = create_parent_chunks(
                doc["content"], doc["source_doc"],
                max_size=settings.parent_chunk_size,
                overlap=settings.parent_chunk_overlap
            )
            all_parents.extend(parents)

    # 插入父块和子块
    with get_db() as db:
        for p in all_parents:
            cursor = db.execute(
                "INSERT INTO parent_chunks (content, source_doc) VALUES (?, ?)",
                (p["content"], p["source_doc"])
            )
            parent_id = cursor.lastrowid

            children = create_child_chunks(
                p["content"], parent_id,
                chunk_size=settings.child_chunk_size,
                overlap=settings.child_chunk_overlap
            )
            for c in children:
                db.execute(
                    "INSERT INTO child_chunks (parent_id, content, seq_order) VALUES (?, ?, ?)",
                    (c["parent_id"], c["content"], c["seq_order"])
                )

    print(f"[Ingest] Inserted {len(all_parents)} parent chunks")

    # 批量获取所有子块 ID
    with get_db() as db:
        rows = db.execute(
            "SELECT id, content FROM child_chunks ORDER BY id"
        ).fetchall()
    child_ids = [r["id"] for r in rows]
    child_texts = [r["content"] for r in rows]
    print(f"[Ingest] Created {len(child_ids)} child chunks")

    # 批量生成嵌入
    embeddings = embedder.encode(child_texts)
    print(f"[Ingest] Generated embeddings, shape: {embeddings.shape}")

    # 建立 FAISS 索引
    index_mgr = FaissIndexManager()
    index_mgr.build(embeddings, child_ids)
    index_mgr.save()
    print("[Ingest] Ingestion complete!")


if __name__ == "__main__":
    ingest_knowledge_base()
