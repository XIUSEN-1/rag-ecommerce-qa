import os
import numpy as np
from sentence_transformers import SentenceTransformer
from .config import settings


BGE_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


def _resolve_model_path(model_name: str) -> str:
    """优先从本地缓存加载模型，避免联网"""
    for cache_dir, repo_style in [
        (os.path.join(os.path.expanduser("~"), ".cache", "modelscope", "models"),
         lambda n: n.replace("/", "--")),
        (os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub"),
         lambda n: f"models--{n.replace('/', '--')}"),
    ]:
        for snap_name in ["master", "main"]:
            model_path = os.path.join(cache_dir, repo_style(model_name), "snapshots", snap_name)
            if os.path.exists(os.path.join(model_path, "pytorch_model.bin")):
                print(f"[Embedding] Found model in local cache: {model_path}")
                return model_path
    print(f"[Embedding] Local cache not found, using model name: {model_name}")
    return model_name


class EmbeddingModel:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
        return cls._instance

    def load(self):
        if self._model is None:
            model_path = _resolve_model_path(settings.embedding_model_name)
            if model_path != settings.embedding_model_name:
                os.environ["TRANSFORMERS_OFFLINE"] = "1"
                os.environ["HF_HUB_OFFLINE"] = "1"
            print(f"[Embedding] Loading model from: {model_path}")
            self._model = SentenceTransformer(
                model_path,
                trust_remote_code=True
            )
            print("[Embedding] Model loaded successfully")
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        model = self.load()
        # 分批处理，避免 Windows 多进程死锁
        batch_size = 200
        all_embs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            embs = model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
            all_embs.append(np.array(embs, dtype=np.float32))
        return np.vstack(all_embs)

    def encode_query(self, text: str) -> np.ndarray:
        model = self.load()
        prefixed_text = f"{BGE_QUERY_PREFIX}{text}"
        embedding = model.encode(
            prefixed_text,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return np.array([embedding], dtype=np.float32)
