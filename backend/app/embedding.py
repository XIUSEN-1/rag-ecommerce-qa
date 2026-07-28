import os
import numpy as np
from sentence_transformers import SentenceTransformer
from .config import settings


def _resolve_model_path(model_name: str) -> str:
    """优先从本地缓存加载模型，避免联网"""
    # 检查 ModelScope 缓存
    ms_path = os.path.join(
        os.path.expanduser("~"), ".cache", "modelscope", "models",
        model_name.replace("/", "--"), "snapshots", "master"
    )
    if os.path.exists(os.path.join(ms_path, "pytorch_model.bin")):
        print(f"[Embedding] Found model in ModelScope cache: {ms_path}")
        return ms_path
    # 检查 HuggingFace 缓存
    hf_path = os.path.join(
        os.path.expanduser("~"), ".cache", "huggingface", "hub",
        f"models--{model_name.replace('/', '--')}", "snapshots", "main"
    )
    if os.path.exists(os.path.join(hf_path, "pytorch_model.bin")):
        print(f"[Embedding] Found model in HF cache: {hf_path}")
        return hf_path
    # 回退到 model name（可能触发联网下载）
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
            print(f"[Embedding] Loading model from: {model_path}")
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["HF_HUB_OFFLINE"] = "1"
            self._model = SentenceTransformer(
                model_path,
                trust_remote_code=True
            )
            print("[Embedding] Model loaded successfully")
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        model = self.load()
        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return np.array(embeddings, dtype=np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        model = self.load()
        embedding = model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return np.array([embedding], dtype=np.float32)
