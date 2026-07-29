"""BGE 嵌入模型封装

使用 BAAI/bge-large-zh-v1.5 或替代模型生成文本向量。
单例模式，支持分批编码避免 Windows 多进程死锁。
"""
import logging
import numpy as np
from sentence_transformers import SentenceTransformer
from .config import settings
from .model_utils import resolve_model_path, set_offline_mode

logger = logging.getLogger(__name__)

BGE_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


class EmbeddingModel:
    """BGE 嵌入模型（单例）

    用法：
        embedder = EmbeddingModel()
        emb = embedder.encode(texts)       # 批量编码
        q_emb = embedder.encode_query(q)   # 单条查询编码（自动加前缀）
    """
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
        return cls._instance

    def _get_device(self) -> str:
        """自动检测可用设备：CUDA > CPU"""
        try:
            import torch
            if torch.cuda.is_available():
                logger.info("Using CUDA device: %s", torch.cuda.get_device_name(0))
                return "cuda"
        except ImportError:
            pass
        return "cpu"

    def load(self):
        """加载模型（懒加载，首次调用时加载）"""
        if self._model is None:
            model_path = resolve_model_path(settings.embedding_model_name)
            if model_path != settings.embedding_model_name:
                set_offline_mode()
            device = self._get_device()
            logger.info("Loading embedding model from: %s (device=%s)", model_path, device)
            self._model = SentenceTransformer(
                model_path,
                device=device,
                trust_remote_code=True
            )
            logger.info("Embedding model loaded successfully")
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        """批量编码文本为向量，分批避免 Windows 多进程死锁

        参数:
            texts: 文本列表

        返回:
            (n, 1024) float32 的归一化向量矩阵（bge-large-zh 输出 1024 维）
        """
        model = self.load()
        batch_size = 200
        all_embs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embs = model.encode(
                batch, normalize_embeddings=True, show_progress_bar=False
            )
            all_embs.append(np.array(embs, dtype=np.float32))
        return np.vstack(all_embs)

    def encode_query(self, text: str) -> np.ndarray:
        """对单条查询编码，自动添加 BGE 查询前缀

        参数:
            text: 用户查询文本

        返回:
            (1, 1024) float32 的归一化查询向量
        """
        model = self.load()
        prefixed_text = f"{BGE_QUERY_PREFIX}{text}"
        embedding = model.encode(
            prefixed_text, normalize_embeddings=True, show_progress_bar=False
        )
        return np.array([embedding], dtype=np.float32)
