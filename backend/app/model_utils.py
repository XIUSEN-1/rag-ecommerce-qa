"""模型路径解析工具

统一管理 BGE Embedding 和 BGE-Reranker 的本地缓存查找逻辑。
搜索顺序：ModelScope 缓存 → HuggingFace 缓存 → 直接使用模型名（在线下载）
"""
import os
import logging

logger = logging.getLogger(__name__)


def resolve_model_path(model_name: str, min_size_bytes: int = 1024 * 1024) -> str:
    """在本地缓存中查找模型，返回路径或原模型名

    参数:
        model_name: 模型名称（如 "BAAI/bge-large-zh-v1.5"）
        min_size_bytes: 最小有效文件大小（默认 1MB，过滤不完整下载）

    返回:
        本地缓存路径（找到时）或原 model_name（未找到时）
    """
    cache_checks = [
        ("ModelScope", _check_modelscope_cache),
        ("HuggingFace", _check_hf_cache),
    ]

    for source_name, check_fn in cache_checks:
        model_path = check_fn(model_name)
        if model_path is None:
            continue
        # 验证关键权重文件存在且大小有效
        for weight_file in ["pytorch_model.bin", "model.safetensors"]:
            file_path = os.path.join(model_path, weight_file)
            if os.path.exists(file_path) and os.path.getsize(file_path) >= min_size_bytes:
                logger.info("Found %s model in %s cache: %s", model_name, source_name, model_path)
                return model_path
        # pytorch_model.bin 不存在时检查目录下是否有其他 .bin 文件
        has_valid_weight = False
        for fname in os.listdir(model_path):
            if fname.endswith((".bin", ".safetensors")):
                fpath = os.path.join(model_path, fname)
                if os.path.getsize(fpath) >= min_size_bytes:
                    has_valid_weight = True
                    break
        if has_valid_weight:
            logger.info("Found %s model in %s cache: %s", model_name, source_name, model_path)
            return model_path

    logger.warning("Local cache not found for %s, will use online", model_name)
    return model_name


def set_offline_mode():
    """设置环境变量，强制 transformers 使用离线模式"""
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"


def _check_modelscope_cache(model_name: str) -> str | None:
    """检查 ModelScope 缓存目录"""
    cache_dir = os.path.join(
        os.path.expanduser("~"), ".cache", "modelscope", "models"
    )
    repo_dir = model_name.replace("/", "--")
    for snap_name in ["master", "main"]:
        path = os.path.join(cache_dir, repo_dir, "snapshots", snap_name)
        if os.path.exists(path):
            return path
    return None


def _check_hf_cache(model_name: str) -> str | None:
    """检查 HuggingFace 缓存目录"""
    cache_dir = os.path.join(
        os.path.expanduser("~"), ".cache", "huggingface", "hub"
    )
    repo_dir = f"models--{model_name.replace('/', '--')}"
    for snap_name in ["master", "main"]:
        path = os.path.join(cache_dir, repo_dir, "snapshots", snap_name)
        if os.path.exists(path):
            return path
    return None
