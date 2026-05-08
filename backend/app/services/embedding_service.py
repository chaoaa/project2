"""语义相似度服务。

【为什么需要语义相似度】
比对模型答案 vs 标准答案、检索结果 vs golden_context 时，
关键词匹配会漏掉同义改写：
- "不能申请" vs "无法申请" 关键词不命中，但语义一致
- 用 embedding 计算余弦相似度可解决此类问题

【两套实现 / 自动降级】
1. 优先：sentence-transformers + BAAI/bge-small-zh-v1.5
   - 中文 SOTA 小模型，约 100MB
   - 首次运行从 HuggingFace 自动下载
2. 兜底：字符 n-gram Jaccard 相似度
   - 不依赖外部模型，纯 Python
   - 精度低但能跑

【线程安全】
模型加载是 lazy 的，使用 threading.Lock 保证多线程下只加载一次。
"""
from __future__ import annotations

import threading
from typing import List, Optional

from app.config import settings
from app.utils.logger import logger


# 全局缓存
_model = None              # SentenceTransformer 实例
_model_lock = threading.Lock()  # 保证只加载一次
_load_failed = False       # 失败标记，避免反复尝试


def _try_load_model():
    """惰性加载 embedding 模型；失败则永久降级到字符级。

    使用"双重检查锁定"模式：
    1. 第一次检查（无锁）：fast path
    2. 加锁
    3. 第二次检查：避免重复加载
    """
    global _model, _load_failed
    if _model is not None or _load_failed:
        return _model
    with _model_lock:
        if _model is not None or _load_failed:
            return _model
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            logger.info(f"正在加载 embedding 模型：{settings.embedding_model}（首次加载会下载）")
            _model = SentenceTransformer(settings.embedding_model)
            logger.info("embedding 模型加载成功")
        except Exception as e:  # noqa: BLE001
            # 任何失败（导入失败 / 网络失败 / 模型不存在）都降级
            logger.warning(
                f"embedding 模型加载失败（{e}），将降级为字符级相似度。"
                f" 你可以 pip install sentence-transformers 并联网首次下载模型。"
            )
            _load_failed = True
            _model = None
    return _model


# ============================================================
# 兜底实现：字符 n-gram Jaccard 相似度
# ============================================================
def _char_ngrams(text: str, n: int = 2) -> set:
    """提取字符 n-gram 集合。

    "不能申请" → {"不能", "能申", "申请"}
    """
    text = (text or "").strip()
    if not text:
        return set()
    if len(text) < n:
        return {text}  # 太短直接整体作为一个 gram
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def _jaccard_similarity(a: str, b: str) -> float:
    """Jaccard 相似度 = |A ∩ B| / |A ∪ B|，范围 0~1。"""
    sa, sb = _char_ngrams(a, 2), _char_ngrams(b, 2)
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)  # 集合交集
    union = len(sa | sb)  # 集合并集
    return inter / union if union else 0.0


# ============================================================
# 对外接口
# ============================================================
def compute_similarity(text_a: Optional[str], text_b: Optional[str]) -> float:
    """计算两个文本的语义相似度，返回 0~1。

    Embedding 模式：余弦相似度（normalized embeddings 的点积）
    字符模式：Jaccard 相似度
    """
    if not text_a or not text_b:
        return 0.0
    model = _try_load_model()
    if model is None:
        return _jaccard_similarity(text_a, text_b)
    try:
        import numpy as np  # noqa: WPS433  延迟 import，没装 numpy 也能用 Jaccard

        # normalize_embeddings=True 让向量范数 = 1，
        # 这时点积就等于余弦相似度（速度更快）
        emb = model.encode([text_a, text_b], normalize_embeddings=True)
        sim = float(np.dot(emb[0], emb[1]))
        # 截断到 [0, 1]，处理浮点误差
        return max(0.0, min(1.0, sim))
    except Exception as e:  # noqa: BLE001
        # 单次调用失败不影响后续调用
        logger.warning(f"语义相似度计算失败，回退字符级：{e}")
        return _jaccard_similarity(text_a, text_b)


def compute_similarities(query: str, candidates: List[str]) -> List[float]:
    """批量计算 query 与多个候选的相似度。

    比循环调用 compute_similarity 快很多：
    - 一次 encode 调用编码所有文本
    - GPU 加速时优势明显
    """
    if not query or not candidates:
        return [0.0] * len(candidates)
    model = _try_load_model()
    if model is None:
        return [_jaccard_similarity(query, c) for c in candidates]
    try:
        import numpy as np  # noqa: WPS433

        all_texts = [query] + list(candidates)
        emb = model.encode(all_texts, normalize_embeddings=True)
        q = emb[0]
        # 对每个候选与 query 做点积
        return [max(0.0, min(1.0, float(np.dot(q, c)))) for c in emb[1:]]
    except Exception as e:  # noqa: BLE001
        logger.warning(f"批量相似度计算失败，回退字符级：{e}")
        return [_jaccard_similarity(query, c) for c in candidates]
