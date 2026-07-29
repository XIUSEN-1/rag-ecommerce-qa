import re

SENSITIVE_KEYWORDS = [
    "投诉", "举报", "法律", "起诉", "律师", "法院",
    "索赔", "赔偿", "监管", "工商", "315", "媒体曝光"
]


def detect_sensitive(query: str) -> bool:
    """检测敏感关键词"""
    for kw in SENSITIVE_KEYWORDS:
        if kw in query:
            return True
    return False


def wants_human(query: str) -> bool:
    """检测用户是否主动要求转人工"""
    patterns = [r"转人工", r"人工客服", r"找人工", r"活人", r"人工服务"]
    return any(re.search(p, query) for p in patterns)


def should_fallback(query: str, top_scores: list[float],
                    threshold: float = 0.6) -> dict:
    """判断是否需要人工兜底，返回决策结果"""
    reasons = []

    # 提前处理空检索结果
    if not top_scores:
        return {
            "need_fallback": True,
            "reasons": ["无检索结果"],
            "avg_score": 0.0
        }

    avg_score = sum(top_scores) / len(top_scores)
    is_sensitive = detect_sensitive(query)
    wants_manual = wants_human(query)
    low_score = avg_score < threshold

    if low_score:
        reasons.append(f"检索得分不足（平均分{avg_score:.2f} < {threshold}）")
    if is_sensitive:
        reasons.append("检测到敏感关键词")
    if wants_manual:
        reasons.append("用户主动要求转人工")

    need_fallback = low_score or is_sensitive or wants_manual or not top_scores

    return {
        "need_fallback": need_fallback,
        "reasons": reasons,
        "avg_score": avg_score
    }


FALLBACK_TEMPLATE = """抱歉，您的问题超出了我的知识范围。
我已为您登记了工单，我们的客服专员将在24小时内联系您。
您也可以拨打客服热线 400-xxx-xxxx 直接咨询。
📋 工单 #{ticket_id}"""


def generate_fallback_response(reasons: list[str]) -> dict:
    """生成兜底回复"""
    import hashlib
    import time
    ticket_id = hashlib.md5(str(time.time()).encode()).hexdigest()[:8]
    return {
        "answer": FALLBACK_TEMPLATE.format(ticket_id=ticket_id),
        "metadata": {
            "type": "fallback",
            "reasons": reasons,
            "ticket_id": f"TK-{ticket_id}"
        }
    }
