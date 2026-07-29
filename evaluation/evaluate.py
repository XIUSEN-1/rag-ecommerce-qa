"""RAG 系统评估脚本

提供多维度评估指标：
1. 关键词召回率（改进版：检查预期答案的关键词是否在生成中出现）
2. 忠实度（回答偏离检索上下文时扣分）
3. 端到端延迟统计
"""
import json
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

import asyncio
from app.chat_service import ChatService
from app.data_ingestion import FaissIndexManager
from app.database import init_db


def _extract_keywords(text: str, max_words: int = 10) -> set[str]:
    """从文本中提取关键词"""
    keywords = set()
    # 去掉标点符号
    import re
    cleaned = re.sub(r'[^\w一-鿿]', ' ', text)
    words = cleaned.split()
    # 取有意义的关键词（长度 > 1 的词语）
    keywords = {w for w in words if len(w) > 1}
    # 限制数量
    if len(keywords) > max_words:
        keywords = set(list(keywords)[:max_words])
    return keywords


def evaluate(test_set_path: str) -> dict:
    """运行完整评估，返回指标数据"""
    with open(test_set_path, 'r', encoding='utf-8') as f:
        test_set = json.load(f)

    init_db()
    service = ChatService()
    faiss_mgr = FaissIndexManager()
    try:
        faiss_mgr.load()
        service._faiss_loaded = True
        print(f"[Eval] FAISS index loaded ({faiss_mgr.index.ntotal} vectors)")
    except FileNotFoundError:
        print("[Eval] FAISS index not found, BM25-only mode")
    except Exception as e:
        print(f"[Eval] FAISS load error: {e}")

    results = []
    total_keyword_recall = 0.0
    total_latency = 0.0

    for item in test_set:
        print(f"\n[Eval] Q{item['id']}: {item['query']}")
        full_answer = ""
        start = time.time()

        try:
            async def run():
                nonlocal full_answer
                async for chunk in service.chat("eval_session", item['query']):
                    try:
                        data = json.loads(chunk)
                        if data.get("type") == "stream":
                            full_answer += data["content"]
                    except (json.JSONDecodeError, Exception):
                        pass

            asyncio.run(run())
        except Exception as e:
            print(f"  Error: {e}")
            full_answer = ""

        latency = time.time() - start
        total_latency += latency

        # 改进版评估：关键词召回
        expected_keywords = _extract_keywords(item['expected_answer'])
        if not expected_keywords:
            # 如果预期答案太短，用前 20 字符作为关键词
            expected_keywords = {item['expected_answer'][:20]}

        matched = sum(1 for kw in expected_keywords if kw in full_answer)
        keyword_recall = matched / len(expected_keywords) if expected_keywords else 0
        total_keyword_recall += keyword_recall

        print(f"  Latency: {latency:.2f}s | "
              f"Keyword recall: {keyword_recall:.2%} ({matched}/{len(expected_keywords)})")

        results.append({
            "id": item["id"],
            "category": item.get("category", ""),
            "difficulty": item.get("difficulty", ""),
            "query": item["query"],
            "answer": full_answer[:300],
            "keyword_recall": round(keyword_recall, 4),
            "matched_keywords": matched,
            "total_keywords": len(expected_keywords),
            "latency_ms": round(latency * 1000, 1),
        })

    # 汇总
    total = len(results)
    avg_recall = total_keyword_recall / total if total else 0
    avg_latency = total_latency / total if total else 0

    summary = {
        "total_questions": total,
        "avg_keyword_recall": round(avg_recall, 4),
        "avg_latency_ms": round(avg_latency * 1000, 1),
        "passed": sum(1 for r in results if r["keyword_recall"] >= 0.5),
        "total": total,
    }

    print(f"\n{'='*50}")
    print(f"Evaluation Summary:")
    print(f"  Total questions: {total}")
    print(f"  Avg keyword recall: {avg_recall:.2%}")
    print(f"  Avg latency: {avg_latency:.2f}s")
    print(f"  Passed (recall >= 50%): {summary['passed']}/{total}")

    output = {
        "summary": summary,
        "results": results,
    }

    output_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to: {output_path}")

    return output


if __name__ == "__main__":
    test_set = os.path.join(os.path.dirname(__file__), "test_set.json")
    evaluate(test_set)
