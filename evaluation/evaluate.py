import json
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

import time
from app.chat_service import ChatService
from app.data_ingestion import FaissIndexManager
from app.database import get_db, init_db


def evaluate(test_set_path: str):
    with open(test_set_path, 'r', encoding='utf-8') as f:
        test_set = json.load(f)

    # 初始化
    init_db()
    service = ChatService()
    faiss_mgr = FaissIndexManager()
    try:
        faiss_mgr.load()
        service._faiss_loaded = True
    except FileNotFoundError:
        print("FAISS index not found, skipping evaluation")
        return

    results = []
    for item in test_set:
        print(f"\nEvaluating Q{item['id']}: {item['query']}")
        full_answer = ""
        try:
            async def run():
                nonlocal full_answer
                async for chunk in service.chat("eval_session", item['query']):
                    import json as j
                    try:
                        data = j.loads(chunk.replace('data: ', ''))
                        if data.get("type") == "stream":
                            full_answer += data["content"]
                    except:
                        pass
            import asyncio
            asyncio.run(run())
        except Exception as e:
            print(f"  Error: {e}")
            full_answer = ""

        # 简单判断：是否包含预期关键词
        keywords = item['expected_answer'][:20]
        contains = keywords in full_answer

        results.append({
            "id": item["id"],
            "query": item["query"],
            "answer": full_answer[:200],
            "has_keywords": contains
        })
        print(f"  {'PASS' if contains else 'FAIL'} Contains keywords: {contains}")

    # 汇总
    total = len(results)
    passed = sum(1 for r in results if r["has_keywords"])
    print(f"\n{'='*40}")
    print(f"Evaluation Results: {passed}/{total} passed ({passed/total*100:.1f}%)")

    with open("evaluation/results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    evaluate("evaluation/test_set.json")
