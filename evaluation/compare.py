import json
import subprocess
import sys
import os


def run_evaluation(label: str):
    """运行一次评测并返回结果"""
    print(f"\n{'='*50}")
    print(f"Running: {label}")
    print(f"{'='*50}")

    result = subprocess.run(
        [sys.executable, "evaluation/evaluate.py"],
        capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(__file__))
    )
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr[:500])

    # 读取结果
    results_path = "evaluation/results.json"
    if os.path.exists(results_path):
        with open(results_path, "r") as f:
            return json.load(f)
    return []


def compare():
    """比较对照组和实验组的评测结果"""
    print("\n准备进行 AB 对比评测...")
    print("注意：你需要先修改检索参数来模拟对照组（固定切片+纯向量检索）")
    print("然后再用最终方案跑一次实验组。")
    print()

    # 这里只是占位，实际对比需要手动修改配置运行两次
    baseline_path = "evaluation/baseline_results.json"
    enhanced_path = "evaluation/enhanced_results.json"

    if os.path.exists(baseline_path) and os.path.exists(enhanced_path):
        with open(baseline_path) as f:
            baseline = json.load(f)
        with open(enhanced_path) as f:
            enhanced = json.load(f)

        b_pass = sum(1 for r in baseline if r.get("has_keywords"))
        e_pass = sum(1 for r in enhanced if r.get("has_keywords"))
        b_total = len(baseline)
        e_total = len(enhanced)

        print(f"\n{'='*40}")
        print("AB 对比结果")
        print(f"{'='*40}")
        print(f"对照组（基础方案）: {b_pass}/{b_total} = {b_pass/b_total*100:.1f}%")
        print(f"实验组（本方案）:   {e_pass}/{e_total} = {e_pass/e_total*100:.1f}%")
        print(f"提升: {(e_pass/e_total - b_pass/b_total)*100:.1f}%")
    else:
        print("未找到对比结果文件。")
        print("请先运行一次基础方案：`python evaluation/evaluate.py`（对照组配置）")
        print("再运行一次增强方案：`python evaluation/evaluate.py`（实验组配置）")


if __name__ == "__main__":
    compare()
