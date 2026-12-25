"""检索评测：用一组带预期来源的问题，计算 Hit@1 / Hit@4。

用法：python scripts/eval_retrieval.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from rag.vector_store import VectorStoreService  # noqa: E402
from utils.config_handler import chroma_conf  # noqa: E402

# (问题, 期望命中的来源文件关键字列表)
CASES = [
    ("Transformer 的自注意力公式是什么", ["04-Transformer"]),
    ("BatchNorm 和 LayerNorm 的区别", ["01-深度学习基础", "09-常见问答"]),
    ("反向传播是怎么计算梯度的", ["01-深度学习基础", "09-常见问答"]),
    ("LSTM 的遗忘门有什么作用", ["03-循环神经网络"]),
    ("GAN 为什么会模式崩溃", ["05-生成模型", "09-常见问答"]),
    ("VAE 的重参数化技巧", ["05-生成模型"]),
    ("扩散模型的前向加噪过程", ["05-生成模型"]),
    ("PPO 的裁剪目标", ["06-强化学习"]),
    ("RAG 的检索流程", ["07-RAG与AI-Agent"]),
    ("目标检测中的 IoU 和 mAP", ["02-卷积神经网络", "09-常见问答"]),
    ("深度学习入门的学习路线", ["00-知识地图", "08-评估部署"]),
]

NEGATIVE_CASES = ["如何做红烧肉", "今天天气怎么样"]


def main() -> None:
    vs = VectorStoreService()
    k = int(chroma_conf.get("k", 4))
    hit1 = 0
    hit4 = 0
    thresholds = float(chroma_conf.get("score_threshold", 0.0) or 0.0)

    print(f"k={k}, score_threshold={thresholds}")
    print("-" * 80)
    for query, expected in CASES:
        results = [
            (doc, score)
            for doc, score in vs.similarity_search_with_rel_scores(query, k=k)
            if score >= thresholds
        ]
        sources = [os.path.basename(str(doc.metadata.get("source", ""))) for doc, _ in results]
        ok1 = bool(sources) and any(e in sources[0] for e in expected)
        okk = any(any(e in s for e in expected) for s in sources)
        hit1 += int(ok1)
        hit4 += int(okk)
        print(f"[{'HIT' if ok1 else 'MISS'}] {query}")
        print("      " + " | ".join(f"{s}:{sc:.3f}" for (_, sc), s in zip(results, sources)))

    print("-" * 80)
    print(f"Hit@1 = {hit1}/{len(CASES)} = {hit1 / len(CASES):.1%}")
    print(f"Hit@{k} = {hit4}/{len(CASES)} = {hit4 / len(CASES):.1%}")
    print("无关问题（应被阈值过滤）：")
    for query in NEGATIVE_CASES:
        results = [
            (doc, score)
            for doc, score in vs.similarity_search_with_rel_scores(query, k=k)
            if score >= thresholds
        ]
        print(f"  {query} -> {len(results)} 条结果")


if __name__ == "__main__":
    main()
