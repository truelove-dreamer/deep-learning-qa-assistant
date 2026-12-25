"""环境自检：检查模型配置、密钥、向量库与一次最小问答。"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.factory import describe_models, get_chat_model, get_embedding_model  # noqa: E402
from utils.config_handler import chroma_conf  # noqa: E402
from utils.path_tool import get_abs_path  # noqa: E402


def main() -> None:
    print("=" * 60)
    print("深度学习知识问答助手 - 环境自检")
    print("=" * 60)
    print("模型配置：", describe_models())
    print("知识库目录：", get_abs_path(chroma_conf["data_path"]))

    ok = True

    try:
        vec = get_embedding_model().embed_query("深度学习")
        print(f"[OK] 向量模型可用，向量维度：{len(vec)}")
    except Exception as e:
        ok = False
        print(f"[FAIL] 向量模型不可用：{e}")

    try:
        answer = get_chat_model().invoke("只回答数字：1+1=?")
        print(f"[OK] 对话模型可用，返回：{str(answer.content)[:80]}")
    except Exception as e:
        ok = False
        print(f"[FAIL] 对话模型不可用：{e}")

    try:
        from rag.vector_store import VectorStoreService

        vs = VectorStoreService()
        print(f"[OK] 向量库片段数：{vs.document_count()}")
        if vs.document_count() == 0:
            print("     提示：可运行 python scripts/build_kb.py 构建知识库。")
    except Exception as e:
        ok = False
        print(f"[FAIL] 向量库不可用：{e}")

    print("-" * 60)
    print("自检通过" if ok else "自检未通过，请根据上面的提示修复")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
