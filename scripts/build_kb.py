"""构建/更新深度学习知识库。

用法：
  python scripts/build_kb.py            # 增量入库（MD5 去重）
  python scripts/build_kb.py --reset    # 清空向量库与 MD5 记录后重建
"""

import os
import shutil
import sys

# 让脚本可以直接运行：把项目根目录加入 import 路径
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.config_handler import chroma_conf  # noqa: E402
from utils.path_tool import get_abs_path  # noqa: E402


def main() -> None:
    reset = "--reset" in sys.argv
    if reset:
        for rel in (chroma_conf["persist_directory"], chroma_conf["md5_hex_store"]):
            path = get_abs_path(rel)
            if os.path.isdir(path):
                shutil.rmtree(path)
                print(f"已删除：{path}")
            elif os.path.exists(path):
                os.remove(path)
                print(f"已删除：{path}")

    from rag.vector_store import VectorStoreService

    service = VectorStoreService()
    added = service.load_document()
    print(f"本次新增入库文件数：{added}")
    print(f"当前向量库片段数：{service.document_count()}")


if __name__ == "__main__":
    main()
