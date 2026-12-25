"""向量库服务：负责知识库文档的加载、MD5 去重与向量化入库。"""

import os

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from model.factory import get_embedding_model
from utils.config_handler import chroma_conf
from utils.file_handler import (
    get_file_md5_hex,
    listdir_with_allowed_type,
    pdf_loader,
    txt_loader,
)
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


class VectorStoreService:
    def __init__(self):
        self.vector_store = Chroma(
            collection_name=chroma_conf["collection_name"],
            embedding_function=get_embedding_model(),
            persist_directory=get_abs_path(chroma_conf["persist_directory"]),
        )
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_conf["chunk_size"],
            chunk_overlap=chroma_conf["chunk_overlap"],
            separators=chroma_conf["separators"],
            length_function=len,
        )

    def get_retriever(self):
        return self.vector_store.as_retriever(search_kwargs={"k": chroma_conf["k"]})

    def similarity_search_with_rel_scores(self, query: str, k: int | None = None):
        """返回 [(Document, 相关性分数)]，分数越高越相关。"""
        return self.vector_store.similarity_search_with_relevance_scores(
            query, k=k or chroma_conf["k"]
        )

    def document_count(self) -> int:
        try:
            return int(self.vector_store._collection.count())
        except Exception:
            return 0

    def load_document(self) -> int:
        """扫描知识库目录，将新增文档切分并写入向量库。

        使用 MD5 去重：已经入库的文件再次启动时会跳过。
        返回本次新入库的文件数。
        """
        md5_store = get_abs_path(chroma_conf["md5_hex_store"])

        def check_md5_hex(md5_for_check: str) -> bool:
            if not os.path.exists(md5_store):
                open(md5_store, "w", encoding="utf-8").close()
                return False
            with open(md5_store, "r", encoding="utf-8") as f:
                return any(line.strip() == md5_for_check for line in f)

        def save_md5_hex(md5_for_check: str) -> None:
            with open(md5_store, "a", encoding="utf-8") as f:
                f.write(md5_for_check + "\n")

        def get_file_documents(read_path: str) -> list[Document]:
            lower = read_path.lower()
            if lower.endswith((".txt", ".md")):
                return txt_loader(read_path)
            if lower.endswith(".pdf"):
                return pdf_loader(read_path)
            return []

        data_path = get_abs_path(chroma_conf["data_path"])
        allowed_files_path = listdir_with_allowed_type(
            data_path, tuple(chroma_conf["allowed_knowledge_file_type"])
        )
        if not allowed_files_path:
            logger.warning(f"[加载知识库]{data_path} 下没有可加载的文档")
            return 0

        loaded_files = 0
        for path in allowed_files_path:
            md5_hex = get_file_md5_hex(path)
            if not md5_hex:
                continue

            if check_md5_hex(md5_hex):
                logger.info(f"[加载知识库]{path} 内容已存在知识库内，跳过")
                continue

            try:
                documents = get_file_documents(path)
                if not documents:
                    logger.warning(f"[加载知识库]{path} 文件内没有有效文本内容，跳过")
                    continue

                split_documents = self.spliter.split_documents(documents)
                if not split_documents:
                    logger.warning(f"[加载知识库]{path} 分片后没有有效文本内容，跳过")
                    continue

                self.vector_store.add_documents(split_documents)
                save_md5_hex(md5_hex)
                loaded_files += 1
                logger.info(
                    f"[加载知识库]{path} 内容加载成功，共 {len(split_documents)} 个片段"
                )
            except Exception as e:
                logger.error(f"[加载知识库]{path} 加载失败：{e}", exc_info=True)

        return loaded_files


if __name__ == "__main__":
    vs = VectorStoreService()
    vs.load_document()
    print(f"当前向量库片段数：{vs.document_count()}")
    for doc, score in vs.similarity_search_with_rel_scores("什么是反向传播"):
        print(f"score={score:.4f} source={doc.metadata.get('source')}")
        print(doc.page_content[:200])
        print("-" * 20)
