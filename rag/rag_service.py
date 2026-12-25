"""RAG 总结服务：检索知识库资料并交给模型总结回答。"""

import os

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from model.factory import get_chat_model
from rag.vector_store import VectorStoreService
from utils.config_handler import chroma_conf
from utils.prompt_loader import load_rag_prompts


def _source_name(doc) -> str:
    source = str((doc.metadata or {}).get("source", "")).replace("\\", "/")
    name = os.path.basename(source) if source else "知识库文档"
    page = (doc.metadata or {}).get("page")
    if page is not None:
        try:
            name = f"{name} 第{int(page) + 1}页"
        except Exception:
            pass
    return name


class RAGSummarizerService:
    def __init__(self):
        self.vector_store = VectorStoreService()
        self.prompt_text = load_rag_prompts()
        self.prompt_template = PromptTemplate.from_template(self.prompt_text)
        self.model = get_chat_model()
        self.chain = self.prompt_template | self.model | StrOutputParser()

    def retrieve(self, query: str, k: int | None = None):
        """返回过滤后的 [(文档, 相关性分数)]。"""
        results = self.vector_store.similarity_search_with_rel_scores(query, k=k)
        threshold = float(chroma_conf.get("score_threshold", 0.0) or 0.0)
        return [(doc, score) for doc, score in results if score >= threshold]

    def retriever_docs(self, query: str):
        return [doc for doc, _score in self.retrieve(query)]

    def rag_summarize(self, query: str) -> str:
        pairs = self.retrieve(query)
        if not pairs:
            return f"知识库中未检索到与「{query}」直接相关的资料，请尝试换一种问法或更具体的关键词。"

        context_parts = []
        sources: list[str] = []
        for i, (doc, _score) in enumerate(pairs, 1):
            source = _source_name(doc)
            if source not in sources:
                sources.append(source)
            context_parts.append(
                f"【参考资料{i}】（来源：{source}）\n{doc.page_content}"
            )
        context = "\n\n".join(context_parts)

        answer = self.chain.invoke({"input": query, "context": context})
        answer = (answer or "").strip()
        if sources:
            answer += "\n\n【参考来源】" + "、".join(sources)
        return answer


if __name__ == "__main__":
    rag = RAGSummarizerService()
    print(rag.rag_summarize("Transformer 的自注意力机制是什么"))
