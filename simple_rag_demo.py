import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import textwrap
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# 加载环境变量
load_dotenv()

# ==========================================
# 简单的 RAG (Retrieval-Augmented Generation) 演示
# ==========================================
#
# 这个脚本演示了一个最基本的 RAG 流程：
# 1. 知识库构建 (Indexing): 加载文档 -> 切分 (Chunking) -> 向量化 (Embedding) -> 存储
# 2. 检索 (Retrieval): 用户提问 -> 问题向量化 -> 在库中搜索最相似的片段
# 3. 生成 (Generation): 将检索到的片段作为上下文 (Context) + 用户问题 -> 构造提示词 (Prompt) -> 真实 LLM 回答
#
# ==========================================

class SimpleRAG:
    def __init__(self):
        self.chunks = [] # 存储文本片段
        self.embeddings = None # 存储对应的向量
        self.model = None
        
        # 初始化 LLM
        if not os.getenv("OPENAI_API_KEY"):
            print("Warning: 未配置 OPENAI_API_KEY，无法使用真实 LLM。")
        else:
            self.llm = ChatOpenAI(
                model=os.getenv("OPENAI_MODEL_NAME", "gpt-4o"),
                temperature=0,
                base_url=os.getenv("OPENAI_BASE_URL")
            )
        
        # 尝试加载 embedding 模型
        try:
            from sentence_transformers import SentenceTransformer
            # 使用一个轻量级的中文模型，第一次运行会自动下载 (约 20MB)
            print("正在加载 Embedding 模型 (paraphrase-multilingual-MiniLM-L12-v2)...")
            self.model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
            print("模型加载完成。")
        except ImportError:
            print("Warning: 未安装 sentence-transformers，将使用随机向量进行演示。")
            print("请运行 `pip install sentence-transformers` 以获得真实效果。")

    # ---------------------------------------------------------
    # 步骤 1: 知识库构建 (Indexing)
    # ---------------------------------------------------------
    def ingest(self, documents, chunk_size=100):
        """
        将文档切分并向量化存储。
        
        优化空间:
        1. Chunking: 这里使用了简单的按字符长度切分。更好的方式是按语义、段落或使用 RecursiveCharacterTextSplitter。
           重叠 (Overlap) 也是必要的，防止上下文在切分处丢失。
        2. Embedding: 这里使用了通用的预训练模型。针对特定领域数据，可以微调模型 (Fine-tuning) 或使用更强的模型 (如 OpenAI text-embedding-3)。
        3. 存储: 这里使用内存 (List + Numpy) 存储。生产环境应使用向量数据库 (Milvus, Pinecone, Chroma, FAISS) 以支持大规模快速检索。
        """
        print(f"\n[Index] 开始处理 {len(documents)} 份文档...")
        
        for doc in documents:
            # 简单的切分逻辑：按 chunk_size 长度切分
            # 优化: 增加 chunk_overlap 参数
            chunks = [doc[i:i+chunk_size] for i in range(0, len(doc), chunk_size)]
            self.chunks.extend(chunks)
            
        print(f"[Index] 共切分为 {len(self.chunks)} 个片段。")
        
        # 向量化
        if self.model:
            self.embeddings = self.model.encode(self.chunks)
        else:
            # 模拟向量 (仅用于演示代码跑通)
            self.embeddings = np.random.rand(len(self.chunks), 384)
            
    # ---------------------------------------------------------
    # 步骤 2: 检索 (Retrieval)
    # ---------------------------------------------------------
    def retrieve(self, query, top_k=2):
        """
        根据 query 检索最相关的文档片段。
        
        优化空间:
        1. 搜索算法: 这里使用全量余弦相似度 (Cosine Similarity)。大规模数据应使用 ANN (Approximate Nearest Neighbor) 算法 (如 HNSW)。
        2. 预处理: 对 Query 进行改写 (Query Rewriting) 或扩展 (Expansion) 可以提高召回率。
        3. 排序: 检索回来的结果可以使用更精细的 Rerank 模型 (如 BGE-Reranker) 进行重排序。
        """
        print(f"\n[Retrieve] 正在检索: '{query}'")
        
        if self.model:
            query_embedding = self.model.encode([query])
        else:
            query_embedding = np.random.rand(1, 384)
            
        # 计算相似度 (Cosine Similarity)
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        
        # 获取 top_k 的索引
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                "score": similarities[idx],
                "content": self.chunks[idx]
            })
            print(f"  - 找到相关片段 (得分: {similarities[idx]:.4f}): {self.chunks[idx][:30]}...")
            
        return results

    # ---------------------------------------------------------
    # 步骤 3: 生成 (Generation)
    # ---------------------------------------------------------
    def generate(self, query, retrieved_docs):
        """
        构建提示词并模拟 LLM 生成。
        
        优化空间:
        1. Prompt Engineering: 提示词模板可以优化，例如增加 "Think step-by-step" (CoT) 或限制只根据上下文回答。
        2. 上下文窗口: 需要注意 Context 长度不能超过 LLM 的最大 Token 限制。
        3. 引用: 要求 LLM 在回答中标注引用来源。
        """
        context_text = "\n\n".join([f"片段 {i+1}: {doc['content']}" for i, doc in enumerate(retrieved_docs)])
        
        # 构建 Prompt
        prompt = f"""
请基于以下参考信息回答用户的问题。如果参考信息中没有答案，请说不知道。

---参考信息开始---
{context_text}
---参考信息结束---

用户问题: {query}
回答:
"""
        print(f"\n[Generate] 构造的 Prompt 如下:\n{'-'*40}")
        print(prompt.strip())
        print(f"{'-'*40}")
        
        # 真实 LLM 调用
        if hasattr(self, 'llm'):
            print("\n[LLM Output] 正在调用真实模型...")
            response = self.llm.invoke([HumanMessage(content=prompt)])
            response_content = response.content
        else:
            response_content = "（错误：未配置 LLM，请检查 OPENAI_API_KEY）"
            
        print(f"\n[LLM Output] 模型回答:\n{response_content}")
        return response_content

# ==========================================
# 测试案例
# ==========================================
if __name__ == "__main__":
    # 1. 准备数据
    # 这里模拟一些关于 RAG 的知识文档
    knowledge_base = [
        "检索增强生成（RAG）是一种技术，它通过从外部知识库中检索相关数据来增强大型语言模型（LLM）的能力。",
        "RAG 的工作流程通常分为三个阶段：索引、检索和生成。索引阶段将文档转换为向量存储；检索阶段查找与查询最相关的文档块。",
        "生成阶段将检索到的信息作为上下文输入给 LLM，使其能够生成更准确、更新的回答，减少幻觉。",
        "向量数据库（Vector Database）是 RAG 架构中的关键组件，用于高效存储和检索高维向量数据。",
        "Trae 是一个基于 AI 的集成开发环境，旨在通过智能代理帮助开发者更高效地编写代码。"
    ]
    
    # 2. 初始化 RAG 引擎
    rag = SimpleRAG()
    
    # 3. 注入数据
    rag.ingest(knowledge_base, chunk_size=50) # 故意设小一点以便演示切分
    
    # 4. 执行测试
    user_query = "RAG 的主要阶段有哪些？"
    
    # 检索
    relevant_docs = rag.retrieve(user_query)
    
    # 生成
    rag.generate(user_query, relevant_docs)
    
    print("\n" + "="*50)
    print("测试完成。请尝试修改 user_query 或 knowledge_base 进行更多实验。")
    print("="*50)
