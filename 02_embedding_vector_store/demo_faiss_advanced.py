import os
import shutil
import numpy as np
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_community.embeddings import FakeEmbeddings # 演示用
from langchain_openai import OpenAIEmbeddings # 真实用

# 加载环境变量
load_dotenv()

# ==========================================
# 02. 向量化与存储 (Embedding & Vector Store)
# ==========================================
#
# 本脚本演示了：
# 1. 向量数据库的持久化 (Save & Load): 避免每次重启都要重新计算 Embedding。
# 2. 检索策略对比:
#    - Similarity Search (标准相似度): 容易返回内容非常接近（甚至重复）的文档。
#    - MMR (Maximal Marginal Relevance): 最大边际相关性，在相关性和多样性之间寻找平衡。
#
# ==========================================

def demo_faiss_advanced():
    # -------------------------------------------------
    # 1. 准备数据
    # -------------------------------------------------
    # 模拟一组关于 "苹果" 的文档，包含水果和公司两种语义
    texts = [
        "苹果是一种红色的水果，富含维生素。",        # 水果
        "苹果很好吃，可以做苹果派。",                # 水果 (语义接近上一个)
        "苹果公司发布了新款 iPhone。",                # 公司
        "苹果公司的市值超过了3万亿美元。",            # 公司 (语义接近上一个)
        "香蕉也是一种富含钾的水果。",                # 水果 (其他)
        "微软是另一家科技巨头。",                    # 公司 (其他)
    ]
    docs = [Document(page_content=t) for t in texts]
    
    # 初始化 Embedding
    print("=== 初始化 Embedding 与向量库 ===")
    if not os.getenv("OPENAI_API_KEY"):
        print("Warning: 未配置 OPENAI_API_KEY，使用 FakeEmbeddings 演示。")
        print("注意: FakeEmbeddings 只是生成随机向量，无法真实反映语义相似度，MMR 效果可能不明显。")
        embeddings = FakeEmbeddings(size=1536) 
    else:
        # 从环境变量获取模型名称
        embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL_NAME", "text-embedding-3-small")
        print(f"使用 OpenAIEmbeddings ({embedding_model})...")
        
        # 兼容性修复：某些非 OpenAI 官方接口可能不支持 array 输入，强制使用 chunk_size=1 逐个请求
        # 或者可能是 openai 包版本与后端接口的兼容问题
        embeddings = OpenAIEmbeddings(
            model=embedding_model,
            base_url=os.getenv("OPENAI_BASE_URL"),
            chunk_size=1, # 尝试减少 batch size 避免参数错误
            check_embedding_ctx_length=False # 禁用上下文长度检查，避免额外的 token 计算请求
        ) 
    
    # -------------------------------------------------
    # 2. 构建索引与持久化 (Persistence)
    # -------------------------------------------------
    db_path = "faiss_index_demo"
    
    # 清理旧数据
    if os.path.exists(db_path):
        shutil.rmtree(db_path)
        
    print(f"正在构建索引并保存到本地: {db_path} ...")
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(db_path)
    print("保存成功。\n")
    
    # 模拟重新加载
    print(f"从本地加载索引: {db_path} ...")
    new_vectorstore = FAISS.load_local(
        db_path, 
        embeddings, 
        allow_dangerous_deserialization=True # 允许加载本地 pickle 文件
    )
    print("加载成功。\n")

    # -------------------------------------------------
    # 3. 检索策略对比 (Search Strategies)
    # -------------------------------------------------
    query = "苹果"
    
    print(f"--- 检索 Query: '{query}' ---\n")
    
    # 3.1 Similarity Search (标准)
    print(">>> 策略 A: Similarity Search (k=3)")
    # 这种方式只找 cos 距离最近的。如果库里有很多重复文档，它会全部返回。
    results_sim = new_vectorstore.similarity_search(query, k=3)
    for doc in results_sim:
        print(f"  - {doc.page_content}")
    print("(缺点: 可能会返回内容高度重复的文档，比如多条关于水果的描述，而漏掉公司的描述)\n")
        
    # 3.2 MMR Search (多样性)
    print(">>> 策略 B: MMR (Maximal Marginal Relevance) (k=3, fetch_k=10)")
    # MMR 原理: 
    # 1. 先检索出 fetch_k 个最相关的文档 (Pool)。
    # 2. 从 Pool 中选择 k 个文档，每次选择时，不仅考虑与 Query 的相似度，还扣除与已选文档的相似度。
    # lambda_mult: 控制多样性。0.5 是平衡，1 是纯相关性(退化为 Similarity)，0 是纯多样性。
    results_mmr = new_vectorstore.max_marginal_relevance_search(
        query, 
        k=3, 
        fetch_k=10, 
        lambda_mult=0.5
    )
    for doc in results_mmr:
        print(f"  - {doc.page_content}")
    print("(优点: 能够返回更多样化的结果，例如同时包含水果和公司的信息)")

if __name__ == "__main__":
    demo_faiss_advanced()
