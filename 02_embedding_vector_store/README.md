# 02. 向量化与存储 (Embedding & Vector Store)

这一层负责将人类的自然语言转换为机器可理解的数学向量 (Vector/Embedding)，并高效存储。

## Embedding 模型
Embedding 是 RAG 的心脏。它将文本映射到一个高维空间（例如 768 维或 1536 维）。
在这个空间中，**语义相似**的文本，其**距离**（欧氏距离或余弦距离）会更近。

- **MTEB Leaderboard**: 选择模型时的权威参考榜单 (Hugging Face MTEB)。
- **常见模型**:
    - OpenAI `text-embedding-3-small/large` (闭源，效果好)
    - BAAI `bge-m3` (开源，多语言，支持长文本)
    - `sentence-transformers/all-MiniLM-L6-v2` (轻量，适合入门)

## 向量数据库 (Vector Store)
传统的 SQL 数据库无法高效处理 "找最近邻居" 这种查询。向量数据库专门为此设计。

- **FAISS**: Meta 开源，纯内存/GPU 加速，速度极快，适合本地构建索引。
- **Chroma / Milvus / Qdrant**: 专门的向量数据库服务，支持持久化、元数据过滤 (Metadata Filtering) 等高级功能。

## 检索算法
1.  **Similarity Search (KNN/ANN)**: 最基础的算法。寻找与 Query 向量夹角最小的 k 个文档。
    - *问题*: 容易产生 "信息茧房"。如果库里有 10 个版本的 "如何重置密码"，它可能把这 10 个都返回给你，而漏掉了其他关键信息。
2.  **MMR (Maximal Marginal Relevance)**: 最大边际相关性。
    - *原理*: 在保证**相关性**的同时，惩罚**冗余性**。
    - *公式*: $Next = \arg\max_{D_i} [\lambda \cdot Sim(Q, D_i) - (1-\lambda) \cdot \max_{D_j \in S} Sim(D_i, D_j)]$
    - *效果*: 检索结果会更加多样化 (Diversity)，覆盖更多视角。
