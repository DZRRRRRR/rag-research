# RAG 召回 (Retrieval) 测试设计指南

## 1. 测试目标与核心挑战

在 RAG 系统中，召回（Retrieval）阶段的目标是从海量知识库中准确、快速地找到与用户 Query 最相关的文档片段（Chunks）。

**核心挑战**：
*   **语义鸿沟**：用户 Query 往往简短模糊，而文档片段可能用词专业或晦涩。
*   **Top-K 截断**：必须在有限的窗口（如 Top-5 或 Top-10）内包含所有必要信息。
*   **排序质量**：最相关的信息必须排在最前面，否则会被 LLM 忽略（Lost in the Middle 现象）。

## 2. 核心评估指标 (Metrics)

召回测试应关注以下三类指标，按优先级排序：

### A. 命中率与召回率 (基础指标)
*   **Hit Rate (HR@k)**: 在 Top-K 个结果中，是否至少包含**一个**相关文档？
    *   *适用场景*：用户只需要一个答案（如“某功能的入口在哪里？”）。
*   **Recall@k**: 在 Top-K 个结果中，包含了多少比例的**所有**相关文档？
    *   *公式*：`相关文档数(Retrieved) / 相关文档总数(Ground Truth)`
    *   *适用场景*：需要综合多个片段才能回答的问题（如“总结 A 公司的 2024 年财报亮点”）。

### B. 排序质量 (进阶指标)
*   **MRR (Mean Reciprocal Rank)**: 第一个相关文档排在第几位？
    *   *计算*：若排在第 1 位，得分为 1；第 2 位得 0.5；第 n 位得 1/n。
    *   *意义*：反映了系统“首选即中”的能力。
*   **NDCG (Normalized Discounted Cumulative Gain)**: 综合考虑了**相关性等级**和**位置权重**。
    *   *特点*：排在第 1 位的相关文档价值远高于排在第 5 位的。
    *   *适用场景*：对排序敏感的高级检索系统。

### C. 负面指标 (工程指标)
*   **Noise Ratio (噪声比)**: Top-K 中不相关文档的比例。过高会干扰 LLM 推理。
*   **Latency (延迟)**: 检索阶段的耗时（P95/P99）。

## 3. 测试数据集构建 (Dataset Construction)

这是 RAG 测试中最困难的一步。你需要一个包含 `(Query, Ground_Truth_Chunks)` 对的“金标准数据集”（Golden Dataset）。

### 策略 A: 人工标注 (最为准确，成本最高)
由业务专家（SME）阅读文档，提出问题，并标记出“答案出处”。
*   **优点**：质量极高，反映真实业务逻辑。
*   **缺点**：耗时耗力，难以扩展。

### 策略 B: 合成数据生成 (Synthetic Data Generation) - **推荐**
利用 LLM（如 GPT-4）逆向生成 QA 对。
1.  **提取 Chunk**: 随机抽取一个文档片段。
2.  **生成 Query**: 让 LLM 根据该片段生成一个问题。
3.  **生成 Answer**: 让 LLM 根据该片段生成标准答案。
4.  **保存**: 形成 `(Query, Chunk_ID)` 映射。

**工具推荐**:
*   **Ragas**: 专门用于 RAG 评估的框架，内置 `TestsetGenerator`。
*   **DeepEval**: 提供合成数据生成器。
*   **LlamaIndex**: 内置 `DatasetGenerator`。

## 4. 推荐测试工具链

| 工具名称 | 类型 | 特点 | 适用阶段 |
| :--- | :--- | :--- | :--- |
| **Ragas** | 开源框架 | 提出 `Context Precision` / `Context Recall` 等 RAG 专属指标 | 开发/测试 |
| **DeepEval** | 开源框架 | 单元测试风格，易于集成到 CI/CD | CI/CD |
| **TruLens** | 观测平台 | 引入 `RAG Triad` (Context Relevance, Groundedness, Answer Relevance) | 生产监控 |
| **LangFuse** | 追踪平台 | 优秀的可视化 Trace，支持 Dataset 管理 | 全生命周期 |

## 5. 实施流程 (Step-by-Step)

1.  **准备语料库**: 清洗好的文档集合。
2.  **生成测试集**: 使用 Ragas 或脚本生成 50-100 个 `(Query, Ground_Truth_Chunk_IDs)` 对。
3.  **运行检索**:
    *   遍历测试集中的 Query。
    *   调用当前的 Retrieval Pipeline（含 Embedding + Vector Search + Rerank）。
    *   记录返回的 `Retrieved_Chunk_IDs`。
4.  **计算指标**:
    *   对比 `Retrieved_Chunk_IDs` 和 `Ground_Truth_Chunk_IDs`。
    *   计算 Hit Rate, Recall@5, MRR@10。
5.  **分析 Bad Case**:
    *   查看 MRR 低的 Query。
    *   原因通常是：分块切断了语义、Embedding 模型对特定术语理解不足、缺少元数据过滤。

## 6. 代码示例 (伪代码)

```python
# 简单的 Hit Rate 计算示例
def calculate_hit_rate(dataset, retriever, k=5):
    hits = 0
    for item in dataset:
        query = item['query']
        ground_truth_id = item['chunk_id']
        
        # 执行检索
        results = retriever.retrieve(query, top_k=k)
        retrieved_ids = [res.id for res in results]
        
        if ground_truth_id in retrieved_ids:
            hits += 1
            
    return hits / len(dataset)
```
