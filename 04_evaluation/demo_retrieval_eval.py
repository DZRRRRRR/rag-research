import numpy as np

# 1. 定义评估指标函数
def calculate_hit_rate(retrieved_ids, ground_truth_ids):
    """
    计算命中率 (Hit Rate): Top-K 结果中是否包含任意一个相关文档
    """
    # 取交集
    hits = set(retrieved_ids).intersection(set(ground_truth_ids))
    return 1.0 if len(hits) > 0 else 0.0

def calculate_mrr(retrieved_ids, ground_truth_ids):
    """
    计算平均倒数排名 (MRR): 第一个相关文档出现的位置倒数
    """
    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in ground_truth_ids:
            return 1.0 / (i + 1)
    return 0.0

def calculate_precision_at_k(retrieved_ids, ground_truth_ids, k):
    """
    计算 Precision@K: Top-K 中相关文档的比例
    """
    retrieved_k = retrieved_ids[:k]
    hits = set(retrieved_k).intersection(set(ground_truth_ids))
    return len(hits) / k

def calculate_recall_at_k(retrieved_ids, ground_truth_ids, k):
    """
    计算 Recall@K: Top-K 中找回了多少比例的相关文档
    """
    if len(ground_truth_ids) == 0:
        return 0.0
    retrieved_k = retrieved_ids[:k]
    hits = set(retrieved_k).intersection(set(ground_truth_ids))
    return len(hits) / len(ground_truth_ids)

# 2. 模拟数据集 (Query, Ground Truth Chunk IDs)
# 在真实场景中，这些通常由人工标注或 LLM 合成生成
eval_dataset = [
    {
        "query": "RAG 的核心组件有哪些？",
        "ground_truth": ["chunk_01", "chunk_02"] # 假设这两个 chunk 包含了完整答案
    },
    {
        "query": "如何优化召回率？",
        "ground_truth": ["chunk_03"]
    },
    {
        "query": "什么是 Late Chunking？",
        "ground_truth": ["chunk_05"]
    }
]

# 3. 模拟检索器 (Mock Retriever)
# 在真实场景中，这里会调用 vector_store.similarity_search(query)
class MockRetriever:
    def retrieve(self, query, top_k=3):
        print(f"Retrieving for query: {query} (Top-{top_k})")
        # 模拟返回结果：这里为了演示，硬编码了一些返回
        if "核心组件" in query:
            return ["chunk_01", "chunk_99", "chunk_02"] # 命中两个，位置分别在 1 和 3
        elif "优化召回" in query:
            return ["chunk_88", "chunk_77", "chunk_66"] # 未命中 (Miss)
        elif "Late Chunking" in query:
            return ["chunk_99", "chunk_05", "chunk_11"] # 命中一个，位置在 2
        else:
            return []

# 4. 执行评估流程
def run_evaluation(dataset, retriever, k=3):
    scores = {
        "hit_rate": [],
        "mrr": [],
        "precision": [],
        "recall": []
    }
    
    print(f"--- Starting Evaluation (K={k}) ---")
    
    for item in dataset:
        query = item["query"]
        ground_truth = item["ground_truth"]
        
        # A. 执行检索
        retrieved_ids = retriever.retrieve(query, top_k=k)
        
        # B. 计算单次查询指标
        hr = calculate_hit_rate(retrieved_ids, ground_truth)
        mrr = calculate_mrr(retrieved_ids, ground_truth)
        precision = calculate_precision_at_k(retrieved_ids, ground_truth, k)
        recall = calculate_recall_at_k(retrieved_ids, ground_truth, k)
        
        # C. 记录分数
        scores["hit_rate"].append(hr)
        scores["mrr"].append(mrr)
        scores["precision"].append(precision)
        scores["recall"].append(recall)
        
        print(f"Query: '{query}' | HR: {hr} | MRR: {mrr:.2f} | Precision: {precision:.2f} | Recall: {recall:.2f}")

    # 5. 汇总平均分
    print("\n--- Final Results ---")
    print(f"Mean Hit Rate: {np.mean(scores['hit_rate']):.2f}")
    print(f"Mean MRR:      {np.mean(scores['mrr']):.2f}")
    print(f"Mean Precision:{np.mean(scores['precision']):.2f}")
    print(f"Mean Recall:   {np.mean(scores['recall']):.2f}")

if __name__ == "__main__":
    retriever = MockRetriever()
    run_evaluation(eval_dataset, retriever, k=3)
