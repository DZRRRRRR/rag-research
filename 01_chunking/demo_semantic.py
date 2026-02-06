from langchain_experimental.text_splitter import SemanticChunker
# 使用 FakeEmbeddings 演示流程 (实际应使用 OpenAI/HuggingFace)
from langchain_community.embeddings import FakeEmbeddings
# 尝试导入 HuggingFace 用于真实演示，如果环境支持
try:
    from langchain_huggingface import HuggingFaceEmbeddings
    HAS_HF = True
except ImportError:
    HAS_HF = False

# ==========================================
# 01_chunking/demo_semantic.py
# 语义切分 (Semantic Chunking)
# ==========================================
#
# 原理:
# 1. 将文本按句子切分。
# 2. 计算相邻句子的 Embedding 相似度。
# 3. 如果相似度低于阈值 (Threshold)，说明话题发生了转换，在此处切一刀。
#
# 优势:
# 分块边界更符合人类直觉，每个分块都是一个独立的语义单元。
#
# ==========================================

def demo_semantic_chunking():
    print("=== 语义切分 (Semantic Chunking) 演示 ===\n")

    # 一段包含明显话题转换的文本
    text = """
    RAG (Retrieval-Augmented Generation) 是一种结合了检索和生成的技术。
    它通过从外部知识库中检索相关数据来增强大型语言模型的能力。
    RAG 的核心流程包括索引、检索和生成。
    
    现在我们来换个话题，谈谈意大利美食。
    披萨是源自意大利的那不勒斯的美食。
    传统的玛格丽特披萨使用番茄、马苏里拉奶酪和罗勒叶。
    意大利面也是全球闻名的主食，有成千上万种做法。
    
    再说回人工智能。
    Transformer 架构由 Google 在 2017 年提出。
    它是现代 LLM 的基石，引入了自注意力机制。
    """
    
    print("初始化 Embedding 模型...")
    if HAS_HF:
        try:
            print("(尝试加载本地 HuggingFace 模型，这可能需要一点时间...)")
            embeddings = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")
            print("模型加载成功。")
        except Exception as e:
            print(f"HuggingFace 加载失败 ({e})，降级使用 FakeEmbeddings。")
            embeddings = FakeEmbeddings(size=384)
    else:
        print("未检测到 langchain_huggingface，使用 FakeEmbeddings。")
        print("注意: FakeEmbeddings 生成的是随机向量，无法正确识别语义边界，仅用于演示代码跑通。")
        embeddings = FakeEmbeddings(size=384)

    print("\n正在进行语义切分...")
    # breakpoint_threshold_type="percentile": 自动计算相似度阈值
    # 意味着只有差异度最大的 top X% 的地方会被切断
    text_splitter = SemanticChunker(
        embeddings, 
        breakpoint_threshold_type="percentile"
    )
    
    docs = text_splitter.create_documents([text])
    
    print(f"切分完成，共 {len(docs)} 个分块。\n")
    
    for i, doc in enumerate(docs):
        print(f"[Chunk {i}]")
        print(f"{doc.page_content}")
        print("-" * 30)

    print("\n[分析]")
    if isinstance(embeddings, FakeEmbeddings):
        print("由于使用了随机向量，切分结果可能是混乱的。请安装 sentence-transformers 以查看真实效果。")
    else:
        print("你应该能看到：")
        print("Chunk 0 包含 RAG 相关内容。")
        print("Chunk 1 包含 披萨/意大利面 相关内容。")
        print("Chunk 2 包含 AI/Transformer 相关内容。")
        print("语义切分成功将不同话题区分开了。")

if __name__ == "__main__":
    demo_semantic_chunking()
