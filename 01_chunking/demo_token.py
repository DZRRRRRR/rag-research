from langchain_text_splitters import TokenTextSplitter

# ==========================================
# 01_chunking/demo_token.py
# Token 切分 (Token-Based Splitting)
# ==========================================
#
# 原理:
# 使用 LLM 对应的 Tokenizer (如 tiktoken) 来计数，而不是字符数。
#
# 为什么需要:
# 1. LLM 的限制是按 Token 算的 (如 Context Window = 4096 Tokens)。
# 2. 字符长度与 Token 长度并不完全对应 (中文通常 1 char ≈ 0.6-0.8 token，英文 1 word ≈ 1.3 token)。
# 3. 使用 Token 切分可以更精确地控制输入长度，避免截断。
#
# ==========================================

def demo_token_splitting():
    print("=== Token 切分演示 ===\n")
    
    text = """
    RAG 技术详解
    RAG (Retrieval-Augmented Generation) 是一种结合了检索和生成的技术。
    核心组件包括索引、检索和生成。
    """
    
    print(f"原始文本长度: {len(text)} 字符")

    # 初始化 Token Splitter
    # encoding_name: 通常使用 "cl100k_base" (GPT-3.5/4) 或 "p50k_base" (GPT-3)
    splitter = TokenTextSplitter(
        chunk_size=10, # 非常小，仅用于演示
        chunk_overlap=0,
        encoding_name="cl100k_base" 
    )

    docs = splitter.create_documents([text])
    
    print(f"切分完成，共 {len(docs)} 个分块 (每个约 10 Tokens)。\n")
    
    for i, doc in enumerate(docs):
        print(f"[Chunk {i}]")
        print(f"Content: {doc.page_content}")
        # 简单估算一下字符数
        print(f"(Length: {len(doc.page_content)} chars)") 
        print("-" * 30)

if __name__ == "__main__":
    demo_token_splitting()
