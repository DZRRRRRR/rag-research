from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter, Language

# ==========================================
# 01. 文本切分 (Chunking) 策略对比
# ==========================================
#
# 本脚本对比了三种常见的切分策略：
# 1. CharacterTextSplitter: 简单的按字符强制切分 (容易打断语义)
# 2. RecursiveCharacterTextSplitter: 智能递归切分 (优先保留段落、句子完整性)
# 3. Code Splitter: 针对代码语言的特殊切分 (保留类、函数结构)
#
# ==========================================

def demo_splitters():
    # 准备一段包含层级结构的文本
    text = """
    # RAG 技术详解
    
    RAG (Retrieval-Augmented Generation) 是一种结合了检索和生成的技术。
    
    ## 核心组件
    1. 索引 (Indexing): 将文档转换为向量。
    2. 检索 (Retrieval): 查找相关文档。
    3. 生成 (Generation): 使用 LLM 生成回答。
    
    ## 为什么需要 Chunking?
    因为 LLM 有上下文窗口限制 (Context Window Limit)。
    如果直接把整本书扔给 LLM，不仅会超长，而且会包含大量无关噪音。
    合理的切分可以提高检索的准确度 (Precision)。
    """

    print("=== 原始文本长度: {} 字符 ===\n".format(len(text)))

    # -------------------------------------------------
    # 策略 1: CharacterTextSplitter (简单粗暴)
    # -------------------------------------------------
    print("--- 策略 1: CharacterTextSplitter ---")
    # 它的工作原理是：先用 separator 切分，如果分块太大，再强制截断
    c_splitter = CharacterTextSplitter(
        separator="\n", # 尝试按行切分
        chunk_size=50,  # 这里的 size 较小以便演示
        chunk_overlap=0 # 不重叠
    )
    docs = c_splitter.create_documents([text])
    for i, doc in enumerate(docs):
        print(f"[Chunk {i}]: {doc.page_content.replace('\n', ' ')}")
    print(f"-> 评价: 可能会在句子中间强行断开，丢失上下文。\n")

    # -------------------------------------------------
    # 策略 2: RecursiveCharacterTextSplitter (推荐)
    # -------------------------------------------------
    print("--- 策略 2: RecursiveCharacterTextSplitter ---")
    # 它会按顺序尝试 separators 列表中的分隔符。
    # 默认顺序: ["\n\n", "\n", " ", ""]
    # 优先在段落间切分，不行再在句子间切分，最后才在单词间切分。
    r_splitter = RecursiveCharacterTextSplitter(
        chunk_size=50,
        chunk_overlap=10, # 增加重叠，防止上下文在边界丢失
        separators=["\n\n", "\n", " ", ""]
    )
    docs = r_splitter.create_documents([text])
    for i, doc in enumerate(docs):
        print(f"[Chunk {i}]: {doc.page_content.replace('\n', ' ')}")
    print(f"-> 评价: 更好地保留了语义块，段落结构更完整。\n")

    # -------------------------------------------------
    # 策略 3: Code Splitter (针对代码)
    # -------------------------------------------------
    print("--- 策略 3: Code Splitter (Python) ---")
    python_code = """
    def hello_world():
        print("Hello, World!")
        
    class RAGDemo:
        def __init__(self):
            self.db = None
            
        def retrieve(self, query):
            return self.db.search(query)
    """
    
    # 针对 Python 语言优化
    py_splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.PYTHON,
        chunk_size=50,
        chunk_overlap=0
    )
    docs = py_splitter.create_documents([python_code])
    for i, doc in enumerate(docs):
        print(f"[Chunk {i}]:\n{doc.page_content}")
        print("-" * 20)
    print(f"-> 评价: 能够识别类和函数的定义边界，避免把一个函数切成两半。")

if __name__ == "__main__":
    demo_splitters()
