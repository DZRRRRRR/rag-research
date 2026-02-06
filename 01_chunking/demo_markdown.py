from langchain_text_splitters import MarkdownHeaderTextSplitter

# ==========================================
# 01_chunking/demo_markdown.py
# 结构化切分 (Structure-Aware Splitting)
# ==========================================
#
# 原理:
# 理解文档的层级结构 (H1, H2, H3)，将内容保留在所属的章节中。
# 并将层级路径 (Header Path) 作为元数据 (Metadata) 附加到分块上。
#
# 优势:
# 1. 语义完整: 避免把一个章节的内容切得支离破碎。
# 2. 元数据过滤: 检索时可以限定只搜索某个章节 (e.g., filter={"Header 1": "API Reference"})。
#
# ==========================================

def demo_markdown_splitting():
    print("=== Markdown 结构化切分演示 ===\n")
    
    markdown_document = """
# RAG 系统开发指南

## 1. 索引阶段 (Indexing)
索引是将文档转换为向量的过程。
它包含加载、切分、嵌入三个步骤。

### 1.1 文档加载
使用 Document Loaders 加载 PDF, HTML, Markdown 等格式。

### 1.2 文本切分
使用 Splitters 将长文本切分为小块。
推荐使用 RecursiveCharacterTextSplitter。

## 2. 检索阶段 (Retrieval)
检索是根据 Query 查找相关文档的过程。

### 2.1 相似度检索
计算 Query 向量与文档向量的余弦相似度。

### 2.2 MMR 检索
最大边际相关性，用于增加结果的多样性。
    """

    # 定义要把哪些标题作为元数据提取出来
    # 格式: (Markdown符号, 元数据Key名)
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]

    print("正在切分文档...")
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on
    )
    
    # 注意: split_text 返回的是 Document 对象列表
    md_header_splits = markdown_splitter.split_text(markdown_document)
    
    print(f"切分完成，共 {len(md_header_splits)} 个分块。\n")
    
    for i, split in enumerate(md_header_splits):
        print(f"[Chunk {i}]")
        print(f"Content: {split.page_content}")
        print(f"Metadata: {split.metadata}")
        print("-" * 30)

    print("\n[分析]")
    print("注意看 'Metadata' 字段。")
    print("例如 Chunk 2 的 Metadata 包含了 {'Header 1': 'RAG 系统开发指南', 'Header 2': '1. 索引阶段 (Indexing)', 'Header 3': '1.2 文本切分'}")
    print("这意味着即使这一小块文本只有两句话，LLM 也能通过元数据知道它是属于 'RAG指南 > 索引 > 切分' 这个上下文的。")

if __name__ == "__main__":
    demo_markdown_splitting()
