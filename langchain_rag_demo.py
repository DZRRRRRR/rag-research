import os
import textwrap

# LangChain 组件
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
# from langchain_huggingface import HuggingFaceEmbeddings # 暂时注释，避免 Torch 报错
from langchain_community.embeddings import FakeEmbeddings # Fallback
# from langchain.chains import RetrievalQA # 似乎缺失，改用 LCEL
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
# 为了演示不需要 API Key，我们使用 FakeListLLM 或 HuggingFacePipeline
# 这里使用 FakeListLLM 模拟生成，实际项目中可替换为 ChatOpenAI
from langchain_community.llms import FakeListLLM 
# 如果你有 OpenAI Key，可以取消下面的注释并使用
# from langchain_openai import ChatOpenAI

# ==========================================
# LangChain RAG 演示
# ==========================================
#
# 这个脚本演示了如何使用 LangChain 框架构建 RAG 流程。
# LangChain 提供了更高级的抽象，使得组件替换和链式调用变得非常简单。
#
# 核心组件:
# 1. Document Loader: 加载数据 (这里手动构造 Document 对象)
# 2. Text Splitter: 文本切分 (RecursiveCharacterTextSplitter)
# 3. Embeddings: 向量化 (HuggingFaceEmbeddings - 本地运行，免费)
# 4. Vector Store: 向量数据库 (FAISS - Facebook AI Similarity Search)
# 5. Retriever: 检索器接口
# 6. LLM: 大语言模型 (FakeListLLM 用于模拟，可无缝切换 OpenAI/Llama)
# 7. Chain: 串联检索和生成 (RetrievalQA)
#
# ==========================================

def run_langchain_rag_demo():
    print("=== 初始化 LangChain RAG 流程 ===\n")

    # ---------------------------------------------------------
    # 1. 准备数据 (Document Loading)
    # ---------------------------------------------------------
    raw_text = """
    LangChain 是一个用于开发由语言模型驱动的应用程序的框架。
    它使得应用程序能够：
    1. 具有上下文感知能力：将语言模型连接到上下文来源（提示指令，少量的示例，内容等）。
    2. 具有推理能力：依靠语言模型进行推理（根据提供的上下文如何回答，采取什么行动等）。
    
    LangChain 的主要价值在于：
    1. 组件化：为使用语言模型提供抽象层，以及每个抽象层的实现集合。组件是模块化的，易于使用。
    2.现成的链：用于完成特定高级任务的组件的结构化组合。
    
    RAG (Retrieval-Augmented Generation) 是 LangChain 的一个典型应用场景。
    在 RAG 中，我们先检索相关文档，然后将其作为上下文传递给 LLM。
    """
    
    # 构造 LangChain 的 Document 对象
    # 在实际应用中，可以使用 TextLoader, PyPDFLoader, WebBaseLoader 等加载器
    docs = [Document(page_content=raw_text, metadata={"source": "manual_input"})]
    print(f"[Step 1] 数据加载完成，原始字符数: {len(raw_text)}")

    # ---------------------------------------------------------
    # 2. 文本切分 (Text Splitting)
    # ---------------------------------------------------------
    # 使用递归字符切分器，它会尝试按段落、句子等语义边界切分
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20,
        separators=["\n\n", "\n", " ", ""]
    )
    splits = text_splitter.split_documents(docs)
    print(f"[Step 2] 文本切分完成，共 {len(splits)} 个片段。")
    for i, split in enumerate(splits):
        print(f"  - Fragment {i}: {split.page_content[:30]}...")

    # ---------------------------------------------------------
    # 3. 向量化与存储 (Embedding & Vector Store)
    # ---------------------------------------------------------
    print("\n[Step 3] 正在初始化 Embedding 模型...")
    
    # 尝试使用 HuggingFaceEmbeddings，如果失败则降级为 FakeEmbeddings
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        # 使用本地模型
        embeddings = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")
        print("  - 使用 HuggingFaceEmbeddings (本地模型)")
    except Exception as e:
        print(f"  - Warning: 加载 HuggingFace 模型失败 ({e})")
        print("  - 降级使用 FakeEmbeddings (仅用于演示流程，无实际语义检索能力)")
        # FakeEmbeddings 需要指定 size，必须与后续使用的向量库匹配
        # paraphrase-multilingual-MiniLM-L12-v2 输出维度是 384
        embeddings = FakeEmbeddings(size=384)

    print("[Step 3] 正在构建 FAISS 向量索引...")
    # FAISS 是一个高效的相似度搜索库
    vectorstore = FAISS.from_documents(splits, embeddings)
    print("[Step 3] 索引构建完成。")

    # ---------------------------------------------------------
    # 4. 构建检索与生成链 (Retrieval & Generation Chain)
    # ---------------------------------------------------------
    
    # 定义检索器
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    
    # 定义 LLM
    # 为了演示方便，我们使用 FakeListLLM，它会随机返回预定义的回答。
    # 在生产环境中，你会替换为: llm = ChatOpenAI(model="gpt-3.5-turbo")
    print("\n[Step 4] 初始化 LLM (使用 FakeListLLM 模拟)...")
    mock_responses = [
        "LangChain 是一个开发框架，它的主要价值在于组件化和提供现成的链，帮助开发者构建上下文感知和具有推理能力的 LLM 应用。",
        "RAG (检索增强生成) 是 LangChain 的典型应用，它结合了检索和生成两个步骤。"
    ]
    llm = FakeListLLM(responses=mock_responses)
    
    # 自定义 Prompt (可选)
    template = """使用以下上下文片段来回答最后的问题。如果你不知道答案，就说不知道，不要试图编造答案。
    
    上下文:
    {context}
    
    问题: {question}
    
    有用的回答:"""
    prompt = PromptTemplate.from_template(template)

    # 构建 LCEL Chain (替代 RetrievalQA)
    # 流程:
    # 1. 接收 question
    # 2. 并行: 
    #    - context: question -> retriever -> 文档拼接
    #    - question: 保持不变
    # 3. 传入 prompt
    # 4. 传入 llm
    # 5. 输出解析 (StrOutputParser)
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # ---------------------------------------------------------
    # 5. 执行问答
    # ---------------------------------------------------------
    query = "LangChain 的主要价值是什么？"
    print(f"\n[Step 5] 用户提问: {query}")
    
    # 执行 Chain
    result = rag_chain.invoke(query)
    
    print("\n" + "="*30 + " 最终结果 " + "="*30)
    print(f"LLM 回答:\n{result}")
    
    # 注意: LCEL 默认不返回 source documents，如果需要，可以使用 assign 或者 parallel
    # 这里为了演示简单，我们手动检索一次打印上下文
    print("\n" + "-"*20 + " (手动)检索到的上下文 " + "-"*20)
    retrieved_docs = retriever.invoke(query)
    for doc in retrieved_docs:
        print(f"[Content]: {doc.page_content}")
        print(f"[Source]: {doc.metadata}")
        print("-" * 10)

if __name__ == "__main__":
    run_langchain_rag_demo()
