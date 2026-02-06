import os
import bs4
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import FakeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

# 加载环境变量
load_dotenv()

# ==========================================
# 03. 检索与生成链 (RAG Chain) - LCEL 进阶
# ==========================================
#
# 本脚本演示了使用 LCEL (LangChain Expression Language) 构建一个生产级的 RAG 流水线。
# 特性包括：
# 1. 真实的 Web 数据加载 (WebBaseLoader)。
# 2. 复杂的 Prompt 模板管理。
# 3. 自定义输出解析。
# 4. 查看中间过程 (虽然 LCEL 是声明式的，但我们可以拆解调试)。
#
# ==========================================

def demo_lcel_rag():
    print("=== 1. 加载与索引 (Indexing) ===")
    
    # 模拟网页内容 (如果网络不通，WebBaseLoader 可能会失败，这里我们 mock 一下文档)
    # 实际用法: loader = WebBaseLoader(web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",))
    from langchain_core.documents import Document
    docs = [
        Document(page_content="Agent = LLM + Memory + Planning + Tool Use", metadata={"source": "lilian_blog"}),
        Document(page_content="Planning includes sub-goal decomposition and reflection.", metadata={"source": "lilian_blog"}),
        Document(page_content="Memory can be short-term (context) or long-term (vector store).", metadata={"source": "lilian_blog"}),
        Document(page_content="Tool use allows LLMs to call external APIs.", metadata={"source": "lilian_blog"}),
    ]
    
    # 切分
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
    splits = text_splitter.split_documents(docs)
    
    # 向量化
    # 注意: 这里用 FakeEmbeddings 演示流程。实际请换用 OpenAIEmbeddings 或 HuggingFaceEmbeddings
    vectorstore = FAISS.from_documents(splits, FakeEmbeddings(size=4))
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    print("索引构建完成。")

    print("\n=== 2. 构建 LCEL 链 (Chain) ===")
    
    # 定义 Prompt
    template = """You are an assistant for question-answering tasks. 
    Use the following pieces of retrieved context to answer the question. 
    If you don't know the answer, just say that you don't know. 
    
    Question: {question} 
    
    Context: {context} 
    
    Answer:"""
    prompt = PromptTemplate.from_template(template)
    
    # 定义 LLM
    print("初始化真实 LLM (ChatOpenAI)...")
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: 未配置 OPENAI_API_KEY，无法继续。")
        return
    
    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL_NAME", "gpt-4o"),
        temperature=0,
        base_url=os.getenv("OPENAI_BASE_URL")
    )
    
    # 定义格式化函数
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # LCEL 管道符语法
    # 1. RunnableParallel (Map): 并行处理输入
    #    - context: 拿到 question -> 传给 retriever -> 拿到 docs -> 格式化为字符串
    #    - question: 直接透传 (Passthrough)
    # 2. prompt: 接收 {context, question} 字典，填充模板
    # 3. llm: 接收 PromptValue，生成 AIMessage
    # 4. StrOutputParser: 将 AIMessage 转为纯字符串
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    print("Chain 构建完成: retriever -> prompt -> llm -> parser")

    print("\n=== 3. 执行与流式输出 (Execution) ===")
    query = "What are the components of an agent?"
    print(f"User Query: {query}\n")
    
    # invoke: 同步调用
    result = rag_chain.invoke(query)
    print(f"Final Answer:\n{result}")
    
    print("\n=== 4. 调试：查看中间检索结果 ===")
    # 很多时候我们需要知道 RAG 到底检索到了什么
    # 可以单独运行 retriever
    retrieved_docs = retriever.invoke(query)
    print(f"Retrieved {len(retrieved_docs)} documents:")
    for i, doc in enumerate(retrieved_docs):
        print(f"[{i}] {doc.page_content} (Source: {doc.metadata['source']})")

if __name__ == "__main__":
    demo_lcel_rag()
