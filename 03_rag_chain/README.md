# 03. 检索与生成链 (RAG Chain)

这一层负责将 "检索" (Retrieval) 和 "生成" (Generation) 优雅地串联起来。

## LCEL (LangChain Expression Language)
LangChain 曾经因为过度封装 (`RetrievalQA`, `ConversationalRetrievalChain`) 而被诟病调试困难。
LCEL 是一种声明式的管道语法 (Pipeline Syntax)，类似于 Linux 的 `|` 管道符。

**核心优势**:
1.  **透明度**: 你可以清楚地看到数据是如何流动的 (Prompt -> LLM -> Parser)。
2.  **并行化**: `RunnableParallel` 可以自动并行执行无依赖的步骤 (例如同时检索两个不同的知识库)。
3.  **流式支持**: 只要链中的组件支持 stream，整个链就可以 stream。

## 典型 RAG 链结构

```python
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()} 
    | prompt 
    | llm 
    | StrOutputParser()
)
```

1.  **Input**: 用户输入的 `question` 字符串。
2.  **Step 1 (Parallel)**:
    - `context`: 拿着 `question` 去 `retriever` 找文档，然后 `format_docs` 拼成字符串。
    - `question`: `RunnablePassthrough` 仅仅是把输入传给下一步，不做修改。
3.  **Step 2 (Prompt)**: 接收包含 `context` 和 `question` 的字典，填充模板。
4.  **Step 3 (LLM)**: 大模型推理。
5.  **Step 4 (Parser)**: 将模型的输出对象转为纯文本。
