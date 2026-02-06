# 01. 文本切分 (Chunking) 深度解析

文本切分是 RAG 系统中**最容易被忽视但影响巨大**的环节。切分策略直接决定了检索的粒度和生成的质量。

## 策略总览

| 策略 | 对应脚本 | 原理 | 优点 | 缺点 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **递归字符切分** | `demo_splitters.py` | 按 `\n\n` > `\n` > ` ` 顺序递归切分 | 通用性强，尽量保持段落完整 | 无法理解深层语义结构 | 大多数非结构化文档 (PDF, Word) |
| **代码切分** | `demo_splitters.py` | 基于编程语言语法 (AST/分隔符) | 保持 Class/Function 完整 | 仅限代码 | 代码库问答 |
| **结构化切分** | `demo_markdown.py` | **(推荐)** 基于 Markdown/HTML 标题层级 | 保留上下文路径 (Metadata) | 需要文档有良好格式 | 技术文档, Notion, Obsidian |
| **语义切分** | `demo_semantic.py` | 基于 Embedding 相似度突变 | 语义边界最精准，话题不混杂 | 计算成本高 (需推理模型) | 杂乱文本, 会议记录, 播客转录 |
| **Token 切分** | `demo_token.py` | 基于 LLM Tokenizer 计数 | 精确控制 Context 窗口 | 容易在单词/句子中间截断 | 对成本/长度极度敏感的场景 |
| **Agentic + Proposition** | `demo_agentic_proposition.py` | **(最强)** LLM 提取原子命题 + LLM 智能聚合 | 解决指代消解问题，切分精度接近人类 | 成本极高 (大量 LLM 调用)，速度慢 | 高价值文档，对检索准确率要求极高的场景 |

## 高级策略详解

### Agentic Chunking + Proposition Chunking (智能命题切分)

这是目前 RAG 领域最前沿、效果最好的切分策略之一，但也是成本最高的。它结合了两个核心思想：

1.  **Proposition Chunking (命题提取)**:
    *   **问题**: 传统的切分会把 "It references..." 切成一块，导致检索 "RAG" 时找不到这句话，因为代词 "It" 丢失了指代对象。
    *   **解决**: 使用 LLM 将长句拆解为独立的、不含代词的**原子命题** (Propositions)。
    *   *例子*: "Elon Musk is the CEO. He is also known for SpaceX." -> ["Elon Musk is the CEO.", "Elon Musk is known for SpaceX."]

2.  **Agentic Chunking (智能聚合)**:
    *   **问题**: 语义切分依赖 Embedding 距离，有时不够精准。
    *   **解决**: 让 LLM 扮演"编辑"，逐条阅读命题，判断："这条命题是属于上一块的上下文，还是开启了一个新话题？"
    *   **效果**: 仿佛人类在做阅读理解，切分边界极其精准。

**使用建议**:
由于需要对每一句话都进行 LLM 调用，建议仅在**离线索引**（非实时）且**文档价值极高**（如法律合同、医疗指南）时使用。

## 最佳实践指南

### 1. 结构化数据 (Markdown/HTML)
**首选 `MarkdownHeaderTextSplitter`**。
*   **理由**: 标题本身就是最好的语义标签。`Metadata: {'H1': 'API', 'H2': 'Login'}` 比单纯的文本块更有价值。

### 2. 杂乱/流式数据 (Speech-to-Text)
**首选 `SemanticChunker`**。
*   **理由**: 语音转录通常没有段落标记。依靠语义相似度来判断话题转换是唯一可靠的方法。

### 3. 通用文档 (PDF/Word)
**组合拳**: `RecursiveCharacterTextSplitter` + `Sliding Window`。
*   **Chunk Size**: 推荐 512 - 1024 Tokens。太小(128)导致语义缺失，太大(2048)导致检索不准。
*   **Chunk Overlap**: 推荐 10% - 20%。跨越切分点的句子必须被保留。
