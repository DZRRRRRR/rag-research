import os
import json
import logging
from typing import List, Dict, Any
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

# 加载环境变量
load_dotenv()

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 检查 API Key
if not os.getenv("OPENAI_API_KEY"):
    logger.warning("未检测到 OPENAI_API_KEY。请在 .env 文件中配置,或设置环境变量。")
    logger.warning("示例: OPENAI_API_KEY=sk-...")

# 初始化 LLM
llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL_NAME", "gpt-4o"),
    temperature=0,
    base_url=os.getenv("OPENAI_BASE_URL")
)

# ==========================================
# 阶段 1: 命题提取 (Proposition Extraction)
# ==========================================

class PropositionList(BaseModel):
    propositions: List[str] = Field(description="List of atomic, independent statements extracted from the text")

# 提示词: 将文本拆解为独立的原子事实
prop_extraction_prompt = ChatPromptTemplate.from_template(
    """
    Decompose the following text into a list of atomic, independent propositions.
    Each proposition must:
    1. Be a simple, standalone statement.
    2. Contain all necessary context (replace pronouns like "he", "it" with specific names).
    3. Retain the original meaning accurately.
    
    Example Input:
    "Tesla was founded in 2003. It is an EV company."
    
    Example Output:
    ["Tesla was founded in 2003.", "Tesla is an electric vehicle company."]

    Text:
    {text}
    
    Format your output as a JSON list of strings.
    """
)

prop_extractor = prop_extraction_prompt | llm.with_structured_output(PropositionList)

def extract_propositions(text: str) -> List[str]:
    logger.info(f"正在提取命题 (Text length: {len(text)})...")
    try:
        result = prop_extractor.invoke({"text": text})
        logger.info(f"提取完成,共 {len(result.propositions)} 条命题。")
        return result.propositions
    except Exception as e:
        logger.error(f"命题提取失败: {e}")
        return []

# ==========================================
# 阶段 2: 智能聚合 (Agentic Grouping)
# ==========================================

class GroupingDecision(BaseModel):
    decision: str = Field(
        description="Decision to 'MERGE' the proposition into the current chunk or 'SPLIT' to start a new chunk.",
        enum=["MERGE", "SPLIT"]
    )
    reasoning: str = Field(description="Brief explanation for the decision")

# 提示词: 决定是否合并
grouping_prompt = ChatPromptTemplate.from_template(
    """
    You are a smart content organizer. You are reading a stream of statements.
    
    Current Chunk Context:
    "{current_chunk_text}"
    
    Next Proposition:
    "{new_proposition}"
    
    Task: Decide if the 'Next Proposition' belongs to the same topic/context as the 'Current Chunk'.
    - If yes, output 'MERGE'.
    - If it starts a new topic or shifts context significantly, output 'SPLIT'.
    """
)

grouping_chain = grouping_prompt | llm.with_structured_output(GroupingDecision)

def agentic_grouping(propositions: List[str]) -> Dict[str, Any]:
    if not propositions:
        return {"chunks": [], "logs": []}

    chunks = []
    current_chunk = [propositions[0]]
    logs = []
    
    logger.info(f"开始智能聚合,共 {len(propositions)} 条命题...")

    for i in range(1, len(propositions)):
        prop = propositions[i]
        current_chunk_text = " ".join(current_chunk)
        
        try:
            decision_obj = grouping_chain.invoke({
                "current_chunk_text": current_chunk_text,
                "new_proposition": prop
            })
            
            decision = decision_obj.decision
            reason = decision_obj.reasoning
            
            log_entry = {
                "proposition": prop,
                "decision": decision,
                "reason": reason,
                "context_preview": current_chunk_text[:50] + "..."
            }
            logs.append(log_entry)
            
            logger.info(f"[{decision}] '{prop[:30]}...' -> {reason}")

            if decision == "MERGE":
                current_chunk.append(prop)
            else:
                chunks.append(" ".join(current_chunk))
                current_chunk = [prop]
                
        except Exception as e:
            logger.error(f"聚合决策失败: {e}")
            # 降级策略: 默认合并,或者根据长度强行切分。这里选择保留到当前块。
            current_chunk.append(prop)
            
    # 添加最后一个块
    if current_chunk:
        chunks.append(" ".join(current_chunk))
        
    return {"chunks": chunks, "logs": logs}

# ==========================================
# 报告生成与主流程
# ==========================================

def generate_markdown_report(text: str, propositions: List[str], grouping_result: Dict[str, Any], filepath: str):
    chunks = grouping_result["chunks"]
    logs = grouping_result["logs"]
    
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("# Agentic + Proposition Chunking 测试报告\n\n")
        
        f.write("## 1. 原始文本\n")
        f.write(f"> {text}\n\n")
        
        f.write("## 2. 命题提取结果 (Proposition Extraction)\n")
        for i, p in enumerate(propositions):
            f.write(f"- **P{i+1}**: {p}\n")
        f.write("\n")
        
        f.write("## 3. 聚合决策日志 (Agentic Grouping Log)\n")
        f.write("| 命题 | 决策 | 理由 |\n")
        f.write("| --- | --- | --- |\n")
        for log in logs:
            f.write(f"| {log['proposition']} | **{log['decision']}** | {log['reason']} |\n")
        f.write("\n")
        
        f.write("## 4. 最终切分结果 (Final Chunks)\n")
        for i, chunk in enumerate(chunks):
            f.write(f"### Chunk {i+1}\n")
            f.write(f"{chunk}\n\n")

def run_demo():
    # 测试文本: 包含明显的话题转换 (Tesla -> RAG -> Apple)
    raw_text = (
        "构建方式该数据集名为NTIRE 2025 RGB2RAW,其构建基于三种智能手机(iPhoneX、SamsungS9和Samsung21)所拍摄的图像。数据集包含标准化的Bayer Pattern RGGB格式的RAW图像,并已经过白平衡校正。图像被分割成多个`512x512x4`尺寸的块,对应的RGB图像为`1024x1024x3`。每张RAW图像都有与之关联的元数据文件。构建过程中,为了保持精度同时减小文件大小,图像被保存为`uint16`格式。特点数据集的特点在于其涵盖了室内外、昼夜不同场景,以及不同的ISO和快门速度级别。它不仅提供了用于NTIRE 2025挑战的验证RGB图像,还包括了大量的RAW-RGB图像对,便于进行图像处理任务如RAW图像重建、ISP学习、图像去噪等。所有RGB图像均以无损PNG格式保存,确保了图像质量。使用方法使用该数据集时,可以通过提供的代码加载RAW图像,并转换为浮点数格式以供模型使用。同时,用户可以加载关联的元数据文件以获取更多图像信息。数据集的使用不仅限于比赛,亦可用于学术研究和商业应用,遵循MIT许可证。背景与挑战背景概述RGB2RAW数据集,全称为NTIRE 2025 RGB2RAW Dataset,是在图像处理与低层次视觉研究领域具有重要影响力的数据集。该数据集由Marcos V Conde, Florin Vasluianu和Radu Timofte等研究人员于2024年创建,旨在推动深度学习在盲RAW图像恢复和超分辨率方面的应用。数据集包含来自iPhoneX、SamsungS9和Samsung21三种智能手机的图像,可用于重构RAW图像、学习ISP处理、图像去噪等多种任务。其标准化至Bayer Pattern RGGB格式,并进行白平衡校正,为相关领域的研究提供了宝贵的资源。当前挑战该数据集在构建过程中面临的挑战主要包括:如何精确地从sRGB图像重构RAW图像,以模拟手机ISP的输出;如何在保持高精度的同时,优化数据存储大小;以及如何通过深度学习技术处理不同场景(室内/室外、白天/夜晚、不同ISO和快门速度)下的图像。此外,数据集的使用者需要克服如何在比赛中提交符合要求的重构RAW图像的挑战,以及如何有效利用数据集中的元数据以优化模型训练等难题。常用场景经典使用场景在图像处理与计算机视觉领域,RGB2RAW数据集被广泛应用于从标准RGB图像重构原始RAW图像的研究。该数据集包含来自iPhoneX、SamsungS9和Samsung21三种智能手机的图像,支持诸如学习图像信号处理器(ISP)以处理RAW图像至RGB格式、对RAW图像添加噪声以训练去噪器等多种任务,是图像质量提升和图像处理算法研究的经典资源。解决学术问题该数据集解决了图像处理中RAW与RGB格式转换的学术难题,为研究人员提供了一种评估图像重构、ISP模拟和图像去噪算法性能的标准方法。其标准化和预处理后的数据格式,有助于深度学习模型在低级视觉任务中的训练和验证,推动了图像重建和视觉质量提升相关研究的进展。衍生相关工作基于RGB2RAW数据集,已衍生出多项相关工作,如Efficient Deep Blind Raw Image Restoration和BSRAW: Improving blind raw image super-resolution等。这些研究在图像重建、超分辨率和盲去噪等方面取得了显著进展,为图像处理领域的发展贡献了新的理论和实践成果。"
    )
    
    # 1. 提取
    propositions = extract_propositions(raw_text)
    
    # 保存中间结果
    with open("01_chunking/output/propositions.json", "w", encoding="utf-8") as f:
        json.dump(propositions, f, indent=2, ensure_ascii=False)
        
    # 2. 聚合
    grouping_res = agentic_grouping(propositions)
    
    # 保存最终结果
    with open("01_chunking/output/final_chunks.json", "w", encoding="utf-8") as f:
        json.dump(grouping_res["chunks"], f, indent=2, ensure_ascii=False)
        
    # 3. 生成报告
    generate_markdown_report(raw_text, propositions, grouping_res, "01_chunking/output/test_report.md")
    
    print("\n" + "="*50)
    print("✅ 测试完成！")
    print("中间结果: 01_chunking/output/propositions.json")
    print("最终结果: 01_chunking/output/final_chunks.json")
    print("详细报告: 01_chunking/output/test_report.md")
    print("="*50)

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ 错误: 未配置 OPENAI_API_KEY,无法运行 LLM。请编辑 .env 文件。")
    else:
        run_demo()
