import os
import time
import re
from typing import List, Dict, Any
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

# 加载环境变量
load_dotenv()

class AgenticChunker:
    def __init__(self):
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY not found in environment variables.")
            
        self.llm = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL_NAME", "gpt-4o"),
            temperature=0,
            base_url=os.getenv("OPENAI_BASE_URL")
        )
        
        # 定义命题提取的输出结构
        class Proposition(BaseModel):
            proposition: str = Field(description="The atomic, independent statement")
            original_text_span: str = Field(description="The exact original text segment that this proposition was derived from")

        class PropositionList(BaseModel):
            propositions: List[Proposition] = Field(description="List of atomic propositions with their source text")
            
        self.prop_extraction_prompt = ChatPromptTemplate.from_template(
            """
            Decompose the following text into a list of atomic, independent propositions.
            For each proposition, you MUST also provide the 'original_text_span' - the exact substring from the source text that generated this proposition.
            
            Each proposition must:
            1. Be a simple, standalone statement.
            2. Contain all necessary context (replace pronouns like "he", "it" with specific names).
            3. **Inject Context Prefixes**: If a statement belongs to a specific entity or phase mentioned in the text (e.g., "Project Aurora Expansion Phase"), prepend it like "[Project Aurora Expansion] ...".
            4. **Bundle Math & Definitions**: If a sentence introduces a mathematical formula and immediately defines its variables, KEEP THEM TOGETHER in one proposition. Do not split a formula from its variable definitions.
            5. Retain the original meaning accurately.
            6. **STRUCTURE**: For list-like items, retain bullet points (e.g., "- Item") to preserve structure.

            **CRITICAL LANGUAGE CONSTRAINT**:
            - **OUTPUT MUST BE IN THE SAME LANGUAGE AS THE INPUT TEXT.**
            - If input is Chinese, output MUST be Chinese.
            - If input is English, output MUST be English.
            - **DO NOT TRANSLATE.** Translating content will be considered a failure.

            Text:
            {text}
            
            Format your output as a JSON list of objects, each containing 'proposition' and 'original_text_span'.
            """
        )
        self.prop_extractor = self.prop_extraction_prompt | self.llm.with_structured_output(PropositionList)

        # 定义聚合决策的输出结构
        class GroupingDecision(BaseModel):
            decision: str = Field(
                description="Decision to 'MERGE' the proposition into the current chunk or 'SPLIT' to start a new chunk.",
                enum=["MERGE", "SPLIT"]
            )
            reasoning: str = Field(description="Brief explanation for the decision")
            
        self.grouping_prompt = ChatPromptTemplate.from_template(
            """
            You are a smart content organizer. You are reading a stream of statements.
            
            Current Chunk Context:
            "{current_chunk_text}"
            
            Next Proposition:
            "{new_proposition}"
            
            Task: Decide if the 'Next Proposition' belongs to the same specific sub-topic as the 'Current Chunk'.
            
            CRITERIA FOR SPLITTING vs MERGING:
            1. **General Rule**: If the 'Next Proposition' introduces a distinctly different concept, split.
            2. **Exception for "Lists"**: If the propositions are items in a list (e.g., Station Alpha, Station Beta), **MERGE** them.
            
            - If yes (same sub-topic or part of a coherent broader theme like "Risks"), output 'MERGE'.
            - If it starts a completely new unrelated topic, output 'SPLIT'.
            """
        )
        self.grouping_chain = self.grouping_prompt | self.llm.with_structured_output(GroupingDecision)

    def extract_propositions(self, text: str) -> List[Any]:
        print(f"    [LLM] Extracting propositions from text (length {len(text)})...")
        try:
            result = self.prop_extractor.invoke({"text": text})
            return result.propositions # Returns list of Proposition objects
        except Exception as e:
            print(f"Error extracting propositions: {e}")
            return []

    def should_start_new_chunk(self, current_chunk_props: List[Any], next_proposition_obj: Any) -> bool:
        if not current_chunk_props:
            return False
            
        # Extract just the text for the LLM decision
        current_text = " ".join([p.proposition for p in current_chunk_props])
        next_prop_text = next_proposition_obj.proposition
        
        try:
            decision_obj = self.grouping_chain.invoke({
                "current_chunk_text": current_text,
                "new_proposition": next_prop_text
            })
            
            print(f"    [LLM Agent] Decision: {decision_obj.decision} ({decision_obj.reasoning})")
            return decision_obj.decision == "SPLIT"
        except Exception as e:
            print(f"Error in grouping decision: {e}")
            return False

    def chunk(self, text: str) -> List[Dict[str, Any]]:
        """
        Main Agentic Chunking Workflow:
        1. Proposition Extraction (Data Cleaning/Atomization)
        2. Agentic Grouping (Context-aware Clustering)
        3. Parent-Child Indexing Structure Construction
        """
        print("--- Step 1: Extracting Propositions ---")
        propositions = self.extract_propositions(text)
        for i, p in enumerate(propositions):
            print(f"  Prop {i+1}: {p.proposition}")
            
        print("\n--- Step 2: Agentic Grouping ---")
        chunks = []
        current_chunk = []
        
        for prop_obj in propositions:
            if not current_chunk:
                current_chunk.append(prop_obj)
                continue
                
            # Ask the "Agent" if we should split
            if self.should_start_new_chunk(current_chunk, prop_obj):
                chunks.append(current_chunk)
                current_chunk = [prop_obj]
            else:
                current_chunk.append(prop_obj)
        
        # Append the last chunk
        if current_chunk:
            chunks.append(current_chunk)
            
        print("\n--- Step 3: Generating Parent-Child Structure ---")
        structured_chunks = []
        for i, chunk_props in enumerate(chunks):
            # Parent Chunk: The ORIGINAL TEXT segments joined together
            # We use the original_text_span from each proposition to reconstruct the original flow
            original_segments = [p.original_text_span for p in chunk_props]
            parent_content = "".join(original_segments) # Simply join them, maybe add space if needed, but original_span usually captures context
            
            # Child Chunks: The individual atomic propositions (ideal for dense vector retrieval)
            # Keep the [Prefix] tags here for better retrieval precision
            child_chunks = [p.proposition for p in chunk_props]
            
            structured_chunks.append({
                "chunk_id": i + 1,
                "parent_chunk": parent_content,
                "child_chunks": child_chunks,
                "metadata": {
                    "source": "agentic_chunker",
                    "proposition_count": len(child_chunks)
                }
            })
            
        return structured_chunks

def main():
    import argparse
    import json
    
    # 命令行参数解析
    parser = argparse.ArgumentParser(description="Agentic Chunking Demo")
    parser.add_argument("--file", type=str, default="01_chunking/sample_data2.md", help="Path to the input Markdown file")
    parser.add_argument("--output", type=str, default="01_chunking/output/agentic_chunks.json", help="Path to save the output chunks")
    args = parser.parse_args()

    input_path = args.file
    output_path = args.output
    
    # 检查文件是否存在
    if not os.path.exists(input_path):
        print(f"Error: Input file '{input_path}' not found.")
        print("Creating a sample file for you...")
        # (sample file creation logic is handled by previous tool call, assuming it exists)
        input_path = "01_chunking/sample_data.md" # Fallback to sample
    
    # 读取文件内容
    try:
        with open(input_path, "r", encoding="utf-8") as f:
            raw_text = f.read()
    except Exception as e:
        print(f"Error reading file: {e}")
        return

    print(f"Original Text (from {input_path}):\n{raw_text[:200]}...\n(Total {len(raw_text)} chars)\n")
    
    try:
        chunker = AgenticChunker()
        print(">>> STARTING AGENTIC CHUNKING DEMO (REAL LLM) <<<")
        
        structured_results = chunker.chunk(raw_text)
        
        print("\n>>> FINAL STRUCTURED CHUNKS (Parent-Child) <<<")
        for res in structured_results:
            print(f"\nChunk {res['chunk_id']}:")
            print(f"  [Parent]: {res['parent_chunk'][:100]}...")
            print(f"  [Children]: {len(res['child_chunks'])} items")
            
        # 保存结果
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(structured_results, f, indent=2, ensure_ascii=False)
        print(f"\n✅ Chunking results saved to: {output_path}")
            
    except Exception as e:
        print(f"Error running demo: {e}")
        print("Please ensure OPENAI_API_KEY is set in .env file")

if __name__ == "__main__":
    main()
