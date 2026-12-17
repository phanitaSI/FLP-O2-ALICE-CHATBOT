import os
import torch
from typing import List, Tuple
from sentence_transformers import util
from transformers import AutoTokenizer, AutoModelForCausalLM
# นำเข้า class เดิมเพื่อให้ Prompt ทำงานได้ถูกต้อง
from chatbot_pipeline_eval_changed_token import StopOnKeywords, embedding_function, embedder

# --- 1. Baseline Retrieval: Simple Vector Search เท่านั้น ---
def retrieve_baseline_rag(query: str, db, top_k=5) -> Tuple[str, str, List[str], List[str]]:
    # ค้นหาผ่าน Chroma โดยตรง (ไม่มี BM25 / ไม่มี Re-rank)
    results = db.similarity_search_with_score(query, k=top_k)
    
    final_blocks = []
    retrieved_sources = []
    
    for doc, score in results:
        final_blocks.append(doc.page_content)
        if 'source' in doc.metadata:
            retrieved_sources.append(doc.metadata['source'])

    retrieved_text = "\n\n".join(final_blocks)
    return retrieved_text, "", [], retrieved_sources # Baseline ไม่ดึง internal_content[cite: 1]

# --- 2. GraphRAG Retrieval: Source-based Edge Index --- (SOTA)
def retrieve_graph_rag_by_source(query: str, db, top_k=5) -> Tuple[str, str, List[str], List[str]]:
    # ค้นหาโหนดเริ่มต้น (Seed Nodes)
    seeds = db.similarity_search_with_score(query, k=2)
    
    final_blocks = []
    retrieved_sources = []
    unique_contents = set()

    for doc, _ in seeds:
        if doc.page_content not in unique_contents:
            unique_contents.add(doc.page_content)
            final_blocks.append(f"[Direct Match]: {doc.page_content}")
        
        source_name = doc.metadata.get('source')
        if source_name:
            retrieved_sources.append(source_name)
            # จำลอง Graph Edge: ดึงเพื่อนบ้านจากไฟล์ (Source) เดียวกัน
            neighbors = db.get(where={'source': source_name}, limit=3)
            for n_content in neighbors['documents']:
                if n_content not in unique_contents:
                    unique_contents.add(n_content)
                    final_blocks.append(f"[Related Context from {os.path.basename(source_name)}]: {n_content}")

    # ส่งคืนเนื้อหาแบบกระจายตัวตามความสัมพันธ์
    return "\n\n".join(final_blocks[:top_k]), "", [], list(set(retrieved_sources))


# --- 3. Baseline Generation: ใช้ Prompt แบบมาตรฐาน (Vanilla) ---
def generate_baseline_response(tokenizer_llm, model_llm, query: str, retrieved_text: str) -> str:
    prompt = f"""Use the following pieces of context to answer the question at the end. 
    If you don't know the answer, just say that you don't know.

    Context:
    {retrieved_text}

    Question: {query}
    Answer:"""

    inputs = tokenizer_llm(prompt, return_tensors="pt", truncation=True, max_length=3500)
    inputs = {k: v.to(model_llm.device) for k, v in inputs.items()}
    input_length = inputs['input_ids'].shape[1]

    with torch.no_grad():
        outputs = model_llm.generate(
            **inputs, 
            max_new_tokens=512,
            do_sample=False, 
            eos_token_id=tokenizer_llm.eos_token_id
        )
    
    return tokenizer_llm.decode(outputs[0][input_length:], skip_special_tokens=True).strip()

