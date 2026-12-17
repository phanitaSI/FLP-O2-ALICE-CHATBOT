import os
import re
import torch
import numpy as np
from typing import List, Tuple
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from sklearn.preprocessing import MinMaxScaler
from sentence_transformers import SentenceTransformer, CrossEncoder, util
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer, AutoModelForCausalLM
from langchain.embeddings import SentenceTransformerEmbeddings

from transformers import StoppingCriteria, StoppingCriteriaList
# create stop criteria class avoid repeated response and too much explaination
class StopOnKeywords(StoppingCriteria):
    def __init__(self, keywords, tokenizer, device):
        # แปลงคำสั่งหยุดเป็น token ids (ดักคำว่า ### และ EOS)
        self.stop_ids = [tokenizer.encode(k, add_special_tokens=False)[-1] for k in keywords]
        self.stop_ids.append(tokenizer.eos_token_id)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return input_ids[0][-1] in self.stop_ids

# Constants
STOP_WORDS = set(stopwords.words("english"))
CHUNK_SEPARATOR = "####"
LINKED_FILES_DIR = "/home/testuser/phanita/md_folder"

# Initialize Shared Embedding Function
embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

# Models (Initialize once globally if possible, or inside loader functions)
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu") 
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# ------------------ Model Loaders ------------------
'''
def load_rephraser_model():
    rephraser_model_path = "/home/phanita/.cache/huggingface/hub/models--meta-llama--Llama-3.2-3B-Instruct/snapshots/0cb88a4f764b7a12671c53f0838cd831a0843b95"
    tokenizer = AutoTokenizer.from_pretrained(rephraser_model_path)
    model = AutoModelForCausalLM.from_pretrained(rephraser_model_path, torch_dtype=torch.float16).to("cuda")
    return tokenizer, model
'''
def load_llm_model(): # เปลี่ยน code เพราะการ load
    # กำหนด Path ให้ชัดเจน
    raw_path = "/home/testuser/.cache/huggingface/hub/models--meta-llama--Llama-2-7b-chat-hf/snapshots/f5db02db724555f92da89c216ac04704f23d4590"
    
    # ใช้ abspath เพื่อเปลี่ยนเป็น Full Path ที่ระบบยอมรับว่าเป็น Local Directory
    llm_model_path = os.path.abspath(raw_path)

    # เช็คก่อนว่า Path นี้มีอยู่จริงไหม (เพื่อ debug)
    if not os.path.exists(llm_model_path):
        raise FileNotFoundError(f"ไม่พบโฟลเดอร์โมเดลที่: {llm_model_path}")

    print(f"DEBUG: Loading LLM from {llm_model_path}")

    # โหลดโดยระบุ local_files_only และใช้ Path ที่ทำ abspath แล้ว
    tokenizer = AutoTokenizer.from_pretrained(
        llm_model_path, 
        local_files_only=True,
        trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        llm_model_path, 
        torch_dtype=torch.float16, 
        device_map="auto", # ใช้ auto เพื่อจัดการ memory
        local_files_only=True,
        trust_remote_code=True
    )
    
    return tokenizer, model

# ------------------ Retrieval Helpers ------------------
def initialize_bm25_from_chroma(db):
    data = db.get()
    documents = data['documents']
    metadatas = data['metadatas']
    
    tokenized_docs = [word_tokenize(doc.lower()) for doc in documents]
    bm25 = BM25Okapi(tokenized_docs)
    
    combined_docs = []
    for doc, meta in zip(documents, metadatas):
        combined_docs.append({"content": doc, "metadata": meta})
        
    return bm25, combined_docs
'''
def rephrase_query(tokenizer, model, chat_history, user_input):
    history_str = "\n".join([f"{m['role']}: {m['content']}" for m in chat_history])
    prompt = f"Given the chat history:\n{history_str}\n\nRephrase the following user input to be a standalone search query:\n{user_input}\n\nStandalone Query:"
    
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    outputs = model.generate(**inputs, max_new_tokens=50)
    rephrased = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return rephrased.split("Standalone Query:")[-1].strip()
'''
# ------------------ Core Retrieval (MODIFIED FOR EVALUATION) ------------------
def retrieve_relevant_chunks(
    query: str, 
    bm25: BM25Okapi, 
    bm25_docs: List, 
    alpha=0.4,             
    top_k=5,                # ดึงมาเผื่อเลือก (Candidate pool)
    rerank_k=3,             # เลือกตัวท็อปสุดท้ายที่จะส่งให้ LLM
    hybrid_threshold=0.5,   # not necessary (can ignore in this new code)
    semantic_threshold=0.4  
) -> Tuple[str, str, List[str], List[str]]:
    
    # --- (ส่วนการคำนวณ Hybrid Score เดิมของคุณ) ---
    tokenized_query = word_tokenize(query.lower())
    bm25_scores = bm25.get_scores(tokenized_query)
    query_embedding = embedder.encode(query)
    doc_contents = [d['content'] for d in bm25_docs]
    doc_embeddings = embedder.encode(doc_contents)
    vector_scores = util.cos_sim(query_embedding, doc_embeddings).flatten().numpy()
    
    scaler = MinMaxScaler()
    bm25_norm = scaler.fit_transform(bm25_scores.reshape(-1, 1)).flatten()
    vector_norm = scaler.fit_transform(vector_scores.reshape(-1, 1)).flatten()
    hybrid_scores = (alpha * vector_norm) + ((1 - alpha) * bm25_norm)
    
    # เลือก Candidates (ยังไม่ตัดเหลือ rerank_k)
    top_indices = np.argsort(hybrid_scores)[::-1][:top_k]
    candidate_docs = [bm25_docs[i] for i in top_indices]

    # ให้ Cross-Encoder สัมภาษณ์ทุก Candidate
    pairs = [[query, doc['content']] for doc in candidate_docs]
    cross_scores = reranker.predict(pairs) # ได้คะแนนความแม่นยำสูงจากโมเดล
    
    # รวมข้อมูลแล้ว Sort ตามคะแนน Cross-Encoder (ไม่ใช่ Hybrid Score)
    scored_docs = []
    for i in range(len(candidate_docs)):
        if cross_scores[i] >= semantic_threshold: # กรอง Noise ทิ้งตรงนี้
            scored_docs.append({
                "content": candidate_docs[i]['content'],
                "metadata": candidate_docs[i]['metadata'],
                "score": cross_scores[i]
            })
            
    # เรียงจากมากไปน้อยตามความหมาย (Semantic Similarity)
    sorted_docs = sorted(scored_docs, key=lambda x: x['score'], reverse=True)[:rerank_k]

    if not sorted_docs:
        return "", "", [], []

    final_blocks = [item['content'] for item in sorted_docs]
    final_metas = [item['metadata'] for item in sorted_docs]
    final_scores = [item['score'] for item in sorted_docs]

    # 5. ใส่ลำดับ Source เพื่อให้ LLM ให้น้ำหนักถูก
    formatted_blocks = []
    for i, (block, score) in enumerate(zip(final_blocks, final_scores)):
        formatted_blocks.append(f"### SOURCE {i+1} (Relevance: {score:.2f}):\n{block}")
    
    retrieved_text = "\n\n".join(formatted_blocks)
    
    internal_files = []
    external_links = []
    retrieved_sources = []
    
    for meta in final_metas:
        if 'source' in meta:
            retrieved_sources.append(meta['source'])
            source_path = os.path.join(LINKED_FILES_DIR, os.path.basename(meta['source']))
            if os.path.exists(source_path):
                with open(source_path, 'r', encoding='utf-8') as f:
                    internal_files.append(f.read())
        
        # Simple regex for external links in metadata or content
        links = re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', str(meta))
        external_links.extend(links)

    internal_content = "\n---\n".join(internal_files)

    return retrieved_text, internal_content, list(set(external_links)), retrieved_sources
    
# ------------------ Generation ------------------
def generate_response(tokenizer_llm, model_llm, query: str, retrieved_text: str, internal_content: str, external_links: List[str]) -> str:
    # ปรับ Prompt ให้ชัดเจน และใส่ Marker จบ [END]
    prompt = f"""[INST] <<SYS>>
    You are a precise and factual assistant. Answer using ONLY the provided Sources. 
    If the answer is not in the sources, say you don't have enough information.
    End your response immediately after the answer. Do not repeat the prompt. <</SYS>>
    ### QUESTION:
    {query}
    
    ### SOURCE:
    {retrieved_text}
    
    ### ADDITIONAL FILES:
    {internal_content[:1500]}

    ### EXIERNAL LINKS:
    {external_links}

    ---
    Answer after "### FINAL ANSWER:". [/INST]

    ### FINAL ANSWER:"""

    # ป้องกัน Token 4096 เต็ม จำกัดขาเข้าที่ 3500 เพื่อเหลือที่ว่าง 500+ ให้คำตอบ
    inputs = tokenizer_llm(prompt, return_tensors="pt", truncation=True, max_length=3500)
    inputs = {k: v.to(model_llm.device) for k, v in inputs.items()}
    input_length = inputs['input_ids'].shape[1]

    # Stop Criteria
    stop_keywords = ["[INST]", "</s>", "[END]"]
    stop_criteria = StoppingCriteriaList([StopOnKeywords(stop_keywords, tokenizer_llm, model_llm.device)])

    with torch.no_grad():
        outputs = model_llm.generate(
            **inputs, 
            max_new_tokens=512,        # ให้พื้นที่คำตอบยาวพอที่จะไม่ขาดกลางคัน
            do_sample=True,           # ใช้ Greedy Search เพื่อความแม่นยำ (Deterministic) แต่ทำให้คำขาด
            temperature=0.1,          # add cretation
            repetition_penalty=1.1,   # กันโมเดลพูดซ้ำซากวนลูป
            length_penalty=1.0,        # ไม่บีบและไม่เร่งความยาว (Neutral)
            stopping_criteria=stop_criteria, 
            eos_token_id=tokenizer_llm.eos_token_id, 
            pad_token_id=tokenizer_llm.eos_token_id
        )
    
    # การหั่นเอาเฉพาะคำตอบ (Slicing)วิธีนี้จะไม่มี Prompt เก่าติดมาแน่นอน
    new_tokens = outputs[0][input_length:]
    answer = tokenizer_llm.decode(new_tokens, skip_special_tokens=True).strip()
    
    # ถ้าโมเดลหลุดพิมพ์ ### หรือ [END] มาตอนท้าย ให้ตัดทิ้ง
    for kw in stop_keywords:
        answer = answer.split(kw)[0].strip()

    return answer