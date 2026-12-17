import os
import argparse
import time
import pandas as pd
import torch
import gc
from langchain.vectorstores import Chroma
from sentence_transformers import SentenceTransformer, util
from bert_score import score as bert_score_func
import transformers

# Import ทั้ง Pipeline เดิม และ Baseline
from chatbot_pipeline_eval_changed_token import load_llm_model, initialize_bm25_from_chroma, retrieve_relevant_chunks, generate_response, embedding_function
from chatbot_pipeline_based import retrieve_baseline_rag, retrieve_graph_rag_by_source, generate_baseline_response

transformers.logging.set_verbosity_error()

def run_single_experiment(args):
    tokenizer_llm, model_llm = load_llm_model()
    eval_model = SentenceTransformer("all-MiniLM-L6-v2")
    
    db_path = f"/home/testuser/phanita/CERN_GIT/CERN_PROJ/chroma_experiments/{args.chunk_type}"
    db = Chroma(persist_directory=db_path, embedding_function=embedding_function)
    bm25, bm25_docs = initialize_bm25_from_chroma(db)

    dataset = pd.read_excel("/home/testuser/phanita/CERN_GIT/CERN_PROJ/ground_truth_dataset.xlsx")
    results = []

    for run_id in range(1, 4):
        for idx, row in dataset.iterrows():
            query = row['question']
            
            # --- START MEASURING LATENCY ---
            if args.mode == "baseline":
                start_ret = time.time()
                ret_text, internal, external, sources = retrieve_baseline_rag(query, db, top_k=args.top_k)
                ret_lat = time.time() - start_ret
                
                start_gen = time.time()
                response = generate_baseline_response(tokenizer_llm, model_llm, query, ret_text)
                gen_lat = time.time() - start_gen
            elif args.mode == "graphrag":
                start_ret = time.time()
                ret_text, internal, external, sources = retrieve_graph_rag_by_source(query, db, top_k=args.top_k)
                ret_lat = time.time() - start_ret
                
                start_gen = time.time()
                response = generate_baseline_response(tokenizer_llm, model_llm, query, ret_text)
                gen_lat = time.time() - start_gen
            else:
                start_ret = time.time()
                ret_text, internal, external, sources = retrieve_relevant_chunks(
                    query, bm25, bm25_docs, alpha=args.alpha, top_k=args.top_k, 
                    rerank_k=args.rerank_k, semantic_threshold=args.semantic_th
                )
                ret_lat = time.time() - start_ret
    
                start_gen = time.time()
                response = generate_response(tokenizer_llm, model_llm, query, ret_text, internal, external)
                gen_lat = time.time() - start_gen
            # --- END MEASURING LATENCY ---

            # Scoring (Binary & Semantic)
            binary = 1 if str(row['golden_answer']).lower() in response.lower() else 0
            emb_g = eval_model.encode(str(row['golden_answer']), convert_to_tensor=True)
            emb_a = eval_model.encode(response, convert_to_tensor=True)
            semantic = util.pytorch_cos_sim(emb_g, emb_a).item()

            ## BERTScore
            P, R, F1 = bert_score_func([response], 
                                       [str(row['golden_answer'])], 
                                       lang="en", model_type="roberta-large",
                                       rescale_with_baseline=False,
                                       device="cpu")
            bert_p = P.item()
            bert_r = R.item()
            bert_f1 = F1.item()

            # Retrieval Match (Source Check)
            unique_srcs = [os.path.basename(s) for s in sources]
            retrieval_match = 1 if str(row['original_source']) in unique_srcs else 0


            results.append({
                "iteration": run_id,
                "mode": args.mode,
                "retrieval_latency": ret_lat,
                "generation_latency": gen_lat,
                "total_latency": ret_lat + gen_lat,
                "binary_score": binary,
                "semantic_score": semantic,
                "bert_precision": bert_p,
                "bert_recall": bert_r,
                "bert_f1": bert_f1,
                "retrieval_match": retrieval_match,
                "model_answer": response,
                "question": query,
                "golden_answer": row['golden_answer']
            })

    # Save CSV
    df = pd.DataFrame(results)
    output_name = f"eval_{args.mode}_{args.chunk_type}.csv"
    df.to_csv(f"/home/testuser/phanita/CERN_GIT/CERN_PROJ/output_evaluation_06112026/{output_name}", index=False)
    
    summary = {
        "avg_binary": df["binary_score"].mean(),
        "avg_semantic": df["semantic_score"].mean(),
        "avg_ret_lat": df["retrieval_latency"].mean(),
        "avg_gen_lat": df["generation_latency"].mean(),
        "avg_bert_p": df["bert_precision"].mean(),
        "avg_bert_r": df["bert_recall"].mean(),
        "avg_bert_f1": df["bert_f1"].mean(),
        "avg_retrieval": df["retrieval_match"].mean()
    }
    print(f"SUMMARY_START|{summary}|SUMMARY_END")

    del model_llm
    torch.cuda.empty_cache()
    gc.collect()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["advance", "baseline", "graphrag"], default="advance")
    parser.add_argument("--chunk_type")
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--rerank_k", type=int, default=3)
    parser.add_argument("--semantic_th", type=float, default=0.6)
    run_single_experiment(parser.parse_args())