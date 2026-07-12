import streamlit as st
import fitz  # PyMuPDF
import faiss
import numpy as np
import time
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# ------------------------------------------------------
# 1. Configuration & Setup
# ------------------------------------------------------
st.set_page_config(page_title="Enterprise RAG POC", layout="centered")

# Professional IT Project Title & Justification
st.title("🛡️ Enterprise RAG Architecture POC")
st.markdown("""
**Project Justification & Overview:**

This POC demonstrates a production-ready RAG pipeline designed for secure, high-accuracy document querying. It implements Semantic Chunking and HNSW FAISS indexing for $O(\log N)$ retrieval latency. To mitigate hallucination and Parametric Knowledge Leakage, the architecture employs dynamic confidence-score guardrails and a dual-LLM Actor-Critic pattern.

---
""")

API_KEY = st.secrets["API_KEY"]

# Dual LLM Setup (Generation vs Validation)
GEN_MODEL = "Qwen/Qwen2.5-7B-Instruct-1M:featherless-ai"
VAL_MODEL = "CohereLabs/tiny-aya-global:cohere"

# Guardrail Threshold (If confidence is below this %, block the answer)
CONFIDENCE_THRESHOLD = 50.0 

hf_client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=API_KEY,
)

# ------------------------------------------------------
# 2. Robust LLM Caller
# ------------------------------------------------------
def call_llm_with_retry(model_name, prompt, system_prompt="You are a helpful assistant.", max_retries=3):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}
    ]
    for attempt in range(max_retries):
        try:
            completion = hf_client.chat.completions.create(
                model=model_name,
                messages=messages,
                max_tokens=500,
                temperature=0.1
            )
            return completion.choices[0].message.content
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return f"Error: API failed after {max_retries} attempts."

# ------------------------------------------------------
# 3. Embedder (Lazy Load)
# ------------------------------------------------------
@st.cache_resource
def get_embedder():
    return SentenceTransformer('all-MiniLM-L6-v2')

# ------------------------------------------------------
# 4. Semantic Chunking & HNSW Indexing
# ------------------------------------------------------
@st.cache_data
def process_and_index_pdf(file_bytes):
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    chunks = []
    
    # Semantic chunking (respecting logical paragraph breaks)
    for page_num in range(len(doc)):
        text = doc.load_page(page_num).get_text()
        paragraphs = [p.strip() for p in text.split('\n\n') if len(p.strip()) > 50]
        
        for p in paragraphs:
            chunks.append({
                "page": page_num + 1,
                "text": p.replace('\n', ' ')
            })

    embedder = get_embedder()
    texts = [c["text"] for c in chunks]
# 1. Add normalize_embeddings=True
    embeddings = embedder.encode(texts, normalize_embeddings=True)
    dimension = embeddings.shape[1]
    
    # 2. Tell FAISS to use Inner Product (Cosine Similarity) instead of L2
    index = faiss.IndexHNSWFlat(dimension, 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 40
    index.add(np.array(embeddings))
    
    return index, chunks

# ------------------------------------------------------
# 5. UI, Retrieval & Guardrails
# ------------------------------------------------------
uploaded_file = st.file_uploader("Upload a PDF Document", type=["pdf"])

if uploaded_file is not None:
    with st.spinner("Building HNSW Vector Graph..."):
        faiss_index, doc_chunks = process_and_index_pdf(uploaded_file.read())
    st.success(f"Graph Built! Indexed {len(doc_chunks)} chunks.")

    # --- AUTOMATIC EXECUTIVE SUMMARY GENERATION ---
    # We use session state to ensure it only generates once per document
    if "exec_summary" not in st.session_state or st.session_state.get("last_file") != uploaded_file.name:
        with st.spinner("Generating Executive Summary..."):
            # Grab the first 5 chunks (usually the intro/abstract) to summarize
            intro_text = " \n".join([c["text"] for c in doc_chunks[:5]])
            summary_prompt = f"Based on the following introductory text from a document, provide a very brief, professional executive summary (maximum 3 sentences):\n\n{intro_text}"
            
            summary = call_llm_with_retry(
                GEN_MODEL, 
                summary_prompt, 
                system_prompt="You are a professional IT and business analyst providing concise document overviews."
            )
            
            st.session_state.exec_summary = summary
            st.session_state.last_file = uploaded_file.name

    st.markdown("### 📄 Executive Summary")
    st.info(st.session_state.exec_summary)
    st.divider()

    # --- QUERY INTERFACE ---
    query = st.text_input("Ask a question based on the document:")
    
    if query:
        with st.spinner("Analyzing & Enforcing Guardrails..."):
            
            # --- FASTER RETRIEVAL ---
            embedder = get_embedder()
            # 1. Normalize the query vector to match the database
            query_vector = embedder.encode([query], normalize_embeddings=True)
            faiss_index.hnsw.efSearch = 32
            
            # 2. Because we use Inner Product, FAISS now returns 'similarities' instead of 'distances'
            similarities, indices = faiss_index.search(np.array(query_vector), k=4)
            
            # --- CONFIDENCE MATH ---
            # Inner Product on normalized vectors IS Cosine Similarity (max value is 1.0)
            best_sim = similarities[0][0] 
            
            # 3. Simply multiply by 100 to get a true percentage
            confidence_score = max(0.0, min(100.0, best_sim * 100))
            
            # --- GUARDRAIL CHECK ---
            st.metric("Retrieval Confidence", f"{confidence_score:.1f}%")
            
            if confidence_score < CONFIDENCE_THRESHOLD:
                st.error("🛑 Guardrail Triggered: Low Confidence")
                st.write("**System Response:** I do not have enough evidence in the provided documents to answer this question accurately.")
                
            else:
                retrieved_context = ""
                for i in indices[0]:
                    if i != -1: 
                        chunk = doc_chunks[i]
                        retrieved_context += f"[Page {chunk['page']}]: {chunk['text']}\n\n"
                
                gen_prompt = f"""You are an expert Enterprise Data Analyst AI. Your primary directive is to answer the user's question with high precision, relying EXCLUSIVELY on the provided context.

                ### STRICT RULES:
                    1. Zero Hallucination: Do NOT use any external or prior knowledge. 
                    2. Missing Information: If the exact answer is not explicitly stated in the context, you MUST state: "I do not have enough evidence in the provided documents to answer this question." Do not attempt to guess or extrapolate.
                    3. Tone & Format: Be objective, highly professional, and concise. Use bullet points if explaining multiple steps, facts, or statistics.
                ### CONTEXT:
                {retrieved_context}
                ### USER QUESTION:
                {query}
                ### ANSWER:"""
                
                raw_answer = call_llm_with_retry(
                    GEN_MODEL, 
                    gen_prompt, 
                    system_prompt="You are a strict, objective, and professional enterprise AI. You follow all prompt rules flawlessly."
                )
                # --- VALIDATION (Cohere) ---
                val_prompt = f"""
                Core Task: Verify if the 'Generated Answer' is explicitly supported by the 'Context' provided below.
                Context: 
                {retrieved_context}
                Generated Answer: 
                {raw_answer}
                Instructions:
                - If the text explicitly states the fact or a direct summary of it (e.g., mentioning that prevalence doubled since 1980), you MUST answer 'YES'.
                - Do not reject an answer just because it is concise or summarizes a trend.
                - Answer format: 'YES' or 'NO' followed by a 1-sentence explanation.
                """

                validation_result = call_llm_with_retry(
                    VAL_MODEL, 
                    val_prompt, 
                    system_prompt="You are an objective, precise QA auditor. You check facts without being pedantic or ignoring explicit sentences."
                )

                # --- UI OUTPUT ---
                st.markdown("### Answer")
                st.write(raw_answer)
                
                st.markdown("### Validation Check")
                if "YES" in validation_result.upper():
                    st.success(f"Passed: {validation_result}")
                else:
                    st.warning(f"Failed: {validation_result}")
                
                with st.expander("View Fast-Retrieved Context"):
                    st.write(retrieved_context)
# ------------------------------------------------------
# 6. Source Code Display
# ------------------------------------------------------
st.divider()
with st.expander("🔍 View Complete Application Source Code"):
    # Read the current file (app.py) and display it
    try:
        with open(__file__, "r", encoding="utf-8") as f:
            source_code = f.read()
        st.code(source_code, language="python")
    except Exception as e:
        st.error(f"Could not load source code: {e}")
