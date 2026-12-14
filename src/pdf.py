from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from groq import Groq
import streamlit as st
import hashlib
import io
import re
import logging
import time
import uuid
from .observe import langfuse

logging.basicConfig(level=logging.INFO,format='%(asctime)s - %(levelname)s - %(message)s')

metrics={"total_questions":0,"total_errors":0,"total_api_calls":0}

@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")
embedder = load_embedder()
client = Groq(api_key=st.secrets["GROQ_API_KEY"])
model = "openai/gpt-oss-20b"

@st.cache_data
def chunk_text(text, chunk_size=800, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

@st.cache_data
def generation_embedding(ch):
    embeddings = embedder.encode(ch)
    return embeddings

@st.cache_resource
def faiss_index(embeddings,hs):
    dimension = embeddings.shape[1]
    ind = faiss.IndexFlatL2(dimension)
    ind.add(np.float32(np.array(embeddings)))
    return ind

def query_router(question):
    if len(question.strip().split()) < 2:
        return None, iter(["Please provide a specific topic or question."])
    q=question.lower()
    docw=["how many",
        "total number",
        "all experiments","no of","list of experiments","number of experiments",
        "total experiments","total exp","exp count","exp number","list all"]
    for k in docw:
        if k in q:
            return "pdf"
    return "general"

def find_experiment_number(question):
    m = re.search(r"(?:experiment|exp\.?)\s*-?\s*(\d+)", question, re.IGNORECASE)
    if not m:
        m = re.search(r"(\d+)(?:st|nd|rd|th)?\s*(?:experiment|exp)\b", question, re.IGNORECASE)
    return int(m.group(1)) if m else None

def get_experiment_context(question, full_text):
    n = find_experiment_number(question)
    if n is None:
        return None
    start_pat = re.compile(rf"Experiment\s*-?\s*0*{n}(?!\d)", re.IGNORECASE)
    end_pat = re.compile(rf"Experiment\s*-?\s*0*{n + 1}(?!\d)", re.IGNORECASE)
    best = ""
    for s in start_pat.finditer(full_text):
        e = end_pat.search(full_text, s.end())
        segment = full_text[s.start(): e.start() if e else len(full_text)]
        if len(segment) > len(best):
            best = segment
    return best[:8000] if best.strip() else None

def counter(full_text):
    pattern = r"(?:Experiment|Exp\.?)\s*-?\s*(\d+)\s*(?:Aim|Objective):\s*(.*?)(?=\s+(?:\d+\.\s*)?Introduction:|\s+Code:|\s+Output:|\n|$)"
    numbers = re.findall(pattern, full_text, re.IGNORECASE|re.DOTALL)
    return numbers

@st.cache_data
def extract_text_from_pdf(filebytes):
    file=io.BytesIO(filebytes)
    reader = PdfReader(file)
    full_text = ""
    tl=[]
    try:
        for i, page in enumerate(reader.pages):
            p = page.extract_text()
            if p:
                tl.append(p)
    except Exception as e:
        global metrics
        metrics["total_errors"] += 1
        logging.exception("Error occurred while extracting text from PDF")
        raise 
    
    full_text = "\n".join(tl)
    return full_text

def process_pdf(uploaded_file,ri):
    byte=uploaded_file.getvalue()
    hs=hashlib.sha256(byte).hexdigest()
    full_text = extract_text_from_pdf(byte)
    chunks = chunk_text(full_text)
    if not chunks:
        logging.warning("[%s] No text extracted from PDF", ri)
        return "Could not extract text from the PDF."
    start_time = time.perf_counter()
    chunk_embeddings = generation_embedding(chunks)
    end_time = time.perf_counter()
    logging.info("%s Time taken to generate embeddings: %.2f seconds", ri, end_time - start_time)
    index=faiss_index(chunk_embeddings, hs)
    return chunks, index, full_text

def pdf(uploaded_file, question):
    try:
        judge = None
        requests_id = str(uuid.uuid4())[:8]
        logging.info("Request ID: %s", requests_id)
        global metrics
        metrics["total_questions"] += 1
        with langfuse.start_as_current_observation(
            as_type="span",
            name="PDF-Processing",
            input={
                "filename": uploaded_file.name
            }
        ) as pdf_trace:
            start_time = time.perf_counter()
            res = process_pdf(uploaded_file, requests_id)
            end_time = time.perf_counter()
            pdf_trace.update(
                output={
                    "status": "completed"
                },
                metadata={
                    "processing_time_seconds": round(
                        end_time - start_time, 3
                    )
                }
            )
        logging.info("[%s] PDF processing completed", requests_id)
        if isinstance(res, str):
            return res
        chunks, index, full_text = res
        stop_time = time.perf_counter()
        logging.info("%s Time taken to process PDF: %.2f seconds", requests_id, stop_time - start_time)
        val = query_router(question)
        logging.info("%s number of chunks generated = %d", requests_id, len(chunks))
        
        if val == "pdf":
            matches = counter(full_text)
            details = "\n".join([f"Experiment {numb}: {title}" for numb, title in matches])
            messages = [
                {"role": "system", "content": "Answer only using the provided PDF context. If the answer is not available or cannot be determined from the context, respond with: The answer was not found in the uploaded PDF. Never return an empty response and never invent information."},
                {"role": "user", "content": f"Context from PDF:\n{details}\n\nQuestion: {question}"}
            ]
            return judge,generate_response(messages, requests_id, question, details) 

        expcontext = get_experiment_context(question, full_text)
        if expcontext:
            messages = [
                {"role": "system", "content": "Answer using only the provided PDF context. If the answer is not in the context, respond with: The answer was not found in the uploaded PDF."},
                {"role": "user", "content": f"Context from PDF:\n{expcontext}\n\nQuestion: {question}"}
            ]
            logging.info("%s Using experiment-specific context for question: %s", requests_id, question)
            judge= judge_answer_quality([expcontext], question)
            return judge,generate_response(messages, requests_id, question, expcontext) 
        
        if val=="general":
            k = min(5, len(chunks))
            with langfuse.start_as_current_observation(
                as_type="span",
                name="Embedding-Generation",
                input={"question": question}
            ) as embedding_trace:

                start_embedding_time = time.perf_counter()

                q_emb = embedder.encode([question])

                end_embedding_time = time.perf_counter()

                embedding_trace.update(
                    output={
                        "embedding_dimensions": int(q_emb.shape[1])
                    },
                    metadata={
                        "embedding_time_seconds": round(
                            end_embedding_time - start_embedding_time, 3
                        )
                    }
                )
            with langfuse.start_as_current_observation(
                as_type="span",
                name="FAISS-Search",
                input={"question": question, "top_k": k}
            ) as trace:
                start_retrieval_time = time.perf_counter()
                distances, indices = index.search(np.array(q_emb), k)
                end_retrieval_time = time.perf_counter()
                trace.update(
                    output={
                        "retrieved_chunks": [chunks[i] for i in indices[0]],
                        "distances": distances[0].tolist()
                    },
                    metadata={
                        "retrieved_count": len(indices[0]),
                        "retrieval_time_seconds": round(
                            end_retrieval_time - start_retrieval_time, 3
                        )
                    }
                )
            logging.info("%s distances: %s", requests_id, distances)
            logging.info("%s Number of retrieved chunks: %s", requests_id, len(indices[0]))
            logging.info("%s Time taken for FAISS search: %.2f seconds", requests_id, end_retrieval_time - start_retrieval_time)
            context = "\n\n".join(chunks[i] for i in indices[0])
            judge = judge_answer_quality([chunks[i] for i in indices[0]], question)
            logging.info("%s Relevance score: %.2f%%", requests_id, judge)
            messages = [
                {"role": "system", "content": "Answer clearly using the provided PDF context. Give complete answers with relevant details. If the answer is not available in the context, say: The answer was not found in the uploaded PDF. Never invent information. Prioritize information directly related to the user's question. Do not combine separate lists or sections unless the question asks for them. Do not add outside information."},
                {"role": "user", "content": f"Context from PDF:\n{context}\n\nQuestion: {question}"}
            ]
            return judge,generate_response(messages, requests_id, question, context) 
        return val
    except Exception as e:
        metrics["total_errors"] += 1
        logging.exception("Error occurred while processing PDF %s", requests_id)
        raise
    
def generate_response(messages, requests_id, question,context):
    with langfuse.start_as_current_observation(
        as_type="generation",
        name="Response-Generation",
        model=model,
        input={"question": question}
    ) as trace:
        start_generation_time = time.perf_counter()
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
            temperature=0,
            reasoning_effort="low",
            max_completion_tokens=2000,
        )
        full_response = ""
        usage = None
        for chunk in response:
            groq_usage = getattr(
                getattr(chunk, "x_groq", None),
                "usage",
                None)
            if groq_usage:
                usage = groq_usage
            if chunk.choices:
                content = chunk.choices[0].delta.content
                if content:
                    full_response += content
                    yield content
        end_generation_time = time.perf_counter()
        ans=evaluate_answer(full_response, question,context)
        langfuse.score_current_trace(
            name="answer_correctness",
            value=ans,
            data_type="NUMERIC",
            comment="LLM-as-a-Judge answer evaluation"
        )
        trace.update(
            output={
                "generation_time_seconds": round(
                    end_generation_time - start_generation_time, 3
                ),
                "model_used": model,
                "response": full_response,
                "response_status": "completed" if full_response else "empty",
                "answer_correctness_score": ans
            }
        )
        if usage:
            trace.update(
                usage_details={
                    "input": usage.prompt_tokens,
                    "output": usage.completion_tokens,
                    "total": usage.total_tokens
                }
            )
    metrics["total_api_calls"] += 1
    logging.info("%s Time taken for response generation: %.2f seconds", requests_id, end_generation_time - start_generation_time)

def judge_answer_quality(chunks, question):
    with langfuse.start_as_current_observation(
        as_type="span",
        name="Relevance-Evaluation",
        input={"question": question, "num_chunks": len(chunks)}
    ) as trace:
        relevance_scores = []
        formatted_chunks = "\n\n".join(
        f"Chunk {i+1}:\n{chunk}"
        for i, chunk in enumerate(chunks)
        )
        messages = [
                {"role": "system", "content": """
                    You are a retrieval relevance evaluator.
                    Evaluate each retrieved chunk independently against the user's question.
                    Rules:
                    1. Return 1 if the chunk contains information that is directly or indirectly useful for answering the question, including relevant concepts, definitions, processes, examples, or supporting details.
                    2. Return 0 if a chunk is irrelevant to answering the question.
                    3. Evaluate every chunk separately.
                    4. Preserve the original chunk order.
                    5. Return exactly one label per chunk.
                    6. Return only comma-separated labels.
                    7. Do not provide explanations or additional text.

                    Example output:
                    1, 0, 1, 1, 0
                    """},
                {"role": "user", "content": f"Context:\n{formatted_chunks}\n\nQuestion: {question}"}
        ]
        response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0,
                max_completion_tokens=500,
        )
        score=response.choices[0].message.content.strip().lower()
        if not score:
            logging.warning("Judge returned an empty response.")
            trace.update(
                output={
                    "status": "failed",
                    "reason": "Empty judge response"
                }
            )
            return 0
        logging.info("Raw judge response: %r", score)
        relevance_scores=[expression.strip() for expression in score.split(",")]
        if len(relevance_scores) != len(chunks):
            logging.warning("Expected %d labels but received %d",len(chunks), len(relevance_scores))
            trace.update(
                output={
                    "status": "failed",
                    "reason": "Not enough labels returned by judge"
                }
            )
            return 0
        if any(score not in ["1", "0"] for score in relevance_scores):
            logging.warning("Undefined relevance scores: %s", relevance_scores)
            trace.update(
                output={
                    "status": "failed",
                    "reason": "Undefined relevance scores"
                }
            )
            return 0
        rev=relevance_scores.count("1") / len(relevance_scores) * 100 if relevance_scores else 0
        langfuse.score_current_trace(
            name="context_relevance",
            value=round(rev / 100, 2),
            data_type="NUMERIC",
            comment="Retrieved context relevance"
        )
        trace.update(
            output={
                "raw_judge_response": score,
                "relevance_percentage": round(rev, 2),
                "relevant_chunks": relevance_scores.count("1"),
                "irrelevant_chunks": relevance_scores.count("0"),
                "total_chunks": len(chunks)
            }
        )
    metrics["total_api_calls"] += 1
    return rev

def evaluate_answer(answer,question,context):
    message=[
        {"role": "system",
        "content": """
            You are an expert evaluator for a PDF-based RAG chatbot.
            Evaluate the generated answer using the question and retrieved context.
            Criteria:
            1. Correctness: Is the answer factually correct according to the context?
            2. Relevance: Does it directly answer the question?
            3. Faithfulness: Does it avoid unsupported information?
            Scoring:
            1.0 = Fully correct, relevant, and supported.
            0.5 = Partially correct or incomplete.
            0.0 = Incorrect, irrelevant, or unsupported.
            Return ONLY a numerical score between 0 and 1.
        """
    },
        {
        "role": "user",
        "content": f"Question: {question}\n\nContext:\n{context}\n\nAnswer:\n{answer}"
    }
    ]
    response = client.chat.completions.create(
                model=model,
                messages=message,
                temperature=0,
                max_completion_tokens=500,
    )
    score=float(response.choices[0].message.content.strip())
    return score
    

if __name__ == "__main__":
    print("Type 'quit' or 'exit' to end.\n")
    while True:
        question = input("You: ")
        if question.lower() in ["quit", "exit"]:
            break
        for part in pdf("document.pdf", question):
            print(part, end="", flush=True)
