import streamlit as st
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import requests
import os
import json
from dotenv import load_dotenv


load_dotenv() 
# ----- Load Data and FAISS Index -----
@st.cache_resource
def load_all():
    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    embeddings = np.load("embeddings.npy")
    index = faiss.read_index("faiss_medical.index")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    return chunks, embeddings, index, model

chunks, embeddings, index, model = load_all()

# ----- Ollama API Setup -----
def ask_ollama(prompt, model_name="gpt-oss:20b"):
    api_key = os.getenv("OLLAMA_API_KEY")
    url = "https://ollama.com/api/chat"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    data = {
        "model": model_name,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "stream": True
    }
    try:
        response = requests.post(url, headers=headers, json=data, stream=True, timeout=60)
        if not response.ok:
            st.error(f"Ollama API call failed: {response.status_code} {response.reason}")
            return ""
        full_text = ""
        for line in response.iter_lines():
            if line:
                decoded = line.decode("utf-8")
                try:
                    msg = json.loads(decoded)
                    if "message" in msg and "content" in msg["message"]:
                        full_text += msg["message"]["content"]
                except json.JSONDecodeError:
                    continue
        return full_text.strip()
    except Exception as e:
        st.error(f"Error calling Ollama: {str(e)}")
        return ""


# ----- Chunk Retrieval -----
def get_embedding(text):
    return model.encode([text])[0].astype('float32')

def retrieve_chunks(query, top_k=3):
    query_vec = get_embedding(query).reshape(1, -1)
    D, I = index.search(query_vec, top_k)
    results = [(chunks[i], D[0][idx]) for idx, i in enumerate(I[0])]
    return results

def build_prompt(query, retrieved_chunks):
    context = "\n\n".join([chunk for chunk, score in retrieved_chunks])
    prompt = (
        f"You are a helpful medical assistant. Use the context below to answer the user's question as specifically as possible.\n\n"
        f"Context:\n{context}\n\n"
        f"User Question: {query}\n"
    )
    return prompt

# ----- Streamlit UI -----
st.set_page_config(page_title="Medical Chatbot", layout="centered")
st.title("🧑‍⚕️ Medical Chatbot")
st.markdown("Ask any medical question and get reliable, context-aware answers powered by RAG and Ollama!")

user_question = st.text_input("Your medical question:")

if st.button("Get Answer", disabled=not bool(user_question)):
    with st.spinner("Thinking..."):
        retrieved_chunks = retrieve_chunks(user_question, top_k=3)
        prompt = build_prompt(user_question, retrieved_chunks)
        answer = ask_ollama(prompt)
    if answer:
        st.success("💡 Medical Chatbot Answer:")
        st.write(answer)
    else:
        st.error("No answer received from Ollama. Please check your API key, model, or connection.")
    with st.expander("Show supporting source context"):
        for idx, (chunk, score) in enumerate(retrieved_chunks, 1):
            st.markdown(f"**Source [{idx}]:** *Score: {score:.2f}*")
            st.text(chunk[:600])



