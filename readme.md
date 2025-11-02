# 🧑‍⚕️ Medical RAG Chatbot

A full-stack, retrieval-augmented medical chatbot that intelligently answers health-related questions using your own curated medical documents and open-source LLMs via Ollama Cloud.

## 🚀 Features
- **Semantic Retrieval:** Finds the most relevant medical info from your reference PDF.
- **Open-source LLM Powered:** Uses free, high-quality LLMs from Ollama Cloud.
- **Streamlit Web App:** Clean, easy-to-use chat interface.
- **Fast & Local:** Vector search powered by FAISS and Sentence Transformers.
- **Expandable:** Add more medical data, models, or features anytime.

## 📋 Structure

Medical RAG app/
├── .env # Environment variables (API keys, not tracked by git)
├── .gitignore
├── app.py # Streamlit app main file
├── chunks.pkl # Pickled document chunks
├── embeddings.npy # Numpy array of embeddings
├── faiss_medical.index # FAISS vector store
├── Medical_book.pdf # Example medical source document
├── Medical_Chatbot.ipynb # Jupyter pipeline notebook
├── requirements.txt
└── README.md


## ⚡️ Quick Start

1. **Clone this repo**  
2. **Set up a Python environment** (e.g., `conda create -n Medical python=3.10`)
3. **Install dependencies**  

pip install -r requirements.txt 

4. **Put your Ollama API key in `.env`:**  

OLLAMA_API_KEY=your_actual_key 

5. **Run the app:**  



## 🤖 How it works

- Loads your medical reference PDF.
- Splits into semantic chunks; computes embeddings.
- Saves chunks & vectors for fast retrieval.
- Uses FAISS for similarity search.
- Builds context for user queries.
- Gets rich answers from Ollama LLM, grounded in your data.

## 🔒 Safety

- `.env` with API credentials is **never** pushed to git.
- Python virtual env is ignored.
- All intermediate files (chunks, embeddings, index) can be rebuilt any time.

## 📚 Credits

Inspired by RAG best practices, Ollama Cloud, and open-source AI community.

---
