# End-to-End AI Assistant

A Streamlit application that combines conversational AI, sentiment analysis,
text summarization, and PDF question answering.

## Features

- **Chatbot**: Multi-turn chat powered by Groq using `openai/gpt-oss-20b`.
- **Sentiment Analyzer**: TF-IDF and Logistic Regression model trained on the
  IMDB dataset, with neutral sentiment detection for low-confidence predictions.
- **Text Summarizer**: Concise summaries generated through the Groq API.
- **PDF Q&A**: PDF text extraction, chunk embeddings, FAISS retrieval, and
  grounded answers from uploaded documents.
- **RAG Observability**: Langfuse traces for PDF processing, retrieval,
  response generation, relevance, and answer correctness.

## Requirements

- Python 3.10 or later
- Groq API key
- Langfuse project credentials

## Installation

```bash
git clone https://github.com/aaditya83/chatbot.git
cd chatbot
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Configuration

Create `.streamlit/secrets.toml` from the project root:

```toml
GROQ_API_KEY = "gsk_your_groq_api_key"

LANGFUSE_PUBLIC_KEY = "pk-lf-your_public_key"
LANGFUSE_SECRET_KEY = "sk-lf-your_secret_key"
LANGFUSE_BASE_URL = "https://cloud.langfuse.com"
```

Keep the secrets file private. `.streamlit/secrets.toml` is excluded by
`.gitignore`.

The first PDF request downloads the
`sentence-transformers/all-MiniLM-L6-v2` embedding model.

## Usage

Start the application:

```bash
streamlit run app.py
```

Open `http://localhost:8501` to use the chatbot, sentiment analyzer,
summarizer, and PDF Q&A tabs.

## Train the Sentiment Model

Pretrained model files are included in `data/`. To retrain them:

```bash
python src/train_model.py
```

This script reads `data/IMDB Dataset.csv` and writes:

- `data/sentiment_model.pkl`
- `data/vectorizer.pkl`

## Docker

Build and run the application with Docker:

```bash
docker build -f dockerfile -t end-to-end-ai-assistant .
docker run --name ai-assistant -p 8501:8501 \
  -v "$(pwd)/.streamlit/secrets.toml:/app/.streamlit/secrets.toml:ro" \
  end-to-end-ai-assistant
```

## Project Structure

```text
chatbot/
├── app.py                 # Streamlit application
├── dockerfile
├── requirements.txt
├── src/
│   ├── ch.py              # Groq chatbot
│   ├── sent.py            # Sentiment inference
│   ├── sum.py             # Groq text summarizer
│   ├── pdf.py             # PDF RAG pipeline
│   ├── observe.py         # Langfuse setup
│   └── train_model.py     # Sentiment model training
└── data/
    ├── IMDB Dataset.csv
    ├── sentiment_model.pkl
    └── vectorizer.pkl
```
