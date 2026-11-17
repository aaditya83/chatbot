# End-to-End AI Assistant

An all-in-one AI Assistant built with Streamlit and various machine learning tools.

## Features

This application includes four main tabs:
1. **💬 Chatbot**: An interactive chatbot using `meta-llama/Meta-Llama-3-8B-Instruct` via the Hugging Face Inference API.
2. **😊 Sentiment Analyzer**: A machine learning model (trained on IMDB movie reviews) that predicts sentiment for input text.
3. **📝 Summarizer**: Summarizes long text into concise output using the Llama-3 model.
4. **📄 PDF Q&A**: Upload a PDF document and ask questions about its content using `SentenceTransformers` and FAISS.

## Installation

1. **Clone the repository** (if you haven't already):
   ```bash
   git clone <your-repo-url>
   cd chatbot
   ```

2. **Install the dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the sentiment model** (optional if the model files are already present):
   ```bash
   python src/train_model.py
   ```
   This reads the dataset from `data/IMDB Dataset.csv` and saves the model to `data/sentiment_model.pkl` and `data/vectorizer.pkl`.

4. **Configure the Hugging Face token**:
   Create `.streamlit/secrets.toml` in the project directory with your Hugging Face access token:
   ```toml
   HF_TOKEN = "hf_your_token_here"
   ```
   Keep this file private; it is excluded from Git.

## Usage

Run the Streamlit application:
```bash
streamlit run app.py
```

The app opens in your browser, where you can navigate through the different tabs to interact with the AI features.

## Project structure

```text
chatbot/
├── app.py
├── README.md
├── requirements.txt
├── .streamlit/
├── src/
│   ├── ch.py
│   ├── sent.py
│   ├── sum.py
│   ├── pdf.py
│   └── train_model.py
├── data/
│   ├── IMDB Dataset.csv
│   ├── sentiment_model.pkl
│   ├── vectorizer.pkl
│   └── t.txt
└── .gitignore
```

## Files
- `app.py`: The main Streamlit dashboard.
- `src/ch.py`: Chatbot logic calling the Hugging Face Inference API.
- `src/sent.py`: Sentiment analysis using the trained Logistic Regression model.
- `src/sum.py`: Text summarization using the Hugging Face Inference API.
- `src/pdf.py`: PDF text extraction, embedding creation, and RAG logic.
- `src/train_model.py`: Training script for the sentiment analysis model.
