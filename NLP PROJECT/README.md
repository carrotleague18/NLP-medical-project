# NLP Sentiment Analysis Dashboard

A beautiful, robust and performant sentiment analysis dashboard built with **Streamlit**, **Hugging Face Transformers**, and **Plotly**.

## Setup Instructions

1. **Clone project structure & install prerequisites**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Streamlit Application**:
   ```bash
   streamlit run app.py
   ```

## File Architecture
- `app.py`: Contains page configs, sidebar parameters, components and navigation logic.
- `sentiment.py`: Orchestrates tokenization, classification pipelines, and caches models to avoid re-loads.
- `utils.py`: Provides heuristics for automating header identification in user-uploaded spreadsheets.
- `requirements.txt`: Houses version-locked libraries.

## Limitations & Considerations
- **English Only**: The foundational models used in this runtime (`distilbert-base-uncased-finetuned-sst-2-english`) have been pre-trained and evaluation-optimized specifically on English semantics.
- **Sarcasm and Subtext**: Statistical classification models are traditionally poor at detecting contextual double-entendres and sarcasm.
- **Confidence-Filtered Ambiguity**: Scores that fail to reach the adjustable user threshold defaults directly to 'Uncertain' instead of binary sentiment buckets.