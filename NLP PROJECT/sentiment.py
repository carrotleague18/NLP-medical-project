import pandas as pd
from typing import Dict, Any, List
from transformers import pipeline
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import numpy as np

@st.cache_resource
def get_pipeline(model_name: str) -> Any:
    """
    Loads and caches the Hugging Face sentiment analysis pipeline.
    Supported model_name options: 'DistilBERT' or 'RoBERTa'.
    """
    if model_name == "RoBERTa":
        # RoBERTa base model fine-tuned on SST-2
        model_id = "siebert/sentiment-roberta-large-english"
    else:
        # Default to DistilBERT fine-tuned on SST-2
        model_id = "distilbert-base-uncased-finetuned-sst-2-english"
    
    return pipeline("sentiment-analysis", model=model_id)

def analyze_sentiment(texts: List[str], model_name: str, confidence_threshold: float) -> List[Dict[str, Any]]:
    """
    Analyzes a list of texts using the selected Hugging Face pipeline.
    Applies a confidence threshold to output 'Uncertain' if needed.
    """
    classifier = get_pipeline(model_name)
    results = classifier(texts)
    
    final_results = []
    for res in results:
        label = res['label']
        score = res['score']
        
        # Convert label nomenclature if necessary
        if label in ["LABEL_1", "POSITIVE"]:
            clean_label = "Positive"
        else:
            clean_label = "Negative"
            
        # Apply threshold filtering
        if score < confidence_threshold:
            clean_label = "Uncertain"
            
        final_results.append({
            "label": clean_label,
            "score": float(score),
            "raw_label": label
        })
    return final_results

@st.cache_resource
def get_baseline_model() -> tuple[TfidfVectorizer, LogisticRegression]:
    """
    Creates and trains a very basic TF-IDF + Logistic Regression model
    on a tiny synthetic sample for comparison structure purposes.
    """
    texts = [
        "I love this product, it is amazing!", "This is the best experience ever.",
        "Absolutely wonderful and spectacular.", "Incredibly happy and satisfied.",
        "I hate this, it is terrible.", "This is the worst experience ever.",
        "Absolutely awful and disastrous.", "Incredibly unhappy and annoyed."
    ]
    labels = [1, 1, 1, 1, 0, 0, 0, 0] # 1 = Positive, 0 = Negative
    
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(texts)
    model = LogisticRegression()
    model.fit(X, labels)
    return vectorizer, model

def analyze_baseline(texts: List[str], confidence_threshold: float) -> List[Dict[str, Any]]:
    """
    Analyzes text list using the baseline TF-IDF + Logistic Regression model.
    """
    vectorizer, model = get_baseline_model()
    X = vectorizer.transform(texts)
    probs = model.predict_proba(X)
    
    results = []
    for prob in probs:
        # Class probabilities: index 0 is Negative, index 1 is Positive
        neg_prob, pos_prob = prob[0], prob[1]
        if pos_prob >= 0.5:
            label = "Positive"
            score = pos_prob
        else:
            label = "Negative"
            score = neg_prob
            
        if score < confidence_threshold:
            label = "Uncertain"
            
        results.append({
            "label": label,
            "score": float(score)
        })
    return results