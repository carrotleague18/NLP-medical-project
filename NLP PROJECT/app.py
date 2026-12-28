import streamlit as st
import pandas as pd
import numpy as np
import datetime
import plotly.express as px
import plotly.graph_objects as go
from sentiment import analyze_sentiment, analyze_baseline
from utils import detect_text_column

# Page Config
st.set_page_config(page_title="Sentiment Analysis", page_icon="🧠", layout="wide")

# Theme/Session Configuration initialization
if "history" not in st.session_state:
    st.session_state.history = []

# Colors
COLOR_MAP = {
    "Positive": "#2ecc71",
    "Negative": "#e74c3c",
    "Uncertain": "#f39c12"
}

# Sidebar
st.sidebar.title("⚙️ Controls")
model_choice = st.sidebar.selectbox("Model Selector", ["DistilBERT", "RoBERTa"])
confidence_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.5,
    max_value=1.0,
    value=0.6,
    step=0.05,
    help="Predictions with confidence score below this will be categorized as 'Uncertain'"
)

st.sidebar.divider()
st.sidebar.caption("Built with Hugging Face & Streamlit")

# App Header
st.title("🧠 NLP Sentiment Analysis Dashboard")
st.write("Analyze user reviews, social posts, or general text batches interactively using Transformer models.")
st.divider()

# Tabs
tab_analyze, tab_batch, tab_metrics, tab_baseline, tab_history = st.tabs([
    "🔍 Analyze Text",
    "📁 Batch Upload",
    "📈 Metrics & Distribution",
    "⚖️ Baseline Comparison",
    "📜 History"
])

# 1. ANALYZE TAB
with tab_analyze:
    st.subheader("Single-text Sentiment Analysis")
    user_input = st.text_area("Enter text below:", "I absolutely love how responsive and intuitive this tool is!")
    
    if st.button("Analyze", key="btn_single"):
        if user_input.strip() == "":
            st.warning("Please enter some text.")
        else:
            with st.spinner("Running inference..."):
                res = analyze_sentiment([user_input], model_choice, confidence_threshold)[0]
                
            label = res["label"]
            score = res["score"]
            
            # Update History
            st.session_state.history.append({
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "text": user_input,
                "label": label,
                "score": score,
                "model": model_choice
            })
            
            col1, col2 = st.columns([1, 2])
            with col1:
                st.metric(
                    label="Resulting Sentiment",
                    value=label,
                    delta=f"{score:.2%} confidence"
                )
                
            with col2:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=score * 100,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Confidence Score %"},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': COLOR_MAP[label]},
                        'steps': [
                            {'range': [0, 50], 'color': "#f5f5f5"},
                            {'range': [50, 100], 'color': "#e0e0e0"}
                        ]
                    }
                ))
                fig.update_layout(height=250, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Displays model certainty level in predicting specified sentiment class.")

# 2. BATCH UPLOAD TAB
with tab_batch:
    st.subheader("CSV Batch Processing")
    uploaded_file = st.file_uploader("Upload a CSV containing text content", type=["csv"])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        text_col = detect_text_column(df)
        
        if text_col:
            st.success(f"Auto-detected column for analysis: **{text_col}**")
            if st.button("Run Batch Analysis"):
                progress_bar = st.progress(0)
                texts = df[text_col].astype(str).tolist()
                results = []
                
                # Batching predictions
                batch_size = 8
                for i in range(0, len(texts), batch_size):
                    chunk = texts[i:i + batch_size]
                    chunk_res = analyze_sentiment(chunk, model_choice, confidence_threshold)
                    results.extend(chunk_res)
                    progress_bar.progress(min((i + batch_size) / len(texts), 1.0))
                
                df["Predicted Sentiment"] = [r["label"] for r in results]
                df["Confidence"] = [r["score"] for r in results]
                df["Analysis Timestamp"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                
                # Record batch execution to session-state history
                for idx, row in df.iterrows():
                    st.session_state.history.append({
                        "timestamp": row["Analysis Timestamp"],
                        "text": str(row[text_col]),
                        "label": row["Predicted Sentiment"],
                        "score": row["Confidence"],
                        "model": model_choice
                    })
                
                st.dataframe(df, use_container_width=True)
                
                csv_download = df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Download Results as CSV",
                    data=csv_download,
                    file_name="analyzed_sentiment_results.csv",
                    mime="text/csv"
                )
        else:
            st.error("Could not determine a valid string column for text processing.")

# 3. METRICS TAB
with tab_metrics:
    st.subheader("Global Analytics (Current Session Performance)")
    if len(st.session_state.history) > 0:
        hist_df = pd.DataFrame(st.session_state.history)
        
        total = len(hist_df)
        pos_pct = len(hist_df[hist_df["label"] == "Positive"]) / total
        neg_pct = len(hist_df[hist_df["label"] == "Negative"]) / total
        avg_conf = hist_df["score"].mean()
        
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("Total Evaluated", total)
        col_m2.metric("Positive Ratio", f"{pos_pct:.1%}")
        col_m3.metric("Negative Ratio", f"{neg_pct:.1%}")
        col_m4.metric("Avg Confidence", f"{avg_conf:.1%}")
        
        st.divider()
        
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            # Pie Chart
            distribution = hist_df["label"].value_counts().reset_index()
            distribution.columns = ["Sentiment", "Count"]
            fig_pie = px.pie(
                distribution, 
                names="Sentiment", 
                values="Count", 
                color="Sentiment",
                color_discrete_map=COLOR_MAP,
                title="Overall Sentiment Distribution"
            )
            st.plotly_chart(fig_pie, use_container_width=True)
            st.caption("A proportional pie-chart visualization tracking distribution ratio of assigned labels.")
            
        with col_c2:
            # Histogram
            fig_hist = px.histogram(
                hist_df, 
                x="score", 
                nbins=15, 
                title="Confidence Score Distribution",
                color_discrete_sequence=["#9b59b6"]
            )
            fig_hist.update_layout(xaxis_title="Confidence Score", yaxis_title="Frequency")
            st.plotly_chart(fig_hist, use_container_width=True)
            st.caption("Distribution frequency of certainty thresholds assigned across inferences.")
    else:
        st.info("No data analyzed yet in this session. Go to the Single Text or Batch tab to analyze data!")

# 4. BASELINE TAB
with tab_baseline:
    st.subheader("Baseline Model Comparison")
    st.write("Observe discrepancy in predictions using modern Transformers vs classic TF-IDF + Logistic Regression.")
    
    compare_text = st.text_input("Compare Sentence:", "This system could have been better, but it is ultimately mediocre.")
    
    if st.button("Compare"):
        with st.spinner("Calculating outputs..."):
            t_res = analyze_sentiment([compare_text], model_choice, confidence_threshold)[0]
            b_res = analyze_baseline([compare_text], confidence_threshold)[0]
            
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            st.markdown(f"### Transformer: {model_choice}")
            st.markdown(f"**Predicted Category:** `{t_res['label']}`")
            st.markdown(f"**Model Confidence:** `{t_res['score']:.2%}`")
            
        with col_b2:
            st.markdown("### Classic Baseline: Logistic Regression")
            st.markdown(f"**Predicted Category:** `{b_res['label']}`")
            st.markdown(f"**Model Confidence:** `{b_res['score']:.2%}`")

# 5. HISTORY TAB
with tab_history:
    st.subheader("Inference Audit Log")
    if len(st.session_state.history) > 0:
        h_df = pd.DataFrame(st.session_state.history)
        st.dataframe(h_df, use_container_width=True)
        
        if st.button("Clear History"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("History is currently empty.")