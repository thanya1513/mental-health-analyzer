import streamlit as st
import pandas as pd
import datetime
import os
import altair as alt  # Ensure this is imported at the top of your file
from transformers import BertTokenizer, BertForSequenceClassification, pipeline


# Define the log file path at the top
log_file = "mood_log.csv"

# Define mood score mapping
mood_map = {"Negative": -1, "Neutral": 0, "Positive": 1}

# Load fine-tuned model
model_path = "mood_bert_model"
model = BertForSequenceClassification.from_pretrained(model_path)
tokenizer = BertTokenizer.from_pretrained(model_path)

# Create prediction pipeline with confidence scores
classifier = pipeline("text-classification", model=model, tokenizer=tokenizer, return_all_scores=True)

# Streamlit App
st.set_page_config(page_title="🧠 Mood Analyzer", page_icon="")
st.title("🧠 Mental Health Mood Analyzer")
st.write("Describe how you're feeling today and get a mood analysis.")

# Journal Input
user_input = st.text_area("✍️ Your Journal Entry", height=200)

if st.button("🔍 Analyze Mood"):
    if user_input.strip():
        # Run model prediction
        results = classifier(user_input)[0]
        results = sorted(results, key=lambda x: x['score'], reverse=True)

        # Map label
        label_map = {"LABEL_0": "Positive", "LABEL_1": "Negative", "LABEL_2": "Neutral"}
        top_result = results[0]
        predicted_mood = label_map[top_result["label"]]
        confidence = round(top_result["score"] * 100, 2)

        # Display prediction
        st.success(f"**Predicted Mood:** {predicted_mood} ({confidence}%)")

        # Bar chart of all label confidences
        chart_data = pd.DataFrame({
            "Mood": [label_map[r["label"]] for r in results],
            "Confidence": [round(r["score"] * 100, 2) for r in results]
        })
        st.bar_chart(chart_data.set_index("Mood"))

        # Logging to CSV
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_row = pd.DataFrame([[timestamp, user_input, predicted_mood, confidence]],
                               columns=["timestamp", "entry", "mood", "confidence"])

        log_file = "mood_log.csv"
        if os.path.exists(log_file):
            log_df = pd.read_csv(log_file)
            log_df = pd.concat([log_df, log_row], ignore_index=True)
        else:
            log_df = log_row

        log_df.to_csv(log_file, index=False)

# Load mood log file safely
if os.path.exists(log_file):
    df_log = pd.read_csv(log_file)
    st.write("📊 Columns in your log file:", df_log.columns.tolist())
else:
    df_log = pd.DataFrame(columns=["timestamp", "entry", "mood", "confidence"])

# Show mood log
if st.checkbox("📁 Show Recent Mood Log"):
    if os.path.exists(log_file):
        log_df = pd.read_csv(log_file)
        st.dataframe(log_df.tail(10))
    else:
        st.info("No mood logs found yet.")

# Define mood score mapping
mood_map = {"Negative": -1, "Neutral": 0, "Positive": 1}

# Mood trend graph
if st.checkbox("📉 Show Mood Trend Over Time"):
    df_trend = df_log.copy()
    df_trend['mood_score'] = df_trend['mood'].map(mood_map)
    df_trend['timestamp'] = pd.to_datetime(df_trend['timestamp'])

    color_scale = alt.Scale(domain=[-1, 0, 1], range=['red', 'gray', 'green'])

    chart = alt.Chart(df_trend).mark_line(point=True).encode(
        x=alt.X('timestamp:T', title='Timestamp'),
        y=alt.Y('mood_score:Q', title='Mood Score'),
        color=alt.Color('mood_score:Q', scale=color_scale, legend=None),
        tooltip=['timestamp:T', 'mood', 'mood_score']
    ).properties(
        width=700,
        height=300
    )

    text = chart.mark_text(align='left', dx=5, dy=-10).encode(
        text='mood:N'
    )

    st.altair_chart(chart + text, use_container_width=True)
