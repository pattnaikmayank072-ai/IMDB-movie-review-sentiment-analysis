import numpy as np
import streamlit as st

# 1. Import TensorFlow / Keras safely so Windows Application Control blocks don't crash the UI
try:
    import tensorflow as tf
    from tensorflow.keras.datasets import imdb
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing import sequence

    TF_AVAILABLE = True
except Exception:
    tf = None
    imdb = None
    load_model = None
    sequence = None
    TF_AVAILABLE = False


# 2. Fallback model (used automatically if Windows blocks TensorFlow locally)
class PretendSentimentModel:
    def __init__(self):
        self.positive_words = {
            "good", "great", "awesome", "amazing", "love", "loved",
            "best", "fantastic", "thrilling", "brilliant", "enjoyed", "nice"
        }
        self.negative_words = {
            "bad", "worst", "terrible", "awful", "hate", "hated",
            "boring", "poor", "waste", "dull", "slow", "disappointing"
        }

    def predict_text(self, text):
        cleaned_words = [w.strip(".,!?;:\"'()").lower() for w in text.split()]
        pos_hits = sum(1 for w in cleaned_words if w in self.positive_words)
        neg_hits = sum(1 for w in cleaned_words if w in self.negative_words)
        raw_score = 0.5 + 0.12 * (pos_hits - neg_hits)
        return float(max(0.01, min(0.99, raw_score)))


# 3. Load real SimpleRNN model + IMDB word index (or fall back cleanly)
@st.cache_resource
def load_sentiment_resources(model_path="simple_rnn_imdb.keras"):
    if TF_AVAILABLE:
        try:
            keras_model = load_model(model_path, compile=False)
            word_index = imdb.get_word_index()
            return keras_model, word_index, True
        except Exception:
            pass
    return PretendSentimentModel(), {}, False


def get_vocab_limit(model, default_limit=10000):
    for layer in getattr(model, "layers", []):
        if layer.__class__.__name__ == "Embedding":
            input_dim = getattr(layer, "input_dim", None)
            if isinstance(input_dim, int) and input_dim > 0:
                return input_dim
    return default_limit


def preprocess_text(text, word_index, maxlen=500, vocab_limit=10000):
    words = [w.strip(".,!?;:\"'()").lower() for w in text.split() if w.strip()]
    encoded_review = []
    for word in words:
        idx = word_index.get(word)
        if idx is None:
            token_id = 2
        else:
            token_id = idx + 3
        if token_id >= vocab_limit:
            token_id = 2
        encoded_review.append(token_id)

    return sequence.pad_sequences([encoded_review], maxlen=maxlen, value=0)


def predict_sentiment(text, model, word_index, is_real_model, threshold=0.5):
    if is_real_model and sequence is not None:
        vocab_limit = get_vocab_limit(model, default_limit=10000)
        padded_input = preprocess_text(
            text, word_index, maxlen=500, vocab_limit=vocab_limit
        )
        prediction = model.predict(padded_input, verbose=0)
        score = float(np.squeeze(prediction))
    else:
        score = model.predict_text(text)

    sentiment = "positive" if score > threshold else "negative"
    return sentiment, score


# 5. Streamlit UI
st.set_page_config(page_title="IMDB Sentiment Analyzer")
st.title("IMDB Movie Review Sentiment Analysis")
st.write("Enter a movie review to classify it as positive or negative.")

if not IS_REAL_MODEL:
    st.caption("Running in local UI preview mode (TensorFlow DLL blocked locally by Windows Application Control).")

user_input = st.text_area("Movie Review", height=150)

if st.button("Classify"):
    if user_input.strip():
        sentiment, confidence = predict_sentiment(
            user_input, model, word_index, IS_REAL_MODEL
        )
        st.write(f"The sentiment of the review is: **{sentiment}**")
        st.write(f"Prediction confidence: {confidence:.4f}")
    else:
        st.write("Please enter a movie review and click 'Classify' to see the sentiment.")