import streamlit as st
import torch
import librosa
import numpy as np
from transformers import AutoProcessor, AutoModelForAudioClassification


#model with fallback
@st.cache_resource
def load_model():
    candidate_models = [
        "dima806/musical_instrument_detection",     # instrument specific
        "MIT/ast-finetuned-audioset-10-10-0.4593", # general audio events
    ]
    
    for model_id in candidate_models:
        try:
            processor = AutoProcessor.from_pretrained(model_id)
            model = AutoModelForAudioClassification.from_pretrained(model_id)
            st.success(f"Loaded model: {model_id}")

            return processor, model
        except Exception as e:
            st.warning(f"Failed to load {model_id}: {e}")
    
    st.error("No audio classification model could be loaded.")
    st.stop()

def predict_instrument(audio_file, processor, model):
    #load audio
    y, sr = librosa.load(audio_file, sr=16000)  # resample to 16kHz
    
    #prepare inputs
    inputs = processor(y, sampling_rate=16000, return_tensors="pt", padding=True)
    
    #run model
    with torch.no_grad():
        logits = model(**inputs).logits
    
    #probabilities
    probs = torch.sigmoid(logits)[0].numpy()
    labels = model.config.id2label
    
    #sort by probability
    sorted_indices = np.argsort(probs)[::-1]
    results = [(labels[i], float(probs[i])) for i in sorted_indices[:5]]
    
    return results

# Streamlit UI

st.title("Instrument / Audio Event Detector")

processor, model = load_model()

uploaded_file = st.file_uploader("Upload an audio file", type=["wav", "mp3", "ogg"])

if uploaded_file is not None:
    st.audio(uploaded_file, format="audio/wav")
    
    with st.spinner("Analyzing audio"):
        predictions = predict_instrument(uploaded_file, processor, model)
    
    st.subheader("Top Predictions")
    for label, prob in predictions:
        st.write(f"**{label}** — {prob:.2%}")
