import streamlit as st
import tensorflow as tf
import numpy as np
import requests
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# --- Constants ---
MODEL_PATH = "Models/ear_classification_model.h5"
AI_AGENT_URL = "http://localhost:5001/generate"

class_names = [
    'Aom', 'Chronic', 'Earventulation', 'Earwax',
    'Foreign', 'Normal', 'OtitExterna', 'PseudoMembran', 'tympanoskleros'
]

# --- Load Model ---
model = load_model(MODEL_PATH)

# --- Streamlit UI ---
st.title("Ear Condition Classification & AI Health Assistant")
st.write("Upload an image of an eardrum, and the model will predict its condition.")

uploaded_file = st.file_uploader("Choose an image...", type=["tiff", "png", "jpg", "jpeg"])

def preprocess_image(img):
    img = img.convert("RGB")
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

if uploaded_file is not None:
    image_data = Image.open(uploaded_file)
    st.image(image_data, caption="Uploaded Image", use_column_width=True)
    
    img_array = preprocess_image(image_data)
    predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions)]
    confidence = np.max(predictions)

    st.write(f"### Prediction: {predicted_class}")
    st.write(f"**Confidence: {confidence:.2f}**")

# --- AI Assistant Sidebar ---
st.sidebar.title("AI Health Assistant")
user_query = st.sidebar.text_input("Ask about Ear Conditions:")

# --- Prompt Templates ---
TEMPLATES = {
    "Aom": (
        "You are a medical AI assistant. Provide a detailed explanation for Acute Otitis Media (AOM).\n"
        "**Symptoms:** \n- Ear pain\n- Fever\n- Irritability in children\n\n"
        "**Causes:** \n- Bacterial or viral infections\n- Cold or flu\n\n"
        "**Treatment Options:** \n- Pain relievers\n- Antibiotics if bacterial\n\n"
        "**Related Medications:** \n- Amoxicillin\n- Acetaminophen"
    ),
    "Chronic": (
        "You are a medical AI assistant. Provide a detailed response for Chronic Otitis Media.\n"
        "**Symptoms:** \n- Persistent ear drainage\n- Hearing loss\n- Ear pain or discomfort\n\n"
        "**Causes:** \n- Recurrent infections\n- Eustachian tube dysfunction\n\n"
        "**Treatment Options:** \n- Long-term antibiotics\n- Surgery if needed\n\n"
        "**Related Medications:** \n- Ciprofloxacin ear drops"
    ),
    "Earventulation": (
        "You are a medical AI assistant. Explain the medical use of Ear Ventilation Tubes.\n"
        "**Symptoms Treated:** \n- Chronic ear infections\n- Fluid in the middle ear\n\n"
        "**Procedure:** \n- Small tubes inserted into the eardrum to drain fluid\n\n"
        "**Benefits:** \n- Improves hearing\n- Reduces infection risk"
    ),
    "Earwax": (
        "You are a medical AI assistant. Provide a detailed explanation for Earwax Plug.\n"
        "**Symptoms:** \n- Fullness in ear\n- Reduced hearing\n- Dizziness\n\n"
        "**Causes:** \n- Excess wax\n- Improper cleaning\n\n"
        "**Treatment Options:** \n- Softening drops\n- Irrigation\n\n"
        "**Related Medications:** \n- Carbamide peroxide"
    ),
    "Foreign": (
        "You are a medical AI assistant. Explain the risks and treatment for Foreign Objects in Ear.\n"
        "**Symptoms:** \n- Pain\n- Hearing issues\n- Discharge\n\n"
        "**Causes:** \n- Insertion of objects (especially in children)\n\n"
        "**Treatment:** \n- Removal by professional\n- Avoid probing the ear"
    ),
    "Normal": (
        "The ear appears to be healthy and normal. No signs of infection or abnormalities detected.\n"
        "Maintain good ear hygiene and avoid inserting objects into the ear canal."
    ),
    "OtitExterna": (
        "You are a medical AI assistant. Provide information on Otitis Externa (Swimmer’s Ear).\n"
        "**Symptoms:** \n- Itching\n- Redness\n- Swelling and pain when touching the ear\n\n"
        "**Causes:** \n- Moisture in the ear canal\n- Bacterial infection\n\n"
        "**Treatment:** \n- Antibiotic or steroid ear drops\n- Keep ears dry"
    ),
    "PseudoMembran": (
        "You are a medical AI assistant. Explain Pseudomembrane in ear conditions.\n"
        "**Symptoms:** \n- Visible white film or layer in the ear\n- Mild discomfort\n\n"
        "**Causes:** \n- Middle ear infection complications\n\n"
        "**Treatment Options:** \n- Antimicrobial drops\n- Cleaning by ENT specialist"
    ),
    "tympanoskleros": (
        "You are a medical AI assistant. Provide details on Tympanosclerosis (Myringosclerosis).\n"
        "**Symptoms:** \n- White patches on the eardrum\n- Hearing loss (mild)\n\n"
        "**Causes:** \n- Chronic ear infections\n- Ear surgery\n\n"
        "**Treatment Options:** \n- No treatment if asymptomatic\n- Surgery or hearing aids if needed"
    )
}

if user_query:
    matched_condition = next(
        (condition for condition in TEMPLATES if condition.lower() in user_query.lower()), None
    )

    prompt = TEMPLATES[matched_condition] if matched_condition else user_query

    try:
        response = requests.post(AI_AGENT_URL, json={"prompt": prompt})

        if response.status_code == 200:
            st.sidebar.write("### AI Response:")
            st.sidebar.write(response.json().get("response", "No response received."))
        else:
            st.sidebar.error("Failed to fetch response from AI Agent.")
    except Exception as e:
        st.sidebar.error(f"Error contacting AI Agent: {e}")
