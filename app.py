import streamlit as st
import numpy as np
import tensorflow as tf
import requests
from keras.models import load_model
from keras.preprocessing import image
import os

AI_AGENT_URL = "http://localhost:5001/generate"  # AI Agent API URL

# Updated Class labels mapping
CLASS_NAMES = {
    0: "Myringosclerosis",
    1: "Chronic Otitis Media",
    2: "Normal",
    3: "Earwax Plug"
}

# Corresponding sound files
SOUND_FILES = {
    0: "music/ear.mp3",
    1: "music/ear.mp3",
    2: "music/ear.mp3",
    3: "music/ear.mp3"
}

# Load the trained model
def load_kmodel():
    try:
        model = load_model("Models/ear_disease_classifier.h5")  # Ensure this file exists
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Preprocess input image
def preprocess_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))  # Updated from 299x299 to 224x224
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0  # Normalize pixel values
    return img_array



# Streamlit UI
st.title("Ear Disease Image Classification & AI Assistant")

# Load model
model = load_kmodel()
if model is None:
    st.stop()

# File uploader for image classification
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])
if uploaded_file is not None:
    file_path = "uploaded_image.jpg"
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.image(file_path, caption="Uploaded Image", use_column_width=True)

    # Preprocess the image and make prediction
    img_array = preprocess_image(file_path)
    prediction = model.predict(img_array)
    predicted_class = np.argmax(prediction)

    # Get class name
    class_name = CLASS_NAMES.get(predicted_class, "Unknown Class")

    # Display predicted class in a textbox
    st.text_input("Predicted Class:", value=class_name, disabled=True)

    # Display sound player if a valid sound file exists
    sound_file = SOUND_FILES.get(predicted_class)
    if sound_file and os.path.exists(sound_file):
        st.audio(sound_file, format="audio/mp3", start_time=0)
    else:
        st.warning("No sound file available for this prediction.")

# AI Assistant for Ear Disease Queries
st.sidebar.title("AI Health Assistant")
user_query = st.sidebar.text_input("Ask something about Ear Diseases:")

# Custom prompt template for medical queries
TEMPLATES = {
    "Chronic Otitis Media": (
        "You are a medical AI assistant. Provide a detailed response for Chronic Otitis Media.\n"
        "**Symptoms:** \n- Persistent ear drainage\n- Hearing loss\n- Ear pain or discomfort\n\n"
        "**Causes:** \n- Recurrent ear infections\n- Eustachian tube dysfunction\n\n"
        "**Treatment Options:** \n- Antibiotics\n- Surgery if necessary\n\n"
        "**Related Medications:** \n- Amoxicillin\n- Ciprofloxacin ear drops"
    ),
    "Earwax Plug": (
        "You are a medical AI assistant. Provide a detailed response for Earwax Plug.\n"
        "**Symptoms:** \n- Ear fullness\n- Muffled hearing\n\n"
        "**Causes:** \n- Excess earwax production\n- Improper ear cleaning\n\n"
        "**Treatment Options:** \n- Earwax softening drops\n- Ear irrigation\n\n"
        "**Related Medications:** \n- Carbamide peroxide drops"
    ),
    "Myringosclerosis": (
        "You are a medical AI assistant. Provide a detailed response for Myringosclerosis.\n"
        "**Symptoms:** \n- White patches on the eardrum\n- Hearing loss (mild)\n\n"
        "**Causes:** \n- Chronic ear infections\n- Ear surgeries\n\n"
        "**Treatment Options:** \n- No treatment if asymptomatic\n- Hearing aids if hearing loss is significant"
    ),
    "Normal": (
        "The ear appears to be healthy and normal. No signs of infection or abnormalities detected.\n"
        "Maintain ear hygiene and avoid inserting foreign objects into the ear."
    )
}

if user_query:
    matched_condition = next(
        (condition for condition in TEMPLATES if condition.lower() in user_query.lower()), None
    )

    if matched_condition:
        prompt = TEMPLATES[matched_condition]  # Use the structured prompt template
    else:
        prompt = user_query  # Send query normally if it doesn't match known conditions

    response = requests.post(AI_AGENT_URL, json={"prompt": prompt})

    if response.status_code == 200:
        st.sidebar.write("### AI Response:")
        st.sidebar.write(response.json().get("response", "No response received."))
    else:
        st.sidebar.error("Failed to fetch response from AI Agent.")
