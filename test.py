import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import cv2
import streamlit as st
from tensorflow.keras.models import load_model

# Load the trained model
model_path = 'Models/ear_disease_model.h5'
model = load_model(model_path)

# Get model input shape dynamically
input_shape = model.input_shape[1:3]  # Extract expected height and width
st.write(f"Model expects input shape: {input_shape}")

# Class names
CLASS_NAMES = {
    0: "Chronic Otitis Media",
    1: "Earwax Plug",
    2: "Myringosclerosis",
    3: "Normal"
}

# Streamlit UI
st.title("Ear Disease Classification")
st.write("Upload an ear image to classify.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Load and preprocess the image
    def preprocess_image(image, target_size):
        image = np.array(bytearray(image.read()), dtype=np.uint8)
        image = cv2.imdecode(image, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, target_size)
        image = image / 255.0  # Normalize
        return np.expand_dims(image, axis=0)  # Add batch dimension
    
    image = preprocess_image(uploaded_file, input_shape)
    
    # Predict
    def predict_image(image):
        predictions = model.predict(image)
        predicted_class = np.argmax(predictions, axis=1)[0]
        predicted_label = CLASS_NAMES[predicted_class]
        return predicted_label
    
    predicted_label = predict_image(image)
    
    # Display image and prediction
    st.image(uploaded_file, caption=f'Predicted: {predicted_label}', use_column_width=True)
    st.write(f'The model predicts this image as: {predicted_label}')
