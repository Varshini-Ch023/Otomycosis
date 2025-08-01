import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# Define dataset paths
BASE_DIR = r"C:\Users\supriya janjirala\Desktop\AD_3rd year\OTOMYCOSIS\Datos\Datos"
TRAIN_DIR = os.path.join(BASE_DIR, r"C:\Users\supriya janjirala\Desktop\AD_3rd year\OTOMYCOSIS\Datos\Datos", r"C:\Users\supriya janjirala\Desktop\AD_3rd year\OTOMYCOSIS\Datos\Datos\Training-validation\train")

# Ensure only valid class directories are used
classes = [d for d in os.listdir(TRAIN_DIR) if os.path.isdir(os.path.join(TRAIN_DIR, d)) and d != ".ipynb_checkpoints"]

# Define image parameters
IMG_SIZE = (150, 150)
BATCH_SIZE = 32

# Data Augmentation & Preprocessing
train_datagen = ImageDataGenerator(
    rescale=1.0/255, 
    rotation_range=20, 
    width_shift_range=0.2, 
    height_shift_range=0.2, 
    shear_range=0.2, 
    zoom_range=0.2, 
    horizontal_flip=True,
    validation_split=0.2  # 20% data for validation
)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    classes=classes  # Only valid classes
)

validation_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    classes=classes
)

# Print class labels for verification
print("Detected class labels:", train_generator.class_indices)

# Define CNN Model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(classes), activation='softmax')  # Output layer matches class count
])

# Compile Model
model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train Model
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=101
)

# Save Model
model.save("ear_disease_model.h5")

print("Model training complete and saved as 'ear_disease_model.h5'")
