
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load trained CNN model
model = tf.keras.models.load_model(
    "plant_disease_cnn.keras"
)

# Class names (same alphabetical order as dataset folders)
class_names = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___healthy",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___healthy",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___healthy",
    "Potato___Late_blight",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___healthy",
    "Strawberry___Leaf_scorch",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___healthy",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus"
]

# Get image path
img_path = input("Enter the complete leaf image path: ").strip().strip('"')

try:
    # Load image
    img = image.load_img(
        img_path,
        target_size=(128, 128)
    )

    # Convert image into array
    img_array = image.img_to_array(img)

    # Normalize image
    img_array = img_array / 255.0

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    # Predict disease
    predictions = model.predict(img_array)

    predicted_index = np.argmax(predictions[0])

    disease = class_names[predicted_index]

    confidence = predictions[0][predicted_index] * 100

    print("\nPLANT DISEASE DETECTION RESULT")
    print("--------------------------------")
    print("Predicted Disease:", disease)
    print("Confidence:", round(float(confidence), 2), "%")

except FileNotFoundError:
    print("ERROR: Image file not found!")

except Exception as e:
    print("ERROR:", e)
