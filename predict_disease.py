
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# --------------------------------
# PLANT DISEASE DETECTION SYSTEM
# --------------------------------

# Dataset folder
dataset_path = (
    r"C:\Users\Gayatri\Downloads\archive"
    r"\plantvillage dataset\color"
)

# Trained CNN model
model_path = "plant_disease_cnn.keras"

print("PLANT DISEASE DETECTION SYSTEM")
print("--------------------------------")

# Check dataset folder
if not os.path.isdir(dataset_path):
    print("ERROR: Dataset folder not found!")
    raise SystemExit

# Check model file
if not os.path.isfile(model_path):
    print("ERROR: CNN model file not found!")
    raise SystemExit

# Load CNN model
print("Loading CNN model...")
model = tf.keras.models.load_model(model_path)

# Get class names in alphabetical order
class_names = sorted([
    folder for folder in os.listdir(dataset_path)
    if os.path.isdir(os.path.join(dataset_path, folder))
])

# Check number of classes
if len(class_names) != model.output_shape[-1]:
    print("ERROR: Number of classes does not match model output!")
    raise SystemExit

print("CNN model loaded successfully!")
print("Total disease classes:", len(class_names))

# Enter image path
img_path = input(
    "\nEnter the complete leaf image path: "
).strip().strip('"')

# Check image path
if not os.path.isfile(img_path):
    print("\nERROR: Image file not found!")
    print("Please enter the correct image path.")

else:
    try:
        # Load leaf image
        img = image.load_img(
            img_path,
            target_size=(128, 128)
        )

        # Convert image to array
        img_array = image.img_to_array(img)

        # Normalize image
        img_array = img_array / 255.0

        # Add batch dimension
        img_array = np.expand_dims(
            img_array,
            axis=0
        )

        # Predict disease
        print("\nAnalyzing leaf image...")

        predictions = model.predict(
            img_array,
            verbose=0
        )

        # Get predicted class
        predicted_index = int(
            np.argmax(predictions[0])
        )

        predicted_class = class_names[predicted_index]

        # Calculate confidence
        confidence = float(
            predictions[0][predicted_index] * 100
        )

        # Display result
        print("\n========== PREDICTION RESULT ==========")

        print("Plant Disease:", predicted_class)

        print(
            "Confidence:",
            round(confidence, 2),
            "%"
        )

        print("\nPrediction completed successfully!")

    except Exception as e:
        print("\nERROR:", e)

