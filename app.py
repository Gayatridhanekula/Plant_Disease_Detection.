
import os
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename

# =====================================
# 1. PROJECT FOLDER PATHS
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Templates folder is in the OUTER project folder
PARENT_DIR = os.path.dirname(BASE_DIR)

TEMPLATE_FOLDER = os.path.join(PARENT_DIR, "templates")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

MODEL_PATH = os.path.join(
    BASE_DIR, "plant_disease_cnn.keras"
)

# Check HTML file
HTML_PATH = os.path.join(
    TEMPLATE_FOLDER, "index.html"
)

if not os.path.isfile(HTML_PATH):
    raise FileNotFoundError(
        f"index.html not found at: {HTML_PATH}"
    )

# Check CNN model
if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"CNN model not found at: {MODEL_PATH}"
    )

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# =====================================
# 2. CREATE FLASK APPLICATION
# =====================================

app = Flask(
    __name__,
    template_folder=TEMPLATE_FOLDER
)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# =====================================
# 3. LOAD CNN MODEL
# =====================================

print("Loading CNN model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("CNN model loaded successfully!")
print("Templates folder:", TEMPLATE_FOLDER)

# =====================================
# 4. DISEASE CLASS NAMES
# =====================================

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

# =====================================
# 5. PREDICTION FUNCTION
# =====================================

def predict_disease(image_path):

    img = image.load_img(
        image_path,
        target_size=(128, 128)
    )

    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(
        img_array,
        verbose=0
    )

    if predictions.shape[-1] != len(class_names):
        raise ValueError(
            "CNN model output does not match 38 classes."
        )

    predicted_index = int(np.argmax(predictions[0]))

    disease = class_names[predicted_index]

    confidence = float(
        predictions[0][predicted_index] * 100
    )

    return disease, round(confidence, 2)

# =====================================
# 6. HOME PAGE
# =====================================

@app.route("/", methods=["GET", "POST"])
def home():

    disease = None
    confidence = None
    filename = None
    error = None

    if request.method == "POST":

        if "file" not in request.files:
            error = "Please select a leaf image."

        else:
            uploaded_file = request.files["file"]

            if uploaded_file.filename == "":
                error = "No image selected."

            else:
                filename = secure_filename(
                    uploaded_file.filename
                )

                extension = os.path.splitext(
                    filename
                )[1].lower()

                if extension not in [".jpg", ".jpeg", ".png"]:
                    error = "Upload JPG, JPEG or PNG images."

                else:
                    filepath = os.path.join(
                        UPLOAD_FOLDER, filename
                    )

                    try:
                        uploaded_file.save(filepath)

                        disease, confidence = predict_disease(
                            filepath
                        )

                    except Exception as e:
                        error = "Prediction error: " + str(e)

    return render_template(
        "index.html",
        disease=disease,
        confidence=confidence,
        filename=filename,
        error=error
    )

# =====================================
# 7. RUN FLASK APPLICATION
# =====================================

if __name__ == "__main__":

    print("\n================================")
    print("PLANT DISEASE DETECTION SYSTEM")
    print("================================")
    print("CNN model loaded successfully!")
    print("Website: http://127.0.0.1:5000/")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )

