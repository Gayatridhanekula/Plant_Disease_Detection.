
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Dataset path
dataset_path = r"C:\Users\Gayatri\Downloads\archive\plantvillage dataset\color"

# Settings
BATCH_SIZE = 32
IMG_SIZE = (128, 128)

# Load CNN model
cnn_model = tf.keras.models.load_model(
    "plant_disease_cnn.keras"
)

# Load MLP model
mlp_model = tf.keras.models.load_model(
    "plant_disease_mlp.keras"
)

# Prepare validation data for CNN
cnn_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2
)

cnn_validation = cnn_datagen.flow_from_directory(
    dataset_path,
    target_size=(128, 128),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

# Evaluate CNN
cnn_loss, cnn_accuracy = cnn_model.evaluate(
    cnn_validation
)

# Prepare validation data for MLP
mlp_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2
)

mlp_validation = mlp_datagen.flow_from_directory(
    dataset_path,
    target_size=(64, 64),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

# Evaluate MLP
mlp_loss, mlp_accuracy = mlp_model.evaluate(
    mlp_validation
)

# Display comparison
print("\nPLANT DISEASE MODEL COMPARISON")
print("--------------------------------")

print("CNN Accuracy:", round(cnn_accuracy * 100, 2), "%")
print("MLP Accuracy:", round(mlp_accuracy * 100, 2), "%")

print("\nEvaluation completed successfully!")

