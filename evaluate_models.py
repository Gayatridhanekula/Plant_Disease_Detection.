
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Dataset location
dataset_path = r"C:\Users\Gayatri\Downloads\archive\plantvillage dataset\color"

# Load both trained models
cnn_model = tf.keras.models.load_model("plant_disease_cnn.keras")
mlp_model = tf.keras.models.load_model("plant_disease_mlp.keras")

# Prepare validation dataset
datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.20
)

# CNN validation images (128 x 128)
cnn_validation = datagen.flow_from_directory(
    dataset_path,
    target_size=(128, 128),
    batch_size=32,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

# MLP validation images (64 x 64)
mlp_validation = datagen.flow_from_directory(
    dataset_path,
    target_size=(64, 64),
    batch_size=32,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

# Evaluate CNN
print("\nCNN MODEL EVALUATION")
cnn_loss, cnn_accuracy = cnn_model.evaluate(
    cnn_validation
)

# Evaluate MLP
print("\nMLP MODEL EVALUATION")
mlp_loss, mlp_accuracy = mlp_model.evaluate(
    mlp_validation
)

# Display comparison
print("\nPLANT DISEASE MODEL ACCURACY COMPARISON")
print("---------------------------------------")

print("CNN Accuracy:", round(cnn_accuracy * 100, 2), "%")
print("MLP Accuracy:", round(mlp_accuracy * 100, 2), "%")

if cnn_accuracy > mlp_accuracy:
    print("\nCNN model performed better.")
elif mlp_accuracy > cnn_accuracy:
    print("\nMLP model performed better.")
else:
    print("\nBoth models performed equally.")

print("\nMODEL EVALUATION COMPLETED!")
