
import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Correct dataset path
dataset_path = r"C:\Users\Gayatri\Downloads\archive\plantvillage dataset\color"

# Check dataset folder
if not os.path.exists(dataset_path):
    print("Dataset folder not found!")
    exit()

# Image settings
IMG_SIZE = 128
BATCH_SIZE = 32

# Load training images
datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.20
)

train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

validation_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

print("\nDATASET LOADED SUCCESSFULLY")
print("Training images:", train_data.samples)
print("Validation images:", validation_data.samples)
print("Number of classes:", train_data.num_classes)
print("\nPlant disease classes:")
print(train_data.class_indices)

