
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Dataset path
dataset_path = r"C:\Users\Gayatri\Downloads\archive\plantvillage dataset\color"

# Image settings
IMG_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 5

# Load dataset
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

# Build MLP model
model = models.Sequential([
    layers.Input(shape=(64, 64, 3)),

    layers.Flatten(),

    layers.Dense(256, activation="relu"),
    layers.Dropout(0.3),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),

    layers.Dense(38, activation="softmax")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Display model
model.summary()

# Train MLP model
history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=EPOCHS
)

# Save model
model.save("plant_disease_mlp.keras")

print("MLP MODEL TRAINING COMPLETED!")
