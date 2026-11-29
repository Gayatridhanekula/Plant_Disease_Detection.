
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Dataset path
dataset_path = r"C:\Users\Gayatri\Downloads\archive\plantvillage dataset\color"

# Load models
cnn_model = tf.keras.models.load_model("plant_disease_cnn.keras")
mlp_model = tf.keras.models.load_model("plant_disease_mlp.keras")

# Prepare validation data
datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.20
)

cnn_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(128, 128),
    batch_size=32,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

mlp_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(64, 64),
    batch_size=32,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

# Evaluate models
cnn_loss, cnn_accuracy = cnn_model.evaluate(cnn_data)
mlp_loss, mlp_accuracy = mlp_model.evaluate(mlp_data)

# Accuracy comparison graph
models = ["CNN", "MLP"]
accuracies = [cnn_accuracy * 100, mlp_accuracy * 100]

plt.figure(figsize=(8, 5))
plt.bar(models, accuracies)
plt.title("CNN vs MLP Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

for i, value in enumerate(accuracies):
    plt.text(i, value + 1, f"{value:.2f}%", ha="center")

plt.savefig("accuracy_comparison.png")
plt.show()

# Loss comparison graph
losses = [cnn_loss, mlp_loss]

plt.figure(figsize=(8, 5))
plt.bar(models, losses)
plt.title("CNN vs MLP Loss Comparison")
plt.xlabel("Models")
plt.ylabel("Loss")

for i, value in enumerate(losses):
    plt.text(i, value + 0.02, f"{value:.3f}", ha="center")

plt.savefig("loss_comparison.png")
plt.show()

print("\nGRAPHS GENERATED SUCCESSFULLY!")
print("Saved: accuracy_comparison.png")
print("Saved: loss_comparison.png")
