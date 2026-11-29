
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset")

print("PLANT DISEASE DATASET CHECK")
print("---------------------------")

print("Project location:", BASE_DIR)
print("Dataset location:", DATASET_PATH)

if not os.path.exists(DATASET_PATH):
    print("Dataset folder not found!")
else:
    print("Dataset folder found!")

    classes = os.listdir(DATASET_PATH)

    print("Number of folders:", len(classes))

    for class_name in classes:
        class_path = os.path.join(DATASET_PATH, class_name)

        if os.path.isdir(class_path):
            images = [
                f for f in os.listdir(class_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]

            print(class_name, ":", len(images), "images")
