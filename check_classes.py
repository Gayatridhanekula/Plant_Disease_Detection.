
import os

dataset_path = r"C:\Users\Gayatri\Downloads\archive\plantvillage dataset\color"

print("PLANT DISEASE DATASET CHECK")
print("---------------------------")

if os.path.exists(dataset_path):
    classes = os.listdir(dataset_path)

    print("Dataset found successfully!")
    print("Number of disease classes:", len(classes))

    print("\nDisease classes:")

    for disease in classes:
        print(disease)
else:
    print("Dataset folder not found!")
