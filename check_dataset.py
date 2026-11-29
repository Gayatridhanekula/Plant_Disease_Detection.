
import os

dataset_path = r"C:\Users\Gayatri\Downloads\archive"

print("DATASET CHECK")
print("----------------------")

print("Checking path:", dataset_path)

if os.path.exists(dataset_path):
    print("Dataset found successfully!")

    for root, dirs, files in os.walk(dataset_path):
        print("\nFolder:", root)
        print("Subfolders:", dirs)
        print("Number of files:", len(files))
        print("Sample files:", files[:5])

else:
    print("Dataset folder not found!")
    print("Please check the folder path.")


