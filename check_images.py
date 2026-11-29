
import os

dataset_path = r"C:\Users\Gayatri\Downloads\archive"

print("PLANT VILLAGE DATASET CHECK")
print("---------------------------")

if os.path.exists(dataset_path):

    print("Dataset found successfully!")

    image_extensions = (".jpg", ".jpeg", ".png")

    total_images = 0

    for root, dirs, files in os.walk(dataset_path):

        images = [
            file for file in files
            if file.lower().endswith(image_extensions)
        ]

        if images:
            print("\nFolder:", os.path.basename(root))
            print("Images:", len(images))

            total_images += len(images)

    print("\n---------------------------")
    print("TOTAL IMAGES:", total_images)

else:
    print("Dataset folder not found!")


