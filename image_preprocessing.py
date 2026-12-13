
import os
import cv2
import numpy as np


from sklearn.model_selection import train_test_split

print("Libraries imported successfully!")

dataset_path = "chest_xray/train"

categories = ["NORMAL", "PNEUMONIA"]

images = []
labels = []

for label, category in enumerate(categories):
    folder_path = os.path.join(dataset_path, category)

    for filename in os.listdir(folder_path):
        image_path = os.path.join(folder_path, filename)
        img = cv2.imread(image_path)

        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = cv2.resize(img, (150, 150))

            images.append(img)
            labels.append(label)

            if len(images) % 100 == 0:
                print("Processed:", len(images), flush=True)
            

print("Total images:", len(images))
images = np.array(images, dtype=np.float32) / 255.0
labels = np.array(labels)

print("Images shape:", images.shape)
print("Labels shape:", labels.shape)
print("Minimum pixel value:", images.min())
print("Maximum pixel value:", images.max())
X_train, X_val, y_train, y_val = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print("Training images:", X_train.shape)
print("Validation images:", X_val.shape)

print("Training class counts:", np.bincount(y_train))
print("Validation class counts:", np.bincount(y_val))
np.save("X_train.npy", X_train)
np.save("X_val.npy", X_val)
np.save("y_train.npy", y_train)
np.save("y_val.npy", y_val)

print("Preprocessed data saved successfully!")