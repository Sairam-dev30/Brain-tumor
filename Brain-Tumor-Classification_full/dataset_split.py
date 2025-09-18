import os
import shutil
import random
import zipfile

# 1. Extract dataset
zip_path = "Tumour-20250805T050123Z-1-001.zip"
extract_dir = "raw_dataset"

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_dir)

print("Extracted:", os.listdir(extract_dir))

# 2. Setup dataset folders
base_dir = "dataset"
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(base_dir, split), exist_ok=True)

# 3. Classes
classes = ["glioma", "meningioma", "no_tumor", "pituitary"]
split_ratio = {"train":0.7, "val":0.15, "test":0.15}

for cls in classes:
    src_folder = os.path.join(extract_dir, cls)
    images = os.listdir(src_folder)
    random.shuffle(images)

    n_total = len(images)
    n_train = int(n_total*split_ratio["train"])
    n_val = int(n_total*split_ratio["val"])

    splits = {
        "train": images[:n_train],
        "val": images[n_train:n_train+n_val],
        "test": images[n_train+n_val:]
    }

    for split, files in splits.items():
        dest_folder = os.path.join(base_dir, split, cls)
        os.makedirs(dest_folder, exist_ok=True)
        for f in files:
            shutil.copy(os.path.join(src_folder,f), os.path.join(dest_folder,f))

print("✅ Dataset reorganized into dataset/train, val, test successfully!")
