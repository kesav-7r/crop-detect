import os
import shutil
import random

# ================== PATHS ==================
PLANTVILLAGE_ROOT = "PlantVillage/Plant_leave_diseases_dataset_with_augmentation"
SOUTH_ROOT = "SouthIndiaCropDiseaseDataset_v1/train"
OUTPUT = "Final_Dataset"

SPLIT = 0.8
IMG_EXT = (".jpg", ".jpeg", ".png")

os.makedirs(f"{OUTPUT}/train", exist_ok=True)
os.makedirs(f"{OUTPUT}/test", exist_ok=True)

class_count = 0

def copy_imgs(imgs, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for img in imgs:
        shutil.copy(img, out_dir)

# =================================================
# 1️⃣ PLANTVILLAGE (Crop___Disease)
# =================================================
print("🔹 Processing PlantVillage...")

for folder in os.listdir(PLANTVILLAGE_ROOT):
    folder_path = os.path.join(PLANTVILLAGE_ROOT, folder)
    if not os.path.isdir(folder_path):
        continue

    images = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.lower().endswith(IMG_EXT)
    ]

    if len(images) < 20:
        continue

    label = folder.replace("___", "_").replace(" ", "_")

    random.shuffle(images)
    split_idx = int(len(images) * SPLIT)

    copy_imgs(images[:split_idx], f"{OUTPUT}/train/{label}")
    copy_imgs(images[split_idx:], f"{OUTPUT}/test/{label}")

    class_count += 1

# =================================================
# 2️⃣ SOUTH INDIA CROPS ({crop}_leaf_disease)
# =================================================
print("🔹 Processing South India crops...")

for crop_folder in os.listdir(SOUTH_ROOT):
    crop_path = os.path.join(SOUTH_ROOT, crop_folder)
    if not os.path.isdir(crop_path):
        continue

    # crop name cleanup
    crop_name = crop_folder.replace("_leaf_disease", "").replace(" ", "_")

    for disease in os.listdir(crop_path):
        disease_path = os.path.join(crop_path, disease)
        if not os.path.isdir(disease_path):
            continue

        images = [
            os.path.join(disease_path, f)
            for f in os.listdir(disease_path)
            if f.lower().endswith(IMG_EXT)
        ]

        if len(images) < 10:
            continue

        label = f"{crop_name}_{disease}".replace(" ", "_")

        random.shuffle(images)
        split_idx = int(len(images) * SPLIT)

        copy_imgs(images[:split_idx], f"{OUTPUT}/train/{label}")
        copy_imgs(images[split_idx:], f"{OUTPUT}/test/{label}")

        class_count += 1

# =================================================
print("\n✅ DATASET REBUILD COMPLETED SUCCESSFULLY")
print("✅ Total disease classes:", class_count)
