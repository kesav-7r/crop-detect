import os
import zipfile
import shutil
import random
import requests

# =========================
# CONFIG
# =========================
FINAL_NAME = "SouthIndiaCropDiseaseDataset_v1"
ROOT = "Final_Dataset"
RAW = "raw"
WORKING = "working"
TRAIN_SPLIT = 0.8

# =========================
# DATASETS (ONLY WORKING)
# =========================
DATASETS = {
    "PlantVillage": {
        "type": "direct",
        "url": "https://prod-dcd-datasets-cache-zipfiles.s3.eu-west-1.amazonaws.com/tywbtsjrjv-1.zip"
    },
    "Rice": {
        "type": "kaggle",
        "dataset": "vbookshelf/rice-leaf-diseases"
    },
    "Cotton": {
        "type": "kaggle",
        "dataset": "janmejaybhoi/cotton-disease-dataset"
    },
    "Mango": {
        "type": "kaggle",
        "dataset": "aryashah2k/mango-leaf-disease-dataset"
    }
}

# =========================
# HELPERS
# =========================
def download_direct(url, out_path):
    print(f"Downloading: {out_path}")
    r = requests.get(url, stream=True)
    with open(out_path, "wb") as f:
        for chunk in r.iter_content(1024 * 1024):
            if chunk:
                f.write(chunk)

def unzip(zip_path, dest):
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(dest)

def split_dataset(category_path):
    images = []

    for f in os.listdir(category_path):
        fp = os.path.join(category_path, f)
        if os.path.isfile(fp) and f.lower().endswith((".jpg", ".jpeg", ".png")):
            images.append(f)

    if len(images) < 5:
        return

    random.shuffle(images)
    split_point = int(len(images) * TRAIN_SPLIT)

    crop = os.path.basename(os.path.dirname(category_path))
    disease = os.path.basename(category_path)

    train_dir = os.path.join(ROOT, "train", crop, disease)
    test_dir = os.path.join(ROOT, "test", crop, disease)

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    for img in images[:split_point]:
        shutil.copy(os.path.join(category_path, img),
                    os.path.join(train_dir, img))

    for img in images[split_point:]:
        shutil.copy(os.path.join(category_path, img),
                    os.path.join(test_dir, img))

# =========================
# MAIN
# =========================
def main():
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(WORKING, exist_ok=True)
    os.makedirs(os.path.join(ROOT, "train"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "test"), exist_ok=True)

    print("\n=== DATASET BUILD STARTED ===\n")

    # DOWNLOAD
    for name, info in DATASETS.items():
        print(f"\n--- {name} ---")
        if info["type"] == "direct":
            zip_path = os.path.join(RAW, f"{name}.zip")
            download_direct(info["url"], zip_path)
        else:
            os.system(f"kaggle datasets download -d {info['dataset']} -p {RAW}")

    # UNZIP
    print("\nUnzipping datasets...")
    for file in os.listdir(RAW):
        if file.endswith(".zip"):
            unzip(os.path.join(RAW, file), WORKING)

    # SPLIT
    print("\nOrganizing train/test...")
    for crop in os.listdir(WORKING):
        crop_path = os.path.join(WORKING, crop)
        if not os.path.isdir(crop_path):
            continue

        for disease in os.listdir(crop_path):
            disease_path = os.path.join(crop_path, disease)
            if os.path.isdir(disease_path):
                split_dataset(disease_path)

    # ZIP FINAL
    print("\nCreating final ZIP...")
    shutil.make_archive(FINAL_NAME, "zip", ROOT)

    print("\n✅ DONE SUCCESSFULLY!")
    print(f"📦 Created: {FINAL_NAME}.zip")

if __name__ == "__main__":
    main()
