import tensorflow as tf
import numpy as np
import os
import sys
from tensorflow.keras.preprocessing import image
from disease_cure_dictionary import disease_cure

# ======================================
# CONFIGURATION
# ======================================
MODEL_PATH = "crop_disease_model.h5"
TRAIN_DIR = "Final_Dataset/train"
IMAGE_SIZE = 224
CONFIDENCE_THRESHOLD = 60.0

# ======================================
# HELPER FUNCTIONS
# ======================================
def normalize_label(text):
    return text.lower().replace(" ", "_").replace("-", "_")

# ======================================
# SAFETY CHECKS
# ======================================
if not os.path.exists(MODEL_PATH):
    print("❌ Model file not found:", MODEL_PATH)
    sys.exit(1)

if not os.path.exists(TRAIN_DIR):
    print("❌ Dataset train folder not found:", TRAIN_DIR)
    sys.exit(1)

if len(sys.argv) < 2:
    print("❌ Usage: python predict.py <image_path>")
    sys.exit(1)

IMAGE_PATH = sys.argv[1]

if not os.path.exists(IMAGE_PATH):
    print("❌ Image file not found:", IMAGE_PATH)
    sys.exit(1)

# ======================================
# LOAD MODEL
# ======================================
print("\n🔄 Loading trained model...")
model = tf.keras.models.load_model(MODEL_PATH)

# ======================================
# LOAD CLASS NAMES
# ======================================
class_names = sorted([
    d for d in os.listdir(TRAIN_DIR)
    if os.path.isdir(os.path.join(TRAIN_DIR, d))
])

# ======================================
# LOAD & PREPROCESS IMAGE
# ======================================
img = image.load_img(IMAGE_PATH, target_size=(IMAGE_SIZE, IMAGE_SIZE))
img_array = image.img_to_array(img)
img_array = img_array.astype("float32") / 255.0
img_array = np.expand_dims(img_array, axis=0)

# ======================================
# PREDICTION
# ======================================
predictions = model.predict(img_array, verbose=0)[0]

top_index = np.argmax(predictions)
confidence = predictions[top_index] * 100
predicted_class = class_names[top_index]

# ======================================
# OUTPUT BASIC RESULT
# ======================================
print("\n🌿 PREDICTION RESULT 🌿")
print("Detected class :", predicted_class)
print(f"Confidence     : {confidence:.2f}%")

# Check if it's not a leaf image
if predicted_class == "Background_without_leaves":
    print("\n❌ Please upload a leaf image")
    sys.exit(0)

if confidence < CONFIDENCE_THRESHOLD:
    print("\n⚠ WARNING:")
    print("Low confidence prediction.")
    print("Please upload a clear leaf image or consult agriculture officer 🧑‍🌾")

# ======================================
# SMART DISEASE–CURE MATCHING
# ======================================
normalized_pred = normalize_label(predicted_class)
matched_key = None

for key in disease_cure:
    if normalize_label(key).endswith(normalized_pred):
        matched_key = key
        break

# ======================================
# TREATMENT OUTPUT
# ======================================
if matched_key:
    info = disease_cure[matched_key]

    print("\n🩺 TREATMENT GUIDE")
    print("Crop               :", info["crop"])
    print("Cause              :", info["cause"])
    print("Organic Treatment  :", info["organic"])
    print("Chemical Treatment :", info["chemical"])
    print("Prevention         :", info["prevention"])
else:
    print("\n⚠ Treatment information not available.")
    print("Please consult agriculture officer 🧑‍🌾")

# ======================================
# TOP 3 PREDICTIONS (OPTIONAL INFO)
# ======================================
print("\n🔍 TOP 3 POSSIBLE RESULTS")
top3 = predictions.argsort()[-3:][::-1]

for idx in top3:
    print(f"- {class_names[idx]} : {predictions[idx]*100:.2f}%")

print("\n✅ Prediction completed successfully.")
