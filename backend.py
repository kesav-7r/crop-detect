from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import os
import tempfile
from PIL import Image
from tensorflow.keras.preprocessing import image
from disease_cure_dictionary import disease_cure
from deep_translator import GoogleTranslator

# ================= CONFIG =================
MODEL_PATH = "crop_disease_model.h5"
TRAIN_DIR = "Final_Dataset/train"
IMAGE_SIZE = 224

# ================= APP =================
app = Flask(__name__, static_folder='cropdisesfront')
CORS(app)   # VERY IMPORTANT for frontend connection

# ================= LOAD MODEL =================
print("🔄 Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded")

# Load class names from dataset
class_names = sorted([
    d for d in os.listdir(TRAIN_DIR)
    if os.path.isdir(os.path.join(TRAIN_DIR, d))
])

print(f"✅ Total classes: {len(class_names)}")

# ================= HELPER FUNCTIONS =================
def normalize(text):
    return text.lower().replace(" ", "_").replace("-", "_")

def find_cure(predicted_label):
    pred_norm = normalize(predicted_label)

    # Fix plural issues (cottons, mangos etc.)
    pred_norm = (
        pred_norm.replace("cottons_", "cotton_")
                 .replace("mangos_", "mango_")
                 .replace("rices_", "rice_")
    )

    for key in disease_cure:
        key_norm = normalize(key)
        # Fix plural issues for key as well
        key_norm = (
            key_norm.replace("cottons_", "cotton_")
                     .replace("mangos_", "mango_")
                     .replace("rices_", "rice_")
        )
        if key_norm.endswith(pred_norm) or pred_norm.endswith(key_norm):
            return disease_cure[key]

    # Fallback
    return {
        "crop": "Unknown",
        "cause": "Consult agriculture officer 🧑‍🌾",
        "organic": "Not available",
        "chemical": "Not available",
        "prevention": "Not available"
    }

def translate_text(text, target_lang):
    """
    Safely translate text using GoogleTranslator.
    If translation fails, return original text.
    """
    if target_lang == "en":
        return text
    try:
        translator = GoogleTranslator(source="en", target=target_lang)
        return translator.translate(text)
    except Exception as e:
        print(f"Translation failed: {e}")
        return text  # Fallback to original

# ================= API ROUTE =================
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    try:
        file = request.files["image"]
        
        # Save to temp file for consistent preprocessing with predict.py
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp_file:
            file.save(temp_file.name)
            temp_path = temp_file.name
        
        # Use same preprocessing as predict.py
        img = image.load_img(temp_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
        img_array = image.img_to_array(img)
        img_array = img_array.astype("float32") / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Clean up temp file
        os.unlink(temp_path)
        
        # Get predictions
        preds = model.predict(img_array)[0]
        
        # Get top 3 predictions
        top_indices = np.argsort(preds)[-3:][::-1]  # Top 3 in descending order
        top_predictions = [
            {
                "class": class_names[idx],
                "confidence": float(preds[idx] * 100)
            }
            for idx in top_indices
        ]
        
        top_prediction = top_predictions[0]  # First is the top one
        
        disease = top_prediction["class"]
        confidence = top_prediction["confidence"]
        
        # Check if it's not a leaf image
        if disease == "Background_without_leaves":
            return jsonify({"message": "Please upload a leaf image"})
        
        cure = find_cure(disease)
        
        # Get selected language from frontend
        language = request.form.get("language", "en")
        
        # Translate treatment fields if language is not English
        if language != "en":
            cure["cause"] = translate_text(cure["cause"], language)
            cure["organic"] = translate_text(cure["organic"], language)
            cure["chemical"] = translate_text(cure["chemical"], language)
            cure["prevention"] = translate_text(cure["prevention"], language)

        return jsonify({
            "disease": disease,
            "confidence": round(confidence, 2),
            "predictions": top_predictions,  # All top 3
            "treatment": {
                "crop": cure.get("crop", ""),
                "cause": cure.get("cause", ""),
                "organic": cure.get("organic", ""),
                "chemical": cure.get("chemical", ""),
                "prevention": cure.get("prevention", "")
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/translate", methods=["POST"])
def translate():
    data = request.get_json()
    text = data.get("text", "")
    target_lang = data.get("language", "en")
    translated = translate_text(text, target_lang)
    return jsonify({"translated": translated})

@app.route('/')
def index():
    return send_from_directory('cropdisesfront', 'index.html')

# ================= RUN =================
if __name__ == "__main__":
    app.run(host='0.0.0.0', debug=True)
