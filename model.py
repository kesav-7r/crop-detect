import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
import os

# ======================================
# CONFIG
# ======================================
DATASET_DIR = "Final_Dataset"
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
TEST_DIR = os.path.join(DATASET_DIR, "test")

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10       # ⚡ QUICK TRAINING (10 EPOCHS ONLY)
LEARNING_RATE = 0.0001

# ======================================
# COUNT CLASSES
# ======================================
NUM_CLASSES = len([
    d for d in os.listdir(TRAIN_DIR)
    if os.path.isdir(os.path.join(TRAIN_DIR, d))
])

print("✅ Total disease classes:", NUM_CLASSES)

if NUM_CLASSES < 2:
    raise ValueError("❌ ERROR: Dataset is empty or only 1 class exists.")

# ======================================
# DATA GENERATORS
# ======================================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

# ======================================
# BASE MODEL (TRANSFER LEARNING)
# ======================================
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
)

base_model.trainable = False   # First stage: freeze base

# ======================================
# BUILD MODEL
# ======================================
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(512, activation="relu"),
    Dropout(0.4),
    Dense(NUM_CLASSES, activation="softmax")  # MULTICLASS OUTPUT
])

model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ======================================
# STAGE 1 TRAINING (8 epochs)
# ======================================
print("\n🚀 Stage 1: Training top layers...")
model.fit(
    train_generator,
    epochs=8,
    validation_data=test_generator
)

# ======================================
# STAGE 2 FINE-TUNING (2 epochs)
# ======================================
print("\n🔧 Stage 2: Fine-tuning base layers...")

base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False  # Train last 30 layers only

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_generator,
    epochs=2,    # FINAL 2 EPOCHS
    validation_data=test_generator
)

# ======================================
# SAVE MODEL
# ======================================
model.save("crop_disease_model.h5")
print("\n✅ MODEL TRAINED & SAVED SUCCESSFULLY")
print("📁 File: crop_disease_model.h5")
