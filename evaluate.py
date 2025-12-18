import tensorflow as tf

print("TensorFlow version:", tf.__version__)

gpus = tf.config.list_physical_devices('GPU')

if gpus:
    print("✅ GPU AVAILABLE")
    for gpu in gpus:
        print("   ", gpu)
        tf.config.experimental.set_memory_growth(gpu, True)
else:
    print("❌ GPU NOT FOUND")
