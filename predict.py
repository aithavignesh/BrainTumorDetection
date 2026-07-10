import tensorflow as tf
import numpy as np
import cv2

# Load trained model
model = tf.keras.models.load_model("brain_tumor_model.h5")

# ⚠️ MUST MATCH training class order
# Check this order from train_generator.class_indices
class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']

IMG_SIZE = 224
IMAGE_PATH = "Te-pi_0191.jpg"   # 👈 paste your MRI image here

# Load image
img = cv2.imread(IMAGE_PATH)

if img is None:
    print("❌ Image not found. Check image name or path.")
    exit()

# Preprocess image
img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img = img / 255.0
img = np.expand_dims(img, axis=0)

# Predict
predictions = model.predict(img)
predicted_index = np.argmax(predictions)
predicted_class = class_names[predicted_index]
confidence = predictions[0][predicted_index] * 100

print("====================================")
print("🧠 Predicted Tumor Type :", predicted_class)
print("📊 Confidence           :", round(confidence, 2), "%")
print("====================================")
