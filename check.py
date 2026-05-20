import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

# Load model
model = load_model("disease.h5", compile=False)

labels = ["MildDemented", "NonDemented"]

# Load test image
img = Image.open("test.jpg").convert("RGB")
img = img.resize((224, 224))

# Preprocess
img_array = np.array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
pred = model.predict(img_array)
score = pred[0]

predicted_class = labels[np.argmax(score)]
confidence = float(np.max(score))

print("Prediction:", predicted_class)
print("Confidence:", confidence)