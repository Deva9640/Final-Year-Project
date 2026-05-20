#!/usr/bin/env python
import os
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps
from io import BytesIO
import base64
import urllib

# -------------------------------------------------
# Flask App
# -------------------------------------------------
app = Flask(__name__)

# -------------------------------------------------
# Load Model ONCE (Very Important)
# -------------------------------------------------
model = load_model("disease.h5", compile=False)

# Correct class labels (4 classes)
labels = [
    "MildDemented",
    "NonDemented",
]

IMAGE_SIZE = 224


# -------------------------------------------------
# Routes
# -------------------------------------------------

@app.route("/")
@app.route("/first")
def first():
    return render_template("first.html")


@app.route("/login")
def login():
    return render_template("login.html")


@app.route("/chart")
def chart():
    return render_template("chart.html")


@app.route("/performance")
def performance():
    return render_template("performance.html")


@app.route("/index")
def index():
    return render_template("index.html")


# -------------------------------------------------
# Upload & Prediction
# -------------------------------------------------

@app.route("/upload", methods=["POST"])
def upload_file():
    try:
        file = request.files["imagefile"]

        # Open image
        img = Image.open(BytesIO(file.read())).convert("RGB")
        img = ImageOps.fit(
            img,
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.LANCZOS
        )

    except Exception as e:
        error_msg = "Please choose a valid image file!"
        return render_template("index.html", error_msg=error_msg)

    # Predict
    out_pred, out_prob = predict(img)
    out_prob = round(out_prob * 100, 2)

    # Set danger/success color
    if out_pred == "NonDemented":
        status = "success"
    else:
        status = "danger"

    # Convert image to base64 for display
    img_io = BytesIO()
    img.save(img_io, "PNG")
    img_io.seek(0)

    png_output = base64.b64encode(img_io.getvalue())
    processed_file = urllib.parse.quote(png_output)

    return render_template(
    "result.html",
    out_pred=out_pred,
    out_prob=out_prob,
    danger=status,
    processed_file=processed_file
)


# -------------------------------------------------
# Prediction Function
# -------------------------------------------------

def predict(img):
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array)
    score = tf.nn.softmax(pred[0])

    predicted_class = labels[np.argmax(score)]
    confidence = float(np.max(score))

    return predicted_class, confidence


# -------------------------------------------------
# Run App
# -------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True)