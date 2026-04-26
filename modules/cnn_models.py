import os
import tensorflow as tf
import cv2
import numpy as np

# 🔥 IMPORTANT: Enable legacy compatibility
os.environ["TF_USE_LEGACY_KERAS"] = "1"

IMG_SIZE = 224


# ---------------- SAFE MODEL LOADER ----------------
def load_model_safe(path):
    try:
        # Try normal loading
        model = tf.keras.models.load_model(path, compile=False)
        print(f"[INFO] Loaded model: {path}")
        return model
    except Exception as e:
        print(f"[WARNING] Standard load failed for {path}")
        print(e)

        try:
            # Try legacy safe mode
            model = tf.keras.models.load_model(
                path,
                compile=False,
                safe_mode=False
            )
            print(f"[INFO] Loaded with safe_mode=False: {path}")
            return model
        except Exception as e2:
            print(f"[ERROR] Failed to load model: {path}")
            print(e2)
            return None


# ---------------- LOAD MODELS ----------------
blur_model = load_model_safe("model/blur_model.h5")
noise_model = load_model_safe("model/noise_model.h5")
contrast_model = load_model_safe("model/contrast_model.h5")


# ---------------- PREPROCESS ----------------
def preprocess(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)


# ---------------- BLUR ----------------
def cnn_blur_score(img):
    if blur_model is None:
        return 0.0

    pred = blur_model.predict(preprocess(img), verbose=0)[0]

    # Multi-class case
    if isinstance(pred, np.ndarray) and len(pred) > 1:
        # defocus + motion blur
        return float(pred[1] + pred[2])

    # Binary case
    return float(pred[0])


# ---------------- NOISE ----------------
def cnn_noise_score(img):
    if noise_model is None:
        return 0.0

    pred = noise_model.predict(preprocess(img), verbose=0)[0]
    return float(pred[0])


# ---------------- CONTRAST ----------------
def cnn_contrast_score(img):
    if contrast_model is None:
        return 0.0

    pred = contrast_model.predict(preprocess(img), verbose=0)[0]
    return float(pred[0])