import cv2

from detectors.face_detector import detect_face
from detectors.ocr_detector import detect_text

from utils.quality_checks import *
from modules.cnn_models import (
    cnn_blur_score,
    cnn_noise_score,
    cnn_contrast_score
)


def predict_tasks(img):

    tasks = []

    # ---------------- STRONG SIGNALS ----------------
    if detect_face(img):
        tasks.append("face")

    if detect_text(img):
        tasks.append("ocr")

    # ---------------- FEATURES ----------------
    brightness, contrast, sharpness, color_var = extract_features(img)

    # ---------------- INTENT (DO NOT DESTROY GOOD IMAGES) ----------------
    if brightness < 60 and contrast > 60 and sharpness > 100:
        return ["no_change"]

    # ---------------- CNN SCORES ----------------
    cnn_noise = cnn_noise_score(img)
    cnn_blur = cnn_blur_score(img)
    cnn_contrast = cnn_contrast_score(img)

    # ---------------- RULE SCORES ----------------
    rule_noise = 1.0 if is_noisy(img) else 0.0
    rule_blur = 1.0 if sharpness < 65 else 0.0
    rule_contrast = 1.0 if (brightness < 70 and contrast < 50) else 0.0

    # ---------------- HYBRID FUSION ----------------
    final_noise = 0.6 * rule_noise + 0.4 * cnn_noise
    final_blur = 0.6 * rule_blur + 0.4 * cnn_blur
    final_contrast = 0.6 * rule_contrast + 0.4 * cnn_contrast

    # ---------------- TASK DECISION ----------------

    # NOISE (highest priority)
    if final_noise > 0.5:
        tasks.append("noise")

    # BLUR (only if not noisy)
    if final_blur > 0.5 and final_noise < 0.6:
        if "ocr" not in tasks:   # avoid blur logic for documents
            tasks.append("blur")

    # LOW LIGHT / CONTRAST
    if final_contrast > 0.5:
        tasks.append("low_light")

    # ---------------- SPECIAL CASES ----------------

    # grayscale noisy images (medical / scans)
    if color_var < 50 and final_noise > 0.5:
        if "noise" not in tasks:
            tasks.append("noise")

    # ---------------- LIMIT TASKS ----------------
    tasks = list(dict.fromkeys(tasks))[:3]

    # ---------------- DEFAULT ----------------
    if not tasks:
        tasks.append("natural")

    return tasks