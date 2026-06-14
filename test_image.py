"""
Test a single captcha image against trained models.
Usage: python test_image.py <image_path>
       python test_image.py  (uses test.png from parent directory by default)
"""
import sys
import os
import numpy as np
from PIL import Image

LETTERSTR = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
MODEL_DIR = "./data/model"
MODEL5 = os.path.join(MODEL_DIR, "imitate_5_model.h5")
MODEL6 = os.path.join(MODEL_DIR, "imitate_6_model.h5")
MODEL56 = os.path.join(MODEL_DIR, "imitate_56_model.h5")

image_path = sys.argv[1] if len(sys.argv) > 1 else "../test.png"

# --- Load and preprocess image ---
print(f"Loading: {image_path}")
img = Image.open(image_path)
print(f"  Original size: {img.size}, mode: {img.mode}")

img = img.convert("RGB").resize((200, 60), Image.LANCZOS)
img.save("./captcha_test_resized.jpg", "JPEG")
print(f"  Resized to: {img.size} → saved as captcha_test_resized.jpg")

arr = np.array(img) / 255.0
data = np.stack([arr])  # shape (1, 60, 200, 3)

# --- Check models ---
missing = [m for m in [MODEL5, MODEL6, MODEL56] if not os.path.exists(m)]
if missing:
    print("\nModels not trained yet. Missing:")
    for m in missing:
        print(f"  {m}")
    print("\nTo train, run in order:")
    print("  python captcha_gen.py          # generate ~170k synthetic images (~20 min)")
    print("  python train_cnn_imitate_56.py # train 5-vs-6 digit classifier")
    print("  python train_cnn_imitate_5.py  # train 5-digit solver")
    print("  python train_cnn_imitate_6.py  # train 6-digit solver")
    print("  python test_image.py           # run this again")
    sys.exit(0)

# --- Run inference ---
from keras.models import load_model

print("\nLoading models...")
model5 = load_model(MODEL5)
model6 = load_model(MODEL6)
model56 = load_model(MODEL56)

p56 = model56.predict(data, verbose=0)[0][0]
digit_count = 6 if p56 > 0.5 else 5
print(f"\n5-vs-6 classifier: {p56:.4f} → predicts {digit_count} digits")

model = model6 if digit_count == 6 else model5
prediction = model.predict(data, verbose=0)

answer = "".join(LETTERSTR[np.argmax(pred[0])] for pred in prediction)
print(f"Predicted captcha: {answer}")

confidences = [float(np.max(pred[0])) for pred in prediction]
print(f"Confidence per digit: {[f'{c:.2%}' for c in confidences]}")
