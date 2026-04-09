import os
import cv2
import numpy as np
import mediapipe as mp
from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping

# ---------------- CONFIG ---------------- #

DATA_DIR = "data/"
IMG_SIZE = 224
MODEL_PATH = "modelnet_model.h5"

app = Flask(__name__)

# ✅ SAFE LABEL LOAD (no crash)
if os.path.exists(DATA_DIR):
    LABELS = sorted(os.listdir(DATA_DIR))
else:
    LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["space", "del", "nothing"]

# ---------------- MEDIAPIPE ---------------- #

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
    model_complexity=0
)

# ---------------- MODEL ---------------- #

def build_model():

    base_model = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights='imagenet'
    )

    for layer in base_model.layers[:-20]:
        layer.trainable = False

    for layer in base_model.layers[-20:]:
        layer.trainable = True

    x = GlobalAveragePooling2D()(base_model.output)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    output = Dense(len(LABELS), activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=output)

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def train_model():

    datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        validation_split=0.2,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.5, 1.5],
        shear_range=0.2
    )

    train_gen = datagen.flow_from_directory(
        DATA_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=32,
        class_mode='categorical',
        subset='training'
    )

    val_gen = datagen.flow_from_directory(
        DATA_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=32,
        class_mode='categorical',
        subset='validation'
    )

    model = build_model()

    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )

    model.fit(
        train_gen,
        epochs=40,
        validation_data=val_gen,
        callbacks=[early_stop]
    )

    model.save(MODEL_PATH)

    return model


# ---------------- LOAD OR TRAIN ---------------- #

model = None

def get_model():
    global model
    if model is None:
        print("Loading model...")
        model = load_model(MODEL_PATH, compile=False)
    return model

# ---------------- PREPROCESS ---------------- #

def preprocess(frame):
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    return img


# ---------------- PREDICTION ---------------- #

def predict_frame(frame):

    frame = cv2.resize(frame, (320, 240))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if not result.multi_hand_landmarks:
        return "No Hand", 0, None

    for hand_landmarks in result.multi_hand_landmarks:

        h, w, _ = frame.shape

        x_coords = [lm.x * w for lm in hand_landmarks.landmark]
        y_coords = [lm.y * h for lm in hand_landmarks.landmark]

        padding = 3  # 🔥 perfect size

        x_min = max(0, int(min(x_coords)) - padding)
        x_max = min(w, int(max(x_coords)) + padding)
        y_min = max(0, int(min(y_coords)) - padding)
        y_max = min(h, int(max(y_coords)) + padding)

        cropped = frame[y_min:y_max, x_min:x_max]

        if cropped.size == 0:
            return "No Hand", 0, None

        img = preprocess(cropped)

        model = get_model()
        preds = model.predict(img, verbose=0)

        idx = np.argmax(preds)
        conf = float(np.max(preds))
        label = LABELS[idx]

        # ✅ Confidence filter
        if conf < 0.6:
            return "nothing", conf, None

        # ✅ RETURN BOX ALSO
        box = {
            "x_min": x_min,
            "y_min": y_min,
            "x_max": x_max,
            "y_max": y_max
        }

        return label, conf, box

    return "No Hand", 0, None


# ---------------- ROUTES ---------------- #

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict_image", methods=["POST"])
def predict_image():

    file = request.files["file"]

    npimg = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    label, conf, box = predict_frame(frame)

    return jsonify({
        "prediction": label,
        "confidence": conf,
        "box": box  # 🔥 IMPORTANT
    })


# ---------------- RUN ---------------- #

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)