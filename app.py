import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

st.set_page_config(page_title="GTSRB Traffic Sign Classifier", page_icon="🚦")

CLASS_NAMES = {
    0: "Speed limit (20km/h)",
    1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)",
    3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)",
    5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)",
    7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5 metric tons",
    11: "Right-of-way at the next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 metric tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Dangerous curve to the left",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 metric tons",
}


@st.cache_resource
def get_model():
    return load_model("traffic_sign_cnn_model.keras")


def predict_sign(pil_img, model):
    rgb_img = pil_img.convert("RGB")
    resized_img = rgb_img.resize((48, 48))
    arr_img = np.array(resized_img, dtype="float32") / 255.0
    batch_img = np.expand_dims(arr_img, axis=0)
    probs = model.predict(batch_img, verbose=0)
    pred_idx = [row.tolist().index(max(row)) for row in probs][0]
    confidence = max(probs[0].tolist()) * 100
    label = CLASS_NAMES.get(pred_idx, f"Class {pred_idx}")
    return pred_idx, label, confidence


st.title("🚦 GTSRB Traffic Sign Classifier")
st.write("Upload a traffic sign image or take a photo with your camera to classify the sign.")

model = get_model()

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
camera_file = st.camera_input("Or use camera")

source_file = uploaded_file if uploaded_file is not None else camera_file

if source_file is not None:
    image = Image.open(source_file)
    st.image(image, caption="Input Image", use_container_width=True)
    pred_idx, label, confidence = predict_sign(image, model)
    st.success(f"Prediction: **{pred_idx} - {label}** ({confidence:.2f}%)")