import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import pandas as pd
import altair as alt


# Load the trained model
model = load_model('deepfake_detection_model.h5')

# Preprocess the image
def preprocess_image(image):
    image = cv2.resize(image, (96, 96))
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image = image / 255.0
    return image

# Predict image and return result + probabilities
def predict_image(image):
    processed_image = preprocess_image(image)
    prediction = model.predict(processed_image)

    real_prob = float(prediction[0][0])   # same logic as your original
    fake_prob = 1 - real_prob

    result = "Real" if real_prob > 0.5 else "Fake"

    return result, fake_prob, real_prob


# ---------------- STREAMLIT UI ----------------

st.markdown("<h1 style='text-align: center; color: grey;'>DEEP FAKE DETECTION AND PREVENTION</h1>", unsafe_allow_html=True)
st.image("coverpage.png")

st.header("Understanding Deepfakes")
st.write("""
Deepfakes are synthetic media where a person in an existing image or video is replaced with someone else's likeness. Leveraging sophisticated AI algorithms, primarily deep learning techniques, deepfakes can create incredibly realistic and convincing fake videos and images. This technology, while having legitimate uses in entertainment and education, poses significant ethical and security challenges. Deepfakes can be used to spread misinformation, create malicious content, and impersonate individuals without consent, raising serious concerns about privacy and trust in digital media. Detection of deepfakes is crucial to mitigate these risks, and AI plays a vital role in identifying such manipulations. By analyzing subtle artifacts and inconsistencies that are often imperceptible to the human eye, AI models can effectively distinguish between real and fake media, ensuring the integrity of visual content.
""")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    # Display image
    st.image(image, channels="BGR")

    # Prediction
    result, fake_prob, real_prob = predict_image(image)

    # Safe defaults
    color = "gray"
    description = ""

    if result == "Fake":
        color = "red"
        description = (
            "Our deepfake detection model has classified this image as fake. "
            "Deepfake images often show artifacts such as mismatched facial features, "
            "unnatural lighting, or blending inconsistencies."
        )

    elif result == "Real":
        color = "green"
        description = (
            "Our deepfake detection model has classified this image as real. "
            "The image does not exhibit strong manipulation artifacts."
        )

    # Display result
    st.markdown(f"<h1 style='color:{color};'>The image is {result}</h1>", unsafe_allow_html=True)
    st.write(description)

    # ---------------- PROBABILITY OUTPUT ----------------
    st.subheader("Prediction Confidence")

    st.write(f"Real Probability: {real_prob * 100:.2f}%")
    st.write(f"Fake Probability: {fake_prob * 100:.2f}%")

    # ----------- BEAUTIFIED PROBABILITY GRAPH -----------

    st.subheader("Prediction Confidence")

    # Create dataframe
    df = pd.DataFrame({
        "Class": ["Real", "Fake"],
        "Probability": [real_prob * 100, fake_prob * 100]
    })

    # Altair styled chart
    chart = alt.Chart(df).mark_bar(
        cornerRadiusTopLeft=8,
        cornerRadiusTopRight=8
    ).encode(
        x=alt.X("Class", title="", axis=alt.Axis(labelFontSize=14)),
        y=alt.Y("Probability", title="Confidence (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color(
            "Class",
            scale=alt.Scale(domain=["Real", "Fake"], range=["#2ecc71", "#e74c3c"]),
            legend=None
        ),
        tooltip=["Class", "Probability"]
    ).properties(
        width=400,
        height=300
    )

    st.altair_chart(chart, use_container_width=True)

# ---------------- TRAINING GRAPHS ----------------

st.title("Model Training Graph")
st.markdown("### Model Training accuracy: 95%")
st.image("Figure_2.jpeg")

st.markdown("### Model Training Loss")
st.image("Figure_1.jpeg")


# ---------------- FOOTER ----------------

st.markdown("""
---
**Contact Us:**  
For more information and queries, please contact us at gorivalekiran79@gmail.com

**Follow us on:**  
Twitter | LinkedIn | Facebook
""")
