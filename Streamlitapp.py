import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
import os 

st.set_page_config(page_title="Fashion MNIST Classifier", layout="wide")
st.title("Класифікатор одягу (Fashion MNIST)")
st.write("Цей веб-застосунок дозволяє розпізнавати елементи одягу за допомогою навчених нейромереж")

class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

@st.cache_resource
def load_models():
    cnn = tf.keras.models.load_model('model_cnn.h5')
    vgg = tf.keras.models.load_model('model_vgg16.h5')
    return cnn, vgg

try:
    model_cnn, model_vgg = load_models()
except Exception as e:
    st.error("Помилка! Переконайтесь що файли знаходяться у папці!!!")
    st.stop()

st.sidebar.header("Налаштування")

model_choice = st.sidebar.radio(
    "Оберіть модель для класифікації:",
    ("Власна CNN", "VGG16 (Transfer Learning)")
)

active_model = model_cnn if model_choice == "Власна CNN" else model_vgg

uploaded_file = st.sidebar.file_uploader("Завантажте зображення (JPG, PNG)", type=['jpg', 'jpeg', 'png'])


if uploaded_file is not None:
    col1, col2 = st.columns(2)
    image = Image.open(uploaded_file)

    with col1:
        st.subheader("Вхідне зображення")
        st.image(image, use_column_width=True)

    if model_choice == "Власна CNN":
        img_processed = image.convert('L')
        img_processed = ImageOps.invert(img_processed)
        img_processed = img_processed.resize((28, 28))

        img_array = np.array(img_processed) / 255.0
        img_array = np.expand_dims(img_array, axis=-1)
        img_array = np.expand_dims(img_array, axis=0)

    else:
        img_processed = image.convert('RGB')
        img_processed = ImageOps.invert(img_processed)
        img_processed = img_processed.resize((32, 32))

        img_array = np.array(img_processed) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

    predictions = active_model.predict(img_array)[0]
    predicted_class_index = np.argmax(predictions)
    predicted_class_name = class_names[predicted_class_index]
    confidence = predictions[predicted_class_index] * 100

    with col2:
        st.subheader("Результат класифікації")
        st.success(f"**Пердбачений клас:** {predicted_class_name}")
        st.info(f"**Впевненість моделі:** {confidence:.2f}%")

        st.write("Ймовірності для всіх класів:")
        fig, ax = plt.subplots(figsize=(6, 4))

        colors = ['skyblue' if i != predicted_class_index else 'orange' for i in range(len(class_names))]
        ax.barh(class_names, predictions, color=colors)
        ax.set_xlabel("Ймовірність")
        st.pyplot(fig)

st.divider()
st.header("Графіки навчання моделей")
col_graph1, col_graph2 = st.columns(2)

with col_graph1:
    st.subheader("Криві навчання: Власна CNN")
    if os.path.exists("cnn_graphs.png"):
        st.image("cnn_graphs.png", use_column_width=True)
    else:
        st.warning("Файл cnn_graphs.png не знайдено")

with col_graph2:
    st.subheader("Криві навчання: VGG16")
    if os.path.exists("vgg16_graphs.png"):
        st.image("vgg16_graphs.png", use_column_width=True)
    else:
        st.warning("Файл vgg16_graphs.png не знайдено")