import os
import json
from PIL import Image

import numpy as np
import tensorflow as tf
import streamlit as st


working_dir = os.path.dirname(os.path.abspath(__file__))
model_path = f"{working_dir}/trained_model/Mymodel.h5"
# Load the pre-trained model
model = tf.keras.models.load_model(model_path)

# loading the class names
class_indices = json.load(open(f"{working_dir}/class_indices.json"))


# Function to Load and Preprocess the Image using Pillow
def load_and_preprocess_image(image_path, target_size=(224, 224)):
    # Load the image
    img = Image.open(image_path)
    # Resize the image
    img = img.resize(target_size)
    # Convert the image to a numpy array
    img_array = np.array(img)
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    # Scale the image values to [0, 1]
    img_array = img_array.astype('float32') / 255.
    return img_array


# Function to Predict the Class of an Image
def predict_image_class(model, image_path, class_indices):
    preprocessed_img = load_and_preprocess_image(image_path)
    predictions = model.predict(preprocessed_img)
    predicted_class_index = np.argmax(predictions, axis=1)[0]
    predicted_class_name = class_indices[str(predicted_class_index)]
    return predicted_class_name


# Streamlit App
st.title('Plant Disease Prediction')

uploaded_image = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])

if uploaded_image is not None:
    image = Image.open(uploaded_image)
    col1, col2 = st.columns(2)

    with col1:
        resized_img = image.resize((150, 150))
        st.image(resized_img)

    with col2:
        if st.button('Classify'):
            # Preprocess the uploaded image and predict the class
            prediction = predict_image_class(model, uploaded_image, class_indices)
            st.success(f'Prediction: {str(prediction)}')
# from keras.models import load_model
# import streamlit as st
# from keras.preprocessing import image
# import numpy as np
# import matplotlib.pyplot as plt
# import os

# Load your trained model
# working_dir = os.path.dirname(os.path.abspath(__file__))
# model_path = f"{working_dir}/trained_model/Mymodel.h5"
# classifier = load_model(model_path)  # Load the .h5 model file directly

# # Class names, assuming you have this from your training set
# class_names = ['Class1', 'Class2', 'Class3']  # Replace with your actual class names

# def load_and_preprocess_image(img_path):
#     """Load and preprocess the image for prediction."""
#     new_img = image.load_img(img_path, target_size=(224, 224))
#     img = image.img_to_array(new_img)
#     img = np.expand_dims(img, axis=0)
#     img = img / 255.0  # Normalize the image
#     return img

# # Streamlit App Layout
# st.title("Plant Disease Detection")
# st.write("Upload an image of a plant leaf to check for diseases.")

# # Image upload
# uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

# if uploaded_file is not None:
#     # Display the uploaded image
#     st.image(uploaded_file, caption='Uploaded Image', use_column_width=True)
    
#     # Preprocess the image for prediction
#     img = load_and_preprocess_image(uploaded_file)
    
#     # Make prediction
#     prediction = classifier.predict(img)
#     d = prediction.flatten()
#     j = d.max()
    
#     # Retrieve the predicted class name
#     class_name = class_names[np.argmax(d)]  # Get the class name for the maximum prediction probability
    
#     # Display the result
#     st.write(f"*Prediction:* {class_name} (Probability: {j:.2f})")

#     # Plot the image with the predicted class name
#     plt.figure(figsize=(4, 4))
#     plt.imshow(image.load_img(uploaded_file))
#     plt.axis('off')
#     plt.title(f'Predicted: {class_name} (Probability: {j:.2f})')
#     st.pyplot(plt)
