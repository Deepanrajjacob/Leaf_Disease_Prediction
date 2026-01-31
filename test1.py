import numpy as np
import cv2
import tkinter as tk
from tkinter import filedialog, messagebox
from tensorflow.keras.models import load_model
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from PIL import Image, ImageTk

# Load the CNN feature extractor model
cnn_feature_extractor = load_model("cnn_feature_extractor.h5",compile=False)

# Load the XGBoost classifier
xgb_classifier = XGBClassifier()
xgb_classifier.load_model("xgb_classifier_model.json")

# Load the label encoder classes
label_encoder_classes = np.load("label_encoder_classes.npy", allow_pickle=True)
label_encoder = LabelEncoder()
label_encoder.classes_ = label_encoder_classes

# Parameters
WIDTH, HEIGHT = 224, 224  # Image dimensions

# Function to process the image
def process_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Image not found at path: {image_path}")
    img = cv2.resize(img, (WIDTH, HEIGHT))
    img = img / 255.0  # Normalize the image
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    return img

# Function to classify a single image
def classify_image(image_path):
    try:
        # Process the image
        processed_image = process_image(image_path)

        # Extract features using the CNN model
        features = cnn_feature_extractor.predict(processed_image)

        # Predict the class using the XGBoost classifier
        predicted_class = xgb_classifier.predict(features)
        class_name = label_encoder.inverse_transform(predicted_class)

        return class_name[0]
    except Exception as e:
        return f"Error: {e}"

# Function to browse, classify, and display image
def browse_and_classify():
    # Open file dialog to select image
    image_path = filedialog.askopenfilename(title="Select an Image", 
                                            filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
    if not image_path:
        return  # If no file is selected, do nothing

    try:
        # Classify the selected image
        result = classify_image(image_path)

        # Display the result in a message box
        messagebox.showinfo("Classification Result", f"Predicted Class: {result}")

        # Display the image in the GUI
        img = Image.open(image_path)
        img = img.resize((300, 300))  # Resize image for display
        img_tk = ImageTk.PhotoImage(img)

        # Create or update the image label
        if hasattr(browse_and_classify, "image_label"):
            browse_and_classify.image_label.configure(image=img_tk)
            browse_and_classify.image_label.image = img_tk
        else:
            browse_and_classify.image_label = tk.Label(root, image=img_tk)
            browse_and_classify.image_label.image = img_tk
            browse_and_classify.image_label.pack(pady=10)

    except Exception as e:
        messagebox.showerror("Error", f"Failed to classify image: {e}")

# Create the GUI window
root = tk.Tk()
root.title("Image Classifier")
root.geometry("400x600")

# Create a label
label = tk.Label(root, text="Image Classification using CNN and XGBoost", font=("Arial", 14))
label.pack(pady=20)

# Create a button to browse and classify
browse_button = tk.Button(root, text="Browse and Classify Image", font=("Arial", 12), command=browse_and_classify)
browse_button.pack(pady=10)

# Run the GUI main loop
root.mainloop()
