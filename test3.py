import numpy as np
import cv2
import tkinter as tk
from tkinter import filedialog, messagebox
from tensorflow.keras.models import load_model
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from PIL import Image, ImageTk
import serial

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

# Initialize serial communication with Arduino
def initialize_serial(port="COM5", baudrate=9600):
    try:
        return serial.Serial(port, baudrate, timeout=1)
    except Exception as e:
        print(f"Error initializing serial communication: {e}")
        return None

arduino = initialize_serial()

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
        processed_image = process_image(image_path)
        features = cnn_feature_extractor.predict(processed_image)
        predicted_class = xgb_classifier.predict(features)
        class_name = label_encoder.inverse_transform(predicted_class)
        return class_name[0]
    except Exception as e:
        return f"Error: {e}"

# Function to send classification result to Arduino
def send_to_arduino(class_name):
    if arduino:
        try:
            command_map = {
                "Aluminium": b'1',
                "Non-Biodegradable": b'2'
            }
            arduino.write(command_map.get(class_name, b'3'))  # Default case
        except Exception as e:
            print(f"Error sending to Arduino: {e}")

# Function to browse, classify, and display the image
def browse_and_classify():
    image_path = filedialog.askopenfilename(title="Select an Image", 
                                            filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
    if not image_path:
        return  

    try:
        result = classify_image(image_path)
        send_to_arduino(result)
        messagebox.showinfo("Classification Result", f"Predicted Class: {result}")

        img = Image.open(image_path)
        img = img.resize((300, 300))
        img_tk = ImageTk.PhotoImage(img)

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

# Create UI elements
tk.Label(root, text="Image Classification using CNN and XGBoost", font=("Arial", 14)).pack(pady=20)
tk.Button(root, text="Browse and Classify Image", font=("Arial", 12), command=browse_and_classify).pack(pady=10)

# Run the GUI main loop
root.mainloop()

# Close the serial connection on exit
if arduino:
    arduino.close()
