import numpy as np
import cv2
import tkinter as tk
from tkinter import filedialog, messagebox
from tensorflow.keras.models import load_model
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from PIL import Image, ImageTk
import pyttsx3

# Load the CNN feature extractor model
cnn_feature_extractor = load_model("cnn_feature_extractor.h5",compile=False)

# Load the XGBoost classifier
xgb_classifier = XGBClassifier()
xgb_classifier.load_model("xgb_classifier_model.json")

# Load the label encoder classes
label_encoder_classes = np.load("label_encoder_classes.npy", allow_pickle=True)
label_encoder = LabelEncoder()
label_encoder.classes_ = label_encoder_classes

# Disease to remedy mapping (expand this list based on your model's possible outputs)
disease_remedy = {
    "tomato_yellow_leaf_curl_virus": "Use a balanced fertilizer with nitrogen, phosphorus, and potassium.",
    "tomato_mosaic_virus": "Remove infected plants, and use resistant varieties.",
    "target_spot": "Apply fungicides, and improve air circulation.",
    "spider_mites_two_spotted_spider_mite": "Use miticides or natural predators like ladybugs.",
    "septoria_leaf_spot": "Apply fungicides and improve crop rotation.",
    "leaf_mold": "Increase air circulation and remove infected leaves.",
    "late_blight": "Use resistant varieties and apply fungicides.",
    "healthy": "No disease detected. Maintain proper care.",
    "early_blight": "Use fungicides and remove infected leaves.",
    "bacterial_spot": "Apply copper-based bactericides and improve plant hygiene.",
    # Add additional remedies for any other classes your model predicts
}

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

# Function to check available classes
def check_classes():
    print("\n=== Available classes from label encoder ===")
    for i, class_name in enumerate(label_encoder.classes_):
        print(f"{i}: '{class_name}'")
    
    print("\n=== Disease remedy dictionary keys ===")
    for key in disease_remedy.keys():
        print(f"'{key}'")
    
    # Show in a message box too
    classes_text = "\n".join([f"'{cls}'" for cls in label_encoder.classes_])
    keys_text = "\n".join([f"'{key}'" for key in disease_remedy.keys()])
    messagebox.showinfo("Available Classes", 
                       f"Model Classes:\n{classes_text}\n\nDictionary Keys:\n{keys_text}")

# Function to normalize class name for matching
def normalize_class_name(class_name):
    """Normalize class name to improve matching chances"""
    # Convert to lowercase
    normalized = class_name.lower().strip()
    # Replace multiple spaces with single space
    normalized = ' '.join(normalized.split())
    # Replace spaces with underscores (for backward compatibility)
    normalized_with_underscores = normalized.replace(' ', '_')
    return normalized, normalized_with_underscores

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

        # Get the original class name
        original_class_name = class_name[0]
        
        # Normalize the class name for matching
        normalized_name, normalized_with_underscores = normalize_class_name(original_class_name)
        
        # Debug print to see what we're getting
        print(f"\n=== Classification Debug ===")
        print(f"Original Class: '{original_class_name}'")
        print(f"Normalized (spaces): '{normalized_name}'")
        print(f"Normalized (underscores): '{normalized_with_underscores}'")
        
        # Try multiple matching strategies
        remedy = None
        
        # Strategy 1: Try exact match with underscores version
        if normalized_with_underscores in disease_remedy:
            remedy = disease_remedy[normalized_with_underscores]
            print(f"Found with exact underscore match: {normalized_with_underscores}")
        
        # Strategy 2: Try exact match with spaces version
        elif normalized_name in disease_remedy:
            remedy = disease_remedy[normalized_name]
            print(f"Found with exact space match: {normalized_name}")
        
        # Strategy 3: Try partial matching
        if not remedy:
            # First check if any dictionary key is contained in our class name
            for key in disease_remedy.keys():
                key_normalized = key.replace('_', ' ')
                if (key in normalized_name or 
                    key in normalized_with_underscores or
                    key_normalized in normalized_name or
                    normalized_name in key_normalized):
                    remedy = disease_remedy[key]
                    print(f"Found with partial match: Dictionary key '{key}' matches '{normalized_name}'")
                    break
        
        # Strategy 4: Try more aggressive matching (remove common words)
        if not remedy:
            # Remove common words like "tomato", "leaf", "spot", etc. and try again
            common_words = ['tomato', 'leaf', 'spot', 'virus', 'bacterial', 'mosaic', 
                           'curl', 'blight', 'mold', 'mite', 'mites', 'septoria']
            simplified_name = normalized_name
            for word in common_words:
                simplified_name = simplified_name.replace(word, '').strip()
            
            simplified_name = ' '.join([w for w in simplified_name.split() if w])
            simplified_underscore = simplified_name.replace(' ', '_')
            
            print(f"Simplified name: '{simplified_name}'")
            print(f"Simplified underscore: '{simplified_underscore}'")
            
            for key in disease_remedy.keys():
                key_simple = key
                for word in common_words:
                    key_simple = key_simple.replace(word, '').replace('_', '').strip()
                
                if (simplified_name and simplified_name in key_simple) or \
                   (simplified_underscore and simplified_underscore in key):
                    remedy = disease_remedy[key]
                    print(f"Found with simplified match: '{simplified_name}' matches key '{key}'")
                    break
        
        # If still no remedy found, use default
        if not remedy:
            remedy = "No specific remedy available for this disease. General care: Maintain healthy soil, use appropriate watering practices, and monitor for pests."
            print("Using default remedy message")
            print(f"Could not match '{original_class_name}' to any dictionary key")
            print(f"Available keys: {list(disease_remedy.keys())}")

        # Provide the remedy via voice
        try:
            engine = pyttsx3.init()
            engine.say(remedy)
            engine.runAndWait()
        except Exception as e:
            print(f"Voice synthesis error: {e}")

        return original_class_name, remedy
    except Exception as e:
        print(f"Error in classify_image: {e}")
        return f"Error: {e}", ""

# Function to browse, classify, and display image
def browse_and_classify():
    # Open file dialog to select image
    image_path = filedialog.askopenfilename(title="Select an Image", 
                                            filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
    if not image_path:
        return  # If no file is selected, do nothing

    try:
        # Classify the selected image
        disease_class, remedy = classify_image(image_path)

        # Display the result in a message box
        messagebox.showinfo("Classification Result", 
                           f"Predicted Disease: {disease_class}\n\nRemedy: {remedy}")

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
root.title("Plant Disease Classifier")
root.geometry("400x650")

# Create a label
label = tk.Label(root, text="Plant Disease Classification", font=("Arial", 14))
label.pack(pady=20)

# Create a button to browse and classify
browse_button = tk.Button(root, text="Browse and Classify Image", font=("Arial", 12), 
                          command=browse_and_classify)
browse_button.pack(pady=10)

# Create a button to check classes
check_button = tk.Button(root, text="Check Available Classes", font=("Arial", 10),
                        command=check_classes)
check_button.pack(pady=5)

# Run the GUI main loop
root.mainloop()
