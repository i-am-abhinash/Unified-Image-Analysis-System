import sys
import os
import torch
import torch.nn as nn # Ensure nn is imported for model definitions if needed
import torch.nn.functional as F # Ensure F is imported for F.mse_loss
import torchvision.transforms as transforms
from PyQt5.QtWidgets import (
    QApplication, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QWidget, QFileDialog, QMessageBox, QGroupBox, QSizePolicy, QLineEdit, QComboBox, QTextEdit, QGridLayout, QFrame
)
from PyQt5.QtGui import QPixmap, QFont, QColor
from PyQt5.QtCore import Qt, QSize
from PIL import Image, UnidentifiedImageError

# Ensure the 'models' directory is in the Python path
script_dir = os.path.dirname(__file__)
models_dir = os.path.join(script_dir, 'models')
if models_dir not in sys.path:
    sys.path.append(models_dir)

# Import your model definitions
try:
    from models.image_classification import ImageClassificationModel
    from models.image_recognition import ImageRecognitionModel
    from models.anomaly_detection import Autoencoder
except ImportError as e:
    print(f"CRITICAL ERROR: Failed to import one or more models: {e}")
    print("Please ensure 'image_classification.py', 'recognition_model.py', "
          "and 'anomaly_detection.py' are in the 'models' directory.")
    sys.exit(1)

# Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Paths to combined model files
# Corrected: Assuming 'saved_models' is directly inside the 'src' directory.
saved_models_dir = os.path.join(script_dir, 'saved_models') 

# Updated classification model filename as per your latest explicit path
classification_model_path = os.path.join(saved_models_dir, "classification_models_combined.pth")
recognition_model_path = os.path.join(saved_models_dir, "recognition_models_combined.pth")
anomaly_model_path = os.path.join(saved_models_dir, "autoencoder_models_combined.pth")

# CIFAR-100 class names (as provided in your code)
cifar100_class_names = [
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle", "bicycle", "bottle",
    "bowl", "boy", "bridge", "bus", "butterfly", "camel", "can", "castle", "caterpillar", "cattle",
    "chair", "chimpanzee", "clock", "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster", "house", "kangaroo", "keyboard",
    "lamp", "lawn_mower", "leopard", "lion", "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain",
    "mouse", "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree", "pear", "pickup_truck", "pine_tree",
    "plain", "plate", "poppy", "porcupine", "possum", "rabbit", "raccoon", "ray", "road", "rocket",
    "rose", "sea", "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake", "spider",
    "squirrel", "streetcar", "sunflower", "sweet_pepper", "table", "tank", "telephone", "television", "tiger", "tractor",
    "train", "trout", "tulip", "turtle", "wardrobe", "whale", "willow_tree", "wolf", "woman", "worm"
]

# Data transformation (kept as is, as per your request)
transform_32 = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

class ImageClassifierApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🧠 Multi-Task AI App")
        self.resize(1200, 700)
        
        # Removed background image path and set a solid dark background
        self.setStyleSheet(f"""
        QWidget {{
            background-color: #2b2b2b; /* Solid dark background */
            color: #e0e0e0; /* Default text color for the app */
            font-family: 'Segoe UI', 'Roboto', sans-serif;
            font-size: 14px;
        }}
        QLabel {{
            color: #e0e0e0;
        }}
        QPushButton {{
            background-color: #4CAF50; /* Green */
            color: white;
            border: none;
            padding: 10px 20px;
            border-radius: 8px; /* Rounded corners */
            font-weight: bold;
            transition: background-color 0.3s ease;
        }}
        QPushButton:hover {{
            background-color: #45a049; /* Darker green on hover */
        }}
        QPushButton#howItWorksBtn {{ /* Specific style for the top-right button */
            background-color: #555555;
            padding: 8px 15px;
            border-radius: 12px;
            font-size: 12px;
            color: white;
        }}
        QPushButton#howItWorksBtn:hover {{
            background-color: #666666;
        }}
        QTextEdit, QLineEdit {{
            background-color: #3c3c3c;
            border: 1px solid #555555;
            border-radius: 8px;
            padding: 8px;
            color: #e0e0e0;
        }}
        QComboBox {{
            background-color: #3c3c3c;
            border: 1px solid #555555;
            border-radius: 8px;
            padding: 8px;
            color: #e0e0e0;
            selection-background-color: #4CAF50;
        }}
        QComboBox::drop-down {{
            border: 0px; /* Remove the arrow border */
        }}
        QComboBox::down-arrow {{
            image: url(arrow_down.png); /* You might need to provide an arrow_down.png icon */
            width: 12px;
            height: 12px;
        }}
        QFrame#outputFrame {{
            background-color: rgba(60, 60, 60, 0.8); /* Semi-transparent dark background */
            border: 1px solid #555555;
            border-radius: 10px;
            padding: 15px;
        }}
        QGroupBox {{
            background-color: rgba(43, 43, 43, 0.7); /* Slightly darker, semi-transparent */
            border: 1px solid #555555;
            border-radius: 10px;
            margin-top: 10px; /* Space for title */
            font-weight: bold;
            color: #e0e0e0;
        }}
        QGroupBox::title {{
            subcontrol-origin: margin;
            subcontrol-position: top left; /* Position at top left */
            padding: 0 5px;
            background-color: #4CAF50; /* Green highlight for title */
            border-radius: 5px;
        }}
        QMessageBox {{
            background-color: #2b2b2b;
            color: #e0e0e0;
            font-size: 14px;
        }}
        QMessageBox QPushButton {{
            background-color: #4CAF50;
            color: white;
            border: none;
            padding: 8px 15px;
            border-radius: 5px;
        }}
        """)

        self.image_path = None
        self.init_ui()
        self.load_models() # This calls the model loading logic

    def init_ui(self):
        font = QFont("Segoe UI", 12) # Changed font to Segoe UI

        # Main Layout
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(15)

        # --- Top Bar: Title and How it Works button ---
        top_bar_layout = QHBoxLayout()
        title_label = QLabel("Intelligent Image Analyzer 🧠")
        title_label.setFont(QFont("Segoe UI", 24, QFont.Bold))
        title_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        top_bar_layout.addWidget(title_label)
        top_bar_layout.addStretch(1) # Pushes the button to the right

        self.how_it_works_btn = QPushButton("How it Works?")
        self.how_it_works_btn.setObjectName("howItWorksBtn") # For specific QSS styling
        self.how_it_works_btn.clicked.connect(self.show_how_it_works_info)
        top_bar_layout.addWidget(self.how_it_works_btn)
        main_layout.addLayout(top_bar_layout)

        # --- Image Display & Upload Section ---
        image_upload_group = QGroupBox("Image Input")
        image_upload_group.setFont(font)
        image_upload_layout = QVBoxLayout()
        image_upload_group.setLayout(image_upload_layout)

        self.image_label = QLabel("📷 Upload an Image")
        # Changed size to 600x350 and background to dark
        self.image_label.setFixedSize(600, 350) 
        self.image_label.setAlignment(Qt.AlignCenter)
        # Changed background-color to #3c3c3c (dark)
        self.image_label.setStyleSheet("border: 2px dashed #888888; background-color: #3c3c3c; border-radius: 10px;") 
        self.image_label.setFont(font)

        self.upload_button = QPushButton("Upload Image")
        self.upload_button.setFixedWidth(256)
        self.upload_button.setFont(font)
        self.upload_button.clicked.connect(self.upload_image)
        
        # Add Clear button
        self.clear_button = QPushButton("Clear All")
        self.clear_button.setFixedWidth(256)
        self.clear_button.setFont(font)
        self.clear_button.clicked.connect(self.clear_outputs)

        image_upload_layout.addWidget(self.image_label, alignment=Qt.AlignCenter)
        image_upload_layout.addWidget(self.upload_button, alignment=Qt.AlignCenter)
        image_upload_layout.addWidget(self.clear_button, alignment=Qt.AlignCenter) # Added clear button

        # --- Output Sections (using QFrames for better styling) ---
        output_grid_layout = QGridLayout()
        output_grid_layout.setSpacing(15) # Increased spacing

        # Classification
        self.classification_result = QTextEdit() # Changed to QTextEdit for better text handling
        self.classification_result.setReadOnly(True)
        self.classification_result.setPlaceholderText("Classification Result: ---")
        self.classify_button = QPushButton("🔍 Classify")
        self.classify_button.setFont(font)
        self.classify_button.clicked.connect(self.predict_classification)
        output_grid_layout.addWidget(self.create_output_frame("Classification", self.classify_button, self.classification_result), 0, 0)

        # Recognition
        self.recognition_result = QTextEdit() # Changed to QTextEdit
        self.recognition_result.setReadOnly(True)
        self.recognition_result.setPlaceholderText("Recognition Result: ---")
        self.recognize_button = QPushButton("🔎 Recognize")
        self.recognize_button.setFont(font)
        self.recognize_button.clicked.connect(self.predict_recognition)
        output_grid_layout.addWidget(self.create_output_frame("Object Recognition", self.recognize_button, self.recognition_result), 0, 1)

        # Anomaly Detection
        self.anomaly_result = QTextEdit() # Changed to QTextEdit
        self.anomaly_result.setReadOnly(True)
        self.anomaly_result.setPlaceholderText("Anomaly Detection: ---")
        self.anomaly_button = QPushButton("🚨 Detect Anomaly")
        self.anomaly_button.setFont(font)
        self.anomaly_button.clicked.connect(self.detect_anomaly)
        output_grid_layout.addWidget(self.create_output_frame("Anomaly Detection", self.anomaly_button, self.anomaly_result), 0, 2)

        # --- Search Bar (for recognition results) ---
        self.search_bar = QLineEdit()
        self.search_bar.setPlaceholderText("Search detected objects (e.g., 'car')")
        self.search_bar.returnPressed.connect(self.perform_search)
        self.search_bar.setFont(font)
        
        search_layout = QHBoxLayout()
        search_layout.addWidget(QLabel("Search:"))
        search_layout.addWidget(self.search_bar)
        
        # --- Status Bar ---
        self.status_label = QLabel("Ready.")
        self.status_label.setFont(QFont("Segoe UI", 10))
        self.status_label.setStyleSheet("color: #bbbbbb;")
        self.status_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        # --- Final Layout Assembly ---
        main_layout.addWidget(image_upload_group, alignment=Qt.AlignCenter)
        main_layout.addSpacing(20)
        main_layout.addLayout(output_grid_layout)
        main_layout.addLayout(search_layout) # Added search bar
        main_layout.addWidget(self.status_label) # Added status bar

        self.setLayout(main_layout)

    def create_output_frame(self, title, button, text_edit):
        """Helper to create a styled QFrame for output sections."""
        frame = QFrame()
        frame.setObjectName("outputFrame")
        frame_layout = QVBoxLayout()
        frame_layout.setContentsMargins(10, 10, 10, 10)
        frame_layout.setSpacing(5)
        
        title_label = QLabel(title)
        title_label.setFont(QFont("Segoe UI", 14, QFont.Bold))
        frame_layout.addWidget(title_label, alignment=Qt.AlignCenter)
        frame_layout.addWidget(button)
        frame_layout.addWidget(text_edit)
        frame.setLayout(frame_layout)
        return frame

    def load_models(self):
        self.status_label.setText("Loading models... Please wait.")
        QApplication.processEvents() # Update UI to show status
        try:
            # Classification Model (num_classes=100 as per your code)
            self.classification_model = ImageClassificationModel(num_classes=100).to(device)
            # Load the state dict from the combined file using the specific key
            state_cls_combined = torch.load(classification_model_path, map_location=device)
            # Assuming the key for CIFAR-100 classification model is 'cifar100_classification_model'
            # based on previous error messages and common naming conventions.
            model_key_cls = "cifar100_classification_model" 
            if model_key_cls not in state_cls_combined:
                raise KeyError(f"Key '{model_key_cls}' not found in classification state dict. Available keys: {list(state_cls_combined.keys())}")
            self.classification_model.load_state_dict(state_cls_combined[model_key_cls])
            self.classification_model.eval()

            # Recognition Model (num_classes=100 for consistency with CIFAR-100)
            # Corrected: Instantiate ImageRecognitionModel WITHOUT num_classes
            self.recognition_model = ImageRecognitionModel().to(device) 
            state_rec = torch.load(recognition_model_path, map_location=device)
            # Assuming 'recognition_models_combined.pth' has a 'cifar100_recognition_model' key
            model_key_rec = "cifar100_recognition_model"
            if model_key_rec not in state_rec:
                raise KeyError(f"Key '{model_key_rec}' not found in recognition state dict. Available keys: {list(state_rec.keys())}")
            self.recognition_model.load_state_dict(state_rec[model_key_rec])
            self.recognition_model.eval()

            # Anomaly Model
            self.anomaly_model = Autoencoder().to(device)
            state_anom = torch.load(anomaly_model_path, map_location=device)
            # Assuming 'autoencoder_models_combined.pth' has a 'cifar100_autoencoder' key
            model_key_ae = "cifar100_autoencoder" 
            if model_key_ae not in state_anom:
                raise KeyError(f"Key '{model_key_ae}' not found in anomaly state dict. Available keys: {list(state_anom.keys())}")
            self.anomaly_model.load_state_dict(state_anom[model_key_ae])
            self.anomaly_model.eval()

            self.status_label.setText("✅ All models loaded successfully.")
            print("✅ All models loaded successfully.")
        except FileNotFoundError as e:
            self.status_label.setText(f"❌ Error: Model file not found. {e}")
            QMessageBox.critical(self, "Model Loading Failed", f"❌ Error loading models:\n\n{str(e)}\n"
                                 "Please ensure model files are in the 'saved_models/' directory and paths are correct.")
            sys.exit(1)
        except KeyError as e:
            self.status_label.setText(f"❌ Error: State dictionary key missing. {e}")
            QMessageBox.critical(self, "Model Loading Failed", f"❌ Error loading models:\n\n{str(e)}\n"
                                 "A key expected in the model's state dictionary was not found. "
                                 "Verify the keys used when saving your models (e.g., 'cifar100_classification_model').")
            sys.exit(1)
        except RuntimeError as e:
            self.status_label.setText(f"❌ Error: Model architecture mismatch. {e}")
            QMessageBox.critical(self, "Model Loading Failed", f"❌ Error loading models:\n\n{str(e)}\n"
                                 "There's a mismatch between the model's architecture and the loaded weights. "
                                 "This often happens if the number of output classes (e.g., in fc2 layer) "
                                 "differs between the saved model and the current model definition.")
            sys.exit(1)
        except Exception as e:
            self.status_label.setText(f"❌ An unexpected error occurred during model loading: {e}")
            QMessageBox.critical(self, "Model Loading Failed", f"❌ An unexpected error occurred during model loading:\n\n{str(e)}")
            sys.exit(1)

    def upload_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Images (*.png *.jpg *.jpeg)")
        if file_path:
            self.image_path = file_path
            pixmap = QPixmap(file_path).scaled(self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.image_label.setPixmap(pixmap)
            self.status_label.setText(f"Image loaded: {os.path.basename(file_path)}")
            self.clear_results() # Clear previous results when new image is loaded

    def load_and_transform(self):
        if not self.image_path:
            QMessageBox.warning(self, "No Image", "Please upload an image first.")
            self.status_label.setText("Action failed: No image uploaded.")
            return None
        try:
            img = Image.open(self.image_path).convert("RGB")
            img_tensor = transform_32(img).unsqueeze(0).to(device)
            return img_tensor
        except UnidentifiedImageError:
            QMessageBox.critical(self, "Image Error", "Invalid image file. Please select a valid image format.")
            self.status_label.setText("Action failed: Invalid image file.")
            return None
        except Exception as e:
            QMessageBox.critical(self, "Image Processing Error", f"❗ Error processing image: {e}\n"
                                 "Ensure the image is compatible with resizing to 32x32.")
            self.status_label.setText("Action failed: Image processing error.")
            return None

    def predict_classification(self):
        self.status_label.setText("Classifying image...")
        QApplication.processEvents()
        img = self.load_and_transform()
        if img is None: return
        try:
            with torch.no_grad():
                output = self.classification_model(img)
                _, pred = output.max(1)
                class_id = pred.item()
                class_name = cifar100_class_names[class_id] if class_id < len(cifar100_class_names) else "Unknown"
                self.classification_result.setText(f"Classification Result:\n📦 Class ID: {class_id}\n🔠 Class Name: {class_name}")
                self.status_label.setText("Classification complete.")
        except Exception as e:
            QMessageBox.critical(self, "Prediction Error", f"❌ Classification failed:\n{e}")
            self.status_label.setText("Classification failed.")

    def predict_recognition(self):
        self.status_label.setText("Recognizing objects...")
        QApplication.processEvents()
        img = self.load_and_transform()
        if img is None: return
        try:
            with torch.no_grad():
                features = self.recognition_model(img)
                # Assuming recognition model output is a direct classification score
                _, pred = features.max(1) 
                recognized_id = pred.item()
                recognized_name = cifar100_class_names[recognized_id] if recognized_id < len(cifar100_class_names) else "Unknown"
                self.recognition_result.setText(f"Recognition Result:\n🔍 Recognized As: {recognized_name} (ID: {recognized_id})")
                self.detected_objects = [recognized_name] # Update for search bar
                self.status_label.setText("Object recognition complete.")
        except Exception as e:
            QMessageBox.critical(self, "Prediction Error", f"❌ Recognition failed:\n{e}")
            self.status_label.setText("Object recognition failed.")

    def detect_anomaly(self):
        self.status_label.setText("Detecting anomaly...")
        QApplication.processEvents()
        img = self.load_and_transform()
        if img is None: return
        try:
            with torch.no_grad():
                output = self.anomaly_model(img)
                loss = torch.mean((img - output) ** 2).item()
                # You might need to tune this threshold based on your anomaly training data
                anomaly_threshold = 0.005 
                label = "🚨 Anomaly Detected!" if loss > anomaly_threshold else "✅ No Anomaly"
                self.anomaly_result.setText(f"Anomaly Detection:\nScore: {loss:.6f}\n{label}")
                self.status_label.setText("Anomaly detection complete.")
        except Exception as e:
            QMessageBox.critical(self, "Prediction Error", f"❌ Anomaly detection failed:\n{e}")
            self.status_label.setText("Anomaly detection failed.")

    def clear_results(self):
        """Clears only the prediction results, not the image."""
        self.classification_result.setPlaceholderText("Classification Result: ---")
        self.recognition_result.setPlaceholderText("Recognition Result: ---")
        self.anomaly_result.setPlaceholderText("Anomaly Detection: ---")
        self.classification_result.clear()
        self.recognition_result.clear()
        self.anomaly_result.clear()
        self.search_bar.clear()
        self.detected_objects = [] # Clear detected objects for search
        self.status_label.setText("Results cleared.")

    def clear_outputs(self):
        """Clears everything, including the image."""
        self.image_label.clear()
        self.image_label.setText("📷 Upload an Image")
        self.image_path = None
        self.clear_results() # Call clear_results to clear text outputs
        self.status_label.setText("All outputs cleared. Ready.")

    def perform_search(self):
        keyword = self.search_bar.text().strip().lower()
        if not keyword:
            self.recognition_result.append("\nSearch Result: Please enter a keyword.")
            return

        found = False
        if self.detected_objects:
            for obj in self.detected_objects:
                if keyword in obj.lower():
                    found = True
                    break
        
        result_text = f"\nSearch Result: {'Found ' + keyword if found else keyword + ' not found'}"
        self.recognition_result.append(result_text)
        self.status_label.setText(f"Search for '{keyword}' complete.")

    def show_how_it_works_info(self):
        info_text = """
        This Intelligent Image Analyzer uses three types of AI models:

        1.  **Classification:** Identifies the main category of an image (e.g., 'dog', 'car').
            * **How it works:** Resizes the image to 32x32, normalizes pixel values, and feeds it into a Convolutional Neural Network (CNN) trained on a labeled dataset (like CIFAR-100) to predict the most likely class.

        2.  **Object Recognition:** (Currently acts as a classifier in this demo) In a full system, this would detect multiple objects and their locations within an image.
            * **How it works (Conceptual):** Typically involves models like YOLO or Faster R-CNN that analyze the image for multiple objects, drawing bounding boxes and assigning labels to each. In this demo, it leverages a CNN for object identification.

        3.  **Anomaly Detection:** Identifies images that deviate significantly from what the model was trained on (i.e., 'normal' data).
            * **How it works:** An Autoencoder model is trained to reconstruct 'normal' images. When an unseen image is fed, if its reconstruction error is high, it's flagged as an anomaly, indicating it's significantly different from the learned patterns.
        """
        msg_box = QMessageBox()
        msg_box.setWindowTitle("How the System Works")
        msg_box.setText(info_text)
        msg_box.setIcon(QMessageBox.Information)
        msg_box.exec_()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = ImageClassifierApp()
    win.show()
    sys.exit(app.exec_())
