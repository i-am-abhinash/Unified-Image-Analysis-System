#  Multi-Task Image AI Desktop Application

This is a PyQt5-based standalone desktop application that integrates **Image Classification**, **Image Recognition**, and **Anomaly Detection** into a single GUI. It was developed as part of a diploma-level project by **Gouri Abhinash**.

##  Project Summary

This application allows users to:

-  Upload any image file
-  Perform image classification (CIFAR-100 classes)
-  Run feature recognition
-  Detect anomalies using an Autoencoder
- View individual results in separate output panels
- Interact through a modern and responsive PyQt5 GUI

---

##  Project Structure

Abhimodel/
├── src/
│ ├── app.py # Main PyQt5 application
│ ├── models/
│ │ ├── image_classification.py
│ │ ├── image_recognition.py
│ │ └── anomaly_detection.py
│ ├── saved_models/
│ │ ├── classification_models_combined.pth
│ │ ├── recognition_models_combined.pth
│ │ └── autoencoder_models_combined.pth
│ ├── requirements.txt
│ └── README.md

---

##  Features

| Feature             | Description                                                                 |
|---------------------|-----------------------------------------------------------------------------|
| Image Classification| Uses a custom model trained on CIFAR-100                       
|
| Image Recognition   | Identifies entities using CNN recognition pipeline       
|
| Anomaly Detection   | Uses an Autoencoder to determine image anomaly by MSE                  threshold             |
| GUI Design          | Built with PyQt5 and displays results in separated output areas                 |
| Image Resize        | All uploaded images are auto-resized to `32x32` before inference             |

---

