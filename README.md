Automatic License Plate Recognition (ANPR) for Cambodian Vehicle Plates

A Deep Learning–based System using YOLOv8 + OCR (CRNN/PaddleOCR)
##############################################################################################################
#                                      📌 Overview
##############################################################################################################


This project implements a complete Automatic License Plate Recognition (ANPR) system designed specifically for Cambodian vehicle plates, which have unique formats and mixed character sets.

The system performs:

- License Plate Detection using YOLOv8

- OCR Text Recognition using CRNN or PaddleOCR

- Post-processing (regex-based correction)

- FastAPI Integration for API-based deployment

- Real-time video detection (future extension)

- This work is part of a Master of IT Engineering (MITE) – Digital Image Processing Final Project (RUPP).


##############################################################################################################
#                                      🧠 Features
##############################################################################################################

🚘 Detect Cambodian license plates from images or video

🔠 OCR recognition for alphanumeric plate text

🧹 Preprocessing (CLAHE, denoise, grayscale)

⚙️ FastAPI endpoint returning structured JSON

🧪 Trained on Roboflow dataset with augmentations

🚀 Real-time inference (~18 FPS depending on model size)

📹 Ready for video-based detection (future work)


##############################################################################################################
#                                      📊 Model Architecture
##############################################################################################################
Detection: YOLOv8n / YOLOv8s
Recognition: CRNN / PaddleOCR
Pipeline:

Input → Preprocess → YOLOv8 → Crop → OCR → Post-process → Output JSON