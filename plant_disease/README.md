# 🌿 PlantGuard — Plant Disease Detection System

AI-powered plant disease detection using TensorFlow (MobileNetV2), Flask, OpenCV, and SQLite.

## Features
- 🔬 Detects **38 plant diseases** across 14 crop types (PlantVillage classes)
- 🔒 Password-protected access (`password: only`)
- 📊 Confidence scores + top-5 predictions
- 💊 Treatment recommendations per disease
- 📋 Detection history with search & delete
- 🗄️ SQLite database for persistent storage

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate the model
```bash
python generate_model.py
```

### 3. Run the app
```bash
python app.py
```

### 4. Open in browser
```
http://localhost:5000
Password: only
```

## Project Structure
```
plant_disease/
├── app.py                  # Flask application
├── generate_model.py       # TensorFlow model builder
├── requirements.txt
├── models/
│   ├── plant_disease_model.h5   # Saved TF model
│   └── classes.json             # 38 class labels
├── database/
│   └── plant_disease.db         # SQLite database
├── static/
│   └── uploads/                 # Uploaded images
└── templates/
    ├── login.html
    ├── index.html
    └── history.html
```

## Supported Plants & Diseases
Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Pepper, Potato,
Raspberry, Soybean, Squash, Strawberry, Tomato — and their common diseases
including scab, blight, rot, rust, mildew, viral infections, and more.

## Notes
- The model architecture uses MobileNetV2 (lightweight, fast inference)
- For production accuracy, fine-tune on the PlantVillage dataset
- Password can be changed in `app.py` → `PASSWORD = "only"`
