# Emotion Detection Project

This TensorFlow/Keras project detects 7 human emotions (Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise) in real-time via webcam. It uses MobileNetV2 transfer learning for accuracy, with OpenCV for face detection and preprocessing.

## Features
- Real-time webcam emotion detection
- 7 emotion classification
- Transfer learning (MobileNetV2)
- Data augmentation during training

## Files
- `realtime_detection.py` - Live emotion detection
- `model_training.py` - Model training script
- `test_model.py` - Test predictions on sample images
- `data_preprocessing.py` - Data loading/augmentation
- `requirements.txt` - Dependencies

## Usage
1. Install dependencies: `pip install -r requirements.txt`
2. Run real-time detection: `python realtime_detection.py`
