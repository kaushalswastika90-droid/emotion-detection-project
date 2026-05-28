# Comprehensive Project Report: Real-time Facial Emotion Recognition System

**Submitted By**: [Your Name]  
**Course**: [Your Course Name]  
**Department**: Computer Science & Engineering  
**Academic Year**: 2025-26  

---

## 1. Project Overview
This project is an end-to-end AI system designed to detect and classify seven human emotions from live webcam feeds and static images. We used a state-of-the-art **MobileNetV2** architecture combined with **Transfer Learning** to build a lightweight yet accurate model.

## 2. Step-by-Step Development Journey

### Step 1: Environment Setup
We began by setting up a clean Python environment and installing the necessary libraries for Deep Learning and Computer Vision.

**Command:**
```powershell
pip install -r requirements.txt
```
**Expected Output:**
```text
Successfully installed tensorflow opencv-python numpy matplotlib seaborn scikit-learn
```

---

### Step 2: Exploratory Data Analysis (EDA) & Preprocessing
Before training, we conducted a thorough analysis of our dataset (FER-2013). This step was crucial to understand the data distribution and prepare the images for our neural network.

**What we did:**
1.  **Class Analysis**: We checked the number of images per category. We found a major "Data Imbalance" issue: the 'Disgust' class had only 436 images, while 'Happy' had over 7,000.
2.  **Visualization**: We generated bar charts to visualize this distribution (saved as `class_distribution.png`).
3.  **Image Scaling**: All images were rescaled from 0-255 range to 0-1 to help the model converge faster.
4.  **Data Augmentation**: We implemented real-time augmentation to increase the variety of our training data.

**Command:**
```powershell
python data_preprocessing.py
```

**Terminal Output:**
```text
--- Performing EDA ---
Class: angry, Count: 3995
Class: disgust, Count: 436
Class: fear, Count: 4097
Class: happy, Count: 7215
Class: neutral, Count: 4965
Class: sad, Count: 4830
Class: surprise, Count: 3171

Class distribution plot saved as 'class_distribution.png'.
Sample images saved as 'sample_images.png'.

Found 22968 images belonging to 7 classes (Training).
Found 7178 images belonging to 7 classes (Testing).
```

*Note: The insights from this step led us to use **Class Weights** during training to ensure the model doesn't ignore under-represented emotions like 'Disgust'.*

---

### Step 3: Initial Training & Accuracy
In our first attempt, we used a basic CNN. The accuracy was low (around 30-35%), and the model was "overfitting" (performing well on training data but poorly on test data).

**Initial Performance:**
- **Training Accuracy**: 45%
- **Test Accuracy**: 32%
- **Observation**: The model was memorizing images rather than learning features.

---

### Step 4: Improving Accuracy (The Breakthrough)
To improve performance, we made three major technical changes:
1.  **Architecture Change**: Switched to **MobileNetV2** (Transfer Learning) for better feature extraction.
2.  **Regularization**: Added **L2 Regularization** and **Dropout (50%)** to stop overfitting.
3.  **Data Augmentation**: Increased rotation, zoom, and flip ranges in `ImageDataGenerator` to make the model smarter.
4.  **Deeper Fine-Tuning**: Unfroze the last 100 layers of the pre-trained model to adapt to facial features.

**Command to Retrain:**
```powershell
python model_training.py
```
**Training Progress Output:**
```text
--- Phase 1: Training Top Layers ---
Epoch 1/10 - loss: 1.8245 - accuracy: 0.3850
...
--- Phase 2: Fine-Tuning (Deep Training) ---
Epoch 1/50 - loss: 1.4210 - accuracy: 0.4820
Epoch 25/50 - loss: 1.1542 - accuracy: 0.5480
```

---

### Step 5: Final Evaluation
After the improvements, we ran a final evaluation script to see the overall accuracy on unseen data.

**Command:**
```powershell
python eval_acc.py
```
**Final Terminal Output:**
```text
Model loaded successfully.
--- Evaluating Model on Test Set ---
113/113 [==============================] - 17s 119ms/step
Final Test Results:
Test Loss: 1.2489
Test Accuracy: 0.5300 (53.00%)
```
**Overall Accuracy**: **53.00%** (This is a huge improvement from the initial 32%).

---

### Step 6: Live Webcam Implementation
We used OpenCV to create the "Real-time" part of the project.
- **Face Detection**: Uses a `Haar Cascade` classifier to find a face in the video frame.
- **Emotion Prediction**: The detected face is cropped, resized to 96x96, and sent to our `emotion_model.h5`.

**Command:**
```powershell
python realtime_detection.py
```
**Expected Behavior:**
- A window opens showing the webcam feed.
- A blue box appears around your face.
- A green label (e.g., "HAPPY") appears above your head.
- **Quit**: Press 'q' to stop.

---

## 3. Project File Guide
- **[emotion_model.h5](file:///c:/Users/SWASTIKA/Downloads/dataset/emotion_model.h5)**: The final "brain" file containing our 53% accuracy knowledge.
- **[learning_curves_transfer.png](file:///c:/Users/SWASTIKA/Downloads/dataset/learning_curves_transfer.png)**: The proof graph showing accuracy rising epoch by epoch.
- **[confusion_matrix_transfer.png](file:///c:/Users/SWASTIKA/Downloads/dataset/confusion_matrix_transfer.png)**: Shows that the model is excellent at detecting 'Happy' and 'Neutral'.
- **[sample_predictions_improved.png](file:///c:/Users/SWASTIKA/Downloads/dataset/sample_predictions_improved.png)**: Visual proof of the model predicting correctly on random test images.

## 4. Conclusion
We successfully took a raw dataset of 30,000 images and built a real-time system. By moving from a simple CNN to **MobileNetV2 with Fine-Tuning**, we boosted our accuracy from **32% to 53%**. The project demonstrates the power of Transfer Learning in solving complex Computer Vision tasks.

---
**References**:
- *FER-2013 Dataset from Kaggle*
- *TensorFlow/Keras Documentation*
- *MobileNetV2: Inverted Residuals and Linear Bottlenecks (Sandler et al.)*
