import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# Load improved model
model = load_model('emotion_model.h5')
emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

def predict_on_samples(test_dir=None, num_samples=5):
    """
    Shows predictions on sample images from the test set using the improved model.
    """
    if test_dir is None:
        test_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test')
    classes = os.listdir(test_dir)
    plt.figure(figsize=(15, 10))
    
    for i in range(num_samples):
        # Pick a random class and image
        cls = np.random.choice(classes)
        img_list = os.listdir(os.path.join(test_dir, cls))
        img_name = np.random.choice(img_list)
        img_path = os.path.join(test_dir, cls, img_name)
        
        # Load and preprocess (96x96 RGB)
        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        roi = cv2.resize(img_rgb, (96, 96))
        roi = roi.astype('float') / 255.0
        roi = np.expand_dims(roi, axis=0)
        
        # Predict
        prediction = model.predict(roi)[0]
        pred_label = emotion_labels[prediction.argmax()]
        
        # Display
        plt.subplot(1, num_samples, i + 1)
        plt.imshow(img_rgb)
        plt.title(f"True: {cls}\nPred: {pred_label}")
        plt.axis('off')
        
    plt.tight_layout()
    plt.savefig('sample_predictions_improved.png')
    plt.show()
    print("Improved sample predictions saved as 'sample_predictions_improved.png'.")

if __name__ == "__main__":
    predict_on_samples()
