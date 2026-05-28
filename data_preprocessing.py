import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Set dataset paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, 'train')
TEST_DIR = os.path.join(BASE_DIR, 'test')

# Configuration
IMG_SIZE = 96
BATCH_SIZE = 64

def get_data_generators():
    """
    Creates and returns train and validation data generators with augmentation.
    """
    # Training data augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20, # Slightly increased
        shear_range=0.2, # Slightly increased
        zoom_range=0.2, # Slightly increased
        width_shift_range=0.2, # Slightly increased
        height_shift_range=0.2, # Slightly increased
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2 
    )

    # Test/Validation data rescaling
    test_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        color_mode='rgb', # Changed to RGB for Transfer Learning
        class_mode='categorical',
        subset='training',
        shuffle=True
    )

    val_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        color_mode='rgb', # Changed to RGB for Transfer Learning
        class_mode='categorical',
        subset='validation',
        shuffle=True
    )

    test_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        color_mode='rgb', # Changed to RGB for Transfer Learning
        class_mode='categorical',
        shuffle=False
    )

    return train_generator, val_generator, test_generator

def perform_eda():
    """
    Performs Exploratory Data Analysis on the dataset.
    """
    print("--- Performing EDA ---")
    
    # 1. Class Distribution
    classes = os.listdir(TRAIN_DIR)
    train_counts = []
    for cls in classes:
        count = len(os.listdir(os.path.join(TRAIN_DIR, cls)))
        train_counts.append(count)
        print(f"Class: {cls}, Count: {count}")

    plt.figure(figsize=(10, 5))
    sns.barplot(x=classes, y=train_counts, palette='viridis')
    plt.title('Class Distribution in Training Set')
    plt.xlabel('Emotion')
    plt.ylabel('Number of Images')
    plt.savefig('class_distribution.png')
    plt.close()
    print("Class distribution plot saved as 'class_distribution.png'.")

    # 2. Display Sample Images
    plt.figure(figsize=(12, 8))
    for i, cls in enumerate(classes):
        img_list = os.listdir(os.path.join(TRAIN_DIR, cls))
        if not img_list: continue
        img_path = os.path.join(TRAIN_DIR, cls, img_list[0])
        img = plt.imread(img_path)
        plt.subplot(2, 4, i+1)
        plt.imshow(img, cmap='gray' if len(img.shape)==2 else None)
        plt.title(cls)
        plt.axis('off')
    plt.tight_layout()
    plt.savefig('sample_images.png')
    plt.close()
    print("Sample images saved as 'sample_images.png'.")

if __name__ == "__main__":
    perform_eda()
    train_gen, val_gen, test_gen = get_data_generators()
    print(f"Train samples: {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    print(f"Test samples: {test_gen.samples}")
