import os
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils import class_weight
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
from tensorflow.keras import regularizers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.applications import MobileNetV2
from data_preprocessing import get_data_generators

# Configuration
IMG_SIZE = 96 # Increased to 96 for MobileNetV2 compatibility
EPOCHS = 50 
BATCH_SIZE = 64

def build_transfer_model(num_classes):
    """
    Builds a Transfer Learning model using MobileNetV2 for maximum accuracy.
    """
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base_model.trainable = False 

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    
    # Improved classification head
    x = Dense(1024, activation='relu', kernel_regularizer=regularizers.l2(0.001))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    
    x = Dense(512, activation='relu', kernel_regularizer=regularizers.l2(0.001))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    
    predictions = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    model.compile(optimizer=Adam(learning_rate=0.001), 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    
    return model

def get_class_weights(train_gen):
    """
    Calculates class weights to handle dataset imbalance.
    """
    labels = train_gen.classes
    class_weights = class_weight.compute_class_weight(
        class_weight='balanced',
        classes=np.unique(labels),
        y=labels
    )
    return dict(enumerate(class_weights))

def train_and_evaluate():
    """
    Main training and evaluation function using Transfer Learning.
    """
    # 1. Load Data
    # Note: I need to update IMG_SIZE in data_preprocessing if I change it here
    train_gen, val_gen, test_gen = get_data_generators()
    num_classes = train_gen.num_classes
    class_labels = list(train_gen.class_indices.keys())

    # 2. Build Model
    model = build_transfer_model(num_classes)
    model.summary()

    # 3. Callbacks
    early_stop = EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True, mode='max')
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.000001, verbose=1)
    checkpoint = ModelCheckpoint('emotion_model.h5', monitor='val_accuracy', save_best_only=True, mode='max', verbose=1)

    # 4. Class Weights
    weights = get_class_weights(train_gen)
    print(f"Calculated Class Weights: {weights}")

    # 5. Train Top Layers
    print("--- Phase 1: Training Top Layers ---")
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=10,
        class_weight=weights,
        callbacks=[reduce_lr, checkpoint]
    )

    # 6. Fine-Tuning
    print("--- Phase 2: Fine-Tuning ---")
    # Unfreeze more layers of the base model
    for layer in model.layers[-100:]:
        layer.trainable = True
    
    model.compile(optimizer=Adam(learning_rate=0.00005), # Even lower LR for fine-tuning
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        class_weight=weights,
        callbacks=[early_stop, reduce_lr, checkpoint]
    )

    # 7. Plot Learning Curves
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title('Accuracy vs Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Loss vs Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('learning_curves_transfer.png')
    plt.close()
    print("Transfer learning curves saved as 'learning_curves_transfer.png'.")

    # 8. Evaluate on Test Set
    print("--- Evaluating Improved Model ---")
    model.load_weights('emotion_model.h5')
    loss, accuracy = model.evaluate(test_gen)
    print(f"Test Loss: {loss:.4f}, Test Accuracy: {accuracy:.4f}")

    # 9. Confusion Matrix & Classification Report
    y_pred = model.predict(test_gen)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = test_gen.classes

    cm = confusion_matrix(y_true, y_pred_classes)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.savefig('confusion_matrix_transfer.png')
    plt.close()
    print("Confusion matrix saved as 'confusion_matrix_transfer.png'.")

    print("--- Classification Report ---")
    print(classification_report(y_true, y_pred_classes, target_names=class_labels))

if __name__ == "__main__":
    train_and_evaluate()
