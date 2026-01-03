"""
Keras-Aeon Time Series Classification Pipeline (Refactored Module)

Authors: Dr. Richard Golden, BonSeung Ku
Repository: https://github.com/bsku07/keras-aeon-timeseries-pipeline

[NOTE FOR REVIEWERS & USERS]
This script demonstrates how the experimental logic in the Jupyter Notebook 
can be refactored into a modularized Python pipeline for production environments.

For:
- Interactive experiments
- Visualization (Plots)
- Student coursework

Please refer to the main notebook:
'notebooks/01_Timeseries_Classification_Walkthrough.ipynb'
"""

import keras
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from aeon.datasets import load_classification
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

def load_data(dataset_name="FordA"):
    """
    Load and split the dataset using Aeon.
    """
    print(f"Loading dataset: {dataset_name}...")
    try:
        # Load training and testing data
        x_train, y_train = load_classification(dataset_name, split="train")
        x_test, y_test = load_classification(dataset_name, split="test")
        
        # Convert to numpy arrays if they aren't already (Aeon usually returns numpy or pandas)
        # Assuming simple 3D numpy array case for this template
        return x_train, y_train, x_test, y_test
    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None, None, None

def build_model(input_shape, num_classes):
    """
    Build a simple CNN model for Time Series Classification.
    Standard FCN architecture as a placeholder.
    """
    input_layer = keras.layers.Input(input_shape)

    conv1 = keras.layers.Conv1D(filters=64, kernel_size=3, padding="same")(input_layer)
    conv1 = keras.layers.BatchNormalization()(conv1)
    conv1 = keras.layers.ReLU()(conv1)

    conv2 = keras.layers.Conv1D(filters=64, kernel_size=3, padding="same")(conv1)
    conv2 = keras.layers.BatchNormalization()(conv2)
    conv2 = keras.layers.ReLU()(conv2)

    conv3 = keras.layers.Conv1D(filters=64, kernel_size=3, padding="same")(conv2)
    conv3 = keras.layers.BatchNormalization()(conv3)
    conv3 = keras.layers.ReLU()(conv3)

    gap = keras.layers.GlobalAveragePooling1D()(conv3)
    output_layer = keras.layers.Dense(num_classes, activation="softmax")(gap)

    return keras.models.Model(inputs=input_layer, outputs=output_layer)

def plot_confusion_matrix(y_true, y_pred, labels, title='Confusion Matrix'):
    """
    Visualize confusion matrix using Seaborn.
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    plt.figure(figsize=(10, 7))
    sns.heatmap(cm_df, annot=True, annot_kws={"size": 12}, fmt='g', xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.ylabel('Actual Labels')
    plt.xlabel('Predicted Labels')
    plt.show()

def main():
    # 1. Configuration
    DATASET_NAME = "FordA"
    BATCH_SIZE = 32
    EPOCHS = 50 # Adjusted for demo
    
    # 2. Data Loading
    x_train, y_train, x_test, y_test = load_data(DATASET_NAME)
    if x_train is None: return

    # Encode labels
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)
    num_classes = len(np.unique(y_train_enc))
    class_labels = le.classes_

    # Reshape for Keras if necessary (Samples, TimeSteps, Channels)
    if len(x_train.shape) == 2:
        x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1))
        x_test = x_test.reshape((x_test.shape[0], x_test.shape[1], 1))

    input_shape = x_train.shape[1:]
    print(f"Input Shape: {input_shape}, Number of Classes: {num_classes}")

    # 3. Model Building & Training
    model = build_model(input_shape, num_classes)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["sparse_categorical_accuracy"])
    
    print("Start Training...")
    history = model.fit(
        x_train, y_train_enc,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=0.2,
        verbose=1
    )

    # 4. Evaluation
    print("\nEvaluating on Test Set...")
    model.evaluate(x_test, y_test_enc, verbose=1)
    
    y_pred_probs = model.predict(x_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # 5. Reporting
    print("\nClassification Report (Test Data):")
    print(classification_report(y_test_enc, y_pred, target_names=[str(c) for c in class_labels]))

    plot_confusion_matrix(y_test_enc, y_pred, [str(c) for c in class_labels], title="Test Data Confusion Matrix")

if __name__ == "__main__":
    main()