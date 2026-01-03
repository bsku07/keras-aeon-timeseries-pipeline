# Keras-Aeon Time Series Classification Pipeline

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-Keras-red)](https://keras.io/)
[![Framework](https://img.shields.io/badge/Framework-Aeon-red)](www.aeon-toolkit.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bsku07/keras-aeon-timeseries-pipeline/blob/main/notebooks/01_Timeseries_Classification_Walkthrough.ipynb)

## Overview
This repository contains a standardized **Time Series Classification (TSC) Pipeline** developed for the *Cognitive and Neural Modeling Laboratory* course (CGS3342) at UT Dallas.

Co-developed by **Dr. Richard Golden** and **BonSeung Ku**, this tool serves as a foundational template for students. It bridges **Keras** and **Aeon**, enabling dynamic ingestion of UCR/UEA datasets without boilerplate code.

## Key Features
*   **Universal Data Ingestion:** Uses `aeon` to dynamically parse `.ts` files.
*   **Automated Diagnostics:** Generates confusion matrices and classification reports automatically.
*   **Student-Friendly Structure:** Designed as a modular scaffold. Students can easily swap out the default FCN model for their own architectures.

## Example Visualization
*Demonstration using the `FordA` dataset.*

The pipeline automatically generates confusion matrices to help students diagnose model performance (fitting vs. generalization).

### 1. Training Performance
<img src="images/confusion_matrix_train_FordA.png" width="450">

### 2. Test Performance
<img src="images/confusion_matrix_test_FordA.png" width="450">

## Quick Start

### 1. Installation
```bash
git clone https://github.com/bsku07/keras-aeon-timeseries-pipeline.git
cd keras-aeon-timeseries-pipeline
pip install -r requirements.txt
```

### 2. Data Setup
1. Download a dataset (Default: `FordA`) from the [Time Series Machine Learning Website](https://www.timeseriesclassification.com/).
2. Place the `.ts` files into the `data/` directory.

### 3. Usage
For experimentation, use the Notebook. For production pipelines, refer to `src/timeseries_pipeline.py`.

> **Note:** The notebook contains `!pip` commands optimized for cloud environments.

Open `notebooks/01_Timeseries_Classification_Walkthrough.ipynb` **in Google Colab** and run the cells.

#### Instruction for using a different dataset:
First, change the **configuration variable**.
```python
 # Change this to the name of the dataset you wish to use 
 # "GunPoint", "FaultDetectionA", etc.
dataset_name = "MyFordA" 
```
To provide students with a hands-on experience, they are instructed to upload their custom dataset themeselves. 

However, if the dataset already exists in the [Time Series Machine Learning Website](https://www.timeseriesclassification.com/), user can remove **extract path** designation to directly import dataset from AEON.
```python
# "extract_path=path" has been removed
x_train, y_train = load_classification(dataset_name, split="train") 
x_test, y_test = load_classification(dataset_name, split="test")
```

## Credits & License
*   **Authors:** Dr. Richard Golden, BonSeung Ku
*   **Reference:** Based on the [Keras Time Series Classification from Scratch](https://keras.io/examples/timeseries/timeseries_classification_from_scratch/) example by [hfawaz](https://github.com/hfawaz/).
*   This project is licensed under the **Apache License 2.0**.
