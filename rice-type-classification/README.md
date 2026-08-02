<div align="center">

# Rice Type Classification

[![Python](https://img.shields.io/badge/Python->=3.8-3c873a?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2?style=flat-square&logo=mlflow&logoColor=white)](https://mlflow.org)

⭐ If you find this project useful, please star it on GitHub!

[Overview](#overview) • [Features](#features) • [Getting started](#getting-started) • [Usage](#usage) • [Results](#results)

</div>

## Overview

This project implements a PyTorch-based Deep Learning model to classify rice types (Cammeo vs. Osmancik) based on morphological features. It leverages a feed-forward neural network to analyze 10 specific characteristics—such as Area, Perimeter, and MajorAxisLength—to determine the rice variety. 

The dataset is sourced from Kaggle, containing over 18,000 samples, and the project is fully instrumented with MLflow for tracking experiments, managing model versions, and promoting the best models to production.

> [!NOTE]
> The original exploratory data analysis and initial modeling are available in the `notebook/rice_type_classifier.ipynb` file.

## Features

- **Deep Learning Model**: A robust Feed Forward Neural Network built with PyTorch, utilizing a hidden layer with 10 neurons, ReLU activation, and a Sigmoid output layer for accurate binary classification.
- **Automated Data Pipeline**: Seamlessly downloads data from Kaggle (if not present), cleans it, and robustly splits it into training, validation, and test sets.
- **Experiment Tracking**: Deep integration with MLflow tracks hyperparameters (epochs, learning rate), loss metrics, and accuracy across runs.
- **Model Registry**: Automated model checkpointing saves the best-performing model based on validation accuracy and registers it in MLflow.
- **Production Management**: Includes a dedicated script (`manage_models.py`) to automate the promotion of the latest top-performing model to the "Production" stage in the MLflow registry.

## Getting started

### Prerequisites

- **Python 3.8+**
- **Kaggle API Credentials**: To download the dataset automatically, ensure you have your `kaggle.json` credentials configured appropriately in your environment (e.g., `~/.kaggle/kaggle.json`).

> [!TIP]
> If you already have the dataset, you can place it manually at `./dataset/riceClassification.csv` to bypass the automated download step.

### Installation

1. Clone the repository and navigate to the project directory.
2. It's recommended to create and activate a virtual environment.
3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Training and Evaluation

Run the main pipeline to load the data, initialize the PyTorch model, train it, and evaluate its performance on the test set.

```bash
python main.py
```

### Experiment Tracking with MLflow

To visualize the training run metrics, compare different experiments, and view registered models, start the MLflow UI:

```bash
mlflow ui
```

Then navigate to `http://127.0.0.1:5000` in your web browser.

### Promoting Models to Production

You can automatically promote the latest version of your trained model to the Production stage within the MLflow registry using the included management script:

```bash
python src/manage_models.py --model RiceTypeClassifier
```

## Results

The model achieves exceptional accuracy on the test set (~98.8%), demonstrating that simple morphological features, combined with a lightweight neural network architecture, are highly effective and efficient in distinguishing between the two classes of rice.
