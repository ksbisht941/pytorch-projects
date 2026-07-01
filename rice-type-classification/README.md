# Rice Type Classification

This project implements a PyTorch-based Deep Learning model to classify rice types based on various features. The dataset is sourced from Kaggle and contains 18,185 samples with 10 morphological features (e.g., Area, Perimeter, MajorAxisLength).

## Project Structure

```
rice-type-classification/
├── main.py                 # Main entrypoint to run the training and evaluation
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── notebook/               # Original Jupyter notebook
│   └── rice_type_classifier.ipynb
└── src/
    ├── data.py             # Data loading, preprocessing, and PyTorch Datasets
    ├── model.py            # PyTorch Neural Network architecture
    ├── train.py            # Training loop with MLFlow integration
    └── evaluate.py         # Model evaluation and classification metrics
```

## Features
- **Data Preprocessing**: Uses `scikit-learn` to scale data (`StandardScaler`) and split it robustly into Train, Validation, and Test sets.
- **Deep Learning Model**: A Feed Forward Neural Network built with PyTorch, comprising a hidden layer with 10 neurons, ReLU activation, and a Sigmoid output layer for binary classification.
- **Experiment Tracking**: Integrated with `mlflow` to track hyperparameters (epochs, learning rate), loss metrics, and accuracy over time.
- **Metrics**: Detailed evaluation reporting using `scikit-learn`'s `classification_report`.
- **Model Checkpointing**: The best model based on validation accuracy is automatically saved.

## Getting Started

### 1. Install Dependencies

It's recommended to use a virtual environment. Install the required packages via `pip`:

```bash
pip install -r requirements.txt
```

### 2. Kaggle Setup (Optional but recommended)

To download the dataset automatically, ensure you have your `kaggle.json` credentials configured appropriately in your environment for `opendatasets`. If the dataset already exists locally under `dataset/riceClassification.csv`, the script will skip downloading.

### 3. Run the Project

Run the main pipeline which will load the data, initialize the PyTorch model, train it for 15 epochs, and evaluate it on the test set:

```bash
python main.py
```

## Results

The model achieves exceptional accuracy on the test set (~98.8%), demonstrating that simple morphological features are highly effective in distinguishing between the two classes of rice in this dataset.

## Experiment Tracking

To view the training run metrics visually:
```bash
mlflow ui
```
Then navigate to `http://127.0.0.1:5000` in your web browser.
