import torch
import pandas as pd
from src.data import get_data, get_dataloaders
from src.model import RiceClassifierModel
from src.train import train_model
from src.evaluate import evaluate_model
import platform
import opendatasets as od
import os
import warnings
import logging

# Suppress warnings and logs for clean output
warnings.filterwarnings("ignore")
logging.getLogger("mlflow").setLevel(logging.ERROR)

import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")

def main():
    print(f"System: {platform.platform()}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    # Only download if dataset doesn't exist
    if not os.path.exists("./dataset/riceClassification.csv"):
        print("Downloading dataset...")
        od.download("https://www.kaggle.com/datasets/mssmartypants/rice-type-classification")
    
    print("Loading and preprocessing data...")
    X_train, X_val, X_test, y_train, y_val, y_test, input_features = get_data("./dataset/riceClassification.csv")
    train_dl, val_dl, test_dl, train_ds, val_ds, test_ds = get_dataloaders(X_train, X_val, X_test, y_train, y_val, y_test)
    
    print("\nInitializing model...")
    HIDDEN_NEURONS = 10
    model = RiceClassifierModel(input_features, HIDDEN_NEURONS).to(device)
    
    print("\nTraining model...")
    train_model(model, train_dl, val_dl, train_ds, val_ds, epochs=15, lr=1e-3, hidden_neurons=HIDDEN_NEURONS)
    
    print("\nEvaluating model...")
    data_df = pd.read_csv("./dataset/riceClassification.csv") 
    evaluate_model(model, test_dl, test_ds, data_df)

if __name__ == "__main__":
    main()
