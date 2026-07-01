import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

class RiceDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.tensor(X.copy(), dtype=torch.float32).to(device)
        self.Y = torch.tensor(Y.copy(), dtype=torch.float32).to(device)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

def get_data(filepath="./dataset/riceClassification.csv"):
    data_df = pd.read_csv(filepath)
    data_df.dropna(inplace=True) 
    data_df.drop_duplicates(inplace=True) 
    data_df.drop(['id'], axis=1, inplace=True) 
    
    X = np.array(data_df.iloc[:, :-1])
    y = np.array(data_df.iloc[:, -1])
    
    # Use same split logic as notebook (with fix for bug that overwrote X_test)
    X_train, X_test_temp, y_train, y_test_temp = train_test_split(X, y, test_size=0.3)
    X_test, X_val, y_test, y_val = train_test_split(X_test_temp, y_test_temp, test_size=0.5)
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    return X_train, X_val, X_test, y_train, y_val, y_test, X.shape[1]

def get_dataloaders(X_train, X_val, X_test, y_train, y_val, y_test):
    train_dataset = RiceDataset(X_train, y_train)
    val_dataset = RiceDataset(X_val, y_val)
    test_dataset = RiceDataset(X_test, y_test)
    
    kwargs = {'pin_memory': True} if torch.cuda.is_available() else {}
    train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=False, **kwargs)
    val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=True, **kwargs)
    test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=True, **kwargs)
    
    return train_dataloader, val_dataloader, test_dataloader, train_dataset, val_dataset, test_dataset
