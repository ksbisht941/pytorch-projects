import torch
import torch.nn as nn
from torch.optim import Adam
import mlflow
import mlflow.pytorch
from rich.console import Console
import warnings

warnings.filterwarnings("ignore", module="mlflow")

console = Console()
device = "cuda" if torch.cuda.is_available() else "cpu"

def train_model(model, train_dataloader, val_dataloader, train_dataset, val_dataset, epochs=15, lr=1e-3, hidden_neurons=10):
    criterion = nn.BCELoss()
    optimizer = Adam(model.parameters(), lr=lr)
    
    mlflow.set_experiment("Rice-Type-Classification")
    mlflow.start_run()
    mlflow.log_param("epochs", epochs)
    mlflow.log_param("learning_rate", lr)
    mlflow.log_param("hidden_neurons", hidden_neurons)
    mlflow.log_param("batch_size", 32)
    
    best_val_acc = 0.0
    
    for epoch in range(epochs):
        total_loss_train = 0
        total_loss_val = 0
        total_accuracy_train = 0
        total_accuracy_val = 0
    
        model.train()
        for data in train_dataloader:
            inputs, labels = data
            optimizer.zero_grad()
            prediction = model(inputs).squeeze(1)
            batch_loss = criterion(prediction, labels)
            total_loss_train += batch_loss.item()
            accuracy = ((prediction).round() == labels).sum().item()
            total_accuracy_train += accuracy
            batch_loss.backward()
            optimizer.step()
    
        model.eval()
        with torch.no_grad():
            for data in val_dataloader:
                inputs, labels = data
                prediction = model(inputs).squeeze(1)
                batch_loss = criterion(prediction, labels)
                total_loss_val += batch_loss.item()
                accuracy = ((prediction).round() == labels).sum().item()
                total_accuracy_val += accuracy
    
        train_loss = total_loss_train / len(train_dataloader)
        val_loss = total_loss_val / len(val_dataloader)
        train_accuracy = round(total_accuracy_train / len(train_dataset) * 100, 4)
        val_accuracy = round(total_accuracy_val / len(val_dataset) * 100, 4)
    
        mlflow.log_metrics({
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy
        }, step=epoch)
    
        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_accuracy": val_accuracy,
                "val_loss": val_loss,
            }, "best_model.pth")
            mlflow.pytorch.log_model(
                model, 
                name="best_model", 
                input_example=inputs.cpu().numpy(),
                registered_model_name="RiceTypeClassifier"
            )
    
        console.print(
            f"[bold cyan]Epoch:[/bold cyan] {epoch+1}/{epochs} | "
            f"[green]Train Loss:[/green] {train_loss:.4f} | "
            f"[green]Train Acc:[/green] {train_accuracy:.2f}% | "
            f"[yellow]Val Loss:[/yellow] {val_loss:.4f} | "
            f"[yellow]Val Acc:[/yellow] {val_accuracy:.2f}%"
        )
    
    print(f"\nBest Validation Accuracy: {best_val_acc:.2f}%")
    mlflow.end_run()
