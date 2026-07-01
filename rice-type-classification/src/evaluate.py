import torch
from sklearn.metrics import classification_report
from rich.console import Console

console = Console()
device = "cuda" if torch.cuda.is_available() else "cpu"

def evaluate_model(model, test_dataloader, test_dataset, data_df):
    criterion = torch.nn.BCELoss()
    model.eval()
    
    with torch.no_grad():
        total_loss_test = 0
        total_accuracy_test = 0
    
        for data in test_dataloader:
            inputs, labels = data
            prediction = model(inputs).squeeze(1)
            batch_loss = criterion(prediction, labels)
            total_loss_test += batch_loss.item()
            accuracy = ((prediction).round() == labels).sum().item()
            total_accuracy_test += accuracy
            
    console.print(f"[green]Accuracy:[/green] {round(total_accuracy_test / len(test_dataset) * 100, 4):.4f}")
    
    y_true = []
    y_pred = []
    
    with torch.no_grad():
        for inputs, labels in test_dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            predictions = (outputs > 0.5).float().squeeze(1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predictions.cpu().numpy())
    
    print(classification_report(y_true, y_pred))
