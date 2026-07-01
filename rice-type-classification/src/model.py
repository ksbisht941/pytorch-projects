import torch.nn as nn

class RiceClassifierModel(nn.Module):
    def __init__(self, input_features, hidden_neurons=10):
        super(RiceClassifierModel, self).__init__()
        self.input_layer = nn.Linear(input_features, hidden_neurons)
        self.relu = nn.ReLU()
        self.linear = nn.Linear(hidden_neurons, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.input_layer(x)
        x = self.relu(x)
        x = self.linear(x)
        x = self.sigmoid(x)
        return x
