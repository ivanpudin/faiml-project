import torch
import torch.nn.functional as F
from torch import nn


class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # 5x5 filters
        self.conv1 = nn.Conv2d(3, 32, 5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, 5, padding=2)
        self.conv3 = nn.Conv2d(64, 128, 5, padding=2)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)

        self.fc1 = nn.Linear(128 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, 43)

    def forward(self, input):
        output = self.pool(F.relu(self.conv1(input)))
        output = self.pool(F.relu(self.conv2(output)))
        output = self.pool(F.relu(self.conv3(output)))
        output = torch.flatten(output, 1)  # flatten all dimensions except batch
        output = F.relu(self.fc1(output))
        output = self.dropout(output)
        output = self.fc2(output)
        return output
