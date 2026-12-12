import torch.nn as nn


class MigrationEnergyNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, use_relu=True):
        super(MigrationEnergyNN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
        self.use_relu = use_relu

    def forward(self, x):
        x = self.fc1(x)
        if self.use_relu and self.fc1.out_features > 1:
            x = self.relu(x)
        x = self.fc2(x)
        return x

# class MigrationEnergyNN(nn.Module):
#     def __init__(self, input_size, hidden_size, output_size):
#         super(MigrationEnergyNN, self).__init__()
#         self.fc1 = nn.Linear(input_size, hidden_size)
#         self.fc2 = nn.Linear(hidden_size, hidden_size)
#         self.fc3 = nn.Linear(hidden_size, output_size)
#         self.relu = nn.ReLU()
#
#     def forward(self, x):
#         x = self.relu(self.fc1(x))
#         x = self.fc2(x)
#         x = self.fc3(x)
#         return x
