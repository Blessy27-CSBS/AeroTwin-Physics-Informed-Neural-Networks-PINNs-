import torch
import torch.nn as nn


class TemperatureNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(3, 32),
            nn.Tanh(),

            nn.Linear(32, 32),
            nn.Tanh(),

            nn.Linear(32, 1)
        )

    def forward(self, inputs):
        x = inputs[:, 0:1]
        y = inputs[:, 1:2]

        raw_output = self.network(inputs)

        boundary_factor = 16 * x * (1 - x) * y * (1 - y)

        return boundary_factor * raw_output