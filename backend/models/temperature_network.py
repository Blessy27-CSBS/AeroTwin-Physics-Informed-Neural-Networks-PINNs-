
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

        temperature = self.network(inputs)

        return temperature
