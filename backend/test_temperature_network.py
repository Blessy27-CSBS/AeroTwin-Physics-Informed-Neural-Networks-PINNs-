
import torch

from backend.models.temperature_network import TemperatureNetwork

# Create the neural network
model = TemperatureNetwork()

# Create sample input: x, y, t
input_data = torch.tensor([[0.2, 0.3, 1.0]])

# Predict temperature
predicted_temperature = model(input_data)

# Display results
print("Predicted Temperature:", predicted_temperature)
print("Output Shape:", predicted_temperature.shape)
