
import torch
import torch.nn as nn
import torch.optim as optim

from backend.models.temperature_network import TemperatureNetwork


# 1. Generate training data
torch.manual_seed(42)

number_of_samples = 1000

x = torch.rand(number_of_samples, 1)
y = torch.rand(number_of_samples, 1)
t = torch.rand(number_of_samples, 1)

# Combine x, y and t into input features
inputs = torch.cat((x, y, t), dim=1)


# 2. Generate mathematically consistent temperature values
alpha = 0.1

actual_temperature = (
    torch.exp(-2 * (torch.pi ** 2) * alpha * t)
    * torch.sin(torch.pi * x)
    * torch.sin(torch.pi * y)
)


# 3. Create the neural network
model = TemperatureNetwork()


# 4. Define loss function
loss_function = nn.MSELoss()


# 5. Define optimizer
optimizer = optim.Adam(model.parameters(), lr=0.001)


# 6. Train the model
epochs = 500

for epoch in range(epochs):

    # Forward propagation
    predicted_temperature = model(inputs)

    # Calculate prediction error
    loss = loss_function(predicted_temperature, actual_temperature)

    # Clear previous gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update weights
    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Loss: {loss.item():.6f}"
        )


# 7. Test a prediction
test_input = torch.tensor([[0.2, 0.3, 0.1]])

model.eval()

with torch.no_grad():
    prediction = model(test_input)

print("\nTest Input:", test_input)
print("Predicted Temperature:", prediction.item())

# Save the trained model
torch.save(
    model.state_dict(),
    "outputs/temperature_model.pth"
)

print("\nTrained model saved successfully!")
