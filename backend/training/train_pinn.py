
import torch
import torch.nn as nn
import torch.optim as optim

from backend.models.temperature_network import TemperatureNetwork
from backend.physics.heat_equation import calculate_heat_residual


# Reproducible experiments
torch.manual_seed(42)

# Thermal diffusivity
alpha = 0.1

# Number of training points
N_data = 500
N_collocation = 1000
N_boundary = 256
N_initial = 256


# Analytical temperature solution
def exact_temperature(points):

    x = points[:, 0:1]
    y = points[:, 1:2]
    t = points[:, 2:3]

    return (
        torch.exp(-2 * (torch.pi ** 2) * alpha * t)
        * torch.sin(torch.pi * x)
        * torch.sin(torch.pi * y)
    )


# Generate labelled training data
data_points = torch.rand(N_data, 3)
actual_temperature = exact_temperature(data_points)


# Generate collocation points
collocation_points = torch.rand(N_collocation, 3)


# Generate boundary points
boundary_x = torch.rand(N_boundary, 1)
boundary_y = torch.rand(N_boundary, 1)
boundary_t = torch.rand(N_boundary, 1)

boundary_points = torch.cat([
    torch.cat([
        torch.zeros_like(boundary_x), boundary_y, boundary_t
    ], dim=1),

    torch.cat([
        torch.ones_like(boundary_x), boundary_y, boundary_t
    ], dim=1),

    torch.cat([
        boundary_x, torch.zeros_like(boundary_y), boundary_t
    ], dim=1),

    torch.cat([
        boundary_x, torch.ones_like(boundary_y), boundary_t
    ], dim=1)
], dim=0)

boundary_temperature = torch.zeros(
    boundary_points.shape[0], 1
)


# Generate initial condition points
initial_x = torch.rand(N_initial, 1)
initial_y = torch.rand(N_initial, 1)
initial_t = torch.zeros(N_initial, 1)

initial_points = torch.cat(
    (initial_x, initial_y, initial_t), dim=1
)

initial_temperature = exact_temperature(initial_points)


# Create PINN model
model = TemperatureNetwork()

# Loss function
mse = nn.MSELoss()

# Optimizer
optimizer = optim.Adam(model.parameters(), lr=0.001)


# Training
epochs = 500

for epoch in range(epochs):

    # Data loss
    predicted_data = model(data_points)

    loss_data = mse(
        predicted_data,
        actual_temperature
    )

    # Physics loss
    residual = calculate_heat_residual(
        model,
        collocation_points,
        alpha
    )

    loss_pde = torch.mean(residual ** 2)

    # Boundary loss
    predicted_boundary = model(boundary_points)

    loss_boundary = mse(
        predicted_boundary,
        boundary_temperature
    )

    # Initial condition loss
    predicted_initial = model(initial_points)

    loss_initial = mse(
        predicted_initial,
        initial_temperature
    )

    boundary_weight = 5.0

    total_loss = (
        loss_data
        + loss_pde
        + boundary_weight * loss_boundary
        + loss_initial
    )

    # Backpropagation
    optimizer.zero_grad()

    total_loss.backward()

    optimizer.step()

    if (epoch + 1) % 50 == 0:

        print(
            f"Epoch [{epoch + 1}/{epochs}] | "
            f"Total: {total_loss.item():.6f} | "
            f"Data: {loss_data.item():.6f} | "
            f"PDE: {loss_pde.item():.6f} | "
            f"Boundary: {loss_boundary.item():.6f} | "
            f"Initial: {loss_initial.item():.6f}"
        )


# Test the trained PINN
test_input = torch.tensor([[0.2, 0.3, 0.1]])

model.eval()

with torch.no_grad():
    prediction = model(test_input)
    actual = exact_temperature(test_input)

print("\nPINN Prediction:", prediction.item())
print("Analytical Temperature:", actual.item())
print("Absolute Error:", abs(prediction.item() - actual.item()))


# Save trained PINN
torch.save(
    model.state_dict(),
    "outputs/pinn_temperature_model.pth"
)

print("\nPINN training completed and model saved!")
