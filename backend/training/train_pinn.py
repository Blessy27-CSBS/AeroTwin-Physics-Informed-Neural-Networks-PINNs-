import torch
import torch.nn as nn
import torch.optim as optim
import csv
from pathlib import Path
from backend.models.temperature_network import TemperatureNetwork
from backend.physics.heat_equation import calculate_heat_residual
from backend.config import (
    ALPHA,
    N_DATA,
    N_COLLOCATION,
    N_BOUNDARY,
    N_INITIAL,
    EPOCHS,
    LEARNING_RATE,
    RANDOM_SEED,
    MODEL_PATH,
)


# Reproducible experiments
torch.manual_seed(RANDOM_SEED)

# Thermal diffusivity
alpha = ALPHA

# Number of training points
N_data = N_DATA
N_collocation = N_COLLOCATION
N_boundary = N_BOUNDARY
N_initial = N_INITIAL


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
optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# Training
epochs = EPOCHS

loss_history = []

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

    # Total loss
    total_loss = (
        loss_data
        + loss_pde
        + loss_initial
    )

    # Backpropagation
    optimizer.zero_grad()

    total_loss.backward()

    optimizer.step()
    # Store losses for this epoch
    loss_history.append({
        "epoch": epoch + 1,
        "total_loss": total_loss.item(),
        "data_loss": loss_data.item(),
        "pde_loss": loss_pde.item(),
        "boundary_loss": loss_boundary.item(),
        "initial_loss": loss_initial.item()
    })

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
print(
    "Absolute Error:",
    abs(prediction.item() - actual.item())
)

# Save training loss history
output_dir = Path("outputs")
output_dir.mkdir(parents=True, exist_ok=True)

loss_file = output_dir / "training_loss_history.csv"

with open(loss_file, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=loss_history[0].keys()
    )
    writer.writeheader()
    writer.writerows(loss_history)

print("\nLoss history saved to:", loss_file)

# Save trained PINN
torch.save(
    model.state_dict(),
    MODEL_PATH
)

print("\nPINN training completed and model saved!")