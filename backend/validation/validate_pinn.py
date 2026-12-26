import torch
from backend.models.temperature_network import TemperatureNetwork
from backend.physics.heat_equation import calculate_heat_residual

torch.manual_seed(123)
alpha = 0.1

# Load the trained PINN
model = TemperatureNetwork()
model.load_state_dict(
    torch.load(
        "outputs/pinn_temperature_model.pth",
        map_location="cpu",
        weights_only=True
    )
)
model.eval()

# Generate unseen test coordinates (x, y, t)
test_points = torch.rand(1000, 3)

x = test_points[:, 0:1]
y = test_points[:, 1:2]
t = test_points[:, 2:3]

# Analytical solution
actual = (
    torch.exp(-2 * torch.pi**2 * alpha * t)
    * torch.sin(torch.pi * x)
    * torch.sin(torch.pi * y)
)

# Predict temperatures
with torch.no_grad():
    predicted = model(test_points)

    error = predicted - actual
    mse = torch.mean(error**2)
    rmse = torch.sqrt(mse)
    mae = torch.mean(torch.abs(error))
    max_error = torch.max(torch.abs(error))

# PDE residual needs automatic differentiation
residual = calculate_heat_residual(model, test_points, alpha)
pde_mse = torch.mean(residual**2)

print("Independent test points:", len(test_points))
print(f"MSE: {mse.item():.6f}")
print(f"RMSE: {rmse.item():.6f}")
print(f"MAE: {mae.item():.6f}")
print(f"Maximum absolute error: {max_error.item():.6f}")
print(f"Test PDE loss: {pde_mse.item():.6f}")