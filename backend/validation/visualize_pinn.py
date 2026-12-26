import torch
import matplotlib.pyplot as plt

from backend.models.temperature_network import TemperatureNetwork

alpha = 0.1
time = 0.1
resolution = 100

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

# Create a 2D grid over the unit square
axis = torch.linspace(0, 1, resolution)
X, Y = torch.meshgrid(axis, axis, indexing="xy")

# Create one (x, y, t) input for each grid point
T = torch.full_like(X, time)
points = torch.stack(
    [X.flatten(), Y.flatten(), T.flatten()],
    dim=1
)

# Predict temperatures
with torch.no_grad():
    predicted = model(points).reshape(resolution, resolution)

# Calculate the analytical solution
actual = (
    torch.exp(-2 * torch.pi**2 * alpha * T)
    * torch.sin(torch.pi * X)
    * torch.sin(torch.pi * Y)
)

# Calculate absolute error
error = torch.abs(predicted - actual)

# Use the same temperature scale for both plots
vmin = min(actual.min().item(), predicted.min().item())
vmax = max(actual.max().item(), predicted.max().item())

def save_heatmap(values, label, filename, low=None, high=None):
    plt.figure(figsize=(6, 5))
    plt.imshow(
        values.numpy(),
        extent=[0, 1, 0, 1],
        origin="lower",
        vmin=low,
        vmax=high
    )
    plt.colorbar(label=label)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"{label} at t = {time}")
    plt.tight_layout()
    plt.savefig(f"outputs/{filename}", dpi=150)
    plt.close()

save_heatmap(actual, "Analytical temperature",
             "analytical_heatmap.png", vmin, vmax)

save_heatmap(predicted, "PINN temperature",
             "pinn_heatmap.png", vmin, vmax)

save_heatmap(error, "Absolute error",
             "error_heatmap.png", 0)

# Compare absolute errors along each boundary
edges = {
    "Bottom (y=0)": error[0, :],
    "Top (y=1)": error[-1, :],
    "Left (x=0)": error[:, 0],
    "Right (x=1)": error[:, -1],
}

for name, edge_error in edges.items():
    print(
        f"{name} | "
        f"Mean error: {edge_error.mean().item():.6f} | "
        f"Max error: {edge_error.max().item():.6f}"
    )

print(f"Grid maximum absolute error: {error.max().item():.6f}")
print("Three heatmaps saved in outputs/")