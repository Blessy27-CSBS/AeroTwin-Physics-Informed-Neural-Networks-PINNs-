import torch
from backend.models.temperature_network import TemperatureNetwork

model = TemperatureNetwork()
model.load_state_dict(
    torch.load(
        "outputs/pinn_temperature_model.pth",
        map_location="cpu",
        weights_only=True
    )
)
model.eval()

s = torch.linspace(0, 1, 100)
zero = torch.zeros_like(s)
one = torch.ones_like(s)

with torch.no_grad():
    for time in [0.0, 0.1, 0.25, 0.5, 1.0]:
        t = torch.full_like(s, time)

        edges = {
            "Bottom": (s, zero),
            "Top": (s, one),
            "Left": (zero, s),
            "Right": (one, s),
        }

        print(f"\nt = {time}")
        for name, (x, y) in edges.items():
            points = torch.stack([x, y, t], dim=1)
            # Expected temperature is zero on every edge.
            error = model(points).abs()
            print(
                f"{name}: mean={error.mean().item():.6f}, "
                f"max={error.max().item():.6f}"
            )