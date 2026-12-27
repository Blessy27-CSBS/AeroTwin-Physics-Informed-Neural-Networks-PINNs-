import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Read training loss history
output_dir = Path("outputs")

df = pd.read_csv(
    output_dir / "training_loss_history.csv"
)

# Create the plot
plt.figure(figsize=(10, 6))

plt.plot(
    df["epoch"],
    df["total_loss"],
    label="Total Loss"
)

plt.plot(
    df["epoch"],
    df["data_loss"],
    label="Data Loss"
)

plt.plot(
    df["epoch"],
    df["pde_loss"],
    label="PDE Loss"
)

plt.plot(
    df["epoch"],
    df["initial_loss"],
    label="Initial Loss"
)

# Graph settings
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("AeroTwin - PINN Training Loss")
plt.yscale("log")
plt.legend()
plt.grid(True)

# Save the graph
plt.tight_layout()

plt.savefig(
    output_dir / "training_loss_curve.png",
    dpi=300
)

plt.show()

print("Training loss curve saved successfully!")