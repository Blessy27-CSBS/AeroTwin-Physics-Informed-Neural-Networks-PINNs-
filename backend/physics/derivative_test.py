
import torch

# Create input coordinates
inputs = torch.tensor(
    [[0.2, 0.3, 0.1]],
    requires_grad=True
)

# Extract x, y and t
x = inputs[:, 0:1]
y = inputs[:, 1:2]
t = inputs[:, 2:3]

# Define a mathematical temperature function
temperature = x**2 + y**2 + 3*t

# Calculate first derivatives
first_derivatives = torch.autograd.grad(
    temperature,
    inputs,
    grad_outputs=torch.ones_like(temperature),
    create_graph=True
)[0]

# Extract first derivatives
dT_dx = first_derivatives[:, 0:1]
dT_dy = first_derivatives[:, 1:2]
dT_dt = first_derivatives[:, 2:3]

# Calculate second derivatives
second_x = torch.autograd.grad(
    dT_dx,
    inputs,
    grad_outputs=torch.ones_like(dT_dx),
    create_graph=True
)[0]

second_y = torch.autograd.grad(
    dT_dy,
    inputs,
    grad_outputs=torch.ones_like(dT_dy),
    create_graph=True
)[0]

# Extract second spatial derivatives
d2T_dx2 = second_x[:, 0:1]
d2T_dy2 = second_y[:, 1:2]

# Calculate heat equation residual
alpha = 0.1

residual = dT_dt - alpha * (d2T_dx2 + d2T_dy2)

# Display results
print("Temperature:", temperature.item())

print("\nFirst derivatives:")
print("dT/dx:", dT_dx.item())
print("dT/dy:", dT_dy.item())
print("dT/dt:", dT_dt.item())

print("\nSecond derivatives:")
print("d2T/dx2:", d2T_dx2.item())
print("d2T/dy2:", d2T_dy2.item())

print("\nHeat Equation Residual:", residual.item())
