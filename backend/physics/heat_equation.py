
import torch


def calculate_heat_residual(model, points, alpha):

    # Enable differentiation with respect to x, y and t
    points = points.clone().detach().requires_grad_(True)

    # Predict temperature
    temperature = model(points)

    # Calculate first derivatives
    first_derivatives = torch.autograd.grad(
        temperature,
        points,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True
    )[0]

    dT_dx = first_derivatives[:, 0:1]
    dT_dy = first_derivatives[:, 1:2]
    dT_dt = first_derivatives[:, 2:3]

    # Calculate second derivatives
    second_x = torch.autograd.grad(
        dT_dx,
        points,
        grad_outputs=torch.ones_like(dT_dx),
        create_graph=True
    )[0]

    second_y = torch.autograd.grad(
        dT_dy,
        points,
        grad_outputs=torch.ones_like(dT_dy),
        create_graph=True
    )[0]

    d2T_dx2 = second_x[:, 0:1]
    d2T_dy2 = second_y[:, 1:2]

    # Calculate heat equation residual
    residual = dT_dt - alpha * (d2T_dx2 + d2T_dy2)

    return residual
