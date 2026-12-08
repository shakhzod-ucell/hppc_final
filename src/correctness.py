
import copy

import torch
from torch import nn

from src.model import build_model
from src.train_utils import set_seed


def gradient_vector(model, images, labels):
    model.zero_grad(set_to_none=True)

    criterion = nn.CrossEntropyLoss()

    outputs = model(images)
    loss = criterion(outputs, labels)

    loss.backward()

    gradients = [
        parameter.grad.detach().flatten()
        for parameter in model.parameters()
    ]

    return torch.cat(gradients)


def compare_serial_to_two_worker_average(seed=42):
    set_seed(seed)

    base_model = build_model()

    initial_state = copy.deepcopy(
        base_model.state_dict()
    )

    images = torch.randn(
        8,
        3,
        32,
        32
    )

    labels = torch.tensor([
        0, 1, 2, 3,
        4, 5, 6, 7
    ])

    # Serial reference
    serial_model = build_model()

    serial_model.load_state_dict(
        initial_state
    )

    serial_gradient = gradient_vector(
        serial_model,
        images,
        labels
    )

    # Simulated two workers
    worker_gradients = []

    for images_part, labels_part in zip(
        images.chunk(2),
        labels.chunk(2)
    ):
        worker_model = build_model()

        worker_model.load_state_dict(
            initial_state
        )

        worker_gradient = gradient_vector(
            worker_model,
            images_part,
            labels_part
        )

        worker_gradients.append(
            worker_gradient
        )

    averaged_gradient = torch.stack(
        worker_gradients
    ).mean(dim=0)

    max_difference = (
        serial_gradient - averaged_gradient
    ).abs().max().item()

    correct = torch.allclose(
        serial_gradient,
        averaged_gradient,
        rtol=1e-5,
        atol=1e-6
    )

    return correct, max_difference


if __name__ == "__main__":
    correct, difference = (
        compare_serial_to_two_worker_average()
    )

    print("correct =", correct)
    print(
        "max_abs_diff =",
        f"{difference:.3e}"
    )

    if not correct:
        raise SystemExit(1)
