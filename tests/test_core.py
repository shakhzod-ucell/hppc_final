
import torch

from src.model import build_model


def test_model_output_shape():
    model = build_model()

    images = torch.randn(
        4,
        3,
        32,
        32
    )

    output = model(images)

    assert output.shape == (4, 10)

    assert torch.isfinite(
        output
    ).all()
