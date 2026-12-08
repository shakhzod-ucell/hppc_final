
import argparse
import csv
import platform
from pathlib import Path

import torch
from torch import nn, optim

from src.data import build_loaders
from src.model import build_model
from src.train_utils import evaluate, set_seed, train_one_epoch


def choose_device(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    return torch.device(requested)


def save_result(path, row):
    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_exists = path.exists()

    with path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=row.keys(),
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    parser.add_argument(
        "--train-limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--test-limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--output",
        default="results/serial_baseline.csv",
    )

    args = parser.parse_args()

    set_seed(args.seed)

    device = choose_device(
        args.device
    )

    print("Device:", device)

    train_loader, test_loader = build_loaders(
        batch_size=args.batch_size,
        seed=args.seed,
        train_limit=args.train_limit,
        test_limit=args.test_limit,
    )

    model = build_model().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
    )

    total_time = 0.0
    total_samples = 0
    final_loss = None

    for epoch in range(
        1,
        args.epochs + 1,
    ):
        final_loss, elapsed, samples = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
        )

        total_time += elapsed
        total_samples += samples

        print(
            f"Epoch {epoch}: "
            f"loss={final_loss:.4f}, "
            f"time={elapsed:.3f}s"
        )

    accuracy = evaluate(
        model,
        test_loader,
        device,
    )

    throughput = (
        total_samples / total_time
    )

    row = {
        "implementation": "serial",
        "dataset": "CIFAR10",
        "model": "CifarCNN",
        "platform": platform.platform(),
        "device": device.type,
        "workers": 1,
        "epochs": args.epochs,
        "global_batch_size": args.batch_size,
        "local_batch_size": args.batch_size,
        "train_samples_per_epoch": len(train_loader.dataset),
        "elapsed_sec": round(total_time, 6),
        "samples_per_sec": round(throughput, 3),
        "final_train_loss": round(
            float(final_loss),
            6,
        ),
        "test_accuracy": round(
            float(accuracy),
            6,
        ),
        "seed": args.seed,
    }

    save_result(
        args.output,
        row,
    )

    print("\nFINAL RESULT")

    for key, value in row.items():
        print(
            f"{key}: {value}"
        )


if __name__ == "__main__":
    main()
