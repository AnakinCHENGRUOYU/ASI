import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
import csv

from bayesian_layers import BayesianMLP


class DeterministicMLP(nn.Module):

    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.0):
        super().__init__()

        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

        self.output_dim = output_dim

    def forward(self, x):
        return self.model(x)


def prepare_data(batch):

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize((0.1307,), (0.3081,))
    ])

    train = torchvision.datasets.MNIST(
        "./data", train=True, download=True, transform=transform)

    test = torchvision.datasets.MNIST(
        "./data", train=False, download=True, transform=transform)

    train_loader = torch.utils.data.DataLoader(
        train, batch_size=batch, shuffle=True)

    test_loader = torch.utils.data.DataLoader(
        test, batch_size=batch)

    return train_loader, test_loader


def train_epoch(model, loader, optimizer, device):

    model.train()

    for x, y in loader:

        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        output = model(x)

        if isinstance(output, tuple):

            logits, kl = output
            # 🚨 终极修复：KL 除以整个数据集的大小，而不是 batch 数量！
            loss = F.cross_entropy(logits, y) + kl / len(loader.dataset)

        else:

            logits = output
            loss = F.cross_entropy(logits, y)

        loss.backward()

        optimizer.step()


def evaluate(model, loader, device):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for x, y in loader:

            x = x.to(device)
            y = y.to(device)

            out = model(x)

            if isinstance(out, tuple):
                logits, _ = out
            else:
                logits = out

            pred = logits.argmax(1)

            correct += (pred == y).sum().item()
            total += y.size(0)

    return 100 * correct / total


def evaluate_bbb(model, loader, device, samples=10):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for x, y in loader:

            x = x.to(device)
            y = y.to(device)

            probs = torch.zeros(x.size(0), model.output_dim).to(device)

            for _ in range(samples):
                logits, _ = model(x)
                probs += F.softmax(logits, dim=1)

            probs /= samples
            pred = probs.argmax(1)

            correct += (pred == y).sum().item()
            total += y.size(0)

    return 100 * correct / total


def evaluate_mc_dropout(model, loader, device, samples=10):

    model.train() 

    correct = 0
    total = 0

    with torch.no_grad():

        for x, y in loader:

            x = x.to(device)
            y = y.to(device)

            probs = torch.zeros(x.size(0), model.output_dim).to(device)

            for _ in range(samples):

                logits = model(x)
                probs += F.softmax(logits, dim=1)

            probs /= samples

            pred = probs.argmax(1)

            correct += (pred == y).sum().item()
            total += y.size(0)

    return 100 * correct / total


def save_results(errors, epochs):

    os.makedirs("results", exist_ok=True)

    with open("results/errors.csv", "w", newline="") as f:

        writer = csv.writer(f)

        header = ["epoch"] + list(errors.keys())
        writer.writerow(header)

        for i in range(epochs):

            row = [i + 1]

            for model in errors:
                row.append(errors[model][i])

            writer.writerow(row)

    with open("results/summary.txt", "w") as f:

        f.write("Final Test Error\n\n")

        for model in errors:

            final_error = errors[model][-1]

            f.write(f"{model}: {final_error:.3f}%\n")

    print("Results saved to /results")


def plot_results(errors):

    os.makedirs("results", exist_ok=True)

    plt.figure(figsize=(8, 5))

    for name, curve in errors.items():

        plt.plot(curve, label=name)

    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("Test Error (%)")
    plt.title("Model Comparison")

    plt.grid(True)

    plt.savefig("results/test_error_curve.png", dpi=300)

    plt.close()

    print("Figure saved to results/test_error_curve.png")


def main():

    INPUT = 784
    HIDDEN = 400
    OUTPUT = 10

    EPOCHS = 50
    BATCH = 128
    LR = 1e-3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, test_loader = prepare_data(BATCH)

    models = {
        "BBB": BayesianMLP(INPUT, HIDDEN, OUTPUT,
                           {"pi": 0.5, "sigma1": 1.0, "sigma2": 0.001}).to(device),

        "Dropout": DeterministicMLP(INPUT, HIDDEN, OUTPUT, 0.5).to(device),

        "Vanilla": DeterministicMLP(INPUT, HIDDEN, OUTPUT, 0.0).to(device)
    }

    optimizers = {
        name: torch.optim.Adam(model.parameters(), lr=LR)
        for name, model in models.items()
    }

    errors = {k: [] for k in models}

    for epoch in range(EPOCHS):

        print("\nEpoch", epoch + 1)

        for name, model in models.items():

            train_epoch(model, train_loader, optimizers[name], device)

            if name == "Dropout":
                acc = evaluate_mc_dropout(model, test_loader, device)
            elif name == "BBB":
                acc = evaluate_bbb(model, test_loader, device)
            else:
                acc = evaluate(model, test_loader, device)

            err = 100 - acc

            errors[name].append(err)

            print(name, "test error:", err)

    plot_results(errors)

    save_results(errors, EPOCHS)


if __name__ == "__main__":
    main()