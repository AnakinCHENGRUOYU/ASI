import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from tqdm import tqdm
import matplotlib.pyplot as plt

from bayesian_layers import BayesianMLP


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


def evaluate(model, loader, device, samples=10):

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


def train(model, loader, optimizer, device):

    model.train()

    for x, y in loader:

        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        logits, kl = model(x)

        # 🚨 终极修复：KL 除以整个数据集的大小
        loss = F.cross_entropy(logits, y) + kl / len(loader.dataset)

        loss.backward()

        optimizer.step()


def main():

    INPUT = 784
    HIDDEN = 400
    OUTPUT = 10

    EPOCHS = 50
    BATCH = 128
    LR = 1e-3

    PRIOR = {"pi": 0.5, "sigma1": 1.0, "sigma2": 0.001}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, test_loader = prepare_data(BATCH)

    model = BayesianMLP(INPUT, HIDDEN, OUTPUT, PRIOR).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    acc_curve = []

    for epoch in range(EPOCHS):

        train(model, train_loader, optimizer, device)

        acc = evaluate(model, test_loader, device)

        acc_curve.append(acc)

        print("Epoch", epoch + 1, "Accuracy", acc)

    plt.plot(acc_curve)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("BBB Performance")
    plt.savefig("training_curve.png", dpi=300) # 添加了自动保存功能
    plt.show()


if __name__ == "__main__":
    main()