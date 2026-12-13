"""Train 4-class Encoder (EfficientNet-B0) and 6-qubit VQC on the 4-class dataset."""
import math
import random
from pathlib import Path

import pennylane as qml
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

CLASSES = ["Chickenpox", "Measles", "Monkeypox", "Normal"]
N_QUBITS = 6
N_CLASSES = len(CLASSES)
SEED = 42

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE.parent / "Monkeypox Skin Image Dataset" / "Monkeypox Skin Image Dataset"
WEIGHTS_DIR = BASE / "weights"

TRAIN_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

VAL_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class LesionDataset(Dataset):
    def __init__(self, samples, tf):
        self.samples = samples
        self.tf = tf

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.tf(img), label


class Encoder4(nn.Module):
    def __init__(self):
        super().__init__()
        bb = models.efficientnet_b0(weights=None)
        bb.classifier = nn.Identity()
        self.backbone = bb
        self.projection = nn.Sequential(
            nn.Linear(1280, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, N_QUBITS),
        )
        self.classifier = nn.Linear(N_QUBITS, N_CLASSES)

    def forward(self, x):
        z = torch.tanh(self.projection(self.backbone(x))) * math.pi
        return self.classifier(z), z


dev = qml.device("default.qubit", wires=N_QUBITS)


def make_qnode(n_layers, reupload):
    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(x, w):
        for l in range(n_layers):
            if l == 0 or reupload:
                qml.AngleEmbedding(x, wires=range(N_QUBITS), rotation="Y")
            qml.StronglyEntanglingLayers(w[l:l + 1], wires=range(N_QUBITS))
        return [qml.expval(qml.PauliZ(i)) for i in range(N_CLASSES)]

    return circuit


class VQC4(nn.Module):
    def __init__(self, n_layers=3, reupload=True):
        super().__init__()
        self.circuit = make_qnode(n_layers, reupload)
        self.w = nn.Parameter(0.1 * torch.randn(n_layers, N_QUBITS, 3))
        self.head = nn.Linear(N_CLASSES, N_CLASSES)

    def forward(self, x):
        q_out = torch.stack(self.circuit(x, self.w), dim=-1)
        return self.head(q_out)


def load_splits():
    rng = random.Random(SEED)
    train_samples, val_samples = [], []
    counts = []
    for idx, cls in enumerate(CLASSES):
        files = sorted((DATA_DIR / cls).glob("*"))
        files = [f for f in files if f.suffix.lower() in (".jpg", ".jpeg", ".png")]
        rng.shuffle(files)
        split = max(1, int(len(files) * 0.85))
        train_samples.extend((p, idx) for p in files[:split])
        val_samples.extend((p, idx) for p in files[split:])
        counts.append(len(files))
    return train_samples, val_samples, counts


def main():
    torch.manual_seed(SEED)
    train_samples, val_samples, counts = load_splits()
    print(f"Dataset: {dict(zip(CLASSES, counts))} | train={len(train_samples)} val={len(val_samples)}")

    # Class weights to counter imbalance (Measles=91 vs Normal=293)
    total = sum(counts)
    weights = torch.tensor([total / (N_CLASSES * c) for c in counts], dtype=torch.float32)

    enc = Encoder4()
    old_ckpt = torch.load(WEIGHTS_DIR / "encoder.pth", map_location="cpu")
    backbone_state = {k: v for k, v in old_ckpt.items() if k.startswith("backbone.") or k.startswith("projection.")}
    enc.load_state_dict(backbone_state, strict=False)

    # Freeze early backbone, fine-tune last 2 blocks + projection + 4-class head
    for name, p in enc.backbone.named_parameters():
        p.requires_grad = ("features.7" in name) or ("features.8" in name)

    train_dl = DataLoader(LesionDataset(train_samples, TRAIN_TF), batch_size=32, shuffle=True)
    val_dl = DataLoader(LesionDataset(val_samples, VAL_TF), batch_size=32, shuffle=False)

    opt = torch.optim.AdamW(
        [p for p in enc.parameters() if p.requires_grad],
        lr=3e-4,
        weight_decay=1e-4,
    )
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    best_acc = 0.0
    best_enc_state = None

    for epoch in range(1, 13):
        enc.train()
        for xb, yb in train_dl:
            opt.zero_grad()
            logits, _ = enc(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

        enc.eval()
        correct = total_v = 0
        with torch.no_grad():
            for xb, yb in val_dl:
                logits, _ = enc(xb)
                correct += (logits.argmax(1) == yb).sum().item()
                total_v += yb.size(0)
        acc = correct / total_v
        print(f"[Encoder] Epoch {epoch:02d}/12 | val_acc={acc:.3f}")
        if acc >= best_acc:
            best_acc = acc
            best_enc_state = {k: v.clone() for k, v in enc.state_dict().items()}

    enc.load_state_dict(best_enc_state)
    enc.eval()

    # Extract 6D latent features for VQC training
    def extract(dl):
        zs, ys = [], []
        with torch.no_grad():
            for xb, yb in dl:
                _, z = enc(xb)
                zs.append(z.double())
                ys.append(yb)
        return torch.cat(zs), torch.cat(ys)

    z_train, y_train = extract(DataLoader(LesionDataset(train_samples, VAL_TF), batch_size=32, shuffle=False))
    z_val, y_val = extract(val_dl)

    vqc = VQC4(n_layers=3, reupload=True).double()
    vqc_opt = torch.optim.Adam(vqc.parameters(), lr=0.05)
    vqc_loss_fn = nn.CrossEntropyLoss(weight=weights.double())

    best_vqc_acc = 0.0
    best_vqc_state = None

    for epoch in range(1, 61):
        vqc.train()
        perm = torch.randperm(z_train.size(0))
        for i in range(0, z_train.size(0), 64):
            idx = perm[i:i + 64]
            vqc_opt.zero_grad()
            logits = vqc(z_train[idx])
            loss = vqc_loss_fn(logits, y_train[idx])
            loss.backward()
            vqc_opt.step()

        vqc.eval()
        with torch.no_grad():
            val_logits = vqc(z_val)
            acc = (val_logits.argmax(1) == y_val).float().mean().item()
        if acc >= best_vqc_acc:
            best_vqc_acc = acc
            best_vqc_state = {k: v.clone() for k, v in vqc.state_dict().items()}
        if epoch % 15 == 0 or epoch == 60:
            print(f"[VQC]     Epoch {epoch:02d}/60 | val_acc={acc:.3f} (best={best_vqc_acc:.3f})")

    torch.save({"classes": CLASSES, "state": best_enc_state}, WEIGHTS_DIR / "encoder.pth")
    torch.save({"layers": 3, "reupload": True, "classes": CLASSES, "state": best_vqc_state}, WEIGHTS_DIR / "vqc.pt")
    print(f"Saved 4-class weights! Best Encoder val_acc={best_acc:.3f}, Best VQC val_acc={best_vqc_acc:.3f}")


if __name__ == "__main__":
    main()
