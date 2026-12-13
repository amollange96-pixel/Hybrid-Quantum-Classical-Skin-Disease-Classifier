import io
import math
import pennylane as qml
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

DEFAULT_CLASSES = ["Chickenpox", "Measles", "Monkeypox", "Normal"]
N_QUBITS = 6
TF = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class Encoder(nn.Module):
    def __init__(self, n_classes=4):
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
        self.classifier = nn.Linear(N_QUBITS, n_classes)

    def forward(self, x):
        z = torch.tanh(self.projection(self.backbone(x))) * math.pi
        return self.classifier(z), z


dev = qml.device("default.qubit", wires=N_QUBITS)


def make_qnode(n_layers, reupload, n_classes=4):
    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(x, w):
        for l in range(n_layers):
            if l == 0 or reupload:
                qml.AngleEmbedding(x, wires=range(N_QUBITS), rotation="Y")
            qml.StronglyEntanglingLayers(w[l:l + 1], wires=range(N_QUBITS))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_classes)]

    return circuit


class VQC(nn.Module):
    def __init__(self, n_layers, reupload, n_classes=4):
        super().__init__()
        self.circuit = make_qnode(n_layers, reupload, n_classes)
        self.w = nn.Parameter(0.1 * torch.randn(n_layers, N_QUBITS, 3))
        self.head = nn.Linear(n_classes, n_classes)

    def forward(self, x):
        q_out = torch.stack(self.circuit(x, self.w), dim=-1)
        return self.head(q_out)


class Predictor:
    def __init__(self, enc_path, vqc_path):
        enc_ck = torch.load(enc_path, map_location="cpu")
        self.classes = enc_ck.get("classes", DEFAULT_CLASSES)
        n_classes = len(self.classes)

        self.enc = Encoder(n_classes=n_classes)
        self.enc.load_state_dict(enc_ck["state"])
        self.enc.eval()

        vqc_ck = torch.load(vqc_path, map_location="cpu")
        self.vqc = VQC(vqc_ck["layers"], vqc_ck["reupload"], n_classes=n_classes).double()
        self.vqc.load_state_dict(vqc_ck["state"])
        self.vqc.eval()

    @torch.no_grad()
    def predict(self, img_bytes):
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((224, 224), Image.BILINEAR)
        logits, z = self.enc(TF(img).unsqueeze(0))
        probs_cl = torch.softmax(logits, dim=1)[0].tolist()
        probs_q = torch.softmax(self.vqc(z.double()), dim=-1)[0].tolist()

        # Combine classical + quantum head probabilities for balanced 4-class prediction
        probs_hybrid = [0.5 * c + 0.5 * q for c, q in zip(probs_cl, probs_q)]
        top_idx = max(range(len(self.classes)), key=lambda i: probs_hybrid[i])
        mp_idx = self.classes.index("Monkeypox") if "Monkeypox" in self.classes else 0

        return {
            "predicted_class": self.classes[top_idx],
            "confidence": probs_hybrid[top_idx],
            "probabilities": dict(zip(self.classes, probs_hybrid)),
            "classical_probabilities": dict(zip(self.classes, probs_cl)),
            "quantum_probabilities": dict(zip(self.classes, probs_q)),
            "p_monkeypox_classical": probs_cl[mp_idx],
            "p_monkeypox_quantum": probs_q[mp_idx],
            "features": z[0].tolist(),
        }
