import io, math
import torch, torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import pennylane as qml

N_QUBITS = 6
TF = transforms.Compose([transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        bb = models.efficientnet_b0(weights=None)
        bb.classifier = nn.Identity()
        self.backbone = bb
        self.projection = nn.Sequential(nn.Linear(1280, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 6))
        self.classifier = nn.Linear(6, 2)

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
        return qml.expval(qml.PauliZ(0))
    return circuit


class VQC(nn.Module):
    def __init__(self, n_layers, reupload):
        super().__init__()
        self.circuit = make_qnode(n_layers, reupload)
        self.w = nn.Parameter(0.1 * torch.randn(n_layers, N_QUBITS, 3))
        self.a = nn.Parameter(torch.tensor(2.0))
        self.b = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        return self.a * self.circuit(x, self.w) + self.b


class Predictor:
    def __init__(self, enc_path, vqc_path):
        self.enc = Encoder()
        self.enc.load_state_dict(torch.load(enc_path, map_location="cpu"))
        self.enc.eval()
        ck = torch.load(vqc_path, map_location="cpu")
        self.vqc = VQC(ck["layers"], ck["reupload"]).double()
        self.vqc.load_state_dict(ck["state"])
        self.vqc.eval()

    @torch.no_grad()
    def predict(self, img_bytes):
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((224, 224), Image.BILINEAR)
        logits, z = self.enc(TF(img).unsqueeze(0))
        p_cl = torch.softmax(logits, 1)[0, 1].item()
        p_q = torch.sigmoid(self.vqc(z.double())).reshape(-1)[0].item()
        return {"p_monkeypox_classical": p_cl, "p_monkeypox_quantum": p_q, "features": z[0].tolist()}
