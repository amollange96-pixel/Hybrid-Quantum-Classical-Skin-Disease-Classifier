import io, math, base64
import torch, torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import pennylane as qml
import numpy as np
import cv2

N_QUBITS = 6
TF = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

BIOMARKER_MAP = [
    {
        "qubit": 0,
        "name": "Raised Bumps",
        "category": "Bump Height",
        "description": "How raised the spot is (deep bumps in Monkeypox vs. surface blisters in Chickenpox vs. flat in Measles)."
    },
    {
        "qubit": 1,
        "name": "Red Ring Around Spot",
        "category": "Skin Redness",
        "description": "Redness around the edge of the spot (clear ring in Monkeypox vs. wider redness in Measles)."
    },
    {
        "qubit": 2,
        "name": "Dark Center or Scab",
        "category": "Center Dip",
        "description": "A small dip, crust, or dark spot in the center, often seen in Monkeypox bumps."
    },
    {
        "qubit": 3,
        "name": "Surrounding Skin",
        "category": "Clear vs. Spread",
        "description": "Whether the skin around the spot looks healthy or has a widespread blotchy rash."
    },
    {
        "qubit": 4,
        "name": "Mixed Spot Shapes",
        "category": "Spot Variety",
        "description": "Spots at different stages at the same time (fresh blisters and scabs), common in Chickenpox."
    },
    {
        "qubit": 5,
        "name": "Grouped Spots",
        "category": "Spot Pattern",
        "description": "How closely the spots are grouped together across the area."
    }
]

DIFFERENTIAL_CONDITIONS = [
    {
        "id": "monkeypox",
        "name": "Monkeypox",
        "pathogen": "Monkeypox virus",
        "hallmark": "Firm, deep bumps with a red ring and often a dark center dip.",
        "morphology": "Deep Bump",
        "evolution": "Spots grow together at the same stage"
    },
    {
        "id": "chickenpox",
        "name": "Chickenpox",
        "pathogen": "Varicella virus",
        "hallmark": "Small, thin-walled surface blisters on red skin at mixed stages.",
        "morphology": "Surface Blister",
        "evolution": "New spots appear in waves"
    },
    {
        "id": "measles",
        "name": "Measles",
        "pathogen": "Measles virus",
        "hallmark": "Flat, blotchy red rash without fluid-filled blisters or deep bumps.",
        "morphology": "Flat Red Rash",
        "evolution": "Spreads outward as red patches"
    },
    {
        "id": "normal",
        "name": "Healthy Skin",
        "pathogen": "No infection",
        "hallmark": "Clear skin surface with no active spots, blisters, or rash.",
        "morphology": "Clear Skin",
        "evolution": "Normal baseline"
    }
]


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        bb = models.efficientnet_b0(weights=None)
        bb.classifier = nn.Identity()
        self.backbone = bb
        self.projection = nn.Sequential(
            nn.Linear(1280, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 6)
        )
        self.classifier = nn.Linear(6, 2)
        # Trained 4-way differential: monkeypox, chickenpox, measles, normal.
        self.diff_head = nn.Linear(1280, 4)

    def forward(self, x):
        feats = self.backbone(x)
        z = torch.tanh(self.projection(feats)) * math.pi
        return self.classifier(z), z, self.diff_head(feats)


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
        self.enc.load_state_dict(torch.load(enc_path, map_location="cpu"), strict=False)
        self.enc.eval()
        ck = torch.load(vqc_path, map_location="cpu")
        self.vqc = VQC(ck["layers"], ck["reupload"]).double()
        self.vqc.load_state_dict(ck["state"])
        self.vqc.eval()

    def _compute_differential(self, probs):
        """4-class probabilities from the trained differential head."""
        probs = [float(p) for p in probs]
        top = max(range(len(probs)), key=lambda i: probs[i])
        differential = []
        for i, cond in enumerate(DIFFERENTIAL_CONDITIONS):
            p = probs[i]
            pct = round(p * 100, 1)
            if i == top:
                status = "Top Match"
            elif p >= 0.25:
                status = "Possible"
            elif p >= 0.10:
                status = "Low Chance"
            else:
                status = "Unlikely"
            differential.append({
                "id": cond["id"],
                "name": cond["name"],
                "pathogen": cond["pathogen"],
                "hallmark": cond["hallmark"],
                "morphology": cond["morphology"],
                "evolution": cond["evolution"],
                "probability": round(p, 4),
                "percentage": f"{pct}%",
                "status": status
            })

        differential.sort(key=lambda x: x["probability"], reverse=True)
        return differential

    @torch.no_grad()
    def predict(self, img_bytes):
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((224, 224), Image.BILINEAR)
        logits, z, diff_logits = self.enc(TF(img).unsqueeze(0))
        p_cl = torch.softmax(logits, 1)[0, 1].item()
        p_q = torch.sigmoid(self.vqc(z.double())).reshape(-1)[0].item()
        z_list = z[0].tolist()
        diff_probs = torch.softmax(diff_logits, 1)[0].tolist()
        differential = self._compute_differential(diff_probs)

        return {
            "p_monkeypox_classical": p_cl,
            "p_monkeypox_quantum": p_q,
            "features": z_list,
            "top_condition": differential[0]["name"],
            "differential": differential
        }

    def _tensor_to_cam(self, act, grad):
        w = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * act).sum(dim=1, keepdim=True))
        cam_np = cam[0, 0].detach().cpu().numpy()
        min_v = cam_np.min()
        max_v = cam_np.max()
        if max_v - min_v > 1e-8:
            cam_np = (cam_np - min_v) / (max_v - min_v)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np

    def _render_heatmap_and_overlay(self, cam_np, orig_arr, colormap="turbo", alpha=0.55):
        h, w, _ = orig_arr.shape
        cam_resized = cv2.resize(cam_np, (w, h), interpolation=cv2.INTER_LINEAR)
        cam_u8 = (np.clip(cam_resized, 0, 1) * 255).astype(np.uint8)

        cmap_flag = cv2.COLORMAP_TURBO
        if colormap == "jet":
            cmap_flag = cv2.COLORMAP_JET
        elif colormap == "viridis":
            cmap_flag = cv2.COLORMAP_VIRIDIS
        elif colormap == "inferno":
            cmap_flag = cv2.COLORMAP_INFERNO

        heatmap_bgr = cv2.applyColorMap(cam_u8, cmap_flag)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

        overlay_rgb = cv2.addWeighted(orig_arr, 1.0 - alpha, heatmap_rgb, alpha, 0)

        _, h_buf = cv2.imencode(".jpg", cv2.cvtColor(heatmap_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        _, o_buf = cv2.imencode(".jpg", cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])

        h_b64 = "data:image/jpeg;base64," + base64.b64encode(h_buf).decode("utf-8")
        o_b64 = "data:image/jpeg;base64," + base64.b64encode(o_buf).decode("utf-8")

        return h_b64, o_b64, cam_resized

    def _extract_hotspots(self, cam_resized, w_orig, h_orig, threshold=0.35):
        mask = (cam_resized >= threshold).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hotspots = []
        for c in cnts:
            area = cv2.contourArea(c)
            if area < 30:
                continue
            x, y, w, h = cv2.boundingRect(c)
            roi = cam_resized[y:y + h, x:x + w]
            peak = float(roi.max()) if roi.size > 0 else float(cam_resized[y, x])
            hotspots.append({
                "bbox": [int(x), int(y), int(w), int(h)],
                "bbox_norm": [round(x / w_orig, 4), round(y / h_orig, 4), round(w / w_orig, 4), round(h / h_orig, 4)],
                "area_px": int(area),
                "peak_activation": round(peak, 4),
                "relative_focus": round(float(area / (w_orig * h_orig) * 100), 2)
            })
        hotspots.sort(key=lambda item: item["peak_activation"], reverse=True)
        return hotspots[:5]

    def explain(self, img_bytes, colormap="turbo"):
        orig_pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        w_orig, h_orig = orig_pil.size
        orig_arr = np.array(orig_pil)

        _, orig_buf = cv2.imencode(".jpg", cv2.cvtColor(orig_arr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        orig_b64 = "data:image/jpeg;base64," + base64.b64encode(orig_buf).decode("utf-8")

        img_224 = orig_pil.resize((224, 224), Image.BILINEAR)
        img_tensor = TF(img_224).unsqueeze(0)

        layer = self.enc.backbone.features[-1]
        acts = []
        grads = []

        def f_hook(m, i, o):
            acts.append(o)

        def b_hook(m, gi, go):
            grads.append(go[0])

        with torch.enable_grad():
            hf = layer.register_forward_hook(f_hook)
            hb = layer.register_full_backward_hook(b_hook)

            try:
                # 1. Forward pass
                self.enc.zero_grad()
                self.vqc.zero_grad()
                logits, z, diff_logits = self.enc(img_tensor)
                p_cl = torch.softmax(logits, 1)[0, 1].item()
                diff_probs = torch.softmax(diff_logits, 1)[0].detach()

                # 2. Quantum forward pass
                p_q_tensor = torch.sigmoid(self.vqc(z.double())).reshape(-1)[0]
                p_q = p_q_tensor.item()

                # 3. Quantum Grad-CAM (Primary Orthopox/Mpox Attention)
                p_q_tensor.backward(retain_graph=True)
                cam_q_np = self._tensor_to_cam(acts[0], grads[0])

                # 4. Classical Grad-CAM
                acts.clear()
                grads.clear()
                self.enc.zero_grad()
                logits, z, diff_logits = self.enc(img_tensor)
                score_cl = logits[0, 1]
                score_cl.backward(retain_graph=True)
                cam_cl_np = self._tensor_to_cam(acts[0], grads[0])

                # 5. Condition Grad-CAM from the trained 4-class head
                # indices: 0 monkeypox, 1 chickenpox, 2 measles, 3 normal
                for class_index, cam_name in ((1, "cpox"), (2, "measles"), (3, "normal")):
                    acts.clear()
                    grads.clear()
                    self.enc.zero_grad()
                    _logits, _z, diff_logits = self.enc(img_tensor)
                    diff_logits[0, class_index].backward(retain_graph=(class_index != 3))
                    cam_np = self._tensor_to_cam(acts[0], grads[0])
                    if cam_name == "cpox":
                        cam_cpox_np = cam_np
                    elif cam_name == "measles":
                        cam_measles_np = cam_np
                    else:
                        cam_normal_np = cam_np

                # 6. Quantum Qubit Feature Attribution (Input x Gradient)
                z_grad = z.clone().detach().requires_grad_(True)
                p_q_attr = torch.sigmoid(self.vqc(z_grad.double())).reshape(-1)[0]
                p_q_attr.backward()
                dz = z_grad.grad[0].cpu().numpy()
                z_val = z[0].detach().cpu().numpy()
                attr = z_val * dz

            finally:
                hf.remove()
                hb.remove()

        # Render heatmaps for all conditions
        q_h, q_o, q_cam_full = self._render_heatmap_and_overlay(cam_q_np, orig_arr, colormap=colormap)
        cl_h, cl_o, cl_cam_full = self._render_heatmap_and_overlay(cam_cl_np, orig_arr, colormap=colormap)
        cpox_h, cpox_o, cpox_cam_full = self._render_heatmap_and_overlay(cam_cpox_np, orig_arr, colormap=colormap)
        measles_h, measles_o, measles_cam_full = self._render_heatmap_and_overlay(cam_measles_np, orig_arr, colormap=colormap)
        normal_h, normal_o, normal_cam_full = self._render_heatmap_and_overlay(cam_normal_np, orig_arr, colormap=colormap)

        differential = self._compute_differential(diff_probs.tolist())
        top_condition = differential[0]
        by_id = {item["id"]: item for item in differential}

        # Hotspots for top condition
        target_cam = q_cam_full if top_condition["id"] == "monkeypox" else (cpox_cam_full if top_condition["id"] == "chickenpox" else (measles_cam_full if top_condition["id"] == "measles" else normal_cam_full))
        hotspots = self._extract_hotspots(target_cam, w_orig, h_orig, threshold=0.40)

        # Quantum attributions
        abs_sum = float(np.sum(np.abs(attr))) + 1e-8
        quantum_attributions = []
        for i in range(N_QUBITS):
            info = BIOMARKER_MAP[i]
            val_z = float(z_val[i])
            val_dz = float(dz[i])
            val_attr = float(attr[i])
            pct_imp = round(abs(val_attr) / abs_sum * 100, 1)
            quantum_attributions.append({
                "qubit": i,
                "name": f"Clue {i + 1}",
                "biomarker": info["name"],
                "category": info["category"],
                "description": info["description"],
                "angle_rad": round(val_z, 4),
                "angle_deg": round(math.degrees(val_z), 1),
                "gradient": round(val_dz, 4),
                "attribution": round(val_attr, 5),
                "importance_pct": pct_imp,
                "direction": "Points Toward Monkeypox" if val_attr > 0 else "Points Toward Other / Healthy Skin"
            })

        # Concordance
        concordance_delta = abs(p_q - p_cl)
        consensus_status = "Models Agree" if concordance_delta <= 0.10 else ("Mostly Agree" if concordance_delta <= 0.25 else "Models Disagree")

        # Plain-English summary covering all conditions
        narrative_parts = []
        top_name = top_condition["name"]
        top_pct = top_condition["percentage"]

        narrative_parts.append(
            f"The top match for this photo is {top_name} ({top_pct}), and the quantum Monkeypox score is {p_q * 100:.1f}%."
        )

        if top_condition["id"] == "monkeypox":
            narrative_parts.append(
                f"The photo shows raised bumps with a dark center or red ring, which often match Monkeypox. Other scores: Chickenpox {by_id['chickenpox']['percentage']}, Measles {by_id['measles']['percentage']}, and Healthy Skin {by_id['normal']['percentage']}."
            )
        elif top_condition["id"] == "chickenpox":
            narrative_parts.append(
                f"The photo looks most like Chickenpox, with small surface blisters or scabs rather than deep bumps. Monkeypox likelihood is {p_q * 100:.1f}%."
            )
        elif top_condition["id"] == "measles":
            narrative_parts.append(
                f"The photo looks most like Measles, showing blotchy red patches without fluid blisters or deep bumps. Monkeypox likelihood is low ({p_q * 100:.1f}%)."
            )
        else:
            narrative_parts.append(
                f"The skin looks clear and healthy, with no obvious blisters, raised bumps, or rash."
            )

        narrative = " ".join(narrative_parts)

        # Grids
        cam_q_grid = cv2.resize(cam_q_np, (28, 28), interpolation=cv2.INTER_AREA)

        return {
            "p_monkeypox_quantum": round(p_q, 4),
            "p_monkeypox_classical": round(p_cl, 4),
            "top_condition": top_name,
            "top_condition_id": top_condition["id"],
            "differential": differential,
            "consensus": consensus_status,
            "concordance_delta": round(concordance_delta, 4),
            "image_meta": {
                "width": w_orig,
                "height": h_orig
            },
            "images": {
                "original": orig_b64,
                "quantum_overlay": q_o,
                "quantum_heatmap": q_h,
                "classical_overlay": cl_o,
                "classical_heatmap": cl_h,
                "condition_overlays": {
                    "monkeypox": q_o,
                    "chickenpox": cpox_o,
                    "measles": measles_o,
                    "normal": normal_o
                },
                "condition_heatmaps": {
                    "monkeypox": q_h,
                    "chickenpox": cpox_h,
                    "measles": measles_h,
                    "normal": normal_h
                }
            },
            "grids": {
                "quantum_grid": np.round(cam_q_grid, 3).tolist(),
                "grid_size": 28
            },
            "hotspots": hotspots,
            "quantum_attributions": quantum_attributions,
            "clinical_narrative": narrative,
            "disclaimer": "Research prototype. Not a certified medical diagnosis. Consult a qualified clinician."
        }
