# DermAssist EXAI - Quantum-Classical Skin Screening & Differential Suite

A hybrid quantum-classical dermatological screening application with comprehensive **Explainable AI (EXAI)** and a human-centered clinical UI for poxviruses and skin condition differential diagnosis (Monkeypox vs. Chickenpox vs. Measles vs. Normal Skin).

---

## Key Human-Centered UI Features

1. **Human Triage & Clinical Impression Banner**:
   - Plain-English clinical findings summary and empathetic guidance.
   - Dynamic Circular Confidence Dial reflecting top condition certainty.
   - Actionable Next Steps (e.g., PCR Swab confirmation, contact precautions, supportive care).

2. **4-Class Differential Diagnostic Matrix**:
   - Compares probabilities for **Monkeypox (Orthopoxvirus)**, **Chickenpox (VZV)**, **Measles (Morbillivirus)**, and **Normal Skin (Clear Epidermis)**.
   - Clickable condition cards to dynamically re-focus the EXAI attention heatmaps.

3. **Interactive Visual Explainability (EXAI) Stage**:
   - **Blend Overlay**: Smooth opacity slider (0% to 100%) for real-time heatmap transparency.
   - **Split Comparison Curtain**: Interactive draggable divider comparing the raw clinical photograph directly against the attention map.
   - **Quadrant Matrix View**: Synchronized 4-view panel showing Raw Photo, Monkeypox Attention, Differential Attention, and Focal Heatmap Isolation.
   - **Real-Time Hover Probe HUD**: Move the cursor over any region of the lesion to inspect exact spatial coordinates and attention intensity (0.00 – 1.00).
   - **Lesion Hotspot Localization**: Automated bounding boxes identifying high-activation lesion clusters and peak focus percentages.

4. **6-Qubit Quantum Latent Biomarkers**:
   - Maps each qubit ($|q_0\rangle \dots |q_5\rangle$) to clinical dermatological biomarkers:
     - $q_0$: Papular / Pustular Elevation
     - $q_1$: Erythematous Halo & Margin Flare
     - $q_2$: Central Umbilication & Crusting
     - $q_3$: Perilesional Skin Texture
     - $q_4$: Margin Pleomorphism & Crops
     - $q_5$: Spatial Cluster Density & Satellites
   - Divergent influence bars ($\nabla_z P_q \odot z$) illustrating pull toward lesion morphology (+) or benign baseline (-).
   - Real-time Variational Quantum Circuit (VQC) schematic with rotation angles.

5. **Camera Capture & Preset Clinical Case Library**:
   - Direct webcam or device camera photo capture for instant triage.
   - One-click testing with preloaded cases: Classic Mpox, Chickenpox, Measles, Normal Skin, Clustered Pustules, and Early Papule.
   - Print-ready clinical audit report generation.

---

## Quick Start

### 1. Install Dependencies
```powershell
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Start the Server
```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 3. Open the UI
Navigate to [http://127.0.0.1:8000](http://127.0.0.1:8000) in your web browser.  
Interactive API documentation is accessible at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

---

## API Endpoints

- `GET /health`: Engine status, model details, and quantum circuit configuration.
- `GET /api/samples`: List preloaded test cases for rapid evaluation.
- `GET /samples/{filename}`: Retrieve sample image assets.
- `POST /predict`: Fast multipart prediction endpoint returning probabilities and differential ranking.
- `POST /explain`: Full EXAI breakdown with Grad-CAM overlays, 28x28 activation grids, quantum qubit attributions, and clinical narrative.

---

*Disclaimer: Research prototype. Not a certified medical device or clinical diagnosis. Always consult a qualified medical professional.*
