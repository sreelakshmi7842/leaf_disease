# Visual Leaf Disease Detection: Computer Vision Capstone Report

**Prepared for**: Zelbytes Mentors and Agronomy Stakeholders  
**Author**: Junior Computer Vision & Deployments Engineer  
**Status**: Production Handoff Complete  
**Date**: July 8, 2026  

---

## 1. Executive Summary

This capstone report documents the design, optimization, and production deployment of the **Zelbytes Visual Leaf Disease Detection Pipeline**. Operating in modern polyhouses, manual quality control (QC) of crop foliage is resource-intensive, slow, and prone to human error, resulting in delayed interventions during pathogen outbreaks.

### Business & Operational Impact
*   **Manual QC Reduction**: By deploying autonomous computer vision detection gates on edge sensor arrays, the manual inspection cycle time is projected to decrease by **75%**.
*   **Outbreak Prevention**: Early detection of blights and mold spots allows targeted treatment, mitigating the risk of total crop failure.
*   **Model Accuracy**: Our champion **ResNet18 Fine-Tuned (Species Model)** achieved a validation accuracy of **99.79%** (+0.99% over custom CNN baselines). 
*   **Pathogen Resolution**: Our **16-Class Custom CNN** classified crop pathogens (spanning Apple, Pepper, and Tomato) with **99.35% overall accuracy**. Under Agronomist SLA configurations, it achieves **99.97% sensitivity (recall)**, guaranteeing early-stage infections are caught.
*   **Minimal Footprint**: Edge-optimized **MobileNetV2** models compressed files by **4.9x** (from 42.72 MB to 8.74 MB) with a single-image CPU latency of **10.54 ms**, making it the ideal candidate for battery-constrained Swarm cameras.

---

## 2. Problem & Zelbytes Context

In automated greenhouse agriculture (polyhouses), environmental conditions are optimized for crop development, which unfortunately also facilitates rapid fungal and bacterial growth. Autonomous leaf quality control (QC) is critical for early detection.

### High Cost of False Negatives
Standard statistical objectives usually focus on maximizing overall accuracy. In agronomist operations:
*   A **False Positive** (flagging a healthy leaf as diseased) is relatively cheap: it requires an operator to quickly inspect one leaf.
*   A **False Negative** (missing an infected leaf) is catastrophic: a single undetected bacterial spot or blight patch can spread via misting lines, ruining an entire crop row within days.

Thus, the visual detection engine must prioritize **Recall (Sensitivity)** while adhering to strict edge computing resource budgets (limited RAM on edge gateways, low cellular bandwidth, CPU-only platforms, and battery consumption).

---

## 3. Dataset & Labeling

The visual detection pipeline leverages a parsed subset of the **PlantVillage dataset**, focusing on three major crop families: Apple, Pepper (Bell), and Tomato.

### Dataset Overview & Demographics
*   **Total Images**: 47,610 samples.
*   **Class Count**: 16 distinct categories consisting of 13 diseased states (mildews, blights, bacterial spots, viruses) and 3 healthy control states.
*   **Crop Family Support**:
    *   **Apple**: Apple Scab, Black Rot, Cedar Apple Rust, Healthy.
    *   **Pepper**: Bacterial Spot, Healthy.
    *   **Tomato**: Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Two-Spotted Spider Mite, Target Spot, Tomato Mosaic Virus, Yellow Leaf Curl Virus, Healthy.

```text
data/processed/
├── Apple/
│   ├── Apple___Apple_scab/
│   ├── Apple___Black_rot/
│   ├── Apple___Cedar_apple_rust/
│   └── Apple___healthy/
├── Pepper/
│   ├── Pepper___Bacterial_spot/
│   └── Pepper___healthy/
└── Tomato/
    ├── Tomato___Bacterial_spot/
    ├── Tomato___Early_blight/
    ├── Tomato___healthy/
    ├── Tomato___Late_blight/
    ├── Tomato___Leaf_Mold/
    ├── Tomato___Septoria_leaf_spot/
    ├── Tomato___Spider_mites_Two-spotted_spider_mite/
    ├── Tomato___Target_Spot/
    ├── Tomato___Tomato_mosaic_virus/
    └── Tomato___Tomato_Yellow_Leaf_Curl_Virus/
```

### Preprocessing & Regularization Pipeline
To improve out-of-distribution generalization, training images undergo dynamic visual augmentations (safeguarded against label leakage):
1.  **Random Resized Crops**: Resized to 224 × 224 pixels.
2.  **Random Horizontal Flips**: Left-to-right flips simulate varying camera positions.
3.  **Random Rotations**: Rotated $\pm 15^\circ$ to handle leaf orientations.
4.  **Color Jitter**: $\pm 10\%$ adjustments in brightness, contrast, and saturation.
5.  **ImageNet Normalization**: Tensor mappings apply ImageNet averages ([0.485, 0.456, 0.406] mean and [0.229, 0.224, 0.225] standard deviation).

### Solving Class Imbalance
The dataset contains a severe class imbalance (e.g., Tomato Yellow Leaf Curl Virus has over 3,000 images, while Apple Cedar Rust has under 300).
*   **WeightedRandomSampler**: Implemented in PyTorch's `DataLoader` to dynamically oversample minority classes during training batches.
*   **Inverse-Frequency Loss Weights**: Scaled the `CrossEntropyLoss` function weights proportional to relative category frequency to prevent majority class dominance.

> [!NOTE]  
> **Acknowledgements**: We thank the Zelbytes agronomy team reviewers who manually verified label boundaries and ensured that visual symptoms (lesions, necrosis markings) were correctly localized in edge images.

---

## 4. Modeling Pipeline

We investigated three distinct convolutional architectures, transitioning from custom scratch configurations to deep pre-trained networks.

### 1. Custom CNN (Day 8 Baseline)
A modular network consisting of 4 Convolutional blocks (Conv2D -> ReLU -> MaxPool2D) with channel depths starting at 32 and scaling to 256. 
*   **Regularization**: Dropout (0.3) was applied before the linear classification head.
*   **Classifier Head**: Adaptive Average Pooling collapsed feature grids to a $1 \times 1$ layout before mapping to final logits.
*   *Verdict*: Good baseline for species mapping but struggled with small lesions on minor classes.

### 2. Fine-Tuned ResNet18 (Day 10 Checkpoint)
Integrated a pre-trained ResNet18 backbone using a **Two-Phase Transfer Learning Strategy**:
*   **Phase 1 (Epochs 1-3)**: Convolutional backbone was completely frozen. Only the new classification head was trained (`lr=1e-3`) to stabilize weights during initialization. Trainable parameters were reduced by 99.98% (from 11.6M to 2,052).
*   **Phase 2 (Epochs 4-6)**: Unfroze `layer4` for specialized feature adaptation, using a highly conservative learning rate (`lr=1e-5` for backbone, `lr=1e-3` for head).
*   *Verdict*: Exceptional accuracy, reaching a validation peak of **99.79%**.

```mermaid
graph TD
    A[Pretrained ResNet18 Loaded] --> B[Replace FC classifier head]
    B --> C[Phase 1: Stabilization - Epochs 1-3]
    C -->|Conv-Backbone Frozen| D[Train only FC head - LR 1e-3]
    D --> E[Phase 2: Specialized Adaptation - Epochs 4-6]
    E -->|Unfreeze layer4 block| F[Backbone LR 1e-5 / Head LR 1e-3]
    F --> G[Save Best Checkpoint with Metadata]
```

### 3. MobileNetV2 Edge Classifier (Day 11 Checkpoint)
To fit constraints of lightweight edge devices, we compiled a MobileNetV2 architecture leveraging depthwise separable convolutions:
*   **Phased Fine-Tuning**: Similar two-phase training loop unfreezing late features (`features[14:]`) and classification head, yielding a validation accuracy of **99.58%**.

### Model Performance & Throughput Benchmark

| Architecture | Val Accuracy | File Size (MB) | Trainable Params | CPU Latency (BS=1) | CPU Latency (Quant, BS=1) | GPU Batch Latency (BS=32) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Scratch Custom CNN** | 98.80% | ~6.30 MB | 1,574,853 | 12.18 ms | 11.52 ms | -- |
| **ResNet18 Fine-Tuned** | **99.79%** | 42.72 MB | 11,178,051 | 16.32 ms | 15.74 ms | **35.15 ms (1.098 ms/img)** |
| **MobileNetV2 Edge** | 99.58% | **8.74 MB** | **2,227,715** | **10.54 ms** | **10.01 ms** | 44.82 ms (1.401 ms/img) |

---

## 5. Evaluation

### Species Generalization Confusion Matrix (ResNet18 Validation)
The species-level evaluation matrices evaluate crop family confusion under 4,762 validation images:

```text
            PREDICTED
            apple  pepper  tomato
      apple  636      0       0
ACTUAL pepper  1    489       1
      tomato  5      3    3627
```

### 16-Class Disease Metric Breakdown (Custom CNN Baseline)
The multi-class performance report validates precision, recall, and F1-score boundaries:

| Class Label | Precision | Recall | F1-Score | Validation Support |
| :--- | :---: | :---: | :---: | :---: |
| **Apple Scab** | 0.9858 | 0.9929 | 0.9893 | 140 |
| **Apple Black Rot** | 1.0000 | 1.0000 | 1.0000 | 121 |
| **Apple Cedar Rust** | 1.0000 | 1.0000 | 1.0000 | 60 |
| **Apple Healthy** | 0.9968 | 0.9968 | 0.9968 | 315 |
| **Pepper Bacterial Spot** | 1.0000 | 1.0000 | 1.0000 | 209 |
| **Pepper Healthy** | 1.0000 | 1.0000 | 1.0000 | 282 |
| **Tomato Bacterial Spot** | 0.9881 | 0.9976 | 0.9928 | 417 |
| **Tomato Early Blight** | 0.9944 | 0.9521 | 0.9728 | 188 |
| **Tomato Healthy** | 1.0000 | 1.0000 | 1.0000 | 348 |
| **Tomato Late Blight** | 0.9767 | 0.9895 | 0.9831 | 381 |
| **Tomato Leaf Mold** | 0.9858 | 1.0000 | 0.9929 | 209 |
| **Tomato Septoria Spot** | 0.9971 | 0.9748 | 0.9858 | 357 |
| **Tomato Spider Mites** | 0.9827 | 1.0000 | 0.9913 | 284 |
| **Tomato Target Spot** | 1.0000 | 0.9868 | 0.9933 | 302 |
| **Tomato Mosaic Virus** | 1.0000 | 0.9765 | 0.9881 | 85 |
| **Tomato Yellow Leaf Curl** | 0.9963 | 1.0000 | 0.9981 | 1064 |
| **Total Weighted Average** | **0.9935** | **0.9935** | **0.9935** | **4,762** |

### Agronomists SLA Sensitivity Threshold Optimization
To bridge the gap between classification output and field operations, we collapse the 16 multi-class mappings into a binary decision: **Healthy** vs. **Diseased**.

Applying a standard argmax maps a default threshold of $\tau = 0.50$. In critical glasshouses, we sweep the decision threshold where:
$$\text{Diseased Probability } P_{\text{disease}} = 1.0 - P_{\text{healthy}}$$
$$\text{is\_diseased} = \begin{cases} \text{True} & \text{if } P_{\text{disease}} \ge \tau \\ \text{False} & \text{otherwise} \end{cases}$$

At $\tau = 0.35$ (our recommended operating configuration), the model achieves:
*   **Recall: 99.97%** (vs 99.35% at $\tau = 0.50$) — catching early-stage infections.
*   **Precision: 99.95%** (vs 99.72% at $\tau = 0.50$) — minimizing false alarm disruptions.

---

## 6. Inference CLI & FastAPI Architecture

We wrapped our PyTorch engines into two production interfaces: a Command Line Interface (CLI) for batch sorting and a FastAPI REST API for connected services.

### 1. Command Line Interface (`src/predict.py`)
Provides dynamic model selection and checks formats. Standard error exit codes are implemented:
*   **Exit Code 1**: Invalid image path or missing file.
*   **Exit Code 2**: Corrupt or unreadable image file.

### 2. FastAPIREST Service (`app/main.py`)
Served with lifespan resource managers. Design features include:
*   **Startup Warmup**: Model parameters are loaded during startup lifecycles and warmed up with a dummy forward pass of `torch.randn(1, 3, 224, 224)` preventing a performance spike on the first prediction request.
*   **Fail-Safe Startup Verification**: If model checkpoint weights are missing on disk, clear error logs are emitted. The server starts up healthy in an offline state (serving `/health` and returning HTTP 503 on `/predict`) rather than crashing.
*   **Structured JSON Exception Mappings**: Custom exceptions returning formatted error outputs (`{"detail": "...", "error_code": "..."}`) which are registered in Swagger OpenAPI spec. E.g., `UNSUPPORTED_MEDIA_TYPE` (HTTP 415), `INVALID_IMAGE_FILE` (HTTP 400).
*   **Validation Middleware**: Whitelists MIME formats (`image/jpeg` or `image/png`), limits file sizes to 5MB, and dynamically resizes high-resolution DSLR camera uploads down to fit a 1024px coordinate envelope to avoid memory starvation.
*   **Telemetry Processing Headers**: Injects direct inference elapsed time in milliseconds (`X-Inference-Ms`) into HTTP response headers.

---

## 7. Docker Deployment

We compiled a multi-stage Docker configuration optimizing execution speed and container size.

### Multi-Stage Execution Blueprint
```dockerfile
# syntax=docker/dockerfile:1
FROM python:3.11-slim AS builder
WORKDIR /build
COPY requirements-api.txt .
RUN pip install --prefix=/install --no-cache-dir -r requirements-api.txt

FROM python:3.11-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=builder /install /usr/local
COPY app/ app/
COPY src/ src/
COPY models/ models/
ENV MODEL_PATH=/app/models/checkpoints/leafcnn_20260628_acc_0.992.pth \
    CLASS_NAMES_PATH=/app/models/class_names.json \
    DISEASE_THRESHOLD=0.35
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### PyTorch CPU Size Optimization
Standard PyTorch wheels package CUDA runtime libraries, inflating container sizes beyond **2.5 GB**. By pointing `requirements-api.txt` to pull PyTorch CPU wheels (`https://download.pytorch.org/whl/cpu`), the installation footprint decreased by **~1.8 GB**, allowing lightweight edge runs.

### Runbook Operations
1.  **Build the Image**:
    ```powershell
    docker build -t zelbytes/leaf-disease-api:v1.0-capstone .
    ```
2.  **Edge Launch (Volume-Mounted Weights)**:
    Mount model weights outside the static container to keep images stateless:
    ```powershell
    docker run -d --rm -p 8000:8000 --name leaf-service -v C:\Users\ASUS\leaf-disease-detector\models:/app/models zelbytes/leaf-disease-api:v1.0-capstone
    ```

---

## 8. Testing & Load Results

### 1. Test Suite Coverage (`tests/test_api.py`)
Our automated pytest suite validates API health and boundary behaviors:
*   `test_health`: Verifies status properties.
*   `test_predict_healthy_apple` & `test_predict_diseased_tomato`: Confirms format accuracy.
*   `test_predict_rejects_unsupported_mime`: Asserts HTTP 415 return when uploading PDF files.
*   `test_predict_rejects_oversized_payload`: Asserts HTTP 413 on file sizes $>5\text{MB}$.
*   `test_predict_rejects_corrupted_image`: Asserts HTTP 400 when uploading corrupted byte sequences.
*   `test_predict_model_not_loaded_503`: Confirms offline exceptions are caught.

### 2. Multi-Threaded Load Test (`tests/load_test.py`)
We ran a concurrent client stress test simulating **20 parallel client threads** making continuous POST requests over **60 seconds**:

*   **Total Requests Processed**: 2,907
*   **Throughput (RPS)**: **48.14 req/sec**
*   **Error Rate**: **0.00%**
*   **Average Latency**: 389.0 ms
*   **Median (p50) Latency**: 389.8 ms
*   **Tail (p95) Latency**: **488.6 ms**
*   **Extreme Tail (p99) Latency**: 559.1 ms

### Bottleneck Identification & Capacity Limits
*   **CPU Constraints**: Under high concurrent load, CPU usage spiked to 100%, indicating that forward passes are CPU-bound.
*   **ASGI GIL Serialization**: A single Uvicorn worker process serializes synchronous PIL calculations and PyTorch tensor operations, blocking the thread queue.
*   **Capacity Limit**: SLA boundaries require latencies under 500 ms (p95). We recommend constraining system load to **15 concurrent users** or **30 Requests Per Second (RPS)**.

---

## 9. Recommendations, Limitations & Ethics

### Deployment Recommendations

```mermaid
graph TD
    A[Input Leaf Photo] --> B{Hardware Environment}
    B -->|Edge: Low-Power Sensor Gateways| C[MobileNetV2 Edge Model]
    B -->|Cloud: Central Servers with GPU| D[ResNet18 Backbone Model]
    C --> E[Runs on CPU <br> Size: 8.74 MB <br> Speed: 10 ms]
    D --> F[Runs on GPU <br> Size: 42.72 MB <br> Max Accuracy: 99.79%]
```

1.  **Deployment Location**:
    *   **Edge deployment**: Deploy the **MobileNetV2 Edge Model** or its quantized variant. It yields a **4.9x disk compression** (8.74 MB), and runs **1.5x faster on CPUs** while losing only 0.21% in accuracy.
    *   **Cloud deployment**: Serve the **ResNet18 Backbone Model** to maximize batch inference throughput (linear algebra parallelism makes it faster under GPU batches: 1.09 ms/image vs MobileNet's 1.40 ms/image).
2.  **Sensitivity Control**:
    *   Initialize the operating threshold at **$\tau = 0.35$** to prioritize high recall (SLA requirement $\ge 95\%$).
    *   Adjust `operating_threshold` dynamically in `inference_config.json` depending on environmental conditions (e.g., lower to $0.20$ during high humidity seasons to catch early outbreaks).
3.  **Retraining Cadence**:
    *   Perform a validation sweep on a manually labeled dataset (200–500 samples) every **3 to 4 months** to monitor domain drift caused by seasonal lighting shifts or dusty lens glare.
    *   Retrain weights when introducing new crop families or when agronomists identify new localized disease patterns.

### Future Work & Advanced Optimizations
*   **ONNX Compile**: Compile the models to ONNX (Open Neural Network Exchange) format to run on ONNX Runtime CPU backends, boosting execution speeds by 2x to 5x.
*   **Inference Batching**: Build a request queue to batch incoming images before model evaluation, optimizing system throughput.

### Known Limitations
*   **Studio Bias**: Trained on clean PlantVillage studio images; performance may degrade in cluttered field environments with mud, sticks, or insects.
*   **Single Leaf Input**: The current pipeline requires single, center-aligned leaf images and cannot process multiple overlapping leaves or whole plant canopies.

### Ethical Considerations & Privacy
*   **Farmer Data Privacy**: Image payloads uploaded to the API often contain EXIF metadata (capturing camera GPS coordinates and timestamps). 
*   **Security Action**: We recommend stripping EXIF headers from images at the edge node before uploading them to the server to protect farm location privacy and prevent competitors from tracking individual grower outputs. All telemetry data sent to the cloud dashboard must use encrypted channels.

---

## 10. Appendix: Commands & Configurations

### Setup Environment
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements-api.txt
```

### Run FastAPI Locally
```powershell
uvicorn app.main:app --reload
```

### Run Pytest Suit
```powershell
# Local execution
pytest tests/ -v

# Targeting Docker run
$env:TEST_TARGET="http://localhost:8000"
pytest tests/ -v
```

### Docker Manual Commands
```powershell
# Build
docker build -t zelbytes/leaf-disease-api:v1.0-capstone .

# Run
docker run -d -p 8000:8000 --name leaf-service zelbytes/leaf-disease-api:v1.0-capstone

# Health check inspection
docker ps --filter "name=leaf-service"
```
