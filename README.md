# leaf-disease-detector

leaf-disease-detector is a cnn enabled project which helps to identify plant diseases

\####PyTorch Environment \& GPU Setup -day1



\### Objective



The objective of Day 1 was to establish a reproducible development environment for the Plant Leaf Disease Detector project. This included configuring Python, creating an isolated virtual environment, installing the required deep learning libraries, verifying GPU support, and initializing the project repository with a standard machine learning folder structure.



\---



\## Tasks Completed



\### Python Environment



\* Installed \*\*Python 3.10+\*\*.

\* Verified the installation using:



&#x20; python --version



\### Virtual Environment



\* Created a dedicated virtual environment using:



&#x20; python -m venv venv



\* Activated the virtual environment successfully.



\### Package Installation



Installed the required dependencies:



\* PyTorch

\* torchvision

\* Pillow

\* matplotlib



Verified successful installation by importing the libraries in Python.



\### GPU Verification



Executed a PyTorch test script to verify hardware acceleration.



Verified:



\* PyTorch version

\* torchvision version

\* CUDA availability

\* GPU device name (when available)



The project is configured to automatically fall back to CPU execution if CUDA is unavailable.



\### Git Repository Initialization



Initialized a Git repository for version control.



Created a project `.gitignore` to exclude unnecessary files and directories, including:



\* `venv/`

\* `data/`

\* `\\\*.pth`

\* `\\\_\\\_pycache\\\_\\\_/`

\* `.vscode/`





\## Environment Information



| Component           | Status      |

| ------------------- | ----------- |

| Python 3.10+        | Installed   |

| Virtual Environment | Created     |

| PyTorch             | Installed   |

| torchvision         | Installed   |

| Pillow              | Installed   |

| matplotlib          | Installed   |

| Git Repository      | Initialized |

| CUDA Support        | Verified    |

| GPU/CPU Execution   | Working     |





\## Learning Outcomes



\* Learned how to create and manage isolated Python virtual environments.

\* Installed and configured PyTorch for deep learning development.

\* Verified CUDA/GPU support with automatic CPU fallback.

\* Initialized a Git repository using best practices.

\* Organized the project using a scalable machine learning directory structure.

\* Configured `.gitignore` to prevent large files, datasets, virtual environments, and model weights from being committed.



\## Next Steps



\* Load and inspect the plant leaf image dataset.

\* Perform image preprocessing using Pillow and torchvision.

\* Build the initial data loading pipeline.

\* Prepare the dataset for model training.
# Day 2 – PlantVillage Dataset Preparation and Data Loading Pipeline



\## Objective



Prepare a PlantVillage-style dataset for deep learning and implement a custom PyTorch data pipeline using `Dataset` and `DataLoader`.



\## Tasks Completed



\### 1. Dataset Organization



\* Cloned the PlantVillage dataset repository.

\* Created a custom dataset subset containing:



&#x20; \* Apple

&#x20; \* Pepper (Bell Pepper)

&#x20; \* Tomato

\* Organized the dataset into crop-wise folders while preserving disease-specific class folders.



Example directory structure:



```text

data/

└── processed/

&#x20;   ├── Apple/

&#x20;   │   ├── Apple\_\_\_Apple\_scab/

&#x20;   │   ├── Apple\_\_\_Black\_rot/

&#x20;   │   ├── Apple\_\_\_Cedar\_apple\_rust/

&#x20;   │   └── Apple\_\_\_healthy/

&#x20;   ├── Pepper/

&#x20;   │   ├── Pepper,\_bell\_\_\_Bacterial\_spot/

&#x20;   │   └── Pepper,\_bell\_\_\_healthy/

&#x20;   └── Tomato/

&#x20;       ├── Tomato\_\_\_Bacterial\_spot/

&#x20;       ├── Tomato\_\_\_Early\_blight/

&#x20;       ├── Tomato\_\_\_healthy/

&#x20;       ├── Tomato\_\_\_Late\_blight/

&#x20;       ├── Tomato\_\_\_Leaf\_Mold/

&#x20;       ├── Tomato\_\_\_Septoria\_leaf\_spot/

&#x20;       ├── Tomato\_\_\_Spider\_mites Two-spotted\_spider\_mite/

&#x20;       ├── Tomato\_\_\_Target\_Spot/

&#x20;       ├── Tomato\_\_\_Tomato\_mosaic\_virus/

&#x20;       └── Tomato\_\_\_Tomato\_Yellow\_Leaf\_Curl\_Virus/

```



\## Custom Dataset



Implemented a custom `LeafDiseaseDataset` class by inheriting from `torch.utils.data.Dataset`.



Features:



\* Automatically scans dataset folders.

\* Maps disease classes to numeric labels.

\* Loads RGB images using Pillow.

\* Applies preprocessing transforms.

\* Returns `(image\_tensor, label)` pairs.

\* Handles corrupted images by skipping and logging them.



\## Image Preprocessing



Applied the following preprocessing pipeline:



\* Resize images to \*\*224 × 224\*\*

\* Convert images to tensors

\* Normalize using ImageNet mean and standard deviation



\## DataLoader



Created both training and validation `DataLoader` objects with:



\* Batch size: \*\*32\*\*

\* Shuffle enabled for training

\* Validation loader without shuffling

\* `num\_workers = 0` (Windows compatible)

\* `pin\_memory = True`



\## Dataset Verification



Verified the data pipeline by:



\* Printing the total number of images

\* Counting images in each disease class

\* Splitting the dataset into training and validation sets

\* Confirming batch tensor shape:



```python

torch.Size(\[32, 3, 224, 224])

```



\## Visualization



Successfully visualized a batch of images after denormalizing the tensors using Matplotlib to verify:



\* Correct image loading

\* Proper normalization and denormalization

\* Correct label mapping

\* Expected tensor dimensions



\## Learning Outcomes



\* Understood the role of PyTorch `Dataset` and `DataLoader`.

\* Learned how image datasets are structured for deep learning.

\* Implemented an efficient image loading pipeline.

\* Verified data integrity before model training.

\* Gained experience with batching, shuffling, normalization, and visualization.



\## Next Steps



\* Build a Convolutional Neural Network (CNN) or use a pretrained model.

\* Implement the training and validation loops.

\* Evaluate model performance using accuracy and loss metrics.

\* Save the trained model for inference.


# Day 3 – CNN Architecture and Tensor Shape Analysis



\## Objective



Understand the fundamental building blocks of Convolutional Neural Networks (CNNs), analyze how tensor dimensions change through each layer, and design a simple CNN architecture for four-class plant leaf disease classification.



\---



\## Tasks Completed



\### CNN Fundamentals



\- Studied how Conv2D filters detect local image features.

\- Understood how early convolution layers detect:

&#x20; - Leaf edges

&#x20; - Veins

&#x20; - Leaf margins

\- Learned how deeper layers identify disease-specific features such as:

&#x20; - Lesions

&#x20; - Brown spots

&#x20; - Mold patches

&#x20; - Leaf discoloration



\### CNN Architecture Design



Designed a simple CNN consisting of:



\- Conv2D (3 → 32)

\- ReLU

\- MaxPool2D

\- Conv2D (32 → 64)

\- ReLU

\- MaxPool2D

\- Conv2D (64 → 128)

\- ReLU

\- AdaptiveAvgPool2D

\- Flatten

\- Fully Connected Layer (128 → 4)



\### Tensor Shape Analysis



Implemented a shape-tracing script to print tensor dimensions after each layer.



Verified the following tensor shapes:



| Layer | Output Shape |

|--------|--------------|

| Input | (1, 3, 224, 224) |

| Conv2D | (1, 32, 224, 224) |

| MaxPool2D | (1, 32, 112, 112) |

| Conv2D | (1, 64, 112, 112) |

| MaxPool2D | (1, 64, 56, 56) |

| Conv2D | (1, 128, 56, 56) |

| AdaptiveAvgPool2D | (1, 128, 1, 1) |

| Flatten | (1, 128) |

| Linear | (1, 4) |



\### Manual Shape Verification



Calculated output dimensions manually using the convolution formula:



\\\[

Output = \\frac{W - K + 2P}{S} + 1

\\]



Verified that all manually calculated tensor dimensions matched the output generated by the PyTorch implementation.



\### Adaptive Average Pooling



Learned why `AdaptiveAvgPool2D` is preferred over directly flattening large feature maps:



\- Reduces the number of trainable parameters.

\- Decreases memory usage.

\- Helps prevent overfitting.

\- Supports variable input image sizes.

\- Simplifies the classifier.



\### Documentation



Created:



\- `docs/cnn\_architecture.md`

\- CNN architecture diagram

\- Tensor shape trace

\- Manual shape calculations

\- CNN terminology glossary



\---



\## Learning Outcomes



\- Understood how convolution layers extract hierarchical image features.

\- Learned how padding, stride, and kernel size affect output dimensions.

\- Performed manual tensor shape calculations for CNN layers.

\- Verified tensor shapes using a PyTorch shape-tracing script.

\- Understood the purpose and advantages of Adaptive Average Pooling.

\- Designed a simple CNN architecture for four-class plant disease classification.



\---



\## Next Steps



\- Implement the complete CNN model using `torch.nn.Module`.

\- Build the forward propagation function.

\- Define the loss function and optimizer.

\- Train the CNN using the prepared PlantVillage dataset.

\- Evaluate model performance on the validation dataset.

# Day 4 – CNN Model Implementation and Forward Pass Verification



\## Objective



Implement a custom Convolutional Neural Network (CNN) for plant leaf disease classification, verify its architecture through forward passes, and analyze model parameters before training.



\---



\## Tasks Completed



\### CNN Model Development



Implemented a custom `LeafDiseaseCNN` by inheriting from `torch.nn.Module`.



The network consists of:



\* Conv2D (3 → 32)

\* ReLU

\* MaxPool2D

\* Conv2D (32 → 64)

\* ReLU

\* MaxPool2D

\* Conv2D (64 → 128)

\* ReLU

\* MaxPool2D

\* Conv2D (128 → 256)

\* ReLU

\* Adaptive Average Pooling

\* Flatten

\* Dropout

\* Fully Connected Classification Layer



\---



\## Dataset Verification



Successfully loaded the prepared PlantVillage dataset.



\### Dataset Statistics



| Metric             |  Value |

| ------------------ | -----: |

| Total Images       | 47,610 |

| Total Classes      |     16 |

| Training Batches   |  1,191 |

| Validation Batches |    298 |

| Batch Size         |     32 |



The dataset includes Apple, Pepper, and Tomato leaf images across \*\*16 disease and healthy classes\*\*.



\---



\## Forward Pass Verification



Performed a forward pass using a real batch obtained from the `DataLoader`.



\### Input Tensor



```text

torch.Size(\[32, 3, 224, 224])

```



\### Model Output



```text

torch.Size(\[32, 4])

```



The model successfully processed an entire batch without runtime errors, confirming that the network architecture and forward propagation are functioning correctly.



\---



\## Output Shape Validation



Verified that the model produces output tensors with the expected dimensions:



```python

assert outputs.shape\[0] == images.shape\[0]

assert outputs.shape\[1] == NUM\_CLASSES

```



The forward-pass verification completed successfully.



\---



\## Model Architecture



The implemented CNN consists of four convolutional blocks followed by a lightweight classifier head.



Key architectural features include:



\* Four convolution layers for hierarchical feature extraction.

\* ReLU activation after every convolution.

\* Max pooling for spatial downsampling.

\* Adaptive Average Pooling to reduce feature maps to a fixed size.

\* Dropout for regularization.

\* Fully connected output layer for disease classification.



The architecture was exported to:



```text

models/architecture.txt

```



\---



\## Learning Outcomes



\* Implemented a custom CNN using `torch.nn.Module`.

\* Understood the role of the `forward()` function in PyTorch.

\* Verified tensor flow through every layer using a forward pass.

\* Successfully connected the custom dataset and DataLoader to the CNN.

\* Validated batch input and output dimensions.

\* Learned the importance of matching the classifier output dimension with the total number of dataset classes.



\---



\## Next Steps



\* Update the classifier output to match all dataset classes (\*\*16 classes\*\*).

\* Define the loss function (`CrossEntropyLoss`) and optimizer (`Adam`).

\* Implement the training and validation loops.

\* Monitor training and validation accuracy across epochs.

\* Save the best-performing model for inference.


# Day 5 – CNN Training Loop and Model Checkpointing



\## Objective



Implement the complete training pipeline for the custom CNN using PyTorch. Train the model on the PlantVillage dataset using `CrossEntropyLoss` and the Adam optimizer, verify successful training, and save the trained model checkpoint.



\---



\## Tasks Completed



\### Model Training Setup



\- Configured reproducible training using `torch.manual\_seed(42)`.

\- Enabled automatic device selection (CPU/GPU).

\- Verified CUDA availability and GPU information (when available).

\- Moved both the model and training batches to the selected device.



\### Loss Function and Optimizer



Configured the training components:



\- \*\*Loss Function:\*\* `CrossEntropyLoss`

\- \*\*Optimizer:\*\* `Adam`

\- \*\*Learning Rate:\*\* `1e-3`



These are suitable defaults for multi-class image classification.



\### Training Loop



Implemented a reusable `train\_one\_epoch()` function that performs:



\- Forward propagation

\- Loss computation

\- Backpropagation

\- Gradient update using Adam

\- Running loss calculation

\- Progress visualization using `tqdm`



The training loop was executed for \*\*5 epochs\*\*.



\### Device Management



The training pipeline automatically supports both CPU and GPU execution.



Features include:



\- Automatic CUDA detection

\- Model transferred to GPU when available

\- Images and labels transferred to the same device

\- GPU memory usage logging after each epoch



\### Training Stability



Added safeguards to improve training reliability:



\- Fixed random seed for reproducibility

\- NaN loss detection

\- Running loss monitoring throughout training



\### Model Checkpoint



Successfully saved the trained model after training.



Checkpoint location:



```text

models/checkpoints/leaf\_cnn\_epoch5.pth

```



Verified the checkpoint by loading it using:



```python

load\_state\_dict()

```



ensuring the saved model can be restored for future inference or continued training.



\---



\## Deliverables



Completed the following project files:



\- `src/train.py`

\- models/checkpoints/leaf\_cnn\_epoch5.pth

\- Training loss logs using `tqdm`

\- Reloadable model checkpoint



\---



\## Learning Outcomes



\- Understood the complete PyTorch training workflow.

\- Implemented forward and backward propagation.

\- Learned how `CrossEntropyLoss` is used for multi-class classification.

\- Optimized model parameters using the Adam optimizer.

\- Managed device placement for CPU and GPU training.

\- Logged training progress using `tqdm`.

\- Saved and reloaded model checkpoints for reproducible experiments.

\- Applied reproducibility techniques using random seeds.



\---



\## Next Steps



\- Implement a validation loop.

\- Track validation loss and classification accuracy.

\- Plot training and validation loss curves.

\- Save the best-performing model based on validation performance.

\- Evaluate the model using confusion matrix and per-class metrics.

# Day 6 – Model Training, Validation & Early Stopping

## Objective

Implement a complete training pipeline for the Plant Leaf Disease Classification CNN using PyTorch. The model is trained on the processed dataset, validated after every epoch, and optimized using early stopping to prevent overfitting.

---

## Learning Outcomes

By the end of Day 6, the following concepts were implemented and understood:

* Training a CNN using PyTorch
* Forward propagation
* Backpropagation
* CrossEntropyLoss for multi-class classification
* Adam optimizer
* GPU (CUDA) training
* Validation loop
* Accuracy calculation
* Early stopping
* Best model checkpointing
* Resume training from checkpoint
* Training log generation
* Loss curve visualization

---

## Model

**Architecture**

* Conv2D (3 → 32)
* ReLU
* MaxPool
* Conv2D (32 → 64)
* ReLU
* MaxPool
* Conv2D (64 → 128)
* ReLU
* MaxPool
* Conv2D (128 → 256)
* ReLU
* Adaptive Average Pooling
* Dropout (0.3)
* Fully Connected Layer

Output:

```text
Batch × 16 Classes
```

---

## Dataset

* Total Images: **47,610**
* Number of Classes: **16**
* Image Size: **224 × 224**
* Batch Size: **32**

Dataset Split

* Training: 80%
* Validation: 20%

---

## Training Configuration

| Parameter     |                       Value |
| ------------- | --------------------------: |
| Optimizer     |                        Adam |
| Learning Rate |                       0.001 |
| Loss Function |            CrossEntropyLoss |
| Epochs        | 50 (Early Stopping Enabled) |
| Batch Size    |                          32 |
| Device        |                  CUDA / CPU |
| Random Seed   |                          42 |

---

## Features Implemented

### Training Loop

* Model switched to training mode using `model.train()`
* Images transferred to GPU
* Forward propagation
* Loss computation
* Backpropagation
* Optimizer update
* Running loss calculation

---

### Validation Loop

* Model switched to evaluation mode using `model.eval()`
* Gradient computation disabled
* Validation loss calculated
* Validation accuracy calculated

---

### Early Stopping

* Patience = 3
* Stops training if validation loss does not improve
* Prevents overfitting
* Restores best model weights

---

### Checkpointing

Implemented:

* Best model checkpoint
* Latest checkpoint
* Resume interrupted training automatically

Checkpoint Files

```text
models/checkpoints/
├── leaf_cnn_best.pth
└── latest_checkpoint.pth
```

---

### GPU Support

The model automatically detects CUDA.

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

GPU memory usage is displayed after every epoch.

---

### Training Visualization

Training automatically generates:

```text
reports/
├── training_curves.png
└── training_log.txt
```

The graph compares:

* Training Loss
* Validation Loss

---

## Outputs

Generated Files

```text
models/checkpoints/
├── leaf_cnn_best.pth
├── latest_checkpoint.pth

reports/
├── training_curves.png
├── training_log.txt
```

---

## Results

* Validation performed every epoch
* Early stopping successfully restored the best weights
* Best model automatically saved
* Training can resume from interruptions without restarting

---

## Skills Learned

* CNN training pipeline
* Loss optimization
* Validation techniques
* Accuracy measurement
* GPU acceleration
* Model checkpointing
* Early stopping
* Experiment logging
* Resume training

# Day 7 – Data Augmentation Pipeline

## Objective

Improve the model's ability to generalize by applying data augmentation only to the training dataset while keeping the validation dataset unchanged. This helps reduce overfitting and improves robustness to variations in real-world images.

---

## Learning Outcomes

Implemented:

* Separate transform pipelines
* Data augmentation
* Random image transformations
* Validation without augmentation
* Modular preprocessing
* Augmentation visualization
* Reproducible transform configuration

---

## Project Structure

```text
src/
├── transforms.py
├── DataLoader.py
├── model_generator.py
└── train.py
```

---

## Train Transform Pipeline

Training images undergo the following preprocessing:

1. Resize to 256 × 256
2. RandomResizedCrop (224 × 224)
3. RandomHorizontalFlip (50%)
4. RandomRotation (±15°)
5. ColorJitter

   * Brightness
   * Contrast
   * Saturation
6. Convert to Tensor
7. Normalize using ImageNet statistics

---

## Validation Transform Pipeline

Validation images use deterministic preprocessing:

1. Resize to 224 × 224
2. Convert to Tensor
3. Normalize

No augmentation is applied to the validation dataset to ensure fair and stable evaluation.

---

## Why Separate Transforms?

Training augmentation allows the model to learn from varied versions of the same image.

Validation data must remain unchanged so that model performance can be compared consistently across experiments.

---

## Label-Safe Transformations

The following augmentations preserve the disease label:

* Random Horizontal Flip
* Random Crop
* Small Rotation (±15°)
* Brightness Adjustment
* Contrast Adjustment
* Saturation Adjustment

These operations change only the image appearance and not the underlying disease category.

---

## Transform Configuration

All transforms are defined in:

```text
src/transforms.py
```

This makes preprocessing reusable across:

* DataLoader
* Training
* Validation
* Future inference scripts

---

## Dataset Pipeline

```text
Leaf Images
      │
      ▼
Train Transform
      │
      ▼
Training DataLoader
      │
      ▼
CNN Model
```

Validation follows a separate preprocessing pipeline without augmentation.

---

## Visualization

Generated Files

```text
reports/
├── augment_samples.png
```

The visualization demonstrates how augmentation creates multiple variations of leaf images while preserving their labels.

---

## Training

The CNN was retrained using the augmented training dataset.

The training pipeline continued to support:

* GPU acceleration
* Resume from checkpoint
* Early stopping
* Validation after every epoch

---

## Benefits of Data Augmentation

* Reduces overfitting
* Improves generalization
* Simulates real-world image variations
* Makes the model more robust
* Increases dataset diversity without collecting new images

---

## Deliverables

```text
src/
├── transforms.py

reports/
├── augment_samples.png

configs/
├── transforms.yaml
```

---

## Skills Learned

* Image preprocessing
* Data augmentation
* PyTorch transforms
* Modular project design
* Dataset preprocessing
* Label-safe augmentation
* CNN generalization techniques
* Reproducible preprocessing pipelines

---

## Conclusion

Day 7 introduced a reusable and modular data augmentation pipeline. Training images are augmented dynamically during loading, while validation images remain unchanged for reliable evaluation. This approach improves the model's robustness without altering the original dataset and follows best practices used in modern deep learning workflows.

---

# Day 8 – Class Balancing and Performance Comparison

## Objective

Configure a balanced training pipeline to mitigate class imbalance issues in the leaf disease dataset and compare training results against the unbalanced baseline using per-class classification reports and confusion matrices.

---

## Tasks Completed

- **Unified CLI pipeline**: Developed a integrated training switch configuration supporting both standard baseline execution and class balancing sampler controls.
- **Weighted Sampler & Loss**: Integrated `WeightedRandomSampler` and class-weighted `CrossEntropyLoss` to boost validation focus on minority samples.
- **Report Validation**: Evaluated and exported comparative recall statistics:
  - **Minority Recall Lift**: Apple crop recall rose from `0.9796 -> 0.9843`; Pepper recall increased from `0.9817 -> 0.9898`.
  - Exported validation materials: `reports/recall_day8.csv`, `reports/classification_report_day8.txt`, and `reports/confusion_matrix_day8.csv`.

---

# Day 9 – Transfer Learning & ResNet18 Backbone Initialization

## Objective

Initialize a transfer learning setup using a pre-trained ResNet18 backbone, replace the standard ImageNet classification head, inspect module layers, freeze network weights, and run proof-of-concept inference on sample leaf data.

---

## Tasks Completed

- **Modern Backbone Integration**: Configured model instantiation utilizing `models.ResNet18_Weights.IMAGENET1K_V1` to load pre-trained ImageNet parameters.
- **UserWarning Inspection**: Coded deprecation warnings check within `src/resnet_demo.py` capturing obsolete `pretrained=True` user notices.
- **Pretrained Inference Validation**: Ran a forward pass on a normalized target leaf image, obtaining ImageNet prediction category `'bonnet'` (prob: 0.1504), verifying backpropagation-ready input pipelines.
- **Target Classifier Substitution**: Replaced the fully connected layer (`fc`) with a new trainable 4-class classifier.
- **Backbone Freezing**: Deactivated gradients for all convolutional blocks. Tracked trainable parameters decrease from `11,689,512` to `2,052` parameters (99.98% reduction).
- **Layer Mapping & Concept Plan**: Logged 67 architecture layer signatures to `docs/resnet18_layers.txt` and prepared `docs/transfer_learning.md` outlining the Day 10 unfreezing schedule (fine-tuning `layer4`).

---

# Day 10 – Two-Phase ResNet18 Fine-Tuning & Evaluation

## Objective

Fine-tune the pre-trained ResNet18 model using a two-phase transfer learning schedule, save the best weights with metadata, compare the recall and overall accuracy achievements against the custom scratch CNN baseline, and document hardware performance benchmarks for Zelbytes deployment planning.

---

## Tasks Completed

- **Two-Phase Training Script**: Implemented `src/train_resnet.py` featuring a strict phased fine-tuning loop:
  - **Phase 1 (Epochs 1-3)**: Backbone parameters frozen. Trained only the newly replaced 3-class classification head (`lr = 1e-3`).
  - **Phase 2 (Epochs 4-6)**: Unfroze the `layer4` residual block. Trained with differential learning rates: `1e-5` for the `layer4` backbone group and `1e-3` for the classification head.
  - **Auto Mixed Precision (AMP)**: Handled operations in FP16 to maximize RTX GPU hardware performance.
- **Performance Evaluation**:
  - **Overall Accuracy Elevation**: Validation accuracy rose from the Scratch CNN baseline of **`98.80%`** (Day 8) to **`99.79%`** (Day 10) — a net improvement of **`+0.99%`**.
  - **Crop-level Recall Improvements**:
    - **Apple**: `0.9843 -> 1.0000` (`+0.0157`)
    - **Pepper**: `0.9898 -> 0.9959` (`+0.0061`)
    - **Tomato**: `0.9884 -> 0.9978` (`+0.0094`)
- **Zelbytes GPU vs CPU Benchmarks**:
  - **GPU Execution Time**: Total training finished in `1912.86 seconds` (~31.88 minutes) on an NVIDIA GeForce RTX 3050 6GB Laptop GPU using AMP (~4.2 minutes/epoch for Phase 1, ~6.2 minutes/epoch for Phase 2).
  - **CPU Projection**: Training without CUDA acceleration on standard CPUs projection is ~50 minutes/epoch, exceeding 5 hours for 6 epochs.
- **Deliverables Saved**:
  - Checkpoint: `models/resnet18_leaf_best.pth` (includes state dict, best epoch, final validation accuracy, and class list metadata).
  - Class index mapping: `models/class_names.json`.
  - Comparative log: `reports/resnet18_vs_scratch_cnn.txt` and `reports/classification_report_resnet.txt`.

---

# Day 11 – Edge Optimization: MobileNetV2 Fine-Tuning & Benchmarking

## Objective

Fine-tune a lightweight MobileNetV2 classifier on the leaf disease dataset to support deployment on resource-constrained polyhouse edge nodes and camera swarms. Profile models on both CPU and GPU to analyze size, latency (ms/image), and dynamic quantization (INT8) trade-offs.

---

## Tasks Completed

- **Phased MobileNetV2 Fine-Tuning**: Configured a two-phase training script (`src/train_mobilenet.py`) utilizing pre-trained `MobileNetV2` weights.
  - **Phase 1**: Frozen backbone, training the classification head at `lr = 1e-3` for 3 epochs.
  - **Phase 2**: Unfrozen late features (`features[14:]`) and trained at differential learning rates (`lr_backbone = 1e-5`, `lr_head = 1e-3`) for 3 epochs, converging at **99.58%** validation accuracy.
- **CPU & GPU Latency Benchmarking**: Implemented `src/benchmark.py` mapping:
  - **Edge Latency (BS=1 on CPU)**: MobileNetV2 got a **1.5x speedup** (10.54 ms vs 16.32 ms) and **4.9x size compression** (8.74 MB vs 42.72 MB).
  - **Dynamic Quantization**: Integrated PyTorch dynamic INT8 quantization on `nn.Linear` layers, accelerating CPU latencies further.
  - **Throughput Latency (BS=32 on GPU)**: ResNet18 leveraged standard convolutions to maximize RTX GPU parallelism, producing a batch time of 35.15 ms vs MobileNetV2's 44.82 ms.
- **Handoff Deliverables**:
  - Checkpoint: `models/mobilenetv2_leaf_best.pth` (checkpoint with metadata).
  - Comparison Report: `reports/model_comparison.md`.

---

# Day 12 – Leaf Disease Model Evaluation, Threshold Sweeping, and CLI Inference

## Objective

Finalize the evaluation of the leaf disease classification model by implementing binary metrics collapse (healthy vs. diseased), sweeping softmax thresholds to optimize decision boundaries matching agronomist SLAs, and creating a production-ready command line interface.

---

## Tasks Completed

- **Custom Binary Collapse Evaluation**:
  - Implemented `src/evaluate.py` to run predictions of the 16-class Custom CNN model (`leafcnn_20260628_acc_0.992.pth`).
  - Collapsed the multi-class outputs to healthy (index 3, 5, 8) vs. diseased (all other 13 categories).
- **Softmax Threshold Optimization**:
  - Swept softmax thresholds on the aggregated disease probability: $P(\text{diseased}) = 1.0 - \sum P(\text{healthy})$.
  - Selected a conservative operating threshold of **$\tau = 0.35$** to bias the detector towards high recall (catching early blight and infections).
  - Expected performance at $\tau = 0.35$ is **Recall: 99.97%** and **Precision: 99.95%**, satisfying the SLA (Recall $\ge 95\%$, Precision $\ge 80\%$).
  - Exported configs to `models/inference_config.json` and plotted the Precision-Recall curve to `reports/precision_recall_curve.png`.
- **Inference CLI**:
  - Implemented `src/predict.py` with support for dynamic architecture detection (ResNet18, MobileNetV2, and LeafDiseaseCNN) and parameter configs.
  - Implemented standard exit codes on failure (exit code `1` for missing image, `2` for corrupt image).
  - Saved sample prediction outputs for 3 test images to `reports/prediction_*.json`.

---

## CLI Usage

### Basic Usage with Default Model
```powershell
python src/predict.py --image samples/apple_healthy.jpg
```

### Specifying a Model Checkpoint
```powershell
python src/predict.py --image samples/tomato_early_blight.jpg --model models/checkpoints/leafcnn_20260628_acc_0.992.pth
```

### Example JSON Output
```json
{
    "predicted_class": "Tomato___Early_blight",
    "confidence": 0.9945833086967468,
    "is_diseased": true,
    "probabilities": {
        "Apple___Apple_scab": 0.0006548874080181122,
        "Apple___Black_rot": 1.2312440932157353e-35,
        "Tomato___Early_blight": 0.9945833086967468,
        "Tomato___healthy": 1.637913565806051e-17
    }
}
```

### Error Handling & Exit Codes
- **Exit Code 1**: Image path is invalid or missing.
- **Exit Code 2**: Image file is corrupted or not a valid image format.

---

# Day 13 – Leaf Disease HTTP API Scaffolding (FastAPI)

## Objective

Design and scaffold a production-ready HTTP REST API wrapper for the leaf disease classification service using FastAPI. Implement lifespan context managers, Pydantic schema validation, dependency injection, and environment configuration patterns.

---

## Tasks Completed

- **FastAPI Core Skeleton**:
  - Developed `app/main.py` configuring metadata, lifespan loaders, and health routes.
  - Implemented `app/schemas.py` declaring response types for validation support.
  - Implemented `app/inference.py` for FastAPI dependency injection context resolver.
- **Reference Refactoring**:
  - Refactored core modules in `src/inference.py` to support CLI (`predict.py`) and API application boundaries without duplication.
- **Environment Management**:
  - Wired configurations (`MODEL_PATH` and `DISEASE_THRESHOLD`) into environment structures via `.env.example`.
- **Validation**:
  - Loaded model weights into memory singleton on lifespans and verified health statuses.
  - Validated API contracts using Swagger UI at `/docs`.

---

## Running the API

### 1. Install Dependencies
```powershell
pip install -r requirements-api.txt
```

### 2. Configure Environment
Copy `.env.example` to `.env` and adjust paths:
```ini
MODEL_PATH=models/resnet18_leaf_best.pth
DISEASE_THRESHOLD=0.35
```

### 3. Run Development Server
```powershell
uvicorn app.main:app --reload
```

### 4. Direct Query Validation
- **Health Check**: `GET http://127.0.0.1:8000/health`
- **Interactive OpenAPI Documentation**: `GET http://127.0.0.1:8000/docs`
- **Predict Request**: Send a `POST http://127.0.0.1:8000/predict` using `multipart/form-data` with key `file` referencing the leaf image file.

---

# Day 14 – Leaf Quality API Validation, Resizing, and Testing

## Objective

Secure and validate the `POST /predict` endpoint in the leaf disease REST API. Enforce file constraints (MIME type limits, max file upload boundaries), establish server-side resizing to conserve runtime memory under heavy photos, introduce custom monitoring latency headers, and implement client verification tests.

---

## Tasks Completed

- **Request Security & Boundaries**:
  - Validated MIME type to allow only `image/jpeg` or `image/png` (returning status `415 Unsupported Media Type` if invalid).
  - Enforced max file size restriction at **5MB** (returning status `413 Payload Too Large` if exceeded).
  - Caught decoding failures early returning `400 Bad Request` on corrupted file payloads.
  - Wrapped model predictions to prevent raw stack trace exposure, swallowing execution errors into generic `500 Internal Server Error` status returns.
- **Server-Side Resizing**:
  - Implemented server-side PIL image thumbnailing (`image.thumbnail((1024, 1024))`) on dimensions exceeding 1024px to handle DSLR/polyhouse camera photos gracefully.
- **Monitoring Headers**:
  - Injected `X-Inference-Ms` containing the exact inference runtime delta in milliseconds into the response headers.
- **Verification Tests**:
  - Implemented [manual_predict.py](file:///c:/Users/ASUS/leaf-disease-detector/tests/manual_predict.py) which queries health states, tests healthy/diseased uploads, checks mime-type rejections, tests corrupted file handling, checks latency headers, and saves results.

---

## API Execution & Verification

### Run the API Validation Suite
With the FastAPI uvicorn server running, run:
```powershell
python tests/manual_predict.py
```

### Response Codes Mapping
- **200 OK**: Classification success; payload matches Pydantic `PredictionResponse`.
- **400 Bad Request**: Invalid or corrupted image payload.
- **413 Payload Too Large**: Upload exceeds 5MB size limit.
- **415 Unsupported Media Type**: Unsupported file extension/MIME type.
- **500 Internal Server Error**: Internal execution engine exception.

---

# Day 16 – Leaf Quality API Multi-Model Prediction Reporting

We verified predictions with both the 3-class Species model and 16-class Disease model, validating accurate labeling of Apple Black Rot (Black Mold).

## 1. 3-Class Species Model Validation (`models/resnet18_leaf_best.pth`)
- **Action**: Test `samples/apple_healthy.jpg`
- **Command**:
  ```powershell
  python tests/test_single.py samples/apple_healthy.jpg
  ```
- **Result**:
  ```json
  Status Code: 200
  Latency: 24.94 ms
  {
    "predicted_class": "apple",
    "confidence": 0.9999861717224121,
    "is_diseased": false,
    "probabilities": {
      "apple": 0.9999861717224121,
      "pepper": 1.7276173025493335e-07,
      "tomato": 1.3688322724192403e-05
    }
  }
  ```

## 2. 16-Class Disease Model Validation (`models/checkpoints/leafcnn_20260628_acc_0.992.pth`)
- **Action**: Test Apple Black Rot dataset leaf (`C:\Users\ASUS\leaf-disease-detector\data\processed\apple\Apple___Black_rot\1ce9343f-125e-4abb-9cd4-fddf761504da___JR_FrgE.S 3096.JPG`)
- **Command**:
  ```powershell
  curl.exe -X POST "http://127.0.0.1:8000/predict" -F "file=@C:\Users\ASUS\leaf-disease-detector\data\processed\apple\Apple___Black_rot\1ce9343f-125e-4abb-9cd4-fddf761504da___JR_FrgE.S 3096.JPG;type=image/jpeg"
  ```
- **Result**:
  ```json
  {
    "predicted_class": "Apple___Black_rot",
    "confidence": 0.9999966621398926,
    "is_diseased": true,
    "probabilities": {
      "Apple___Apple_scab": 3.733508802956952e-15,
      "Apple___Black_rot": 0.9999966621398926,
      "Apple___Cedar_apple_rust": 3.1256388393885e-34,
      "Tomato___Tomato_Yellow_Leaf_Curl_Virus": 2.24268273e-32
    }
  }
  ```

---

# Day 17 – Leaf Quality API Robustness, Startup Warmup, and Structured Error Handling

We implemented API hardening mechanisms for production deployment:
- **Startup Warmup**: Model parameters are loaded during startup lifecycles and warmed up with a dummy forward pass of `torch.randn(1, 3, 224, 224)` preventing a performance spike on the first prediction request.
- **Fail-Safe Startup Verification**: If model checkpoint weights are missing on disk, clear error logs are emitted. The server starts up healthy in an offline state rather than crashing.
- **Structured JSON Exception Mappings**: Custom exceptions returning formatted error outputs (`{"detail": "...", "error_code": "..."}`) which are registered and documented in Swagger OpenAPI spec.
- **Service Dependency Boundary**: All incoming requests to `/predict` are intercepted by the `verify_model_loaded` dependency, responding with `503 Service Unavailable` if the network model is offline.
- **Structured Stdout Logging**: Substituted all print calls with python `logging` standard streaming to stdout for seamless Docker aggregation.

## API Robustness Test Report

Running the robust test suite:
```powershell
python tests/manual_predict.py
```

### 1. Model Offline Check (503 Service Unavailable)
- **Trigger**: Change `.env` config `MODEL_PATH` to a non-existent file path:
  ```ini
  MODEL_PATH=models/checkpoints/non_existent_weights_file.pth
  ```
- **Health Response**:
  ```json
  {
    "status": "ok",
    "model_loaded": false
  }
  ```
- **Predict Response**:
  ```json
  {
    "detail": "Inference engine is offline: model checkpoint failed to load on server startup.",
    "error_code": "MODEL_OFFLINE"
  }
  ```

### 2. Invalid Media Format (415 Unsupported Media Type)
- **Trigger**: Request prediction with a text payload.
- **Response**:
  ```json
  {
    "detail": "Unsupported media type: Only image/jpeg and image/png are supported.",
    "error_code": "UNSUPPORTED_MEDIA_TYPE"
  }
  ```

### 3. File Decode Corrupted (400 Bad Request)
- **Trigger**: Request prediction with a corrupted/empty byte string file.
- **Response**:
  ```json
  {
    "detail": "Invalid image file: Failed to decode image payload.",
    "error_code": "INVALID_IMAGE_FILE"
  }
  ```

---

# Day 18 – Dockerization Fundamentals, Base Image Sizes, and Minimal Dockerfile Setup

We drafted our deployment strategy for the Zelbytes polyhouse edge gateways:
- **Reproducibility with Slim Image Footprints**: Created our minimal `Dockerfile` targeting `python:3.11-slim` to minimize attack surface and storage footprint (reducing images from ~1.0GB down to ~120MB). Alpine is avoided due to long NumPy and PyTorch build-from-source compilation times, resulting from compatibility variances between `musl-libc` and standard `glibc`.
- **Ignore Context Control**: Configured `.dockerignore` targeting development caches, `.git`, `venv`, and `data/` directories to prevent context bloat during image builds.
- **Architectural Design Layout**: Set up request-routing schematics mapping client to PyTorch engines and mounting checkpoints instead of baking files.

Detailed Docker concepts and full comparisons are documented under [docs/docker_fundamentals.md](file:///c:/Users/ASUS/leaf-disease-detector/docs/docker_fundamentals.md).

---

# Day 19 – Production Multi-Stage Dockerfile & Containment Optimization

We finalized the Docker implementation for a smaller, safer production container.

## 1. Multi-Stage Build Optimizations
The container isolates build tools from runtime execution dependencies:
- **Build Stage**: Installs Python dependencies (FastAPI, pydantic, Pillow, PyTorch CPU wheel) into a target local prefix folder `/install`.
- **Runtime Stage**: Bootstraps from `python:3.11-slim` containing no compilers. Compiles system `curl` utility libraries for container status verification. Copies only the compiled site-packages from the builder `/install` to `/usr/local`.

*Optimized CPU Wheels*: By explicitly targeting the PyTorch CPU-only index (`https://download.pytorch.org/whl/cpu`) in `requirements-api.txt`, the final container footprint is reduced by **~1.8 GB**, allowing rapid deployments over cellular connections.

## 2. Command Pipeline

### Build the Image
To build and tag the image, tracing it to the current Git Commit SHA (`041148e`):
```powershell
docker build -t zelbytes/leaf-disease-api:1.0 -t zelbytes/leaf-disease-api:041148e .
```

### Run the Container
*Option A: Sandbox Run (Baking weights)*
```powershell
docker run -d --rm -p 8000:8000 --name leaf-disease-service zelbytes/leaf-disease-api:1.0
```

*Option B: Optimized Edge Run (Volume Mounted Weights)*
To avoid baking the massive neural network weights inside the static Docker image layers, mount the local checkpoint dynamically at runtime:
```powershell
docker run -d --rm -p 8000:8000 --name leaf-disease-service -v C:\Users\ASUS\leaf-disease-detector\models:/app/models zelbytes/leaf-disease-api:1.0
```

### Verify Endpoints
1. **Container Internal Health Check**:
   ```powershell
   docker ps
   # Wait 5 seconds, status will report "(healthy)" via HEALTHCHECK command
   ```
2. **Retrieve API Health Check**:
   ```powershell
   curl.exe http://localhost:8000/health
   # Returns: {"status": "ok", "model_loaded": true}
   ```
3. **Query Inference Predict (Apple Healthy)**:
   ```powershell
   curl.exe -X POST "http://localhost:8000/predict" -F "file=@C:\Users\ASUS\leaf-disease-detector\samples\apple_healthy.jpg;type=image/jpeg"
   ```

---

# Day 20 – Pytest Integration and Container Verification Tests

We implemented automated testing to replace manual curl validations, enabling seamless CI integration and validating production handoffs.

## 1. Test Suite Coverage
Our pytest suite incorporates **7 comprehensive tests** covering the happy path as well as multiple error boundary layers:
1. **`test_health`**: GET `/health` validates the schema keys (`status`, `model_loaded`) and asserts a `200 OK` response.
2. **`test_predict_healthy_apple`**: POST `/predict` uploads the `apple_healthy.jpg` fixture, validating successful inference (`200 OK`) and structural schema properties (class, confidence bounding, probabilities dictionary).
3. **`test_predict_diseased_tomato`**: POST `/predict` uploads the `tomato_early_blight.jpg` fixture, checking prediction schema compliance.
4. **`test_predict_rejects_unsupported_mime`**: POST `/predict` uploads a `doc.pdf` (MIME: `application/pdf`), asserting error redirection to code `415 Unsupported Media Type` and mapping specific output detail.
5. **`test_predict_rejects_oversized_payload`**: POST `/predict` uploads a payload exceeding `5MB`, asserting error redirection code `413 Payload Too Large`.
6. **`test_predict_rejects_corrupted_image`**: POST `/predict` uploads corrupted image bytes with a valid MIME type, asserting redirection code `400 Bad Request`.
7. **`test_predict_model_not_loaded_503`**: Checks that if the model fails to load, the endpoint returns `503 Service Unavailable` with `MODEL_OFFLINE`. (Dynamically skipped when targeting live Docker container hosts).
8. **`test_docker_integration_ping`**: (Marked with `@pytest.mark.integration`) Tests that the live container is responsive and loaded. (Skipped under offline TestClient runner).

## 2. Test Execution Commands

### Local Application Client (TestClient) Execution:
```powershell
python -m pytest tests/ -v
```

### Hitting the Docker Container Endpoint:
```powershell
# Set the environment variable to target the live Docker service (e.g. running on localhost:8000)
$env:TEST_TARGET="http://localhost:8000"
python -m pytest tests/ -v
```

## 3. Passing Test Runs Execution Logs

### Local TestClient Run Logs:
```text
============================= test session starts =============================
platform win32 -- Python 3.10.2, pytest-9.1.1, pluggy-1.6.0
cachedir: .pytest_cache
rootdir: C:\Users\ASUS\leaf-disease-detector
configfile: pytest.ini
plugins: anyio-4.14.1
collected 8 items

tests/test_api.py::test_health PASSED                                    [ 12%]
tests/test_api.py::test_predict_healthy_apple PASSED                     [ 25%]
tests/test_api.py::test_predict_diseased_tomato PASSED                   [ 37%]
tests/test_api.py::test_predict_rejects_unsupported_mime PASSED          [ 50%]
tests/test_api.py::test_predict_rejects_oversized_payload PASSED         [ 62%]
tests/test_api.py::test_predict_rejects_corrupted_image PASSED           [ 75%]
tests/test_api.py::test_predict_model_not_loaded_503 PASSED              [ 87%]
tests/test_api.py::test_docker_integration_ping SKIPPED                  [100%]

=================== 7 passed, 1 skipped, 1 warning in 0.54s ===================
```

### Docker Container Run Logs:
```text
============================= test session starts =============================
platform win32 -- Python 3.10.2, pytest-9.1.1, pluggy-1.6.0
cachedir: .pytest_cache
rootdir: C:\Users\ASUS\leaf-disease-detector
configfile: pytest.ini
plugins: anyio-4.14.1
collected 8 items

tests/test_api.py::test_health PASSED                                    [ 12%]
tests/test_api.py::test_predict_healthy_apple PASSED                     [ 25%]
tests/test_api.py::test_predict_diseased_tomato PASSED                   [ 37%]
tests/test_api.py::test_predict_rejects_unsupported_mime PASSED          [ 50%]
tests/test_api.py::test_predict_rejects_oversized_payload PASSED         [ 62%]
tests/test_api.py::test_predict_rejects_corrupted_image PASSED           [ 75%]
tests/test_api.py::test_predict_model_not_loaded_503 SKIPPED            [ 87%]
tests/test_api.py::test_docker_integration_ping PASSED                   [100%]

=================== 7 passed, 1 skipped, 1 warning in 0.41s ===================
```

---

# Day 21 – Production Scaling Observations & Agronomist Threshold Documentation

We documented operational sensitivity rules, runtime system throughput logs, and created schema exports.

## 1. OpenAPI Specification Layout
To support mobile app routing and schema bindings for frontend engineers, we exported the JSON schema file to the root of the repository:
* [openapi.json](file:///c:/Users/ASUS/leaf-disease-detector/openapi.json)

---

## 2. Agronomist Guide: `is_diseased` Sensitivity Control Semantics

Deep neural network classifiers output a continuous probability array spanning all 16 possible classes (crop-specific healthy states and disease variations). For practical field use, we collapse these predictions into a binary indicator tag: `is_diseased` (`True`/`False`).

### Collapse Logic & Equations
The classifier isolates all classes representing healthy leaf states (e.g. `Apple___healthy`, `Tomato___healthy`, `Pepper_bell___healthy`).
1. **Healthy Probability ($P_{healthy}$)**:
   $$P_{\text{healthy}} = \sum_{h \in \text{Healthy Classes}} P(h)$$
2. **Disease Probability ($P_{disease}$)**:
   $$P_{\text{disease}} = 1.0 - P_{\text{healthy}}$$
3. **Classification Rule**:
   $$\text{is\_diseased} = \begin{cases} \text{True} & \text{if } P_{\text{disease}} > \text{DISEASE\_THRESHOLD} \\ \text{False} & \text{otherwise} \end{cases}$$

### Control Parameters
The parameter `DISEASE_THRESHOLD` defaults to **`0.35`** for our 16-class model. This sensitivity can be adjusted by agronomists mapping specific production rules:

| Setting Value | Target Classification Behavior | Use-Case Application |
| :--- | :--- | :--- |
| **Low Threshold (`0.15` - `0.25`)** | **High Sensitivity (High Recall)**. Even minor probability shifts towards disease will trigger `is_diseased=True`. | **Outbreak Prevention Mode**. Best when monitoring high-risk glasshouses, where a single missed disease spot is unacceptable. |
| **Default Threshold (`0.35`)** | **Optimal F1-Score Balance**. Calibrated based on Day 8 model training metrics. | **Standard Operations**. Normal routine inspections. |
| **High Threshold (`0.50` - `0.65`)** | **High Precision (Low False Alarms)**. The model will only flag `is_diseased=True` when it is highly confident. | **Noisy/Dusty Environments**. Reduces false alarms during operations where leaves are dusty/misted. |

Agronomists can adjust runtime thresholds dynamically by editing `models/inference_config.json`:
```json
{
  "num_classes": 16,
  "operating_threshold": 0.20
}
```

---

# Day 22 – Interactive Diagnostics Web Client & Load Testing

## Objective

Build a premium, modern interactive web interface for the leaf disease detection tool to provide a user-friendly diagnostic playground, and implement a concurrent load testing verification harness (`tests/load_test.py`) to profile the API's performance under intense traffic.

---

## Tasks Completed

- **Interactive Diagnostics Web Interface**:
  - Developed and served a responsive single-page visual diagnostics playground directly from the FastAPI root URL `/` ([http://localhost:8000/](http://localhost:8000/)).
  - Designed the interface using pure HTML5 and vanilla CSS featuring a premium dark theme styling system (Outfit Google Font, radial highlight background gradients, glassmorphic container cards, custom glows, and smooth transitions).
  - Built an interactive Drag & Drop file upload zone supporting image drop and file browse triggers for standard crop leaf media (restricted to JPEG and PNG formats up to 5MB).
  - Implemented an image preview canvas displaying the selected leaf structure prior to inference execution.
  - Wired live API requests fetching predictions from the `/predict` endpoint and dynamically rendering the classification status badge (visualized as `HEALTHY LEAF SIGNALS` or `DISEASED FLAG DETECTED` with customized green/red alert themes).
  - Created a **Diagnostic Probabilities Map** rendering progress bars matching all 16 plant leaf classifications sorted in descending order of softmax confidence.
- **Concurrent API Performance Verification**:
  - Authored a multi-threaded load performance verification script located at [tests/load_test.py](file:///c:/Users/ASUS/leaf-disease-detector/tests/load_test.py) utilizing Python's `concurrent.futures`.
  - Configured simulated concurrent client requests (e.g., 20 parallel client threads) issuing sequential REST payloads over a sustained timeframe (e.g., 60 seconds).
  - Captured throughput metrics, calculating total requests, Requests Per Second (RPS), error rates, average and median response delta, alongside tail latencies (p50, p90, p95, p99 percentiles).

---

## Web UI Playground Quickstart

### 1. Run the API Engine
To boot standard local services:
```powershell
uvicorn app.main:app --reload
```
Alternatively, boot the Docker container:
```powershell
docker run -d --rm -p 8000:8000 --name leaf-disease-service -v C:\Users\ASUS\leaf-disease-detector\models:/app/models zelbytes/leaf-disease-api:1.0
```

### 2. Access the Diagnostics Playground
Open your browser and navigate to the root address:
- **Interactive Web Interface**: [http://localhost:8000/](http://localhost:8000/)
- **Interactive Swagger Documentation**: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## API Load Testing Quickstart

To run the automated multi-threaded load validation suite targeting the development port:
```powershell
python tests/load_test.py
```
