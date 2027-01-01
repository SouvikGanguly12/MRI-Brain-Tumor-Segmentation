# MRI Brain Tumor Segmentation Using Deep Learning

A deep-learning project that uses a **2D U-Net model** to segment potential brain-tumor regions from multi-modal brain MRI scans. The project includes a PyTorch training workflow and a Streamlit web application for uploading MRI volumes, generating a segmentation prediction, and visualizing the result.

> **Project status:** The model has been trained, and the Streamlit application is the inference interface. The current application implementation predicts the **middle 2D slice** of the uploaded MRI volumes. It does **not** yet generate a complete 3D tumor segmentation. See [Current limitations](#current-limitations) before using it.

> **Medical disclaimer:** This is an educational/research prototype, not a clinically validated medical device. It must not be used to diagnose, treat, or make decisions about a patient. Predictions must not replace review by a qualified radiologist or other medical professional.

---

## Table of contents

- [Project overview](#project-overview)
- [Problem this project addresses](#problem-this-project-addresses)
- [How it works](#how-it-works)
- [Features](#features)
- [MRI modalities](#mri-modalities)
- [Dataset](#dataset)
- [Model and training](#model-and-training)
- [Technology stack](#technology-stack)
- [Project structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Model files](#model-files)
- [Run the application](#run-the-application)
- [Using the application](#using-the-application)
- [Expected input data](#expected-input-data)
- [Output and interpretation](#output-and-interpretation)
- [Evaluation metrics](#evaluation-metrics)
- [Troubleshooting](#troubleshooting)
- [Current limitations](#current-limitations)
- [Future improvements](#future-improvements)
- [Responsible use](#responsible-use)
- [Acknowledgements](#acknowledgements)

---

## Project overview

Brain MRI scans contain complementary information about brain anatomy and abnormal tissue. This project explores how deep learning can assist with one specific image-analysis task: **segmentation**, or marking the pixels that the model predicts belong to a tumor region.

The system takes four MRI modalities from the **same patient** as input:

1. FLAIR
2. T1
3. T1ce (T1-weighted contrast-enhanced)
4. T2

The four volumes are preprocessed and supplied as the four input channels of a trained U-Net. The model returns a binary prediction mask for the slice being processed. The Streamlit interface displays the original scan, the predicted mask, and an overlay to make the prediction easier to inspect.

### Main objective

> To build a deep-learning-based brain MRI segmentation prototype that uses four MRI modalities and a U-Net architecture to identify and visualize potential whole-tumor regions through an interactive Streamlit application.

## Problem this project addresses

Manually outlining regions of interest in medical images can be time-consuming and requires specialist knowledge. This project investigates an automated segmentation workflow that can produce a preliminary region mask from MRI data.

The system is designed to **highlight image regions for research and demonstration**. It does not determine whether a person has cancer, classify a tumor, recommend treatment, or provide a clinical diagnosis.

## How it works

```text
Four MRI volumes from one patient
       │
       ├── FLAIR (.nii / .nii.gz)
       ├── T1    (.nii / .nii.gz)
       ├── T1ce  (.nii / .nii.gz)
       └── T2    (.nii / .nii.gz)
                  │
                  ▼
       Load and validate the MRI volumes
                  │
                  ▼
       Preprocess each modality
       - Intensity normalization
       - Select the slice to process
       - Resize to 128 × 128
       - Arrange channels in training order
                  │
                  ▼
       Trained 2D U-Net (PyTorch)
                  │
                  ▼
       Sigmoid probability + threshold
                  │
                  ▼
       Binary whole-tumor prediction mask
                  │
                  ▼
       Streamlit results
       - Original FLAIR slice
       - Predicted mask
       - Tumor overlay
```

## Features

- **Four-modality MRI input:** accepts FLAIR, T1, T1ce, and T2 NIfTI volumes.
- **NIfTI support:** works with `.nii` and `.nii.gz` files.
- **Deep-learning inference:** loads a trained PyTorch U-Net checkpoint.
- **Preprocessing pipeline:** normalizes MRI intensities and resizes the selected 2D slice to the model's expected input size.
- **Whole-tumor segmentation:** produces a binary mask in which foreground represents the model-predicted whole-tumor region.
- **Visual comparison:** displays the original FLAIR slice, predicted mask, and an overlay.
- **Hardware selection:** uses CUDA when available and otherwise runs on CPU.
- **Configurable model metadata:** reads the model configuration JSON alongside the checkpoint.

The exact feature set depends on the version of `app.py` in the repository. For example, the starter implementation described here processes the middle slice and displays the result; it does not yet provide a full-volume 3D result or a NIfTI mask export workflow.

## MRI modalities

All four scans must belong to **the same patient and the same MRI study**. They provide complementary image information.

| Modality | Description | Why it is used |
|---|---|---|
| FLAIR | Fluid-attenuated inversion recovery | Helps show edema and other abnormal tissue while suppressing much of the cerebrospinal-fluid signal. |
| T1 | T1-weighted MRI | Provides anatomical and structural information. |
| T1ce | Contrast-enhanced T1-weighted MRI | Can show regions that enhance after contrast administration. |
| T2 | T2-weighted MRI | Provides information about fluid-rich tissue and abnormalities. |

**Required channel order:** `FLAIR → T1 → T1ce → T2`. The order must be identical to the order used during model training.

## Dataset

The project uses the **BraTS 2020 (Brain Tumor Segmentation Challenge 2020)** dataset for model development.

- Dataset page: [BraTS2020 Training and Validation on Kaggle](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation)
- Dataset files are NIfTI MRI volumes, commonly named with modality suffixes such as `_flair`, `_t1`, `_t1ce`, `_t2`, and (for labelled training cases) `_seg`.
- For model training and validation, use patients with available ground-truth segmentation masks.
- For a Streamlit prediction, upload only the four MRI modality files. A ground-truth `_seg` file is not required for inference.

### Important dataset rule

Choose the four files from **one patient folder**. Do not combine modalities from different patients. The volumes should have matching dimensions and spatial alignment. Matching array shapes alone does not guarantee matching orientation or alignment, so the source dataset's corresponding files should be used together.

## Model and training

| Item | Current project configuration |
|---|---|
| Framework | PyTorch |
| Architecture | 2D U-Net |
| Input channels | 4 (FLAIR, T1, T1ce, T2) |
| Output channels | 1 |
| Input slice size | 128 × 128 pixels |
| Segmentation task | Binary whole-tumor segmentation |
| Target mapping | BraTS labels 1, 2, and 4 are combined as tumor (1); background is 0 |
| Loss | Binary cross-entropy with logits + Dice loss |
| Optimizer | Adam |
| Reported training metrics | Dice, IoU, precision, and recall |

The training workflow was designed to run in Google Colab with the BraTS2020 data. It uses patient-level train/validation splitting to reduce the risk of slices from the same patient appearing in both sets. MRI volumes are loaded lazily to reduce memory usage.

### Training workflow summary

1. Download and locate the labelled BraTS2020 patient folders.
2. Split patients into training and validation groups.
3. Load the four modalities and segmentation mask for each labelled patient.
4. Convert the multi-class segmentation labels into a binary whole-tumor mask.
5. Extract 2D slices, normalize the modalities, and resize the slices and masks to `128 × 128`.
6. Train the U-Net and evaluate it on the held-out validation patients.
7. Save the best checkpoint and its JSON configuration.

For reproducibility, keep the training notebook, preprocessing logic, model definition, and configuration with the project. The model architecture and preprocessing used by the Streamlit app must match the training workflow exactly.

## Technology stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Model definition, training, and inference |
| U-Net | Image segmentation architecture |
| BraTS2020 | Brain MRI dataset |
| NiBabel | Reading NIfTI (`.nii` / `.nii.gz`) files |
| NumPy | Numerical operations and image arrays |
| Matplotlib | Displaying MRI slices and segmentation overlays |
| Streamlit | Interactive web interface |

## Project structure

The application is expected to follow a structure similar to this:

```text
brain-tumor-segmentation/
│
├── app.py                         # Streamlit application
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
│
├── models/
│   ├── brain_tumor_unet.pth        # Trained PyTorch checkpoint
│   └── model_config.json           # Model and preprocessing metadata
│
├── utils/
│   ├── __init__.py
│   ├── model.py                    # U-Net definition
│   └── preprocessing.py            # NIfTI loading and preprocessing
│
└── outputs/                        # Optional local output directory
```

Do not commit private dataset files, Kaggle credentials, or large model files to a public repository unless you have checked the dataset licence, repository policy, and file-size limits. A Git LFS or release asset workflow may be more suitable for a large checkpoint.

## Requirements

- Python 3.10 or 3.11 is recommended for a straightforward environment setup.
- `pip`
- A CPU or NVIDIA GPU. A GPU is helpful but not mandatory for inference.
- The trained model checkpoint and its matching JSON configuration.
- Four corresponding MRI modality volumes in NIfTI format for prediction.

The PyTorch installation command can differ depending on the operating system and CUDA version. Use the official [PyTorch installation selector](https://pytorch.org/get-started/locally/) if you need a CUDA-specific build.

## Installation

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd brain-tumor-segmentation
```

Replace `<your-repository-url>` with the URL of your Git repository.

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install PyTorch

Install a PyTorch build appropriate for your machine using the [official PyTorch selector](https://pytorch.org/get-started/locally/).

### 4. Install the remaining dependencies

Create or use `requirements.txt`:

```text
streamlit
numpy
nibabel
matplotlib
scipy
pillow
```

Then run:

```bash
pip install -r requirements.txt
```

If `torch` is not already installed, install it separately using the official command for your environment.

## Model files

Place the trained files in the `models/` directory:

```text
models/
├── brain_tumor_unet.pth
└── model_config.json
```

The application implementation expects a PyTorch checkpoint containing a `model_state_dict` entry, similar to:

```python
{
    "model_state_dict": ...,
    "best_dice": ...,
    "image_size": 128,
    "modalities": ["flair", "t1", "t1ce", "t2"],
    "threshold": 0.5,
    "architecture": "UNet",
    "segmentation": "whole_tumor"
}
```

The JSON configuration should describe the same model and preprocessing settings. The precise keys must match the loader implemented in `app.py`.

**Critical compatibility requirement:** `utils/model.py` must contain the exact U-Net layer structure used to train the saved checkpoint. Matching only the class name or number of input channels is not enough. If the layer names, channel counts, or layer definitions differ, PyTorch will not load the checkpoint correctly. Likewise, do not change the modality order, normalization, image size, interpolation mode, or prediction threshold without checking how the model was trained.

## Run the application

From the project root, run:

```bash
streamlit run app.py
```

Streamlit will print a local URL in the terminal (usually `http://localhost:8501`). Open that address in your browser.

To stop the app, press `Ctrl + C` in the terminal.

## Using the application

1. Start the Streamlit application.
2. In the sidebar, locate the four MRI upload controls.
3. Upload the patient's FLAIR file in the FLAIR control.
4. Upload the corresponding T1, T1ce, and T2 files in their matching controls.
5. Confirm that all four files came from the same patient and study.
6. Select **Start Tumor Segmentation**.
7. Wait for the scans to load and the model to complete inference.
8. Inspect the original FLAIR slice, predicted mask, and overlay.

### Example filenames

A BraTS2020 patient folder may contain filenames resembling:

```text
BraTS20_Training_001_flair.nii.gz
BraTS20_Training_001_t1.nii.gz
BraTS20_Training_001_t1ce.nii.gz
BraTS20_Training_001_t2.nii.gz
BraTS20_Training_001_seg.nii.gz
```

For inference, upload the first four modality files. The `_seg.nii.gz` file is a ground-truth annotation and is not an input to the prediction application.

## Expected input data

- **File formats:** `.nii` or `.nii.gz`.
- **Dimensions:** 3D MRI volumes.
- **Modalities:** exactly one FLAIR, one T1, one T1ce, and one T2 volume.
- **Patient consistency:** all four volumes must come from the same patient and MRI study.
- **Spatial consistency:** volumes should share the same dimensions, orientation, voxel spacing, and alignment.
- **Preprocessing consistency:** the input pipeline must reproduce the preprocessing used during training.

The app's initial validation checks for 3D inputs and matching array shapes. For robust medical-image handling, orientation and affine alignment should also be checked before inference.

## Output and interpretation

The current application displays three panels:

| Display | Meaning |
|---|---|
| Original FLAIR | The selected original FLAIR MRI slice. |
| Predicted mask | The binary segmentation predicted by the model. |
| Tumor overlay | The predicted mask displayed over the FLAIR image for visual inspection. |

The model produces a probability map using a sigmoid activation. A threshold (currently `0.5` in the starter inference code) converts probabilities into a binary mask. The threshold should remain consistent with the value selected or evaluated during model development.

A white/foreground pixel means the model classified that pixel as part of the target whole-tumor region. It is a model prediction, not confirmation that tumor is present.

## Evaluation metrics

The training workflow tracks the following metrics:

- **Dice coefficient:** measures overlap between the predicted mask and the ground-truth mask. A higher score indicates greater overlap.
- **Intersection over Union (IoU):** measures the intersection divided by the union of the predicted and ground-truth regions.
- **Precision:** among pixels predicted as tumor, measures the fraction that are tumor in the ground truth.
- **Recall:** among ground-truth tumor pixels, measures the fraction identified by the model.

Report the actual validation results produced by your training run in your project presentation or experiment notes. Do not claim a performance score in this README unless it is supported by the saved training logs and evaluation results.

## Troubleshooting

| Problem | What to check |
|---|---|
| `FileNotFoundError` for the checkpoint | Confirm that `models/brain_tumor_unet.pth` exists and that you launched Streamlit from the project root. |
| Configuration JSON not found | Confirm that `models/model_config.json` exists and contains valid JSON. |
| `Missing key(s)` or `Unexpected key(s)` while loading weights | The U-Net implementation in `utils/model.py` does not exactly match the architecture used during training, or the checkpoint has a different structure. Use the original training model class and inspect the checkpoint keys. |
| `KeyError: 'model_state_dict'` | The checkpoint may contain a raw state dictionary or use a different key. Update the loader to match the way the checkpoint was saved. |
| MRI file cannot be loaded | Confirm that the file is a valid `.nii` or `.nii.gz` NIfTI volume and is not damaged. |
| MRI volumes have different shapes | Make sure all four modalities are from the same patient and study. |
| CUDA out-of-memory error | Try CPU inference or reduce memory use. Close other GPU applications and verify the selected PyTorch/CUDA installation. |
| `ModuleNotFoundError` | Activate the correct virtual environment and install the dependencies. |
| Prediction looks empty or incorrect | Verify the modality order, patient matching, image orientation, normalization, slice selection, input size, threshold, and architecture against the training pipeline. |

## Current limitations

The following limitations should be understood by users and interviewers:

1. **2D inference only:** the current Streamlit starter code selects the middle slice of each 3D volume. It does not segment every slice or generate a full 3D tumor mask.
2. **Binary output:** labels 1, 2, and 4 are combined into one whole-tumor class. The current model does not separately segment enhancing tumor, edema, or necrotic/non-enhancing tumor core.
3. **No clinical validation:** the project is an educational/research prototype and has not been validated for clinical use.
4. **Input alignment matters:** matching array dimensions alone does not prove that the four scans are spatially aligned. Orientation and affine checks should be added for a robust workflow.
5. **Model compatibility matters:** the app must use the exact trained architecture and preprocessing pipeline.
6. **Performance depends on training:** prediction quality depends on the dataset, patient split, preprocessing, training procedure, and validation results. No performance level is guaranteed for arbitrary MRI scans.
7. **No diagnosis or treatment advice:** the application only creates an image segmentation prediction.

## Future improvements

Potential next steps include:

- Extend inference from one middle slice to all slices and reconstruct a 3D segmentation volume.
- Add orientation, voxel-spacing, and affine checks for all uploaded modalities.
- Add an interactive slice selector and axial/coronal/sagittal viewing.
- Export the predicted segmentation as a NIfTI file while preserving the correct spatial metadata.
- Display model confidence or probability maps with clear explanations of their limitations.
- Add quantitative evaluation against ground-truth masks when they are available.
- Improve the user interface with clearer upload validation, progress feedback, and downloadable reports.
- Add automated tests for file loading, preprocessing, checkpoint loading, and inference.

## Responsible use

- Use appropriately licensed datasets and respect their terms of use.
- Do not upload identifiable patient data to a public or third-party deployment without proper authorization, consent, and privacy safeguards.
- Do not use this prototype to make medical decisions.
- Have all medical-image interpretations reviewed by qualified professionals.
- Clearly label generated outputs as AI predictions.

## Acknowledgements

- The [BraTS 2020 dataset](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation) for the MRI data used in model development.
- The PyTorch, NiBabel, NumPy, Matplotlib, and Streamlit open-source communities.

---

## Author

**Your Name**  
Add your GitHub profile, LinkedIn profile, email address, and project/demo link here before publishing the repository.

