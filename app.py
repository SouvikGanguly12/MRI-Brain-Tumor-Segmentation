
import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
import json
import io
import nibabel as nib
import tempfile
import urllib.request

from pathlib import Path
from PIL import Image
from scipy.ndimage import zoom
from utils.model import UNet
from utils.preprocessing import load_mri, preprocess_slice


# -----------------------------
# Page configuration
# -----------------------------

st.set_page_config(
    page_title="Brain Tumor Segmentation",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 MRI Brain Tumor Segmentation")
st.write(
    "Upload four MRI modalities to generate a predicted "
    "whole-tumor segmentation mask."
)


# -----------------------------
# Load model
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "brain_tumor_unet (1).pth"
CONFIG_PATH = BASE_DIR / "models" / "brain_tumor_unet_config (1).json"
MODEL_URL = None

try:
    if "MODEL_URL" in st.secrets:
        MODEL_URL = st.secrets["MODEL_URL"]
    elif "HUGGING_FACE_MODEL_URL" in st.secrets:
        MODEL_URL = st.secrets["HUGGING_FACE_MODEL_URL"]
    elif "general" in st.secrets and "MODEL_URL" in st.secrets["general"]:
        MODEL_URL = st.secrets["general"]["MODEL_URL"]
except Exception:
    MODEL_URL = None

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


@st.cache_resource
def load_model():

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    if not MODEL_URL:
        raise RuntimeError(
            "MODEL_URL is not configured. Add the Hugging Face resolve "
            "URL to Streamlit Community Cloud Secrets."
        )

    model_path = Path(tempfile.gettempdir()) / "brain_tumor_unet.pth"
    if not model_path.exists():
        try:
            urllib.request.urlretrieve(MODEL_URL, model_path)
        except Exception as error:
            raise RuntimeError(
                "Could not download the model from Hugging Face. "
                "Check MODEL_URL and confirm the file is public."
            ) from error

    model = UNet(
        in_channels=4,
        out_channels=1
    )

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, config


# -----------------------------
# Upload MRI scans
# -----------------------------

st.sidebar.header("Upload MRI Scans")

flair_file = st.sidebar.file_uploader(
    "Upload FLAIR",
    type=["nii", "gz"]
)

t1_file = st.sidebar.file_uploader(
    "Upload T1",
    type=["nii", "gz"]
)

t1ce_file = st.sidebar.file_uploader(
    "Upload T1ce",
    type=["nii", "gz"]
)

t2_file = st.sidebar.file_uploader(
    "Upload T2",
    type=["nii", "gz"]
)


# -----------------------------
# Prediction
# -----------------------------

if all([
    flair_file,
    t1_file,
    t1ce_file,
    t2_file
]):

    if st.button("Start Tumor Segmentation"):

        try:
            with st.spinner("Loading MRI scans..."):

                flair, affine, header = load_mri(flair_file)
                t1, _, _ = load_mri(t1_file)
                t1ce, _, _ = load_mri(t1ce_file)
                t2, _, _ = load_mri(t2_file)

                shapes = {
                    flair.shape,
                    t1.shape,
                    t1ce.shape,
                    t2.shape
                }

                if len(shapes) != 1:
                    st.error("All MRI scans must have identical dimensions.")
                    st.stop()

                if flair.ndim != 3:
                    st.error("Please upload 3D NIfTI MRI volumes.")
                    st.stop()

            model, config = load_model()

            slice_index = flair.shape[2] // 2

            with st.spinner("Predicting tumor segmentation..."):

                input_tensor = preprocess_slice(
                    flair, t1, t1ce, t2, slice_index
                ).to(device)

                with torch.no_grad():
                    prediction = model(input_tensor)
                    prediction = torch.sigmoid(prediction)
                    prediction = (prediction > 0.5).float()

                predicted_mask = prediction[0, 0].cpu().numpy()

            st.success("Segmentation completed!")

            # -----------------------------
            # Display results
            # -----------------------------

            tumor_pixels = int(np.count_nonzero(predicted_mask))
            tumor_percentage = (
                tumor_pixels / predicted_mask.size * 100
            )

            if tumor_pixels > 0:
                st.subheader("AI Prediction Report")
                st.warning(
                    "Tumor tissue is detected in this MRI slice. "
                    "The model found a predicted tumor region in the "
                    "segmentation mask."
                )
            else:
                st.subheader("AI Prediction Report")
                st.success(
                    "No tumor tissue is detected in this MRI slice by the "
                    "model."
                )

            metric_col1, metric_col2 = st.columns(2)
            metric_col1.metric("Predicted tumor pixels", f"{tumor_pixels:,}")
            metric_col2.metric(
                "Slice area covered",
                f"{tumor_percentage:.2f}%"
            )

            st.caption(
                "This is an AI-assisted screening result, not a medical "
                "diagnosis. Please consult a qualified radiologist."
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.subheader("Original MRI Scan")
                fig, ax = plt.subplots()
                ax.imshow(
                    flair[:, :, slice_index].T,
                    cmap="gray",
                    origin="lower"
                )
                ax.axis("off")
                st.pyplot(fig)
                plt.close(fig)

            with col2:
                st.subheader("Predicted Mask")
                fig, ax = plt.subplots()
                ax.imshow(predicted_mask, cmap="gray")
                ax.axis("off")
                st.pyplot(fig)
                plt.close(fig)

            with col3:
                st.subheader("Tumor Overlay")

                original_shape = flair[:, :, slice_index].shape
                mask_zoom = (
                    original_shape[0] / predicted_mask.shape[0],
                    original_shape[1] / predicted_mask.shape[1]
                )
                display_mask = zoom(
                    predicted_mask,
                    mask_zoom,
                    order=0
                )

                fig, ax = plt.subplots()
                ax.imshow(
                    flair[:, :, slice_index].T,
                    cmap="gray",
                    origin="lower"
                )
                ax.imshow(
                    display_mask.T,
                    cmap="Reds",
                    alpha=0.4,
                    origin="lower"
                )
                ax.axis("off")
                st.pyplot(fig)
                plt.close(fig)

            st.subheader("Download Segmentation")

            mask_image = Image.fromarray(
                (predicted_mask * 255).astype(np.uint8)
            )
            png_buffer = io.BytesIO()
            mask_image.save(png_buffer, format="PNG")

            mask_nifti = nib.Nifti1Image(
                predicted_mask.astype(np.uint8),
                affine
            )
            nifti_bytes = mask_nifti.to_bytes()

            download_col1, download_col2 = st.columns(2)
            download_col1.download_button(
                "Download Mask (PNG)",
                data=png_buffer.getvalue(),
                file_name="predicted_tumor_mask.png",
                mime="image/png"
            )
            download_col2.download_button(
                "Download Mask (NIfTI)",
                data=nifti_bytes,
                file_name="predicted_tumor_mask.nii",
                mime="application/octet-stream"
            )

        except Exception as e:
            st.error(f"Error: {e}")

else:
    st.info("Please upload all four MRI modalities to continue.")
