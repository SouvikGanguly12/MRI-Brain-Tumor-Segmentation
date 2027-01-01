
import numpy as np
import torch
import torch.nn.functional as F
import nibabel as nib
import os
import tempfile


IMAGE_SIZE = 128


def load_mri(file):
    uploaded_name = getattr(file, "name", "")
    file_bytes = file.getvalue()
    lower_name = str(uploaded_name).lower()

    is_gzip = file_bytes.startswith(b"\x1f\x8b")
    suffix = ".nii.gz" if lower_name.endswith(".nii.gz") or is_gzip else ".nii"

    temp_path = None
    nii = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            temp_file.write(file_bytes)
            temp_path = temp_file.name

        try:
            nii = nib.load(temp_path)
        except Exception as error:
            raise ValueError(
                f"'{uploaded_name}' is not a readable NIfTI file. "
                "Upload a valid .nii or .nii.gz MRI volume."
            ) from error

        if not isinstance(nii, nib.spatialimages.SpatialImage):
            raise ValueError(
                f"'{uploaded_name}' is not a supported 3D NIfTI image."
            )

        volume = nii.get_fdata().astype(np.float32)
    finally:
        if temp_path:
            try:
                os.remove(temp_path)
            except OSError:
                pass

    if nii is None:
        raise ValueError(f"Unable to load '{uploaded_name}'.")

    return volume, nii.affine, nii.header


def normalize_volume(volume):
    mask = volume > 0

    if np.any(mask):
        mean = volume[mask].mean()
        std = volume[mask].std()

        if std > 0:
            volume[mask] = (volume[mask] - mean) / std

    return volume


def preprocess_slice(flair, t1, t1ce, t2, slice_index):

    modalities = [flair, t1, t1ce, t2]
    processed = []

    for volume in modalities:

        volume = normalize_volume(volume.copy())

        slice_img = volume[:, :, slice_index]

        tensor = torch.from_numpy(slice_img).float()
        tensor = tensor.unsqueeze(0).unsqueeze(0)

        tensor = F.interpolate(
            tensor,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

        processed.append(tensor.squeeze(0))

    return torch.cat(processed, dim=0).unsqueeze(0)
