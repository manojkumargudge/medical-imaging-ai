"""Models the worker runs on a study: DenseNet121 + Grad-CAM for DX/CR, the 3D U-Net for CT.

Both reuse the evaluation code: the classifier's `resize_png` + test-split transform (through
src/explain/gradcam.py), and the U-Net's evaluation transforms with sliding-window inference.
CPU only. Output files go under `<results_dir>/<study UID>/<model>/` and are stored as paths
relative to results_dir. For DX, each label gets the blended overlay (`overlay`) and the raw
Grad-CAM map as an 8-bit grey 224px PNG (`cam`), which a viewer colours and blends itself. For
education only, not for clinical use.
"""

from __future__ import annotations

import io
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from http.client import HTTPException as HTTPTransportError
from pathlib import Path
from typing import Any, Protocol

import nibabel as nib
import numpy as np
import torch
import yaml
from monai.inferers import sliding_window_inference
from numpy.typing import NDArray
from pydicom import dcmread
from pydicom.dataset import Dataset
from torch import nn

from src.data.preprocess import read_params, sha256_file
from src.dicom.convert import read_ct_series
from src.dicom.render import to_png
from src.explain import gradcam
from src.models.checkpoints import load_checkpoint
from src.models.classifier import build_model
from src.models.segmentation import SegConfig, build_transforms, build_unet, load_seg_config
from src.service.orthanc import OrthancError


class Reader(Protocol):
    def get_json(self, path: str) -> Any: ...

    def get_bytes(self, path: str) -> bytes: ...


def output_uid(value: Any) -> str:
    uid = str(value)
    if len(uid) > 64 or not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*))*", uid):
        raise ValueError("invalid DICOM UID for an inference output")
    return uid


class RetryableStudyError(RuntimeError):
    """The worker must retry the study without advancing the Orthanc cursor."""


def read_instance(orthanc: Reader, instance: str) -> bytes:
    try:
        return orthanc.get_bytes(f"/instances/{instance}/file")
    except (OSError, HTTPTransportError) as error:
        raise RetryableStudyError("could not reach Orthanc to read an instance") from error
    except OrthancError as error:
        if error.retryable:
            raise RetryableStudyError(f"Orthanc instance read returned {error.status}") from error
        raise


class Analyzer(Protocol):
    name: str
    modalities: tuple[str, ...]
    checkpoint_name: str
    checkpoint_sha256: str

    def analyze(
        self, orthanc: Reader, series: Sequence[Mapping[str, Any]], out_dir: Path, root: Path
    ) -> dict[str, Any]: ...


def checkpoint_digest(checkpoint: Path, expected: str | None) -> str:
    digest = sha256_file(checkpoint)
    if expected and digest != expected:
        raise ValueError("configured checkpoint does not match its expected SHA-256")
    return digest


@dataclass
class ClassifierAnalyzer:
    model: nn.Module
    labels: Sequence[str]
    viewer: Mapping[str, Mapping[str, Any]]
    params: dict[str, Any]
    config_path: Path
    checkpoint_name: str
    checkpoint_sha256: str
    name: str = "densenet121-chestxray14"
    modalities: tuple[str, ...] = ("DX", "CR")

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Path,
        config_path: Path = Path("configs/classifier.yaml"),
        params_path: Path = Path("params.yaml"),
        viewer_path: Path = Path("configs/viewer_thresholds.yaml"),
        *,
        expected_sha256: str | None = None,
    ) -> ClassifierAnalyzer:
        digest = checkpoint_digest(checkpoint, expected_sha256)
        state = load_checkpoint(checkpoint)
        labels = list(state["config"]["labels"])
        model = build_model(len(labels), None)
        model.load_state_dict(state["model"])
        viewer = yaml.safe_load(viewer_path.read_text(encoding="utf-8"))["labels"]
        if sorted(viewer) != sorted(labels):
            raise ValueError("viewer_thresholds.yaml and the checkpoint have different labels")
        return cls(
            model.eval(),
            labels,
            viewer,
            read_params(params_path),
            config_path,
            checkpoint.name,
            digest,
        )

    def analyze(
        self, orthanc: Reader, series: Sequence[Mapping[str, Any]], out_dir: Path, root: Path
    ) -> dict[str, Any]:
        instances = []
        for one in series:
            for instance in one["Instances"]:
                ds = dcmread(io.BytesIO(read_instance(orthanc, instance)))
                instances.append(self._instance(ds, out_dir, root))
        return {"instances": instances}

    def _instance(self, ds: Dataset, out_dir: Path, root: Path) -> dict[str, Any]:
        seen, pixels = gradcam.preprocess(to_png(ds), self.params, self.config_path)
        sop = output_uid(ds.SOPInstanceUID)
        labels: dict[str, Any] = {}
        for index, label in enumerate(self.labels):
            result = gradcam.grad_cam(self.model, pixels, index)
            path = out_dir / f"{sop}_{label}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            gradcam.overlay(seen, result.cam).save(path, format="PNG")
            cam_path = out_dir / f"{sop}_{label}_cam.png"
            gradcam.cam_image(result.cam).save(cam_path, format="PNG")
            entry = self.viewer[label]
            threshold = entry["threshold"]
            labels[label] = {
                "score": result.score,
                "threshold": threshold,
                "threshold_set": entry["set"],
                "low_reliability": entry["low_reliability"],
                "above_threshold": None if threshold is None else result.score >= threshold,
                "overlay": path.relative_to(root).as_posix(),
                "cam": cam_path.relative_to(root).as_posix(),
            }
        return {
            "sop_instance_uid": sop,
            "series_uid": str(ds.SeriesInstanceUID),
            "labels": labels,
            "score_note": "sigmoid of the model output; not a calibrated probability",
        }


@dataclass
class SegmentationAnalyzer:
    model: nn.Module
    config: SegConfig
    checkpoint_name: str
    checkpoint_sha256: str
    name: str = "monai-unet-spleen"
    modalities: tuple[str, ...] = ("CT",)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Path,
        config_path: Path = Path("configs/segmentation.yaml"),
        *,
        expected_sha256: str | None = None,
    ) -> SegmentationAnalyzer:
        digest = checkpoint_digest(checkpoint, expected_sha256)
        config = load_seg_config(config_path)
        state = load_checkpoint(checkpoint)
        if state["fingerprint"] != config.fingerprint():
            raise ValueError("the checkpoint was trained with another segmentation config")
        model = build_unet(config)
        model.load_state_dict(state["model"])
        return cls(model.eval(), config, checkpoint.name, digest)

    def segment(self, nifti: Path) -> tuple[NDArray[np.uint8], NDArray[np.float64]]:
        """Spleen mask (1) and its affine, in the model's space: RAS, pixdim, body crop."""
        image = build_transforms(self.config, train=False, keys=("image",))({"image": str(nifti)})[
            "image"
        ]
        with torch.no_grad():
            logits = sliding_window_inference(
                image.unsqueeze(0),
                self.config.roi_size,
                self.config.sw_batch_size,
                self.model,
                overlap=self.config.overlap,
            )
        assert isinstance(logits, torch.Tensor)
        mask = logits.argmax(dim=1)[0].to(torch.uint8).numpy()
        return mask, np.asarray(image.affine, dtype=np.float64)

    def analyze(
        self, orthanc: Reader, series: Sequence[Mapping[str, Any]], out_dir: Path, root: Path
    ) -> dict[str, Any]:
        results = []
        for one in series:
            with tempfile.TemporaryDirectory() as folder:
                paths = []
                for number, instance in enumerate(one["Instances"]):
                    path = Path(folder) / f"{number:05d}.dcm"
                    path.write_bytes(read_instance(orthanc, instance))
                    paths.append(path)
                volume, affine = read_ct_series(paths)
                nifti = Path(folder) / "ct.nii.gz"
                nib.save(nib.Nifti1Image(volume.astype(np.float32), affine), nifti)
                mask, mask_affine = self.segment(nifti)
            series_uid = output_uid(one["MainDicomTags"]["SeriesInstanceUID"])
            path = out_dir / f"{series_uid}_spleen_mask.nii.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(mask, mask_affine), path)
            voxels = int(mask.sum())
            results.append(
                {
                    "series_uid": series_uid,
                    "slices": len(paths),
                    "mask": path.relative_to(root).as_posix(),
                    "mask_space": (
                        f"RAS, {self.config.pixdim} mm, cropped to the body (the model's input "
                        "space); the NIfTI affine maps it to patient coordinates"
                    ),
                    "spleen_voxels": voxels,
                    "spleen_ml": voxels * float(np.prod(self.config.pixdim)) / 1000,
                }
            )
        return {"series": results}
