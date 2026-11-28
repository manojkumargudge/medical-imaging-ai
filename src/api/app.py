"""The viewer API: worklist, study details, DX image, raw Grad-CAM maps, thresholds, reviews,
uploads and the audit log. The writes are a review and an upload, each with its audit row in one
transaction.

- Orthanc is reached only from here, with the credentials in this process's environment
  (ORTHANC_URL, ORTHANC_USER, ORTHANC_PASSWORD); the browser never calls Orthanc.
- A study ID in a URL must be one Orthanc lists, and a label one of the 14 in
  configs/viewer_thresholds.yaml, before any file path is built; a file must also resolve
  inside RESULTS_DIR. Anything else is 404.
- Orthanc or the results database down: 503 with a message saying which and why.
- Reviews: 409 if the submit token was used already or a newer result exists; 422 for missing
  or invalid fields (reject needs a comment). Hosted reviews use authenticated gateway names.
- Uploads (src/api/uploads.py): one PNG or DX/CR DICOM file, at most 20 MB (413 above). A file
  already uploaded (same sha256, study still in Orthanc) answers 200 with that study and adds
  nothing. Otherwise the rows are written only after Orthanc has stored the study.

Environment: ORTHANC_URL, ORTHANC_USER, ORTHANC_PASSWORD, RESULTS_DB_URL, RESULTS_DIR (the
worker's output folder, read-only), VIEWER_THRESHOLDS, CT_CACHE_DIR (writable: CT masks resampled to
the DICOM grid, as .npz). For education only, not for clinical use.

Run: uvicorn src.api.app:create_app --factory --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import hashlib
import io
import os
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime
from http.client import HTTPException as HTTPTransportError
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar
from uuid import UUID

import numpy as np
import yaml
from fastapi import FastAPI, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator
from pydicom import dcmread

from src.api import ct as ct_view
from src.api import studies, uploads
from src.api.db import (
    Database,
    DatabaseUnavailableError,
    NewReview,
    NewUpload,
    PostgresDatabase,
    ReviewConflictError,
    ReviewInvalidError,
)
from src.api.gateway import configure_gateway
from src.dicom.render import to_png
from src.service.orthanc import Orthanc, OrthancError
from src.service.stack import DEMO, TEST, demo_study_uids

T = TypeVar("T")
ORTHANC_TIMEOUT = 10.0
DEMO_UIDS = demo_study_uids()


class OrthancUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class Services:
    orthanc: Orthanc
    db: Database
    results_dir: Path
    thresholds: dict[str, Any]
    ct: ct_view.CtCache = field(default_factory=ct_view.CtCache)

    @property
    def labels(self) -> list[str]:
        return list(self.thresholds["labels"])

    def inside_results(self, relative: str) -> Path:
        """A stored output path, resolved inside the results folder, or 404."""
        root = self.results_dir.resolve()
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise HTTPException(404, "result file not found")
        return path

    def ct_grid(self, study_id: str) -> tuple[str, ct_view.Geometry, dict[str, Any] | None]:
        """The study UID, its CT grid (slices in patient order) and its newest segmentation
        row (None if there is none)."""
        study = self.known_study(study_id)
        uid = str(study["MainDicomTags"].get("StudyInstanceUID", ""))
        rows = [r for r in self.db.newest_results(uid) if r["model"] == studies.SEGMENTATION]
        row = rows[0] if rows else None
        grid = self.ct.geometries.get(study_id)
        if grid is None:
            series = [
                x
                for x in self.get_json(f"/studies/{study_id}/series")
                if x["MainDicomTags"].get("Modality") == "CT"
            ]
            if not series:
                raise HTTPException(404, "this study has no CT series")
            instances = self.get_json(f"/series/{series[0]['ID']}/instances")
            header = dcmread(
                io.BytesIO(self.get_bytes(f"/instances/{instances[0]['ID']}/file")),
                stop_before_pixels=True,
            )
            grid = ct_view.geometry(instances, header)
            if study.get("IsStable"):  # no more slices will arrive
                self.ct.geometries[study_id] = grid
        return uid, grid, row

    def ct_mask(
        self, uid: str, grid: ct_view.Geometry, row: dict[str, Any] | None
    ) -> NDArray[np.uint8] | None:
        if row is None or row["status"] != "ok":
            return None
        try:
            relative = str(row["results"]["series"][0]["mask"])
        except (KeyError, IndexError, TypeError):
            return None
        try:
            path = self.inside_results(relative)
        except HTTPException:  # the file is gone (e.g. outputs moved): slices without a mask
            return None
        return self.ct.mask_on_grid(uid, path, grid)

    def call_orthanc(self, call: Callable[[str], T], path: str) -> T:
        try:
            return call(path)
        except OrthancError as error:
            if error.status in (401, 403):
                raise OrthancUnavailableError(
                    f"Orthanc at {self.orthanc.url} refused the API's credentials"
                ) from None
            if error.retryable:
                raise OrthancUnavailableError(f"Orthanc returned HTTP {error.status}") from None
            raise
        except (OSError, HTTPTransportError) as error:
            reason = getattr(error, "reason", error)
            raise OrthancUnavailableError(
                f"Orthanc is not reachable at {self.orthanc.url}: {reason}"
            ) from None

    def get_json(self, path: str) -> Any:
        return self.call_orthanc(self.orthanc.get_json, path)

    def get_bytes(self, path: str) -> bytes:
        return self.call_orthanc(self.orthanc.get_bytes, path)

    def known_study(self, study_id: str) -> dict[str, Any]:
        """The Orthanc study, or 404 if Orthanc does not list this ID."""
        if study_id not in set(self.get_json("/studies")):
            raise HTTPException(404, "unknown study")
        study: dict[str, Any] = self.get_json(f"/studies/{study_id}")
        return study


Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
Comment = Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)]


class ReviewIn(BaseModel):
    """A review as the browser sends it. The hosted gateway supplies the authoritative actor."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "reject"]
    reviewer: Name
    comment: Comment | None = None
    submit_token: UUID
    inference_result_id: int

    @model_validator(mode="after")
    def reject_needs_comment(self) -> ReviewIn:
        if self.decision == "reject" and not self.comment:
            raise ValueError("a comment is required to reject")
        return self


def load_thresholds(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    if len(data["labels"]) != 14:
        raise ValueError(f"{path}: expected 14 labels, found {len(data['labels'])}")
    return data


def services_from_env() -> Services:
    url = os.environ.get("RESULTS_DB_URL")
    if not url:
        raise ValueError("set RESULTS_DB_URL")
    return Services(
        replace(Orthanc.from_env(), timeout=ORTHANC_TIMEOUT),
        PostgresDatabase(url),
        Path(os.environ.get("RESULTS_DIR", "results/worker")),
        load_thresholds(
            Path(os.environ.get("VIEWER_THRESHOLDS", "configs/viewer_thresholds.yaml"))
        ),
        ct_view.CtCache(Path(os.environ.get("CT_CACHE_DIR", "results/api-cache"))),
    )


def iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def summary(
    study: dict[str, Any],
    series: list[dict[str, Any]],
    results: list[dict[str, Any]],
    review: dict[str, Any] | None,
    uploaded: set[str],
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    study_uid = str(study["MainDicomTags"].get("StudyInstanceUID", ""))
    modalities = {
        str(x["MainDicomTags"]["Modality"]) for x in series if x["MainDicomTags"].get("Modality")
    }
    times = [studies.orthanc_time(study["LastUpdate"])]
    times += [row["created_at"] for row in results]
    if review:
        times.append(review["created_at"])
    return {
        "id": study["ID"],
        "study_uid": study_uid,
        "patient_id": study.get("PatientMainDicomTags", {}).get("PatientID", ""),
        "description": studies.description(study, series),
        "modality": ",".join(sorted(modalities)),
        "status": studies.processing_status(
            bool(study["IsStable"]), modalities, {row["model"]: row["status"] for row in results}
        ),
        "review_status": studies.review_status(review["decision"] if review else None),
        "source": studies.source(study["ID"], study_uid, uploaded, DEMO_UIDS),
        "summary": studies.result_summary(results, thresholds["labels"]),
        "updated_at": iso(max(times)),
    }


def validation_errors(error: RequestValidationError) -> list[dict[str, Any]]:
    return [
        {"loc": [str(p) for p in item.get("loc", ())], "msg": str(item.get("msg", ""))}
        for item in error.errors()
    ]


def readable(error: RequestValidationError) -> str:
    """FastAPI's validation errors as one sentence for the viewer."""
    parts = []
    for item in validation_errors(error):
        where = ".".join(p for p in item["loc"] if p != "body")
        message = item["msg"].removeprefix("Value error, ")
        parts.append(f"{where}: {message}" if where else message)
    return "; ".join(parts) or "invalid request"


def public_result(row: dict[str, Any]) -> dict[str, Any]:
    return {**row, "created_at": iso(row["created_at"])}


def public_review(row: dict[str, Any] | None) -> dict[str, Any] | None:
    return {**row, "created_at": iso(row["created_at"])} if row else None


def _errors(*codes: int) -> dict[int | str, dict[str, Any]]:
    """Error responses for the OpenAPI document (docs/openapi.json, docs/api.md)."""
    text = {
        404: "Unknown study, label or slice, or no such result file (path checks failed).",
        409: "Review conflict: the submit token was saved before, or a newer result exists.",
        413: "The uploaded file is larger than 20 MB.",
        422: "Missing or invalid input; `detail` says what (one sentence).",
        503: "Orthanc or the results database is down, or Orthanc refused the credentials.",
    }
    return {code: {"description": text[code], "model": ErrorBody} for code in codes}


class ErrorBody(BaseModel):
    detail: str


def create_app(services: Services | None = None) -> FastAPI:
    app = FastAPI(title="AIML-02 viewer API", description=studies.NOTICE)
    configure_gateway(app)
    app.state.services = services

    def svc() -> Services:
        if app.state.services is None:
            app.state.services = services_from_env()
        found: Services = app.state.services
        return found

    @app.exception_handler(OrthancUnavailableError)
    async def orthanc_down(_: Request, error: OrthancUnavailableError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=503)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, error: RequestValidationError) -> JSONResponse:
        body = {"detail": readable(error), "errors": validation_errors(error)}
        return JSONResponse(body, status_code=422)

    @app.exception_handler(DatabaseUnavailableError)
    async def db_down(_: Request, error: DatabaseUnavailableError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=503)

    @app.get("/api/health", responses=_errors(503))
    def health() -> JSONResponse:
        s = svc()
        checks: dict[str, Any] = {}
        try:
            checks["database"] = {"ok": True, "name": s.db.name()}
        except DatabaseUnavailableError as error:
            checks["database"] = {"ok": False, "error": str(error)}
        try:
            name = s.get_json("/system")["Name"]
            stack = {DEMO["orthanc_name"]: "demo", TEST["orthanc_name"]: "test"}.get(
                name, "unknown"
            )
            checks["orthanc"] = {"ok": True, "name": name, "stack": stack}
        except (OrthancUnavailableError, OrthancError) as error:
            checks["orthanc"] = {"ok": False, "error": str(error)}
        ok = all(check["ok"] for check in checks.values())
        body = {"status": "ok" if ok else "unavailable", **checks, "notice": studies.NOTICE}
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/api/studies", responses=_errors(503))
    def list_studies() -> dict[str, Any]:
        s = svc()
        orthanc_studies = s.get_json("/studies?expand")
        series_by_study: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for series in s.get_json("/series?expand"):
            series_by_study[series["ParentStudy"]].append(series)
        results: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in s.db.newest_results():
            results[row["study_uid"]].append(row)
        reviews, uploaded = s.db.newest_reviews(), s.db.uploaded()
        items = []
        for study in orthanc_studies:
            uid = str(study["MainDicomTags"].get("StudyInstanceUID", ""))
            items.append(
                summary(
                    study,
                    series_by_study[study["ID"]],
                    results[uid],
                    reviews.get(uid),
                    uploaded,
                    s.thresholds,
                )
            )
        items.sort(key=lambda item: item["updated_at"] or "", reverse=True)
        return {"studies": items, "notice": studies.NOTICE}

    @app.get("/api/studies/{study_id}", responses=_errors(404, 503))
    def study_detail(study_id: str) -> dict[str, Any]:
        s = svc()
        study = s.known_study(study_id)
        series = s.get_json(f"/studies/{study_id}/series")
        uid = str(study["MainDicomTags"].get("StudyInstanceUID", ""))
        results = s.db.newest_results(uid)
        review = s.db.newest_reviews(uid).get(uid)
        return {
            "study": summary(study, series, results, review, s.db.uploaded(), s.thresholds),
            "series": [
                {
                    "id": x["ID"],
                    "modality": x["MainDicomTags"].get("Modality"),
                    "description": x["MainDicomTags"].get("SeriesDescription", ""),
                    "instances": len(x["Instances"]),
                }
                for x in series
            ],
            "results": [public_result(row) for row in results],
            "review": public_review(review),
            "score_note": studies.SCORE_NOTE,
            "notice": studies.NOTICE,
        }

    @app.get("/api/studies/{study_id}/image", responses=_errors(404, 422, 503))
    def dx_image(study_id: str) -> Response:
        s = svc()
        s.known_study(study_id)
        instances = [
            instance
            for series in s.get_json(f"/studies/{study_id}/series")
            if series["MainDicomTags"].get("Modality") in ("DX", "CR")
            for instance in series["Instances"]
        ]
        if not instances:
            raise HTTPException(404, "this study has no DX or CR image")
        ds = dcmread(io.BytesIO(s.get_bytes(f"/instances/{instances[0]}/file")))
        try:
            png = to_png(ds)
        except ValueError as error:
            raise HTTPException(422, f"cannot show this image: {error}") from None
        return Response(png, media_type="image/png")

    @app.get("/api/studies/{study_id}/cam/{label}", responses=_errors(404, 503))
    def raw_cam(study_id: str, label: str) -> Response:
        s = svc()
        if label not in s.labels:
            raise HTTPException(404, "unknown label")
        study = s.known_study(study_id)
        uid = str(study["MainDicomTags"].get("StudyInstanceUID", ""))
        rows = [
            row
            for row in s.db.newest_results(uid)
            if row["model"] == studies.CLASSIFIER and row["status"] == "ok"
        ]
        if not rows:
            raise HTTPException(404, "no classifier result for this study yet")
        entry = rows[0]["results"]["instances"][0]["labels"].get(label, {})
        if "cam" not in entry:
            raise HTTPException(404, "this result has no raw map (made before maps were stored)")
        root = s.results_dir.resolve()
        path = (root / str(entry["cam"])).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise HTTPException(404, "raw map file not found")
        return Response(path.read_bytes(), media_type="image/png")

    @app.get("/api/studies/{study_id}/reviews", responses=_errors(404, 503))
    def list_reviews(study_id: str) -> dict[str, Any]:
        s = svc()
        uid = str(s.known_study(study_id)["MainDicomTags"].get("StudyInstanceUID", ""))
        rows = s.db.reviews(uid)
        return {"reviews": [public_review(row) for row in rows], "notice": studies.NOTICE}

    @app.post(
        "/api/studies/{study_id}/reviews",
        status_code=201,
        responses=_errors(404, 409, 422, 503),
    )
    def add_review(study_id: str, review: ReviewIn, request: Request) -> dict[str, Any]:
        s = svc()
        uid = str(s.known_study(study_id)["MainDicomTags"].get("StudyInstanceUID", ""))
        try:
            row = s.db.add_review(
                NewReview(
                    study_uid=uid,
                    inference_result_id=review.inference_result_id,
                    decision=review.decision,
                    reviewer=getattr(request.state, "demo_user", review.reviewer),
                    comment=review.comment or None,
                    submit_token=review.submit_token,
                    actor_verified=hasattr(request.state, "demo_user"),
                )
            )
        except ReviewConflictError as error:
            raise HTTPException(409, str(error)) from None
        except ReviewInvalidError as error:
            raise HTTPException(422, str(error)) from None
        return {"review": public_review(row)}

    @app.post("/api/uploads", status_code=201, responses=_errors(413, 422, 503))
    def upload(
        request: Request, file: UploadFile, uploader: Annotated[str, Form()]
    ) -> JSONResponse:
        s = svc()
        name = uploader.strip()
        if not name or len(name) > 100:
            raise HTTPException(422, "uploader: a name of 1 to 100 characters is required")
        data = file.file.read(uploads.MAX_BYTES + 1)
        if len(data) > uploads.MAX_BYTES:
            raise HTTPException(413, "the file is larger than 20 MB")
        if not data:
            raise HTTPException(422, "the file is empty")
        sha256 = hashlib.sha256(data).hexdigest()

        def save() -> JSONResponse:
            earlier = s.db.find_upload(sha256)
            if earlier and earlier["orthanc_study_id"] in set(s.get_json("/studies")):
                body = {
                    "duplicate": True,
                    "upload_id": earlier["id"],
                    "study_id": earlier["orthanc_study_id"],
                    "message": "this file was uploaded before; nothing new was added",
                }
                return JSONResponse(body, status_code=200)

            try:
                checked = uploads.check(data)
            except uploads.UploadRejectedError as error:
                raise HTTPException(422, str(error)) from None
            upload_id = s.db.reserve_upload_id(sha256)
            ds = uploads.to_dicom(data, checked, upload_id, sha256)
            dicom = uploads.dicom_bytes(ds)
            try:
                stored = s.call_orthanc(lambda _: s.orthanc.upload(dicom), "/instances")
            except OrthancError as error:
                raise HTTPException(
                    422, f"Orthanc refused the file (HTTP {error.status})"
                ) from None
            row = s.db.add_upload(
                NewUpload(
                    id=upload_id,
                    uploader=getattr(request.state, "demo_user", name),
                    kind=checked.kind,
                    filename="",
                    size_bytes=len(data),
                    sha256=sha256,
                    study_uid=str(ds.StudyInstanceUID),
                    orthanc_study_id=str(stored["ParentStudy"]),
                    actor_verified=hasattr(request.state, "demo_user"),
                )
            )
            body = {
                "duplicate": False,
                "upload_id": row["id"],
                "study_id": row["orthanc_study_id"],
                "kind": row["kind"],
                "notice": studies.NOTICE,
                "scope_warning": uploads.SCOPE_WARNING,
            }
            return JSONResponse(body, status_code=201)

        return s.db.serialize_upload(sha256, save)

    @app.get("/api/audit", responses=_errors(422, 503))
    def audit(
        page: Annotated[int, Query(ge=1)] = 1,
        page_size: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> dict[str, Any]:
        rows, total = svc().db.audit(page_size, (page - 1) * page_size)
        return {
            "entries": [{**row, "created_at": iso(row["created_at"])} for row in rows],
            "page": page,
            "page_size": page_size,
            "total": total,
            "notice": studies.NOTICE,
        }

    @app.get("/api/studies/{study_id}/ct/meta", responses=_errors(404, 503))
    def ct_meta(study_id: str) -> dict[str, Any]:
        s = svc()
        uid, grid, row = s.ct_grid(study_id)
        mask = s.ct_mask(uid, grid, row)
        with_mask = np.flatnonzero(mask.any(axis=(0, 1))) if mask is not None else np.array([])
        stored_ml = None
        if row is not None and row["status"] == "ok":
            stored_ml = sum(x["spleen_ml"] for x in row["results"].get("series", []))
        return {
            "slices": grid.shape[2],
            "columns": grid.shape[0],
            "rows": grid.shape[1],
            "slice_index": "0-based, in patient order along the slice normal",
            "window": {"center": ct_view.WINDOW_CENTER, "width": ct_view.WINDOW_WIDTH},
            "mask": mask is not None,
            "first_mask_slice": int(with_mask[0]) if with_mask.size else None,
            "last_mask_slice": int(with_mask[-1]) if with_mask.size else None,
            "spleen_ml": stored_ml,
            "spleen_ml_dicom_grid": (
                round(float(mask.sum()) * grid.voxel_ml, 3) if mask is not None else None
            ),
            "result_id": row["id"] if row else None,
            # The slice and mask PNGs are shown anterior up, the patient's right on the left.
            "orientation": grid.display.markers(),
            "display_flips": {
                "rows": grid.display.flip_rows,
                "columns": grid.display.flip_columns,
            },
            "notice": studies.NOTICE,
        }

    def slice_index(grid: ct_view.Geometry, k: int) -> int:
        if not 0 <= k < grid.shape[2]:
            raise HTTPException(404, f"slice {k} is out of range (0 to {grid.shape[2] - 1})")
        return k

    @app.get("/api/studies/{study_id}/ct/slice/{k}", responses=_errors(404, 422, 503))
    def ct_slice(study_id: str, k: int) -> Response:
        s = svc()
        _, grid, _ = s.ct_grid(study_id)
        instance = grid.instance_ids[slice_index(grid, k)]
        png = s.ct.slice_png((instance, k))
        if png is None:
            png = ct_view.windowed_png(
                dcmread(io.BytesIO(s.get_bytes(f"/instances/{instance}/file"))), grid.display
            )
            s.ct.keep_slice((instance, k), png)
        return Response(
            png, media_type="image/png", headers={"Cache-Control": "private, max-age=300"}
        )

    @app.get("/api/studies/{study_id}/ct/mask/{k}", responses=_errors(404, 422, 503))
    def ct_mask(study_id: str, k: int) -> Response:
        s = svc()
        uid, grid, row = s.ct_grid(study_id)
        index = slice_index(grid, k)
        mask = s.ct_mask(uid, grid, row)
        if mask is None:
            raise HTTPException(404, "no spleen mask for this study")
        return Response(
            ct_view.mask_png(mask[:, :, index], grid.display),
            media_type="image/png",
            headers={"Cache-Control": "private, max-age=300"},
        )

    @app.get("/api/config/thresholds")
    def thresholds() -> dict[str, Any]:
        data = svc().thresholds
        return {
            "source": data.get("source"),
            "labels": data["labels"],
            "note": studies.SCORE_NOTE,
            "notice": studies.NOTICE,
        }

    return app
