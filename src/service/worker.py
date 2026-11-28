"""Inference worker: run the models on every new stable study in Orthanc and store the results.

Polls Orthanc's `/changes` for StableStudy events. For each study:

- DX/CR series go to the classifier with Grad-CAM.
- CT series go to the 3D U-Net.

Results go to Postgres, one row per (StudyInstanceUID, checkpoint), so a rerun adds nothing. The
last processed change sequence is stored too, so a restart resumes where it stopped.

A model error is stored as a row with status "error" and the worker moves on. Delete that row
to retry. An Orthanc or database error stops the poll without advancing, so the change is
retried on the next poll.

Checkpoints are read from mounted paths (CLASSIFIER_CHECKPOINT, SEGMENTATION_CHECKPOINT), never
from the image or git. CPU only. For education only, not for clinical use.

Run: python -m src.service.worker [--once]
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import torch

from src.service.analyzers import (
    Analyzer,
    ClassifierAnalyzer,
    Reader,
    RetryableStudyError,
    SegmentationAnalyzer,
    output_uid,
)
from src.service.orthanc import Orthanc, OrthancError, load_env
from src.service.store import PostgresStore, Result, Store

Log = Callable[[str], None]


class Worker:
    def __init__(
        self,
        orthanc: Reader,
        store: Store,
        analyzers: Sequence[Analyzer],
        results_dir: Path,
        log: Log = print,
        heartbeat: Path | None = None,
    ) -> None:
        if not analyzers:
            raise ValueError("no model configured")
        self.orthanc, self.store, self.analyzers = orthanc, store, list(analyzers)
        self.results_dir, self.log, self.heartbeat = results_dir, log, heartbeat

    def beat(self) -> None:
        """Touch the heartbeat file (if any). The Compose healthcheck reads its age, since the
        worker serves no HTTP. Touched after the models load, after each study and after each
        poll, so a poll with several new studies does not look like a hang."""
        if self.heartbeat is not None:
            self.heartbeat.touch()

    def poll_once(self, limit: int = 100) -> int:
        """Handle the next changes; returns how many were read."""
        changes = self.orthanc.get_json(f"/changes?since={self.store.last_seq()}&limit={limit}")
        for change in changes["Changes"]:
            if change["ChangeType"] == "StableStudy":
                self.process_study(change["ID"])
            self.store.set_last_seq(int(change["Seq"]))
        if changes["Changes"]:
            self.store.set_last_seq(int(changes["Last"]))
        return len(changes["Changes"])

    def process_study(self, orthanc_id: str) -> list[str]:
        """Run every analyzer whose modality is in the study; returns the outcomes."""
        try:
            study = self.orthanc.get_json(f"/studies/{orthanc_id}")
        except OrthancError as error:
            if error.status != 404:
                raise
            # Deleted since it became stable (e.g. scripts/reset_demo.py): nothing to do.
            self.log(f"study {orthanc_id} is no longer in Orthanc, skipped")
            self.beat()
            return ["gone"]
        try:
            study_uid = output_uid(study["MainDicomTags"].get("StudyInstanceUID"))
        except ValueError:
            self.log(f"study {orthanc_id} has an invalid DICOM study UID, skipped")
            self.beat()
            return ["invalid"]
        series = self.orthanc.get_json(f"/studies/{orthanc_id}/series")
        outcomes = []
        for analyzer in self.analyzers:
            matching = [
                s for s in series if s["MainDicomTags"].get("Modality") in analyzer.modalities
            ]
            if not matching:
                continue
            if self.store.has(study_uid, analyzer.checkpoint_sha256):
                self.log(f"{study_uid}: {analyzer.name} already done, skipped")
                outcomes.append("skipped")
                continue
            started = time.monotonic()
            try:
                out_dir = self.results_dir / study_uid / analyzer.name
                results = analyzer.analyze(self.orthanc, matching, out_dir, self.results_dir)
                status = "ok"
            except RetryableStudyError:
                raise
            except Exception as error:  # a bad study must not stop the worker
                results, status = {"error": f"{type(error).__name__}: {error}"}, "error"
            modalities = sorted({s["MainDicomTags"]["Modality"] for s in matching})
            added = self.store.insert(
                Result(
                    study_uid=study_uid,
                    orthanc_study_id=orthanc_id,
                    modality=",".join(modalities),
                    model=analyzer.name,
                    checkpoint_name=analyzer.checkpoint_name,
                    checkpoint_sha256=analyzer.checkpoint_sha256,
                    status=status,
                    results=results,
                    seconds=round(time.monotonic() - started, 3),
                )
            )
            self.log(f"{study_uid}: {analyzer.name} {status}, stored {added}")
            outcomes.append(status if added else "skipped")
            self.beat()
        self.beat()
        return outcomes

    def run(self, interval: float, heartbeat: Path | None = None) -> None:
        """Poll forever. Only a successful poll renews the readiness heartbeat."""
        if heartbeat is not None:
            self.heartbeat = heartbeat
        while True:
            try:
                changes = self.poll_once()
            except Exception as error:  # Orthanc or the database is down: retry later
                self.log(f"poll failed: {type(error).__name__}: {error}")
                time.sleep(interval)
            else:
                self.beat()
                if changes == 0:
                    time.sleep(interval)


CHECKPOINT_SETTINGS = ("CLASSIFIER_CHECKPOINT", "SEGMENTATION_CHECKPOINT")


def missing_checkpoints() -> list[str]:
    """The configured checkpoint paths that are not files. (Docker mounts a missing host file
    as an empty folder unless told not to, so a folder counts as missing.)"""
    paths = [os.environ[key] for key in CHECKPOINT_SETTINGS if os.environ.get(key)]
    return [path for path in paths if not Path(path).is_file()]


def idle() -> None:
    """Wait without a heartbeat: the container shows as unhealthy instead of restarting."""
    while True:
        time.sleep(3600)


def analyzers_from_env() -> list[Analyzer]:
    analyzers: list[Analyzer] = []
    classifier = os.environ.get("CLASSIFIER_CHECKPOINT")
    if classifier:
        analyzers.append(
            ClassifierAnalyzer.from_checkpoint(
                Path(classifier), expected_sha256=os.getenv("CLASSIFIER_CHECKPOINT_SHA256")
            )
        )
    segmentation = os.environ.get("SEGMENTATION_CHECKPOINT")
    if segmentation:
        analyzers.append(
            SegmentationAnalyzer.from_checkpoint(
                Path(segmentation), expected_sha256=os.getenv("SEGMENTATION_CHECKPOINT_SHA256")
            )
        )
    return analyzers


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="handle pending changes, then exit")
    parser.add_argument("--interval", type=float, default=5.0, help="seconds between polls")
    args = parser.parse_args(argv)
    load_env()
    torch.set_num_threads(int(os.environ.get("WORKER_THREADS", "4")))
    heartbeat_env = os.environ.get("WORKER_HEARTBEAT")
    heartbeat = Path(heartbeat_env) if heartbeat_env else None
    if heartbeat is not None:
        # A restarted container keeps /tmp: an old heartbeat must not count before this start.
        heartbeat.unlink(missing_ok=True)
    missing = missing_checkpoints()
    if missing:
        print(
            f"checkpoint file(s) not found: {', '.join(missing)}. On the host, run "
            "`python -m scripts.fetch_checkpoints` (it downloads them to the paths in .env and "
            "checks their sha256), then restart the worker. Waiting, not restarting.",
            flush=True,
        )
        idle()
        return
    analyzers = analyzers_from_env()
    for analyzer in analyzers:
        print(f"{analyzer.name}: {analyzer.checkpoint_name} sha256 {analyzer.checkpoint_sha256}")
    if heartbeat is not None:
        heartbeat.touch()  # the models are loaded
    url = os.environ.get("RESULTS_DB_URL")
    if not url:
        raise ValueError("set RESULTS_DB_URL")
    store = PostgresStore(url)
    results_dir = Path(os.environ.get("RESULTS_DIR", "results/worker"))
    worker = Worker(Orthanc.from_env(), store, analyzers, results_dir, heartbeat=heartbeat)
    if args.once:
        while worker.poll_once():
            pass
    else:
        worker.run(args.interval)


if __name__ == "__main__":
    main()
