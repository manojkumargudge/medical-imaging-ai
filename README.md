**For education only. Not for clinical use.**

# Medical Imaging AI (AIML-02)

A teaching project: chest X-rays (NIH ChestX-ray14) are classified by a DenseNet121 with
Grad-CAM maps, CT volumes (MSD Task09_Spleen) are segmented by a 3D U-Net, studies flow through
an Orthanc DICOM server and an inference worker, and a React viewer shows the results for review
with an audit log. Results are measured on named splits only: the classifier in
[docs/results_v2.md](docs/results_v2.md), the segmentation in
[docs/results_seg.md](docs/results_seg.md). What the models and the system cannot do is in
[docs/limitations.md](docs/limitations.md). Progress against the brief is tracked in
[docs/brief-evidence.md](docs/brief-evidence.md).

## Documentation and screenshots

- [docs/architecture.md](docs/architecture.md): how data, models and studies flow (Mermaid
  diagram).
- [docs/api.md](docs/api.md): every viewer API endpoint, its inputs and error codes;
  [docs/openapi.json](docs/openapi.json) is the exported OpenAPI document.
- [docs/limitations.md](docs/limitations.md): limits and bias, in plain terms.
- Screenshots of the demo stack (taken by viewing only: nothing was saved, selected or uploaded):
  - [worklist](docs/screenshots/demo_worklist.png)
  - [DX 00000116_000 with the Cardiomegaly Grad-CAM overlay](docs/screenshots/demo_dx_116_cardiomegaly_overlay.png)
  - [DX 00000116_000 scores table, Model scope and Known limits panels](docs/screenshots/demo_dx_116_scores_scope_limits.png)
    ([full page](docs/screenshots/demo_dx_116_full_page.png))
  - [DX 00000013_021](docs/screenshots/demo_dx_13.png)
  - [CT spleen_14, slice 34, mask on, A/P/R/L markers](docs/screenshots/demo_ct_spleen_14_slice34_mask.png)
  - [upload page (empty)](docs/screenshots/demo_upload_page_empty.png)
  - [audit log](docs/screenshots/demo_audit_log.png)
  - [review panel with history, from the test stack (synthetic test data and test reviews)](docs/screenshots/test_data_review_panel_with_history.png)
  - [real Fujifilm CR (MONOCHROME1) on the test stack, Nodule overlay, with the model-scope warning](docs/screenshots/test_tcia_covid19ar_cr_nodule.png).
    The image is from TCIA COVID-19-AR (patient COVID-19-AR-16434356), CC BY 4.0: Desai S, et al.
    (2020), The Cancer Imaging Archive, https://doi.org/10.7937/tcia.2020.py71-5978. The scores
    have no meaning for this image.

## Quick start: the whole demo stack

From a fresh clone, on Windows (PowerShell); prerequisites under [Setup](#setup). The models are
not trained here: training runs on Colab only (see Data versioning and the notebooks). Times are
what a fresh clone took on the development laptop.

1. **Python environment** (about 15 min the first time, mostly torch):
   ```powershell
   python -m venv .venv
   .venv\Scripts\python -m pip install -e ".[dev,api]"
   ```
2. **Settings:**
   ```powershell
   Copy-Item .env.example .env   # then set ORTHANC_PASSWORD and RESULTS_DB_PASSWORD
   ```
   The checkpoint paths in `.env.example` point to `C:\aiml02-checkpoints\`, outside the
   repository; change `CLASSIFIER_CHECKPOINT` and `SEGMENTATION_CHECKPOINT` for another place.
   To run a second copy of the stack, stop the first one and add
   `COMPOSE_PROJECT_NAME=<another name>` to its `.env`, so its containers and volumes are
   separate (the ports are the same).
3. **Checkpoints** (142 MB from the GitHub release
   [v1.0-models](https://github.com/manojkumargudge/medical-imaging-ai/releases/tag/v1.0-models),
   sha256-checked, never overwritten). Do this before the first `docker compose up`: Docker
   creates an empty folder where a missing checkpoint should be.
   ```powershell
   .venv\Scripts\python -m scripts.fetch_checkpoints
   ```
4. **Demo data** (Kaggle account and API token: see the note below the commands):
   ```powershell
   .venv\Scripts\kaggle datasets download nih-chest-xrays/data -f Data_Entry_2017.csv -p data/raw
   Expand-Archive data/raw/Data_Entry_2017.csv.zip -DestinationPath data/raw
   foreach ($f in "00000116_000.png", "00000013_021.png") {
       .venv\Scripts\kaggle datasets download nih-chest-xrays/data -f "images_001/images/$f" -p data/raw/demo
   }
   .venv\Scripts\python -m src.data.spleen download --root data/raw   # about 1.5 GB, 12 min
   ```
   `-p data/raw/demo` is right: Kaggle keeps the `images_001/images/` part of the path.
   Kaggle: on 2026-11-15 these three downloads worked with no Kaggle credentials on the machine
   (Kaggle CLI 2.2.5). Kaggle can require sign-in for dataset downloads; if the CLI asks for
   credentials, create a Kaggle account, download an API token (Settings → API → Create New
   Token) and save it as `%USERPROFILE%\.kaggle\kaggle.json`. Never commit it (`.gitignore`
   lists `kaggle.json`). The spleen download (1.5 GB) can stop part way on a slow connection, and
   rerunning the command starts over. To resume instead, fetch the archive with curl (rerun it
   to continue from where it stopped), then run the `src.data.spleen download` command above: it
   checks the md5 (`410d4a301da4e5b2f6f86ec3ddba524e`), skips the download and extracts.
   ```powershell
   curl.exe -L -C - --retry 3 --retry-all-errors --speed-limit 10000 --speed-time 60 -o data/raw/Task09_Spleen.tar https://msd-for-monai.s3-us-west-2.amazonaws.com/Task09_Spleen.tar
   ```
5. **Start, migrate, load** (the first `--build` took about 13 min; later starts take under a
   minute):
   ```powershell
   docker compose up -d --build --wait     # Orthanc, results DB, worker, API, frontend
   .venv\Scripts\python -m src.service.migrate   # once, with the stack up
   .venv\Scripts\python -m scripts.upload_demo   # the 3 demo studies (2 NIH DX, MSD spleen_14 CT)
   ```
   The worker processes the 3 studies in about 90 s; the worklist shows them as Done.
6. **Checks:** `.venv\Scripts\python -m pytest` (348 passed, 37 skipped on a fresh clone with the
   demo data above, 2026-11-16: the skipped tests need the full datasets, the real-scanner
   DICOMs, dciodvfy or the integration test stack).

Then open http://127.0.0.1:8080. `compose.yaml` merges `docker-compose.base.yml`,
`docker-compose.worker.yml`, `docker-compose.api.yml` and `docker-compose.frontend.yml`. Every
service has a healthcheck (the worker's reads a heartbeat file that it deletes on start, then
touches after loading the models, after each study and after each poll; its start period is
180 s), each
waits for the services it needs, every port is bound to 127.0.0.1, and every image is pinned to
a version. `docker compose down` stops and removes the containers and
keeps the volumes (Orthanc studies, results database); do not add `-v` unless you mean to delete
them.

## Layout

- `src/data/split.py`: patient-level train/val/test split (standard library only)
- `src/data/eda.py`: EDA report, written to `docs/eda.md`
- `src/data/spleen.py`: MSD Task09_Spleen download, case-level split (DVC stage `seg_split`), EDA
- `src/data/preprocess.py`: DVC stage `preprocess`: 224px grayscale shards with a checksum
  manifest, plus the ImageNet mean and std for the loader
- `src/dicom/convert.py`: NIH PNG -> DICOM DX and spleen NIfTI -> DICOM CT series, read back with pydicom
- `src/models/`: DenseNet121 classifier (config, data and augmentation, training, metrics,
  evaluation), 3D U-Net segmentation (`segmentation.py`), shared checkpoint helpers
- `configs/classifier.yaml`, `configs/segmentation.yaml`: the fixed training configs
- `src/explain/gradcam.py`: Grad-CAM overlays for the classifier
- `notebooks/colab_preprocess.ipynb`: download, `dvc repro preprocess`, `dvc push` on Colab
- `notebooks/colab_train.ipynb`: train and evaluate the classifier on a Colab GPU
- `notebooks/colab_seg.ipynb`: 3D U-Net training and evaluation on a Colab GPU
- `dvc.yaml`, `params.yaml`: DVC pipeline (stages `split`, `preprocess`, `seg_split`)
- `tests/`: pytest tests
- `configs/`: configuration
- `data/`: local data, gitignored
- `reports/`: classifier metrics JSON (after the Colab run)
- `frontend/`: the React viewer (Vite, TypeScript), `docker-compose.frontend.yml`
- `src/api/`: the viewer's read-only API (FastAPI), `Dockerfile.api`, `docker-compose.api.yml`
- `migrations/`: numbered SQL for the results database, applied by `src/service/migrate.py`
- `compose.yaml`: the whole demo stack in one command
- `docs/`: `brief.md` (the brief), `brief-evidence.md` (requirement tracker), `architecture.md`,
  `api.md` and `openapi.json`, `limitations.md`, `screenshots/`, `eda.md`, `results.md`, `results_v2.md`, `results_seg.md`, `dicom-notes.md`

## Setup

Prerequisites: Python 3.11, Docker with Compose, and for the viewer's frontend Node.js 22.22.2
or a later 22.x (`frontend/.nvmrc`; `package.json` `engines` is `>=22.22.2 <23`).

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev,api]"
```

On Linux or macOS, install with the CPU-only PyTorch index, as CI does, or pip fetches the CUDA
builds (several GB): `PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu pip install -e
".[dev,api]"`.

## Data

Dataset: NIH ChestX-ray14 on Kaggle, `nih-chest-xrays/data` (CC0). The three metadata files
come from the Kaggle API, without credentials:

```powershell
foreach ($f in "Data_Entry_2017.csv", "train_val_list.txt", "test_list.txt") {
    .venv\Scripts\kaggle datasets download nih-chest-xrays/data -f $f -p data/raw
}
```

`Data_Entry_2017.csv` and `train_val_list.txt` arrive as `.zip`; extract them in `data/raw/`.

Then build the splits and the report:

```powershell
.venv\Scripts\dvc repro split
.venv\Scripts\python -m src.data.eda --splits-dir data/splits --out docs/eda.md
```

- The test split is the official `test_list.txt`. Val is 10% of the `train_val_list.txt` patients,
  chosen with seed 42 (`params.yaml`). No patient is in two splits; the stage fails if one is.
- The `split` stage runs `python` from the path, so any Python 3.11 works; `split.py` needs no
  packages.
- Labels are NLP-mined from radiology reports, not radiologist-verified.

## Segmentation data (MSD Task09_Spleen)

Medical Segmentation Decathlon Task09: 41 labelled portal-venous CT volumes (NIfTI), label 1 =
spleen. Source: the copy MONAI downloads (`msd-for-monai` on S3, CC-BY-SA 4.0), checked against its
md5. The 20 unlabelled challenge test volumes are not used.

```powershell
.venv\Scripts\python -m src.data.spleen download --root data/raw   # about 1.5 GB, md5 checked
.venv\Scripts\dvc repro seg_split
.venv\Scripts\python -m src.data.spleen eda --task-dir data/raw/Task09_Spleen --split data/seg_splits/spleen.csv --out docs/eda.md
```

- DVC stage `seg_split`: the labelled cases are split by case into 29 train, 6 val and 6 test (seed
  42; `params.yaml`). The stage prints the counts and fails if a case, image or label file is in two
  splits. MSD gives no patient IDs, so one case is treated as one patient.
- Only `dataset.json` is a dependency: the split depends on the case list, not on the volumes. The
  volumes are not tracked by DVC (public, md5-checked download), so they take no Drive space.
- `docs/eda.md` has a spleen section (volumes, spacing, sizes, spleen volume), generated from the
  NIfTI headers and labels. Each EDA generator replaces only its own section of that file.

## DICOM conversion

`src/dicom/convert.py` turns the public data into DICOM for the Orthanc and viewer steps. Both
paths read back with pydicom (`read_dx`, `read_ct_series`), and the tests compare pixels and
geometry. What this proved is in [docs/dicom-notes.md](docs/dicom-notes.md).

```powershell
.venv\Scripts\python -m src.dicom.convert nih --png <image.png> --data-entry data/raw/Data_Entry_2017.csv --out data/dicom/nih/<image>.dcm
.venv\Scripts\python -m src.dicom.convert spleen --nifti data/raw/Task09_Spleen/imagesTr/spleen_2.nii.gz --out data/dicom/spleen_2
```

- NIH PNG -> DX (For Presentation), MONOCHROME2, 8 bits. PatientID is the NIH patient ID;
  PixelSpacing is computed from the original spacing and the resize to 1024. No names or dates.
- MSD NIfTI -> CT series, one file per slice, HU with rescale tags. ImagePositionPatient,
  ImageOrientationPatient, PixelSpacing and SliceThickness are computed from the affine (RAS -> LPS).
- UIDs are new, under pydicom's root, and derived from the source name. Reconverting the same file
  gives the same UIDs.
- Existing files are never overwritten. `data/dicom/` is gitignored, like all data (`*.dcm`).
- The DX files carry the DX Image module (chest anatomic region code, ImageLaterality U,
  identity rescale and Presentation LUT, a 0-255 window, LOG / sign -1 pixel intensity). The CT
  files carry BodyPartExamined ABDOMEN and empty PatientPosition and AcquisitionNumber. `dciodvfy`
  finds no errors in either; see Known limitations below for its warnings.

## Real scanner DICOMs

Four real chest X-ray files, none of them in git, test the pipeline on scanner output rather
than converted PNGs:

| file | source | license | modality, photometric, transfer syntax, bits stored |
|---|---|---|---|
| `RG1_J2KR.dcm` | NEMA WG04 RG1 (Philips CR, chest PA) via pydicom-data | no formal license; local use only | CR, MONOCHROME1, JPEG 2000 lossless, 15 |
| `RG1_J2KI.dcm` | the same image, lossy | no formal license; local use only | CR, MONOCHROME1, JPEG 2000 lossy, 15 |
| `covid19ar_cr.dcm` | TCIA COVID-19-AR, COVID-19-AR-16434356 (Fujifilm CR) | CC BY 4.0 | CR, MONOCHROME1, Implicit VR Little Endian, 10 |
| `covid19ar_dx.dcm` | TCIA COVID-19-AR, COVID-19-AR-16424105 (Philips DX, AP) | CC BY 4.0 | DX, MONOCHROME2, Implicit VR Little Endian, 12 |

```
python -m scripts.fetch_real_dicom    # data/raw/real_dicom/, sha256-checked, never overwrites
python -m scripts.check_real_dicom    # test stack only (.env.test): upload, worker, API checks
```

`check_real_dicom` uploads each file to the test Orthanc, waits for the worker, and checks:

- the 14 scores against the same pipeline run outside Docker (within 1e-6);
- a raw Grad-CAM map for every label, which re-blends to the stored overlay within 1 grey level;
- that the API serves the image and a map, and labels the study `unknown`, so the viewer shows
  the model-scope warning.

All four passed on 2026-11-07 ([reports/real_dicom_check.json](reports/real_dicom_check.json));
`tests/test_real_dicom.py` checks that report. With the files present, it also checks the tags,
the hashes, and that MONOCHROME1 renders inverted (bone bright). Without them, as in CI, those
tests skip. JPEG 2000 is decoded by Pillow (already a dependency); no extra decoder was needed.
RG1_J2KR and RG1_J2KI share all their UIDs, so the check gives the J2KI copy new UIDs derived
from its hash; its compressed pixel data is sent unchanged.

TCIA data: Desai S, et al. (2020). Data from Chest Imaging with Clinical and Genomic Correlates
Representing a Rural COVID-19 Positive Population [Data set]. The Cancer Imaging Archive.
https://doi.org/10.7937/tcia.2020.py71-5978 (CC BY 4.0). Also cite: Desai S, et al. Chest
imaging representing a COVID-19 positive rural U.S. population. Scientific Data 7, 414 (2020).
https://doi.org/10.1038/s41597-020-00741-6

The scores on these files have no meaning. The model was trained on NIH ChestX-ray14 PNGs, and
these files come from other scanners, other processing and a different population. They show
that the files are read, displayed and run, not that the model works on them.

## Known limitations

General limits and bias are in [docs/limitations.md](docs/limitations.md). For DICOM:

- **dciodvfy warnings on our generated files** (dicom3tools snapshot 20260927, 0 errors on the
  NIH DX 00000116_000 and 00000013_021, and on all 54 slices of spleen_14):
  - Study Date, Study Time and Study ID are empty (DICOMDIR warnings, 3 per file). They are
    removed on purpose: no dates in de-identified data.
  - DX only: no ViewCodeSequence, although ViewPosition (PA/AP) is set (1 warning).
- **Uploaded PNGs** (`/api/uploads`) become DX with two dciodvfy errors that cannot be fixed
  honestly: PatientOrientation and ImagerPixelSpacing are unknown for an arbitrary PNG, so they
  are left out rather than made up.
- **PixelIntensityRelationship** in our DX is LOG with sign -1 by assumption. NIH does not say
  how its PNGs relate to X-ray intensity.
- **Real scanner files have validator findings too.** These are not ours to fix, and the
  pipeline does not need the attributes involved. Per file:

  | file | dciodvfy errors | warnings | errors found |
  |---|---|---|---|
  | RG1 (both) | 2 | 15 | PixelSpacing is 0\0 |
  | covid19ar_cr | 1 | 14 | Laterality present when not allowed |
  | covid19ar_dx | 4 | 28 | empty ImageLaterality and code scheme, no AnatomicRegionSequence |
- **Tested scanner formats are few.** Four files have been tested: MONOCHROME1 (CR), MONOCHROME2
  (DX), JPEG 2000 lossless and lossy, and uncompressed. JPEG baseline/lossless, JPEG-LS, RLE,
  multi-frame images, VOI LUT sequences and For Processing DX have not been tested on real files.
- **Landscape images are squashed** to 224x224, as in training (a plain resize). The
  Fujifilm CR is 2045 wide by 1378 high, so the model sees it distorted. The overlay is
  stretched back over the full image, so it lines up with what the model saw.
- **No view code for PA/AP.** Our DX files set ViewPosition but no ViewCodeSequence. This is
  the last dciodvfy warning on them, besides the deliberately empty study date, time and ID.
- **The worker image is not built in CI.** CI builds the API and frontend images (integration
  job) but not `Dockerfile` (torch, MONAI), so a broken worker build is only found on a local
  `docker compose up --build`.

## Data versioning (DVC remote on Google Drive)

The default DVC remote is a folder on Google Drive, `MyDrive/aiml02-dvc`, configured in
`.dvc/config` as the Colab mount path `/content/drive/MyDrive/aiml02-dvc`.

**Storage rule:** data is built and read on the Colab VM disk. Drive holds only the DVC remote
(written by `dvc push`), the training checkpoints and the reports. The notebooks delete nothing on
Drive. The code enforces this: the preprocess stage and the training loader refuse any data path
under `/content/drive`.

**On Colab**, `notebooks/colab_preprocess.ipynb` does the following:

1. It checks free disk space on the VM and on Drive (`df -h`) and stops if either is short.
2. It downloads the Kaggle zip (about 45 GB) to the VM and reads the images straight from it.
   Only the three metadata files are copied out, and they are checked against `dvc.lock`.
3. It runs `dvc repro preprocess` with `NIH_ZIP` (the zip) and `AIML02_RESUME_DIR`
   (`/content/work/nih_224`, on the VM). Shards are built there and recorded in its manifest only
   when complete. A rerun in the same session skips finished shards; a disconnect wipes the VM, so
   the run starts over. The DVC cache is set to hardlink, so it adds no second copy.
4. It verifies the shards and the manifest, with counts on both sides and a check that no patient
   is in two splits, then runs `dvc push` to the Drive remote.
5. It copies `dvc.lock` to `MyDrive/aiml02-runs/preprocess/dvc.lock.<commit>`.
6. It deletes the zip from the VM only if you type `DELETE`, and only after the checks pass.

Stage `preprocess`: deps `data/splits` and the code; params `preprocess.*` in `params.yaml`; outs
`data/processed/nih_224/` (shards, `shards.csv`, `images.csv`, `preprocess.json`) and
`data/manifests/nih_224.csv` (one row per image: split columns plus shard and sha256).

- Images are stored as 8-bit grayscale PNG, not as normalized floats. Float32 RGB would need about
  67 GB. The ImageNet mean and std are stage params, recorded in `preprocess.json` and applied by
  the loader (`src/models/data.py`), after the channel is copied to RGB.
- The zip is not a DVC dependency. Hashing 45 GB is slow, and the zip is deleted afterwards. The
  stage instead checks that the zip has exactly the split images and records its name and size.
- The stage command uses `$NIH_ZIP`, so it runs on Linux (Colab), not in Windows `cmd`.

Then commit the `dvc.lock` from Drive (step 5), so that `dvc pull` knows the outputs:

```powershell
Copy-Item "G:\My Drive\aiml02-runs\preprocess\dvc.lock.<commit>" dvc.lock
git diff dvc.lock   # only the preprocess entry should be new
```

**On the laptop**, through [Google Drive for desktop](https://www.google.com/drive/download/):

1. Install it and sign in with the same Google account. `My Drive` appears as a drive letter,
   for example `G:\My Drive`.
2. In its settings, either choose **Mirror files**, or right-click `My Drive\aiml02-dvc` and choose
   **Make available offline**. Streamed files are fetched one by one on first read, which makes
   `dvc pull` slow.
3. Point DVC at the local path. This goes to `.dvc/config.local`, which is not committed, so the
   Colab path in `.dvc/config` stays as it is:

   ```powershell
   .venv\Scripts\dvc remote modify --local drive url "G:\My Drive\aiml02-dvc"
   .venv\Scripts\dvc pull preprocess
   .venv\Scripts\dvc status --cloud
   ```

`dvc push` from the laptop goes to the same folder and syncs to Drive in the background. Wait for
Drive for desktop to finish syncing before you run the Colab notebooks.

`notebooks/colab_train.ipynb` runs `dvc pull` to the VM disk (about 2.4 GB) and trains from
there. It asserts that the data path is not under `/content/drive`.

### Drive usage

| What | Where on Drive | Size |
|---|---|---|
| DVC remote: NIH 224px shards (`data/processed/nih_224`) | `aiml02-dvc/` | 2.40 GB (measured, `dvc.lock`: 57 shards plus manifests, 60 files; about 21 KB per image) |
| DVC remote: NIH manifest (`data/manifests/nih_224.csv`) | `aiml02-dvc/` | 14.7 MB (measured, `dvc.lock`) |
| DVC remote: split CSVs | `aiml02-dvc/` | 5 MB (measured locally) |
| Classifier checkpoints, 5 epochs | `aiml02-runs/classifier/` | 5 × 84.5 MB = 0.42 GB (measured: DenseNet121 weights + AdamW state) |
| Segmentation checkpoints, every 10 of 200 epochs | `aiml02-runs/segmentation/` | 20 × 57.9 MB = 1.16 GB (measured: 3D UNet weights + Adam state) |
| MSD Task09_Spleen volumes | not on Drive | 0 (downloaded to the VM disk, md5 checked) |
| Reports and `dvc.lock` copies | `aiml02-runs/` | under 1 MB |
| **Total** | | **about 4.0 GB** |

The NIH sizes are from the Colab preprocess run (`dvc.lock`). The checkpoint sizes were measured
locally by saving one checkpoint of each model, before training. The preprocess notebook still checks for about 7 GB
free on Drive, because it was written with the earlier 6 GB shard estimate; the real need is about
2.4 GB.

## Classifier

DenseNet121 with ImageNet weights (torchvision `IMAGENET1K_V1`) and a 14-output head, one per NIH
finding, trained with multi-label BCE. "No Finding" means all 14 targets are 0. The fixed config
is in `configs/classifier.yaml`:

- batch 64, AdamW with lr 1e-4 (weight decay 0.01), at most 5 epochs, AMP on GPU
- one checkpoint per epoch to `MyDrive/aiml02-runs/classifier/`, never overwritten; a rerun
  resumes after the latest one, and refuses if the config changed
- best epoch = highest mean AUROC over the 14 labels on val
- augmentation on the train split only: rotation up to 5 degrees, shift up to 5%, brightness and
  contrast up to 10%. There are no flips, because left and right matter in a chest X-ray (heart
  position). Val and test are only scaled and normalized, and a test checks this.

Evaluation (`src/models/evaluate.py`) scores the best epoch on val and test and writes
`reports/classifier_metrics.json`, `reports/classifier_thresholds.json` and `docs/results.md`:

- AUROC per label, with positive and negative counts
- one threshold per label, chosen on val only (highest F1) and applied unchanged to test
- AUROC by sex and by age band. Ages above 100 are recording errors, so those images are counted
  but not scored.

`python -m src.models.evaluate` now writes report version 2 by default:
`reports/classifier_metrics_v2.json`, `reports/thresholds_v2.json` and `docs/results_v2.md`.
Version 1 (`--version 1`) is unchanged, and an existing report is never replaced without
`--overwrite`. Version 2 adds:

- a second threshold set, also chosen on val only: per label, the highest threshold with val
  sensitivity of at least 0.80. Labels with fewer than 30 val positives get no threshold (score
  only). Test sensitivity and specificity are reported for both sets.
- 95% bootstrap intervals (1000 resamples, seed 42, percentile) for per-label test AUROC and the
  test mean AUROCs. Patients are resampled, each with all of its images.
- sex and age-band means over one label set per grouping: the labels with at least 10 positives in
  every group of that split, so that the groups are compared on the same labels.

On Colab, after training (`--checkpoint-dir` points at the Drive checkpoints; the reports go to
the same Drive folder):

```
!python -m src.models.evaluate --checkpoint-dir /content/drive/MyDrive/aiml02-runs/classifier \
    --metrics /content/drive/MyDrive/aiml02-runs/classifier/reports/classifier_metrics_v2.json \
    --thresholds /content/drive/MyDrive/aiml02-runs/classifier/reports/thresholds_v2.json \
    --results /content/drive/MyDrive/aiml02-runs/classifier/reports/results_v2.md \
    --repo-commit "$(git rev-parse HEAD)"
```

Run `notebooks/colab_train.ipynb` on a GPU runtime. On Colab, the notebooks use Colab's own torch
build. The versions it uses are recorded in each checkpoint and in the report, and may differ from
the local pins.

## Grad-CAM

`src/explain/gradcam.py` shows which regions of a chest X-ray raised one label's score.

- **Target layer:** the classifier's last dense block (`features.denseblock4`).
- **Preprocessing:** the image goes through the evaluation path: `resize_png` from the
  preprocess stage, then the test-split transform from `src/models/data.py`.
- **Output:** a map the size of the model input with values in [0, 1].

```
python -m src.explain.gradcam --checkpoint epoch_003.pt --image 00000013_045.png     --label Cardiomegaly --out-dir reports/gradcam
```

This writes:

- an overlay PNG
- a JSON with the score, plus the threshold and reliability from `configs/viewer_thresholds.yaml`

It runs on CPU and never overwrites a file. Tests check four things:

- the map size
- the value range
- determinism
- the sanity check: the map changes when the top layers are randomized

The sanity check was also run on the trained checkpoint (`epoch_003.pt`). The classifier and
the last dense block were randomized, and the trained and randomized maps compared:

- correlation -0.19 for 00000013_045 (Cardiomegaly)
- correlation 0.23 for 00000013_021 (Effusion)
- correlation -0.18 for 00000013_020 (Pneumothorax)

So the maps depend on the trained weights. That does not show they mark the finding.

Twelve demo overlays from test-split images are in
[docs/figures/gradcam](docs/figures/gradcam/README.md): two sets chosen by fixed rules, with
scores and where each map sits. A map shows what raised the score, not where a finding is.
Caveats from the demo:

- Devices: 4 of the 6 first-set images show a pacemaker, including both Cardiomegaly images.
- Label specificity: maps for different labels can cover nearly the same region.

## Segmentation model (3D U-Net)

MONAI `UNet` with `spatial_dims=3`, channels 16-32-64-128-256, residual units, batch norm, 2
output channels (background, spleen). The fixed config is in `configs/segmentation.yaml`; the code is
`src/models/segmentation.py`.

- Preprocessing (every split): reorient to RAS, resample to 1.5 mm isotropic, CT window -57 to
  164 HU mapped to [0, 1] and clipped, crop to the body.
- Train split only: four random 96^3 crops per volume (half centred on spleen), then light
  augmentation: a small random affine (rotation up to 10 degrees, scaling up to 10%, probability
  0.2) and an intensity shift of up to 0.1. There are no flips, because the spleen is on the left.
  A test checks that val and test get no random transform.
- Dice + cross-entropy loss, Adam with lr 1e-4, batch 2 volumes (8 crops), at most 200 epochs, AMP
  on GPU.
- Every 10 epochs: sliding-window inference over each whole val volume (96^3 windows, overlap
  0.25), spleen Dice per case, and a checkpoint to `MyDrive/aiml02-runs/segmentation/`. Checkpoints
  are never overwritten; a rerun resumes after the latest one, and refuses if the config changed.
  The best checkpoint has the highest val mean Dice.
- `python -m src.models.segmentation evaluate` scores the best checkpoint on val and test (Dice
  per case) and writes `reports/segmentation_metrics.json`.

Run `notebooks/colab_seg.ipynb` on a GPU runtime. It downloads the data to the VM disk, rebuilds
`seg_split` and stops if `dvc.lock` changes, then trains and evaluates.

## Orthanc and the results database

`docker-compose.base.yml` runs two services, for synthetic or public de-identified data only:

- **Orthanc** (`orthancteam/orthanc:26.9.1`):
  - REST API and web UI on `127.0.0.1:8042`, with basic auth on.
  - DICOM on `127.0.0.1:4242`. The DICOM protocol itself has no password, so the port is bound
    to localhost only.
  - A study becomes `StableStudy` 5 s after its last instance arrives.
- **Results Postgres** (`postgres:16.14`) on `127.0.0.1:5434`, separate from the AIML-01 database
  on 5432. Port 5433 is taken by a local PostgreSQL 18 service on the development machine. The
  port is `RESULTS_DB_PORT` in `.env`.

```
cp .env.example .env              # then set both passwords; .env is never committed
docker compose -f docker-compose.base.yml up -d --wait   # Orthanc and the results DB only
python -m scripts.upload_demo     # 2 NIH demo PNGs as DX, MSD spleen_14 as a CT series
```

`scripts/upload_demo.py` converts the files with `src/dicom/convert.py`: no names or dates, and
UIDs derived from the source. A rerun therefore reports `AlreadyStored` instead of duplicating.
It then checks that each study can be found in Orthanc.

`tests/test_orthanc_integration.py` uploads synthetic DX and CT studies, finds them, and checks
that a wrong password is refused.

**Integration tests never use the demo stack.** They run against a separate Compose project,
`aiml02-test`, configured by `.env.test`:

| setting | demo stack | test stack |
|---|---|---|
| ports | 8042, 4242, 5434 | 18042, 14242, 15434 |
| viewer API and frontend ports | 8000, 8080 | 18000, 18080 |
| worker results folder | `results/worker` | `results/worker-test` |
| Docker volumes | `aiml02_*` | `aiml02-test_*` |
| Orthanc name | `aiml02` | `aiml02-test` |
| database | `aiml02_results` | `aiml02_results_test` |

The tests read only `.env.test`, and they check the Orthanc name and the database name before
doing anything.

```
python -m scripts.make_test_env                               # writes .env.test, never overwrites
docker compose -p aiml02-test --env-file .env.test up -d --wait
AIML02_INTEGRATION=1 python -m pytest -m integration
```

The CI job `integration` does the same.

**Resetting the demo.** `scripts/reset_demo.py` returns the demo stack to the three demo studies
only. It deletes:

- every study in the demo Orthanc
- every row of `inference_results`
- the worker's output files under `results/`

It keeps the viewer's tables (`reviews`, `audit_log`, `uploads`) and checks that their row
counts are unchanged. A review refers to its result row, so the reset refuses, before deleting
anything, while any review exists.

`audit_log` is append-only: database triggers refuse UPDATE, DELETE and TRUNCATE. A reset
therefore keeps the old audit rows, including the `inference_done` rows of the results it
deletes. When the worker processes the re-uploaded studies, it adds one new `inference_done`
row per result: 3 for the demo, so the count grows by 3 with every reset.

It then re-uploads with `upload_demo.py`. It shows the counts and asks you to type `wipe` before
deleting anything. It checks that it is on the demo stack by Orthanc name and database name, and
it keeps the worker's change-log position. Stop the worker before running it, and start it again
afterwards.

## Inference worker

`src/service/worker.py` polls Orthanc's `/changes` for `StableStudy` events and stores the last
change sequence in the results database, so a restart resumes where it stopped. For each study:

- **DX/CR series:** the DenseNet121 classifier with Grad-CAM (all 14 labels). It records:
  - scores, which are not calibrated probabilities
  - the threshold, its set and the reliability flag from `configs/viewer_thresholds.yaml`
  - one overlay PNG per label (the map blended over the 224px image), and the raw Grad-CAM map
    as an 8-bit grey 224px PNG (`cam`), so the viewer can colour and blend it itself.
    Re-blending the raw map gives the stored overlay within 1 grey level.
  The 8-bit MONOCHROME2 images converted from NIH PNGs go through unchanged. Other DX images are
  windowed and scaled to 8 bits, which differs from the training data.
- **CT series:** the 3D U-Net with the evaluation transforms and sliding-window inference. It
  records the spleen mask as NIfTI in the model's space (RAS, 1.5 mm, body crop, with its
  affine) and the spleen volume.

Results go to the Postgres table `inference_results`:

- **Key:** one row per (StudyInstanceUID, checkpoint sha256), so reruns and repeated
  `StableStudy` events add nothing.
- **Columns:** model, checkpoint name and hash, status, results JSON, seconds, and created_at.
  Output paths in the results JSON are relative to `RESULTS_DIR`.
- **Errors:** a study that fails is stored with status `error`, and the worker moves on. Delete
  that row to retry it.

The worker runs CPU only. The image (`Dockerfile`) holds code and configs only. The checkpoints
are files on this machine, kept in `C:\aiml02-checkpoints\` (outside the repository):

- `epoch_003.pt`: the classifier, sha256 `1a35108eeeac9726b9f9d718e737c9d42a7325b40fcbdc9e08d46de96b501708`
- `epoch_180.pt`: the U-Net, sha256 `8839d5379168dd6c64e869356a86eeed72cfc9bb7409d3386d721096ac26cc36`

Both are assets of the GitHub release
[v1.0-models](https://github.com/manojkumargudge/medical-imaging-ai/releases/tag/v1.0-models).
`python -m scripts.fetch_checkpoints` downloads them to the paths in `.env` and checks these
values. If a checkpoint is missing, the worker logs which file and how to get it, then waits
(unhealthy) instead of restarting.

They are set as `CLASSIFIER_CHECKPOINT` and `SEGMENTATION_CHECKPOINT` in `.env` and mounted
read-only. They are never in the image or in git, and a test checks both. The worker logs each
checkpoint's sha256 at start-up, and every result row records it.

Worker time per study on CPU: 6 runs each inside the worker container. The first run in a new
process is the cold run (one-off set-up costs) and is shown on its own; the median and range are
of the 5 warm runs after it (`reports/worker_timing.json`):

| study | model | warm median | warm range | cold first run |
|---|---|---|---|---|
| DX 00000116_000 (1 image) | classifier + Grad-CAM for 14 labels | 6.9 s | 5.5 to 21.8 s | 6.0 s |
| DX 00000013_021 (1 image) | classifier + Grad-CAM for 14 labels | 7.6 s | 7.0 to 10.3 s | 10.5 s |
| CT spleen_14 (54 slices) | U-Net, sliding window | 13.7 s | 12.2 to 18.7 s | 66.6 s |

```
docker compose exec worker python -m src.service.timing --runs 6 --warm-up 1
```

- **Machine:** Intel Core i5-1235U laptop (2 performance and 8 efficiency cores), Docker Desktop
  VM with 12 CPUs and 10 GB, on AC power.
- **Threads:** the worker uses `WORKER_THREADS=4`.
- **What is timed:** download from Orthanc, inference and writing outputs (as the worker's
  `seconds` column). The outputs go to a temporary folder; nothing is written to the database.
- **Why the spread:** the same study on the same machine has taken anywhere from 5.5 to 28.7 s
  (DX) and 12.2 to 94.9 s (CT) across runs and days. The first run in a new process pays one-off
  set-up costs (66.6 s against a 13.7 s median for CT); after that, the time depends on which
  cores the VM's threads land on and on what else the laptop is doing. Earlier single-run
  numbers (24.2, 16.2 and 58.5 s) were one point in that spread.
- **Grad-CAM:** most of the DX time. It runs one forward and backward pass per label.

```
docker compose -f docker-compose.base.yml -f docker-compose.worker.yml up -d --build
python -m scripts.upload_demo
python -m scripts.check_worker    # real checks against the published outputs
```

Tests:

- `tests/test_worker.py` runs the worker with fake models and an in-memory Orthanc.
- `tests/test_worker_integration.py` runs it against the real services, using temporary tables
  (CI job `integration`).
- `scripts/check_worker.py` compares the worker on the real demo studies with the published
  outputs:
  - DX: scores must equal the Grad-CAM JSON scores within 1e-6.
  - CT: Dice on `spleen_14` must match `segmentation_metrics.json` within 0.005.

## Results database migrations

The results database schema is in `migrations/`, as numbered SQL files applied in order by
`src/service/migrate.py`. The table `schema_migrations` records each applied file and its
sha256, and the runner refuses an applied file that has changed: add a new file instead.
All pending files are applied in one transaction: if one fails, none is applied.
Migrations only add tables and triggers, and nothing in them drops or deletes data.

- `001_initial.sql`: the worker's tables (`inference_results`, `worker_state`) with
  `IF NOT EXISTS`, so it is a no-op on a database the worker created before migrations existed.
- `002_reviews_audit_uploads.sql`: the viewer's tables.
  - `reviews`: append-only. Decision `approve` or `reject`, reviewer required, comment required
    on reject, a unique `submit_token` (one per opened review panel, so a double submit is
    refused), and the reviewed `inference_results` row, which must belong to the same study.
    A study's current review state is its newest row.
  - `audit_log`: append-only. Events `upload`, `inference_done`, `inference_failed`, `review`.
    A trigger on `inference_results` adds `inference_done` or `inference_failed` for every new
    result row, in the same transaction.
  - `uploads`: who uploaded what file (kind, size, sha256) and the resulting study.

  Triggers refuse UPDATE, DELETE and TRUNCATE on `reviews` and `audit_log`. There is no login:
  the local stack accepts self-reported reviewer and uploader names.

```
python -m src.service.migrate --dry-run   # demo database (.env): list pending migrations
python -m src.service.migrate             # apply; prints row counts before and after
python -m src.service.migrate --env-file .env.test
```

`tests/test_migrate.py` checks file names, order and changed files without a database.
`tests/test_migrations_integration.py` runs the migrations on the test stack inside a
transaction that is rolled back: it checks an existing worker database keeps its rows, the
review rules, the audit trigger, and the append-only triggers.

## Viewer API

`src/api/` is the viewer's own API (FastAPI). Its writes are a review and an upload, each saved
with its audit row in one transaction. For education only, not for clinical use. The browser
talks only to this API: the Orthanc credentials are in the API container's environment and
nowhere else. The port is bound to 127.0.0.1.

| endpoint | returns |
|---|---|
| `GET /api/health` | database and Orthanc reachable, Orthanc name and stack (`demo` or `test`); 503 if either is down |
| `GET /api/studies` | worklist: study, patient ID, study name, modality, processing status, summary of the newest result, review status, source, updated time |
| `GET /api/studies/{id}` | the study, its series, the newest result per model, the latest review |
| `GET /api/studies/{id}/image` | the DX/CR image as an 8-bit PNG, from the DICOM file in Orthanc |
| `GET /api/studies/{id}/cam/{label}` | the raw Grad-CAM map (8-bit grey 224px PNG) of the newest classifier result |
| `GET /api/config/thresholds` | `configs/viewer_thresholds.yaml` and the note that scores are not calibrated probabilities |
| `GET /api/studies/{id}/reviews` | the study's reviews, newest first |
| `POST /api/studies/{id}/reviews` | save a review: `decision` (`approve` or `reject`), `reviewer`, `comment` (required to reject), `submit_token` (a UUID), `inference_result_id` (the result the reviewer saw) |
| `GET /api/audit?page=&page_size=` | the audit log, newest first, paged (at most 200 per page) |
| `GET /api/studies/{id}/ct/meta` | slice count, window 40/400, whether a mask exists, the first and last slice with mask, the stored spleen volume and the volume of the mask on the DICOM grid |
| `GET /api/studies/{id}/ct/slice/{k}` | slice k (0-based, in patient order) as an 8-bit PNG, window 40/400 |
| `GET /api/studies/{id}/ct/mask/{k}` | the spleen mask on slice k as a transparent PNG; 404 if k is out of range |
| `POST /api/uploads` | one file (`file`) and the uploader's name (`uploader`): a PNG or a DX/CR DICOM, stored in Orthanc as a new study |

An upload is checked by its content, never by its name (`src/api/uploads.py`):

- **PNG:** the PNG signature, mode L, RGB or RGBA, and an image that decodes. It is converted to
  a DX image with `png_to_dx`, PatientID `UPLOAD-<id>`.
- **DICOM:** the `DICM` preamble and pixel data the worker can read; modality DX or CR (a CT
  answers 422 "CT needs a full series; not supported for upload"); `PatientIdentityRemoved` must
  be `YES`.
- At most 20 MB (413 above), each side 256 to 4096 pixels (422 otherwise).
- New UIDs seeded by the upload ID and the file's sha256, so an upload never collides with
  another study; StudyDescription `Upload <id>`. The file name is kept in the `uploads` table
  only: it is never written into the DICOM or returned by the API.
- The same file again (same sha256, and its study still in Orthanc) answers 200 with the
  earlier study and adds nothing.
- The `uploads` row and its audit row (`event = upload`) are written only after Orthanc has
  stored the study. Orthanc down: 503 and no rows.

nginx allows 21 MB request bodies on `/api/uploads` only (1 MB elsewhere).

A review answers 409 if its submit token was saved before ("already saved"), or if
`inference_result_id` is not the study's newest result of that model ("a newer result exists,
reload"); 422 for a missing or invalid field, including a reject without a comment (the
database checks that too). The review and an audit row (`event = review`) are written in one
transaction. The local stack accepts self-reported reviewer names.

Study name: the DICOM StudyDescription, else the first SeriesDescription. The converter sets
StudyDescription (the NIH image name, or the MSD case); an upload's is `Upload <id>`. Summary: for DX,
how many of the 13 labels with a threshold are at or above it (Hernia is score only); for CT,
the spleen volume from the mask.

Processing status: `receiving` (Orthanc has not marked the study stable), `processing` (stable,
no result row yet for a model that should run), `done`, `failed` (the newest row is an error),
`no_model` (no DX, CR or CT series). Review status is the newest review: `none`, `approved` or
`rejected`. Source is `upload` if the study is in `uploads`, `demo` if its StudyInstanceUID is
one of the demo studies (`DEMO_NIH_IMAGES` and `DEMO_SPLEEN_CASE` in `src/service/stack.py`, the
list `upload_demo.py` and `reset_demo.py` use), and `unknown` otherwise. The viewer shows the
model-scope warning for every study that is not a demo study.

CT (`src/api/ct.py`): slices are ordered by ImagePositionPatient along the slice normal, never by
InstanceNumber. The worker's mask is in the model's space (RAS, 1.5 mm, cropped); the API puts it
on the DICOM grid by nearest neighbour through both affines, once per mask file and grid, and
caches the result as `.npz` in `CT_CACHE_DIR` (`results/api-cache`, the API's only writable
folder; the worker outputs stay read-only). Slice PNGs are cached in memory. Checked on the real
`spleen_14` (`tests/test_ct_real.py`, skipped without the data): the mask on the DICOM grid is
441.9 mL against 440.8 mL stored (+0.26%), and its Dice against the ground-truth label on the
same grid is 0.9673 (0.9579 reported on the 1.5 mm grid), so the orientation is right.

Display: the API flips a slice and its mask PNG with the same function when an image axis's
direction cosine is negative, so every axial series shows anterior up and the patient's right
on the image's left; the CT view puts A, P, R and L on the image edges from the orientation after
the flip. The converted MSD series keep ImageOrientationPatient `-1\0\0\0\-1\0` (valid DICOM),
which a viewer that draws the stored pixels as they are (Orthanc's own) shows rotated by 180
degrees.
Volumes and the mask itself do not change.

Safety checks:

- `{id}` must be a study ID that Orthanc lists, and `{label}` one of the 14 labels, before any
  file path is built. A stored file path must also resolve inside the results folder, which is
  mounted read-only. Anything else is 404, including path-traversal attempts (tested).
- Orthanc or the database down, or Orthanc refusing the credentials: 503, with a message
  naming the service and the reason.

The API image (`Dockerfile.api`, `requirements-api.txt`) has no torch or MONAI; nibabel reads the CT masks.

```
python -m src.service.migrate                         # once: the API reads the viewer's tables
docker compose -f docker-compose.base.yml -f docker-compose.api.yml up -d --build --wait
curl http://127.0.0.1:8000/api/studies
```

The test stack runs its own API on port 18000 (`API_PORT` in `.env.test`), with its own results
folder. Tests: `tests/test_api.py` (fake Orthanc and database), `tests/test_api_packaging.py`
(pins, image contents, ports, mounts), and `tests/test_api_integration.py` (test stack only: a
study from upload to review, 503s, and the API container). An `.env.test` written before this
change needs `API_PORT=18000`, `FRONTEND_PORT=18080` and
`WORKER_RESULTS_DIR=./results/worker-test` added.

## Viewer

`frontend/` is the React viewer (Vite, TypeScript). For education only, not for clinical use:
every page carries the banner "For education only. Not for clinical use." The browser talks only
to the viewer's origin; nginx serves the build and proxies `/api` to the API, so the browser
never calls Orthanc and the frontend holds no credentials.

Built so far:

- **Worklist:** patient ID, study name, modality, processing status and review status as text
  badges (the colour only repeats the text), a summary of the newest result, source, and the
  updated time in the browser's time zone (for example "06 Nov 2026, 10:40 IST"). A click
  anywhere on a row opens the study. It refreshes every 3 s only while a study is being received
  or processed. If the API reports a service down (`/api/health` 503), it says which one and why.
- **DX view:** the image with the raw Grad-CAM map coloured in the browser (jet, as the worker)
  and stretched over the whole image, as the model saw it (resized, not cropped). Overlay on/off,
  opacity (default 0.45) and a label picker. The scores table lists the 14 labels with score,
  threshold, above or below in text, the low-reliability badge, and Hernia as score only, under
  the note that scores are not calibrated probabilities. Panels: known limits (from the Grad-CAM
  demo and the test-split metrics) and model scope (NIH ChestX-ray14 frontal X-rays only).
- **CT view:** the slices with a slider ("k / N"), arrow keys, previous and next, "jump to
  spleen" (the first slice with mask), the spleen mask on or off with an opacity slider, and the
  spleen volume. The next and previous slices are loaded ahead. `?slice=<n>` (1-based) opens a
  given slice.
- **Review panel** (DX and CT): Approve or Reject, with neither selected at first; the
  reviewer's name; a comment, required to reject. Save is enabled only when that is complete,
  and only a click saves: there is no form, so Enter never submits. The button is disabled while
  saving, and each opened panel sends a new submit token, so a double click saves once. 409 and
  422 messages from the API are shown. The history is below, newest first, and the panel says
  the local-name and hosted-account note.
- **Audit log:** a paged table, newest first (link in the header).

- **Upload:** one PNG or DX/CR DICOM file and the uploader's name, checked in the browser first
  (PNG or DICOM by content, at most 20 MB) and again by the API. Then the worklist opens, and the
  new study refreshes until it is processed. A file uploaded before links to the earlier study.
  The upload page, and the DX view of an uploaded study, warn: "Trained on NIH ChestX-ray14
  frontal chest X-rays. Scores for other images have no meaning."


```
docker compose -f docker-compose.base.yml -f docker-compose.api.yml -f docker-compose.frontend.yml \
    up -d --build --wait                  # http://127.0.0.1:8080 (FRONTEND_PORT)
cd frontend && npm ci && npm run dev      # development: http://127.0.0.1:5173, /api -> :8000
cd frontend && npm run typecheck && npm test
```

Tests (Vitest, CI job `frontend`): status and review badges, polling that stops when nothing is
processing, the 503 message, the scores table (Hernia, flags), and the browser's colouring and
blending, compared with the worker's stored overlay for DX 00000116_000 / Cardiomegaly at 0.45:
max difference 2 grey levels per channel (fixtures from `scripts/export_blend_fixture.py`). The
integration job also starts the frontend container and checks that it serves the viewer with a
Content-Security-Policy and proxies `/api` to the test stack's API.

## Checks

```powershell
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m ruff format --check .
.venv\Scripts\python -m mypy
.venv\Scripts\python -m pytest
```

CI (`.github/workflows/ci.yml`) runs the same checks on CPU, with torch from the PyTorch CPU
index. Training, augmentation, evaluation and the preprocess stage are tested on tiny synthetic
images (`tests/conftest.py`). Tests marked `real_data` skip in CI, because `data/` is not in git.

## Hosted research demo

The local quick start is intended for loopback access. Use the hosted Compose
override and HTTPS gateway together for remote access. Use a fresh stack seeded
only with public or synthetic images whose metadata and visible pixels were
checked for identifiers. Existing uploads can contain legacy metadata. Never
copy the development Orthanc volume into a hosted stack.

### Start the stack

1. On a Linux x86-64 VM, install Docker Engine with Compose and Caddy. Point an
   approved DNS hostname to the VM. Permit inbound TCP 80 and 443, and restrict
   SSH to administrative addresses. Keep all published Compose ports on loopback.
   The gateway connects to the frontend on loopback port 8080. The frontend
   can reach the API over the viewer network. Orthanc, PostgreSQL and the
   worker use a separate data network that the API also joins. Orthanc disables
   its DICOM listener. PostgreSQL retains a loopback port for migrations and backups.
2. On persistent storage, configure the checkpoint and results paths in a
   private environment file based on .env.example. Create the results and CT
   cache directories with ownership UID/GID 10001 before starting Compose.
   Make the read-only checkpoints readable by UID 10001. Generate independent
   Orthanc and database credentials using URL-safe characters. Keep the default
   results database name so the migration command recognizes it. Add DEMO_HOST, DEMO_REVIEWERS (quoted,
   space-separated account names), and DEMO_GATEWAY_SECRET (32 random bytes
   encoded as lowercase hexadecimal). Limit file access to the service operator.
3. Install deploy/Caddyfile as the host Caddy configuration. Set DEMO_HOST and
   DEMO_GATEWAY_SECRET in the Caddy service environment as well. In
   /etc/caddy/demo-users.caddy, put one username and Caddy password hash per
   line, generated interactively with caddy hash-password. Use named accounts.
   People outside DEMO_REVIEWERS can view images and outputs. Reviewers can
   upload, submit decisions and read the audit log. The API records the gateway
   account as the actor. Browser writes must originate from the demo hostname.
4. Fetch release checkpoints and start the hosted override. Run migrations
   before opening inbound traffic, then validate Caddy and start it.

~~~sh
demo_compose() {
  docker compose -p aiml02-hosted --env-file .env.hosted \
    -f docker-compose.base.yml -f docker-compose.worker.yml \
    -f docker-compose.api.yml -f docker-compose.frontend.yml \
    -f deploy/compose.hosted.yml "$@"
}
python -m scripts.fetch_checkpoints --env-file .env.hosted
demo_compose up -d --wait orthanc results-db
python -m src.service.migrate --env-file .env.hosted
demo_compose up -d --build --wait
~~~

The hosted worker checks the two release digests before loading. Use
worker logs and the heartbeat health check to diagnose missing or mismatched
artifacts. Confirm TLS from another network and verify that an anonymous
request gets an authentication challenge. Test a viewer and a reviewer
separately with synthetic data. Keep the public listener closed until these
checks pass.

### Operations and recovery

- Alert on API readiness failures, stale worker heartbeat, repeated inference
  failures, low free space, and growing study processing delay. Inspect Docker
  health status and service logs from the host. Limit local log retention and
  avoid forwarding image payloads or credentials.
- Back up Postgres with pg_dump in custom format. Capture the Orthanc volume
  and worker results from the same maintenance window, with the gateway closed
  and writers stopped. Record the image digests, release commit, checkpoint
  hashes and migration version. Encrypt backups, keep an independent copy, and
  restrict access to operators. The CT cache can be rebuilt.
- Rehearse restores on an isolated host or Compose project. Check that the
  worklist and study images align with database rows, overlays, reviews and the
  audit history. Validate a fresh synthetic inference before reopening traffic.
- Before upgrading an existing PostgreSQL 16.14 volume, take a verified backup
  and review the index maintenance guidance for both minor releases.
  [PostgreSQL 16.15 release notes](https://www.postgresql.org/docs/release/16.15/)
  and [PostgreSQL 16.16 release notes](https://www.postgresql.org/docs/release/16.16/).
- Keep the last working image digests and configuration. For rollback, close
  ingress and stop writers, then start the previous images. If a schema change
  is incompatible, restore the matching database, Orthanc and result snapshot
  into separate volumes, verify them, and switch ingress after validation.
- The development DVC toolchain includes DiskCache 5.6.3, affected by
  CVE-2025-69872. Keep its cache under a trusted local account and accept cache
  files only from trusted sources. The hosted API and worker install without
  the development extras.

### Capacity and cost

Start with 4 vCPUs, 16 GB RAM and a persistent SSD of at least 100 GiB for
a low-traffic CPU demo. Historical laptop runs measured warm median inference
of 6.9 and 7.6 seconds on two DX studies and 13.7 seconds on a 54-slice CT.
Measure peak RAM, disk growth and end-to-end latency on the selected host before
downsizing or adding GPU capacity.

- AWS Lightsail Linux IPv4, 4 vCPU, 16 GB and 320 GB SSD is $84/month at the
  listed rate. At $0.05/GB-month, 100 GB of billed snapshot data adds $5.
  [AWS bundle pricing](https://docs.aws.amazon.com/lightsail/latest/userguide/amazon-lightsail-bundles.html)
  and [snapshot pricing](https://aws.amazon.com/lightsail/faq/).
- GCP Compute Engine e2-standard-4 in Iowa is approximately $111.49/month
  for 730 hours with 100 GiB of balanced persistent disk and one external IPv4
  address. Add snapshots, egress, monitoring beyond included usage and tax.
  [GCP compute pricing](https://cloud.google.com/products/compute/pricing/general-purpose)
  [disk pricing](https://cloud.google.com/products/block-storage)
  and [IPv4 pricing](https://cloud.google.com/vpc/network-pricing).

These are planning estimates. Confirm region, traffic and backup usage before
authorizing spend. This deployment is for education and research only.
