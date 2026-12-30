# V4 Dataset Upload Note (Colab / Drive)

Goal: place the v4 training dataset in Google Drive so `ml/colab_train_v4_agri.ipynb` (and `ml/train_v4_colab.py`) can find all **32 classes** (same class mapping as v3).

## Canonical Drive paths (match notebook)
- Drive run root: `/content/drive/MyDrive/yosh_runs`
- Dataset dir (upload/extract here): `/content/drive/MyDrive/yosh_runs/dataset`
- Output dir (checkpoints/reports, resume-safe): `/content/drive/MyDrive/yosh_runs/output`
- Repo in Colab runtime: `/content/agri-cure-ai` (clone/copy)
- Optional Drive repo copy (if not cloning): `/content/drive/MyDrive/yosh_runs/agri-cure-ai`

**Do not use** `/content/drive/MyDrive/yosh_runs/agri-cure-ai/{dataset,output}` for dataset/output; the notebook expects `.../yosh_runs/dataset` and `.../yosh_runs/output`.

## Expected dataset folder keys (v3/v4 FOLDER_MAPS)
Place these folders under the dataset root (or map them via `disease_paths.json`):
- `arecanut/`
- `banana/`
- `black_pepper/`
- `black_pepper_extra/`
- `coconut/`
- `coconut_healthy_extra/`
- `kerala_tree_leaves/` (recommended; used as `other:non_target_tree` negative class)

The notebook passes `--data-root /content/drive/MyDrive/yosh_runs/dataset` and `--kerala-dir /content/drive/MyDrive/yosh_runs/dataset/kerala_tree_leaves`. The training script auto-discovers the key folders under `--data-root`.

## Layout A (recommended): extracted folders
Upload/extract so the final structure is:
```text
MyDrive/yosh_runs/dataset/
  arecanut/...
  banana/...
  black_pepper/...
  black_pepper_extra/...
  coconut/...
  coconut_healthy_extra/...
  kerala_tree_leaves/...            # optional but recommended (other:non_target_tree)
  disease_paths.json                # optional (only if you want explicit mapping)
```
Then run the notebook as-is (`--data-root /content/drive/MyDrive/yosh_runs/dataset`).

## Layout B: zip + explicit mapping
1. Upload zip to: `MyDrive/yosh_runs/dataset/agri_dataset.zip`
2. In Colab, unzip (notebook cell 5) to: `/content/drive/MyDrive/yosh_runs/dataset/extracted/`
3. Ensure `disease_paths.json` maps the required keys to extracted folder paths:
   - keys: `arecanut`, `banana`, `black_pepper`, `black_pepper_extra`, `coconut`, `coconut_healthy_extra`
   - place at: `MyDrive/yosh_runs/dataset/disease_paths.json` (notebook auto-passes it if present)
4. Set/pass `--data-root` to the extracted folder that contains those key folders (or keep dataset root and use `--paths-json` for explicit paths). If needed, also pass `--kerala-dir /content/drive/MyDrive/yosh_runs/dataset/kerala_tree_leaves`.

## Zip/unzip steps (quick)
- Local (PowerShell example): zip the dataset folders into `agri_dataset.zip`, then upload to `MyDrive/yosh_runs/dataset/`.
- Colab unzip (notebook): extracts `agri_dataset.zip` to `/content/drive/MyDrive/yosh_runs/dataset/extracted/`.
- Manual Colab unzip:
```bash
mkdir -p /content/drive/MyDrive/yosh_runs/dataset/extracted
unzip -q /content/drive/MyDrive/yosh_runs/dataset/agri_dataset.zip -d /content/drive/MyDrive/yosh_runs/dataset/extracted
```

## disease_paths.json
- Optional for Layout A (auto-discovery). Useful/explicit for Layout B.
- Must contain the key names above mapped to actual extracted directory paths.
- Keep it in dataset dir: `/content/drive/MyDrive/yosh_runs/dataset/disease_paths.json`.

## Outputs (v4 only; do not overwrite v3)
- Deploy checkpoint: `/content/drive/MyDrive/yosh_runs/output/agri_cls_v4.pt`
- Resume checkpoint: `/content/drive/MyDrive/yosh_runs/output/agri_cls_v4_ckpt.pt`
- Eval report: `/content/drive/MyDrive/yosh_runs/output/eval_report_v4.json`

`predict_dl.py` remains backward compatible (missing `temperature` defaults to 1.0); do not replace `weights/agri_cls_v3.pt`.
