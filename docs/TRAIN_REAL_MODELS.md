# Train Real Agri-Cure Models (Phase 1)

Phase 1 crops: **arecanut, coconut, black_pepper, banana**.
This replaces heuristic color fallback with a real trained classifier (`trained-dl`).

## 1) Get datasets (Kaggle / Roboflow)

Use real labeled leaf/disease images. Recommended search keywords:

### Kaggle (search)
- `arecanut disease leaf dataset`
- `areca nut leaf disease`
- `coconut leaf disease dataset`
- `black pepper plant disease leaf dataset`
- `pepper leaf disease dataset`
- `banana leaf disease dataset`
- `banana sigatoka leaf disease`
- `plant village banana leaf`

### Roboflow (search)
- `arecanut leaf disease`
- `coconut leaf disease`
- `black pepper leaf disease`
- `banana leaf disease sigatoka panama`

Download/export as image folders (classification). If a dataset is detection/segmentation, crop to class folders first.

## 2) Folder structure (exact)

Place data at:
`data/datasets/cls/train/<class_name>/...`
`data/datasets/cls/val/<class_name>/...`

Class folder names must map to seed condition IDs. Use `__` instead of `:` (Windows-safe):
- `arecanut__mahali`          -> `arecanut:mahali`
- `arecanut__bud_rot`         -> `arecanut:bud_rot`
- `arecanut__healthy`         -> `arecanut:healthy`
- `coconut__bud_rot`          -> `coconut:bud_rot`
- `coconut__healthy`          -> `coconut:healthy`
- `black_pepper__quick_wilt`  -> `black_pepper:quick_wilt`
- `black_pepper__healthy`     -> `black_pepper:healthy`
- `banana__sigatoka`          -> `banana:sigatoka`
- `banana__healthy`           -> `banana:healthy`

Use the exact condition IDs from `data/seed_data.json` (after `:`) for disease folders. Add `<crop>__healthy` for healthy samples.

## 3) Train (RTX 3050 4GB, local)

From repo root:

```powershell
.\.venv\Scripts\python.exe ml\train_classifier.py --arch mobilenet_v3_large --data data\datasets\cls --out weights --epochs 12 --batch-size 16 --img-size 224
```

4GB-safe alternative (bigger model): 

```powershell
.\.venv\Scripts\python.exe ml\train_classifier.py --arch efficientnet_v2_s --data data\datasets\cls --out weights --epochs 12 --batch-size 8 --img-size 224
```

## 4) Train (Google Colab T4)

```bash
pip install torch torchvision pillow
python ml/train_classifier.py --arch efficientnet_v2_s --data data/datasets/cls --out weights --epochs 12 --batch-size 16 --img-size 224
```

Copy back to repo:
- `weights/agri_cls.pt`
- `weights/class_names.json`
- `weights/val_report.json`

## 5) Backend auto-load

No code change needed. Backend loads weights automatically:
- default: `weights/agri_cls.pt`
- or env var: `AGRI_CLS_WEIGHTS=C:\path\to\agri_cls.pt`

Check:
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
# GET http://127.0.0.1:8000/health -> cls_model_loaded:true
```

When weights are missing, `/detect` returns `model_mode:"heuristic-fallback-untrained"` + warning (not reliable). When loaded, it returns `model_mode:"trained-dl"` with real softmax probabilities.
