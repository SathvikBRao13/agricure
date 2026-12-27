# Local Dataset Catalog (India / Agri-Cure)

Shared reference for all subagents & training scripts. Generated from local inspection.

## 1) Kaggle: All Agriculture Related Datasets for India
- **Source**: `thammuio/all-agriculture-related-datasets-for-india` (KaggleHub)
- **Local path (workspace)**: `C:\Users\dvw13\.gemini\antigravity\scratch\agri-cure-ai\data\raw\india_agri_datasets\`
- **Cache path**: `C:\Users\dvw13\.cache\kagglehub\datasets\thammuio\all-agriculture-related-datasets-for-india\versions\4`
- **File**: `csv` (single CSV, no extension) — 205,185 bytes

### Actual contents (inspected)
- **Type**: India mandi/market commodity price data (**NOT** disease labels, **NOT** leaf/plant images).
- **Columns (8)**: `state, district, market, commodity, variety, arrival_date, min_price, max_price, modal_price`
- **Rows**: 2,238 data rows (+ header = 2,239 lines total)
- **Unique commodities**: 156

### Phase 1 crop relevance (commodity price rows present)
| Phase 1 crop | Commodity name(s) in CSV | Rows |
|---|---|---:|
| arecanut | `Arecanut(Betelnut/Supari)` | 9 |
| coconut | `Coconut` (29), `Coconut Seed` (7), `Copra` (14), `Coconut Oil` (1), `Tender Coconut` (1) | 52 |
| black_pepper | `Black pepper` (2), `Pepper garbled` (2) | 4 |
| banana | `Banana` (74), `Banana - Green` (22) | 96 |

**Conclusion**: Phase 1 crops **do appear** as market-price commodities, but this dataset has **no disease labels and no images**. Useful only for market/economics context, not vision disease training.

### Other useful Indian commercial crops/trees present (examples)
`Rubber` (1), `Cashewnuts` (2), `Mango` (2), `Mango (Raw-Ripe)` (3), `Papaya` (19), `Papaya (Raw)` (6), `Ginger(Green)` (40), `Ginger(Dry)` (8), `Turmeric` (8), `Turmeric (raw)` (3), `Cotton` (23), `Coffee` (not present as commodity name), `Tobacco` (2), `Paddy/Rice/Wheat/Maize` etc.

## 2) Kerala: Tree Leaf Image Dataset from Kerala, India
- **Source**: Uploaded zip `Tree_Leaf_Image_Dataset_from_Kerala,_India.zip`
- **Local path (workspace)**: `C:\Users\dvw13\.gemini\antigravity\scratch\agri-cure-ai\data\raw\kerala_tree_leaves\`
- **Extracted folder**: `Tree Leaf Image Dataset from Kerala, India\Leaf Dataset & Code\`
- **Files**:
  - `Tree leaf images\` — **161 `.jpg` files** (one image per species; filenames are scientific names)
  - `Metadata.xlsx` — 20,419 bytes (taxonomic/morphological metadata; title indicates Kerala, India; ~168 metadata rows)
  - `MATLAB_Codes.docx` — 23,639 bytes (MATLAB code for leaf segmentation/fractal complexity: grayscale/Otsu threshold/perimeter; example `Azadirachta indica.jpg`)

### Actual contents (inspected)
- **Type**: **Healthy leaf species-identification dataset** (botanical/taxonomic leaf images). 
- **NOT disease-labeled**. No disease classes, no healthy-vs-diseased splits, no symptom annotations. Images appear to be clean/healthy leaf specimens for species/morphology recognition.
- **Labeling**: species identity only (scientific name via filename/metadata). 

### Phase 1 crop match (scientific-name search in image filenames)
Searched for `Areca, Cocos, Piper, Musa` (arecanut/coconut/black pepper/banana): **NO MATCHES (0/161)**.
- Areca catechu (arecanut): absent
- Cocos nucifera (coconut): absent
- Piper nigrum (black pepper): absent
- Musa spp. (banana): absent

**Conclusion**: Kerala dataset does **not** cover Phase 1 crops. It is useful as healthy-species reference / morphology data, not for Phase 1 disease diagnosis.

### Matching useful Indian commercial crops/trees present (by filename/metadata)
| Species (image filename) | Relevance |
|---|---|
| `Anacardium occidentale.jpg` | Cashew (commercial) |
| `Artocarpus heterophyllus.jpg` | Jackfruit (commercial/food) |
| `Artocarpus hirsutus.jpg` | Wild jack (native timber/food) |
| `Artocarpus lingnanensis.jpg` | Artocarpus sp. |
| `Carica papaya.jpg` | Papaya (commercial) |
| `Coffea arabica.jpg` | Coffee (commercial; future crop) |
| `Hevea brasiliensis.jpg` | Rubber (major Kerala commercial) |
| `Mangifera indica.jpg` | Mango (commercial) |
| `Myristica fragrans.jpg` | Nutmeg (commercial spice) |
| `Myristica malabarica.jpg` | Malabar nutmeg (native) |
| `Syzygium aromaticum.jpg` | Clove (commercial spice) |
| `Syzygium cumini.jpg` | Jamun |
| `Syzygium aqueum/jambos/malaccense/samarangense.jpg` | Syzygium spp. (fruit trees) |
| `Theobroma cacao.jpg` | Cocoa (commercial) |

(Also contains many other Kerala/native trees: teak, neem, cinnamon, moringa, tamarind, etc.; total 161 species images.)

## Next steps for training (Agri-Cure)
1. **Do not use Kerala dataset as disease-training labels.** Treat as *healthy species leaf* reference only (species ID / morphology / augmentation sanity checks). If used, label as `healthy` + species, not disease.
2. **Do not use Kaggle CSV for vision training.** Use only for market-price/context features or dashboards; no disease/image signal.
3. **For Phase 1 disease models (arecanut/coconut/black_pepper/banana)**, pair with *disease-labeled* image datasets (e.g., PlantVillage where available, Kaggle/ICAR/field datasets with disease classes). Map labels into Agri-Cure disease taxonomy.
4. **Build/verify disease dataset catalog**: for each Phase 1 crop, source images with explicit disease class + healthy class; record license, class balance, and train/val/test split.
5. **Future crops**: Kerala species images can support species-ID baselines for cashew/jackfruit/papaya/coffee/rubber/mango/nutmeg/clove/cocoa; still need disease-labeled datasets per crop before disease diagnosis training.
6. **Training scripts**: point data loaders to workspace paths above; keep a manifest (path, crop, species, label_type=`healthy_species_id|market_price|disease`, source, license) before mixing datasets.
