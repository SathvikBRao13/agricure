# AgriCure AI — Dataset Inventory, Taxonomy & Deep Learning Architecture

**Phase 1 Scope:** South India multi-tier plantation intercrops — **Arecanut**, **Coconut**, **Black Pepper**, **Banana**  
**Platform:** Android-first (Flutter) + Python FastAPI AI backend + Firebase/Supabase  
**Languages:** English, Kannada, Malayalam

---

## 1. Crop–Disease–Pest–Deficiency Taxonomy (Phase 1)

### A. Arecanut (*Areca catechu*)
| Condition | Type | Visible Parts | Key Symptoms | Primary Verified Source |
|---|---|---|---|---|
| **Mahali / Koleroga (Fruit Rot)** | Fungal (*Phytophthora meadii*) | Nut, bunch, crown | Dark green water-soaked lesions, nut drop, whitish mycelium in wet monsoon | ICAR–CPCRI |
| **Yellow Leaf Disease (YLD)** | Phytoplasma | Lower/middle fronds | Yellowing starting at leaf tips, necrosis, reduced crown/nut size | ICAR–CPCRI |
| **Bud Rot** | Fungal (*Phytophthora palmivora*) | Crown / spindle leaf | Yellowing of central spindle, foul smell, rotting bud | ICAR–CPCRI |
| **Inflorescence Dieback** | Fungal (*Colletotrichum*) | Inflorescence / bunch | Yellowing & drying of floral axis from tip backward | ICAR–CPCRI |
| **Anabe / Foot Rot** | Fungal (*Ganoderma lucidum*) | Base of trunk, roots | Oozing reddish-brown liquid near base, wilting, bracket fungus | ICAR–CPCRI |
| **Spindle Bug** | Pest (*Carvalhoia arecae*) | Spindle / young fronds | Linear necrotic streaks, shredded young leaves | ICAR–CPCRI |
| **Mite Infestation** | Pest (*Raoiella indica*) | Leaf underside | Yellowish speckles turning bronze/rusty | ICAR–CPCRI |
| **Nitrogen / Potassium Deficiency** | Nutrient | Older fronds | Uniform yellowing (N) or marginal scorching (K) | UAS Dharwad / KAU |

### B. Coconut (*Cocos nucifera*)
| Condition | Type | Visible Parts | Key Symptoms | Primary Verified Source |
|---|---|---|---|---|
| **Bud Rot** | Fungal (*Phytophthora palmivora*) | Crown / spindle | Drooping/yellowing spindle leaf, soft foul-smelling rot | ICAR–CPCRI |
| **Root (Wilt) Disease** | Phytoplasma | Fronds, leaflets | Flaccidity/ribbing of leaflets, yellowing, marginal necrosis | ICAR–CPCRI |
| **Stem Bleeding** | Fungal (*Thielaviopsis paradoxa*) | Trunk / stem | Dark reddish-brown gummy exudation from trunk cracks | ICAR–CPCRI |
| **Leaf Blight / Grey Leaf Spot** | Fungal (*Pestalotiopsis palmarum*) | Older fronds | Oval greyish-white spots with dark brown margins | ICAR–CPCRI |
| **Rhinoceros Beetle** | Pest (*Oryctes rhinoceros*) | Fronds / crown | Characteristic V-shaped geometric cuts on opened leaves | ICAR–CPCRI |
| **Red Palm Weevil** | Pest (*Rhynchophorus ferrugineus*) | Trunk / crown | Oozing holes in trunk, chewed fiber, toppling crown | ICAR–CPCRI |
| **Eriophyid Mite** | Pest (*Aceria guerreronis*) | Tender nuts | Triangular yellow patches near perianth, brownish corky scarring | ICAR–CPCRI |
| **Magnesium / Boron Deficiency** | Nutrient | Older / young fronds | Interveinal yellowing (Mg); crinkled/hooked young leaflets (B) | ICAR–CPCRI / TNAU |

### C. Black Pepper (*Piper nigrum*)
| Condition | Type | Visible Parts | Key Symptoms | Primary Verified Source |
|---|---|---|---|---|
| **Quick Wilt / Foot Rot** | Fungal (*Phytophthora capsici*) | Collar, leaves, vine | Water-soaked black lesions, rapid yellowing & leaf drop in monsoon | ICAR–IISR |
| **Slow Decline** | Nematode + Fungal complex | Roots, leaves | Gradual yellowing, defoliation, root galls/necrosis | ICAR–IISR |
| **Pollu Disease (Anthracnose)** | Fungal (*Colletotrichum gloeosporioides*) | Berries / spikes, leaves | Hollow blackened berries, circular leaf spots with yellow halo | ICAR–IISR |
| **Leaf Spot / Bacterial Blight** | Bacterial / Fungal | Leaves | Irregular dark brown/black patches spreading from margins | ICAR–IISR |
| **Stunt Disease (Viral)** | Viral (PYMoV/CMV) | Leaves, vine | Mosaic/mottling, narrow deformed leaves, stunted internodes | ICAR–IISR |
| **Pollu Beetle** | Pest (*Longitarsus nigripennis*) | Tender berries, shoots | Feeding holes, hollow blackened berries | ICAR–IISR |
| **Mealybug / Scale** | Pest | Nodes, spikes, leaves | White cottony clusters, sooty mold | ICAR–IISR |

### D. Banana (*Musa spp.*)
| Condition | Type | Visible Parts | Key Symptoms | Primary Verified Source |
|---|---|---|---|---|
| **Sigatoka Leaf Spot (Yellow/Black)** | Fungal (*Pseudocercospora*) | Leaves | Yellow/brown streaks turning into necrotic spots with yellow halos | ICAR–NRCB |
| **Panama Wilt (Fusarium)** | Fungal (*Fusarium oxysporum*) | Outer leaves, pseudostem | Bright yellowing of oldest leaves, skirt-like collapse, internal discoloration | ICAR–NRCB |
| **Bunchy Top (BBTV)** | Viral | Crown / young leaves | Narrow erect chlorotic leaves bunched at top, dark green Morse-code streaks | ICAR–NRCB |
| **Anthracnose** | Fungal (*Colletotrichum musae*) | Fruit / bunch | Dark sunken lesions on peel, salmon-colored spore masses | ICAR–NRCB |
| **Moko / Bacterial Wilt** | Bacterial (*Ralstonia*) | Leaves, pseudostem, fruit | Wilting of young inner leaves, reddish fruit core rot | ICAR–NRCB |
| **Pseudostem Weevil** | Pest (*Odoiporus longicollis*) | Pseudostem | Small bore holes, gummy exudate, weakening stem | ICAR–NRCB |
| **Aphids / Thrips** | Pest | Leaves, fruit | Curled leaves, rust-colored fruit scarring (vector for BBTV) | ICAR–NRCB |
| **Potassium / Iron Deficiency** | Nutrient | Older / young leaves | Orange-yellow marginal leaf scorching (K); interveinal chlorosis on young leaves (Fe) | ICAR–NRCB |

---

## 2. Public Dataset Inventory & Real-World Gaps

| Source | Crops Covered | Format | Notes / Gaps |
|---|---|---|---|
| **PlantVillage** (Kaggle/GitHub) | Tomato, potato, pepper, etc. | Classification | Lab backgrounds — poor transfer to Indian fields without augmentation/fine-tuning. |
| **PlantDoc** | Multi-crop (incl. bell pepper, etc.) | Detection + Class | Real-world backgrounds; good for domain-adaptation pretraining. |
| **Kaggle Coconut & Arecanut Datasets** | Coconut (bud rot, stem bleeding, yellowing, pests), Arecanut (mahali, yellow leaf, healthy) | Classification / Detection | Varying label quality; verify labels against ICAR/CPCRI photos before training. |
| **Kaggle Black Pepper & Banana Datasets** | Black pepper leaf diseases; Banana Sigatoka, Panama, BBTV, healthy | Classification | Small sample sizes for rare diseases (e.g., Moko, Pollu beetle). |
| **Roboflow Universe** | Coconut, arecanut, banana, pepper | Detection / Segmentation | Useful for Stage 1 focal crop/part bounding boxes and masks. |
| **ICAR / CPCRI / IISR / NRCB / KAU / TNAU** | All 4 crops | Advisories, Package of Practices, CIBRC lists | Authoritative source for **treatment DB**, dosages, organic alternatives, waiting periods. |

### Critical Data Gaps (Must Build in Pilot)
1. **Mixed-farm focal scenes:** Pepper vines climbing arecanut/coconut trunks with banana understory.
2. **Same-plant time-series (before/after recovery) pairs:** Almost zero public datasets exist; your consented pilot uploads become your core moat.
3. **High-crown palm evidence:** Fallen nuts, lower fronds, trunk bleeding, and zoomed crown photos.

---

## 3. AI & Deep Learning Concepts for Modeling Relationships

Every DL/AI technique below directly answers a specific **relationship** question in AgriCure AI:

| Relationship to Learn | Recommended AI / DL Technique | What It Outputs |
|---|---|---|
| **Which plant/part is the user focusing on in a mixed farm?** | **Object Detection + Instance Segmentation** (`YOLOv8/11-seg` or `SAM 2` promptable mask) | Tight mask around *only* the focal leaf/nut/trunk/berry, ignoring background crops. |
| **How does texture/lesion relate to disease severity?** | **Vision Transformer / ConvNeXt + Semantic Segmentation** (`UNet++` / `SegFormer`) | Disease class + **% affected area**, lesion count, yellowing/necrosis texture score. |
| **How do two look-alike diseases differ using non-visual clues?** | **Multimodal Fusion** (Image embedding + tabular/context vector: *rain, tree age, season, spread*) | Re-weighted diagnosis probability (e.g., *Bud Rot* vs *Yellow Leaf* vs *Nutrient Deficiency*). |
| **How do Crop ↔ Part ↔ Disease ↔ Pest ↔ Treatment ↔ Escalation connect?** | **Knowledge Graph (KG) / Graph Neural Network (GNN)** (Neo4j or NetworkX in v1; GNN in v2) | Valid treatments strictly bound to the crop+disease+stage; never hallucinates dosages. Also models **intercrop spread** (e.g., aphids spreading BBTV across banana plots, *Phytophthora* attacking both coconut/arecanut/pepper in monsoon!). |
| **Is the updated photo *cured, improving, unchanged,* or *worsening*?** | **Siamese Network / Change Detection** (v2) + **Color/Lesion Severity Delta** (v1) | Embedding similarity + pixel-level delta on ghost-overlay aligned photos → recovery score. |
| **Why do we trust the result?** | **Explainable AI (Grad-CAM / Attention Heatmaps)** | Highlights the exact lesion/texture patch on the photo so the farmer sees *where* the AI looked. |
| **How does a farmer understand & act effortlessly?** | **LLM + RAG over Verified ICAR/CPCRI DB** (with Kannada/Malayalam translation + TTS) | Plain-language explanation grounded *only* in retrieved verified records. |
| **How does the model improve with few labeled field photos?** | **Transfer Learning + Few-Shot Metric Learning + Active Learning** | Routes low-confidence pilot scans to an expert review queue to retrain v2 efficiently. |

### Recommended Build Order
1. **v1 (Now / Prototype):** Knowledge Graph + Context Disambiguation + Verified Treatment DB + Classical CV Severity Delta (`demo.py`).
2. **v1.5 (Baseline ML):** Fine-tuned `YOLO-seg` (Stage 1 focal isolation) + `EfficientNetV2 / ConvNeXt` (Stage 2 disease classifier) + `UNet/SegFormer` (lesion mask %).
3. **v2 (Post-Pilot):** Multimodal fusion (image + weather/rain/age) + Siamese recovery-comparison model trained on real before/after pilot pairs + GNN for plot-level outbreak & intercrop spread prediction.
