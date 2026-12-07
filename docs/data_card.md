# Data card: solar panel condition images (Part 1 and 2)

> Filled in during ticket SS-04 from the outputs of notebook 01 (run from commit `85f9aee`). This
> page becomes the dataset section of the report.

## Source

* Kaggle: "Solar Panel Images Clean and Faulty Images",
  <https://www.kaggle.com/datasets/pythonafroz/solar-panel-images>
* Version downloaded: **2** (kagglehub path `.../pythonafroz/solar-panel-images/versions/2`;
  class folders sit under `Faulty_solar_panel/`)
* License: **Unknown** (Kaggle lists the license as "Unknown"; uploader "Afroz", version 2, last
  updated 2023-06-10). The images were scraped from the web, so their copyright stays with the
  original owners. We therefore do not redistribute any images: they are not committed to the repo
  (photo grids are stripped from notebook outputs), and the report cites the Kaggle dataset.
* How the images were collected: **scraped from the internet**, according to the dataset
  description, which also explains the slight class imbalance. Visually this is a mix of stock and
  professional photos, phone snapshots of house roofs, catalogue shots and a few collages, not one
  camera setup.

## Classes

| Class (our spelling) | Folder name on Kaggle | Raw files | Kept | Train | Val | Test |
|---|---|---|---|---|---|---|
| Clean | Clean | 193 | 186 | 131 | 27 | 28 |
| Dusty | Dusty | 190 | 182 | 127 | 26 | 29 |
| Bird-drop | Bird-drop | 207 | 155 | 106 | 26 | 23 |
| Snow-covered | Snow-Covered | 123 | 113 | 79 | 16 | 18 |
| Electrical-damage | Electrical-damage | 103 | 91 | 64 | 12 | 15 |
| Physical-damage | Physical-Damage | 69 | 62 | 46 | 8 | 8 |
| **Total** | | **885** | **789** | **553** | **115** | **121** |

## Cleaning (see ADR 0002)

* Unreadable files removed: **0**
* Exact duplicates removed: **85** (MD5 match; one copy of each kept)
* Images removed for label conflicts (same photo, different labels): **11**
* Near-duplicate groups kept together across the split: **63** groups, **145** images
* Near-duplicate threshold: dHash Hamming distance ≤ **5** (change only via a new ADR). **Kept at 5**
  after a visual check of all 36 cross-split image pairs with distance ≤ 12 (SS-04). Real copies
  (crops and resizes of one photo) appeared at distances 7–11, but so did unrelated photos, from
  distance 6 upwards. A higher threshold would catch only some copies and would merge unrelated
  images; merged images with different labels are dropped as label conflicts, which would remove
  rare-class photos.
* **Known leakage (accepted, not fixed):** these cropped or resized copies sit in different splits.
  The split was kept as it is and the leak is documented instead.

  | Copy pair | dHash distance | Splits |
  |---|---|---|
  | `Electrical-damage/Electrical (66).JPG` / `Electrical (11).jpg` | 7 | train / test |
  | `Dusty/Dust (21).jpg` / `Dust (2).jpg` | 8 | train / test |
  | `Electrical-damage/Electrical (96).jpg` / `Electrical (26).jpg` | 10 | train / test |
  | `Bird-drop/Bird (23).JPG` / `Bird (69).JPG` | 11 | train / test |
  | `Bird-drop/New/12.JPG` and `Bird (114).jpg` / `Bird (111).jpg` | 8, 11 | val / test |

  So 4 of the 121 test images (2 Electrical-damage, 1 Dusty, 1 Bird-drop) are copies of training
  images, which makes test scores slightly optimistic. Copies further apart than distance 12 (larger
  crops) cannot be found with dHash and were not searched for.
* Full list of exclusions with reasons: `splits/excluded.csv`

## Image properties

* Size range and median per class (width × height in pixels; all images are resized to 224 × 224
  for training):

  | Class | Width min–max (median) | Height min–max (median) |
  |---|---|---|
  | Clean | 250–6240 (800) | 180–4160 (768) |
  | Dusty | 149–5472 (1078) | 168–4032 (960) |
  | Bird-drop | 178–3024 (638) | 158–4032 (600) |
  | Snow-covered | 196–3000 (784) | 110–2250 (500) |
  | Electrical-damage | 164–4032 (474) | 125–5376 (398) |
  | Physical-damage | 260–3024 (700) | 136–4032 (521) |
* Formats and colour modes: 862 JPEG, 21 PNG, 2 MPO (a multi-picture JPEG variant); 866 RGB and
  19 RGBA (transparent PNGs; `load_rgb` pastes them onto white so transparent areas do not turn
  black). Counts are over all 885 raw files.
* Shortcut risks noticed (from the notebook 01 observations; check with Grad-CAM in SS-06):
  * **Framing:** Electrical-damage images are almost all close-ups of one or two cells; the other
    classes are mostly wide shots.
  * **Background:** Dusty panels are often on residential roofs with terracotta tiles; Clean and
    Snow-covered photos often show blue sky.
  * **Resolution:** Electrical-damage images are much smaller (median width 474 px vs 1078 px for
    Dusty), so after resizing they are upscaled and look softer.
  * **Watermarks:** a few (*shutterstock*, a vendor logo), spread over several classes, so a minor risk.
  * **Thermal images:** none found in 144 training images checked.

## Intended use and limitations

* Intended: training and evaluating a 6-class panel-condition classifier for a course project.
* **Not representative of field conditions.** Web photos differ from drone or fixed-camera
  inspection imagery in viewpoint, resolution and framing. Reported accuracy will not transfer
  directly to a real inspection pipeline. The planned Boston test set (own photos) probes this gap.
* Labels come from the dataset author and were not independently verified, apart from the
  conflicts found by duplicate detection.
* Small rare-class test sets (Physical-damage 8, Electrical-damage 15, Snow-covered 18 test images)
  make per-class recall noisy: one Physical-damage image is 12.5 percentage points of recall.
* Test scores are slightly optimistic: 4 test images are cropped copies of training images (see
  Cleaning above).
