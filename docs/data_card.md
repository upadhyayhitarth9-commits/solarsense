# Data card: solar panel condition images (Part 1 and 2)

> Fill in every **TODO** during ticket SS-04 from the outputs of notebook 01. This page becomes
> the dataset section of the report.

## Source

* Kaggle: "Solar Panel Images Clean and Faulty Images",
  <https://www.kaggle.com/datasets/pythonafroz/solar-panel-images>
* Version downloaded: **2** (kagglehub path `.../pythonafroz/solar-panel-images/versions/2`;
  class folders sit under `Faulty_solar_panel/`)
* License: **TODO (you)** (copy from the Kaggle page, and note any attribution requirement)
* How the images were collected: **TODO (you)** (check the dataset description; many images appear to
  be web-sourced photos rather than one camera setup)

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
* Near-duplicate threshold: dHash Hamming distance ≤ **5** (change only via a new ADR)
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
* Shortcut risks noticed (watermarks, thermal images, resolution differences by class): **TODO (you)**

## Intended use and limitations

* Intended: training and evaluating a 6-class panel-condition classifier for a course project.
* **Not representative of field conditions.** Web photos differ from drone or fixed-camera
  inspection imagery in viewpoint, resolution and framing. Reported accuracy will not transfer
  directly to a real inspection pipeline. The planned Boston test set (own photos) probes this gap.
* Labels come from the dataset author and were not independently verified, apart from the
  conflicts found by duplicate detection.
* Small rare-class test sets (Physical-damage 8, Electrical-damage 15, Snow-covered 18 test images)
  make per-class recall noisy: one Physical-damage image is 12.5 percentage points of recall.
