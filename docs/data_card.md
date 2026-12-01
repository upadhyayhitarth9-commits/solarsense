# Data card: solar panel condition images (Part 1 and 2)

> Fill in every **TODO** during ticket SS-04 from the outputs of notebook 01. This page becomes
> the dataset section of the report.

## Source

* Kaggle: "Solar Panel Images Clean and Faulty Images",
  <https://www.kaggle.com/datasets/pythonafroz/solar-panel-images>
* Version downloaded: **TODO** (the number at the end of the kagglehub path)
* License: **TODO** (copy from the Kaggle page, and note any attribution requirement)
* How the images were collected: **TODO** (check the dataset description; many images appear to
  be web-sourced photos rather than one camera setup)

## Classes

| Class (our spelling) | Folder name on Kaggle | Raw files | Kept | Train | Val | Test |
|---|---|---|---|---|---|---|
| Clean | Clean | TODO | | | | |
| Dusty | Dusty | | | | | |
| Bird-drop | Bird-drop | | | | | |
| Snow-covered | Snow-Covered | | | | | |
| Electrical-damage | Electrical-damage | | | | | |
| Physical-damage | Physical-Damage | | | | | |
| **Total** | | | | | | |

## Cleaning (see ADR 0002)

* Unreadable files removed: **TODO**
* Exact duplicates removed: **TODO**
* Images removed for label conflicts (same photo, different labels): **TODO**
* Near-duplicate groups kept together across the split: **TODO** groups, **TODO** images
* Near-duplicate threshold: dHash Hamming distance ≤ **5** (change only via a new ADR)
* Full list of exclusions with reasons: `splits/excluded.csv`

## Image properties

* Size range and median per class: **TODO**
* Formats and colour modes: **TODO**
* Shortcut risks noticed (watermarks, thermal images, resolution differences by class): **TODO**

## Intended use and limitations

* Intended: training and evaluating a 6-class panel-condition classifier for a course project.
* **Not representative of field conditions.** Web photos differ from drone or fixed-camera
  inspection imagery in viewpoint, resolution and framing. Reported accuracy will not transfer
  directly to a real inspection pipeline. The planned Boston test set (own photos) probes this gap.
* Labels come from the dataset author and were not independently verified, apart from the
  conflicts found by duplicate detection.
* Small rare-class test sets (**TODO**: exact counts) make per-class recall noisy.
