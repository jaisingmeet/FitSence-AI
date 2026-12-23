# Third-Party Notices & Verified Licenses

FitSense AI relies on the following third-party open-source libraries, pretrained models, and research datasets. Licenses listed below were verified against official project pages on 2026-12-22:

| Component | Official Source | License | Restrictions / Notes |
|---|---|---|---|
| **Ultralytics YOLOv8** | https://github.com/ultralytics/ultralytics | **AGPL-3.0** | Copyleft; closed-source commercial use requires an Ultralytics Enterprise license. |
| **MediaPipe Pose** | https://developers.google.com/mediapipe | **Apache-2.0** | Permissive; keep copyright and license notices. |
| **FASHN VTON v1.5** | https://huggingface.co/fashn-ai/fashn-vton-1.5 | **Apache-2.0** | Permissive; used via HF Space or optional self-hosted worker. |
| **Amazon BodyM Dataset** | https://registry.opendata.aws/bodym | **CC BY-NC 4.0** | Non-commercial research use; raw dataset is NOT redistributed here. |
| **DeepFashion2** | https://github.com/switchablenorms/DeepFashion2 | **Non-commercial research & educational use** | Code components use Simplified BSD; dataset/weights are non-commercial only. |
| **ANSUR II** *(reference literature)* | U.S. Army Anthropometric Survey II | **Public Domain** (tabular data; CC0 on Kaggle) | Referenced in anthropometric background notes. |
| **Myntra Catalog Sample** | `final/data/sample/` | Proprietary source (sample schema only) | Bulk scraped catalog & cookies excluded; provided as ≤30 row/brand educational sample only. |
| **Flask, Werkzeug, scikit-learn, pandas, numpy, scipy, joblib, XGBoost, gradio_client, PyTorch** | PyPI | BSD-3-Clause / Apache-2.0 | Installed via `requirements-laptop.txt`; not vendored in git. |

## Optional Scraper npm Dependencies (`package.json`)

Verified directly from each package's own `package.json` (`license` field):

| Package | Version | License | Node Engine |
|---|---|---|---|
| `csv-parser` | `3.2.1` | MIT | `>= 10` |
| `csv-writer` | `1.6.0` | MIT | *(not specified)* |
| `dotenv` | `17.4.2` | BSD-2-Clause | `>= 12` |
| `playwright` | `1.62.1` | Apache-2.0 | `>= 20` |
| `playwright-extra` | `4.3.6` | MIT | `>= 12` |
| `puppeteer-extra-plugin-stealth` | `2.11.2` | MIT | `>= 8` |

If you plan any commercial deployment, replace all **CC BY-NC 4.0** / **non-commercial** weights and datasets and verify compliance with **AGPL-3.0** or obtain commercial licenses.

*Background / literature (not used in the current release):* **VITON-HD** (https://github.com/shadow2496/VITON-HD, **CC BY-NC 4.0**) was studied as coursework background only; neither its checkpoints nor its runner are included in this release.

## Model Weights Notice *(not legal advice)*

While this repository's source code is licensed under **AGPL-3.0**, the separately downloadable pretrained/trained model weights (`v1.0-models`) were trained on or derived from **Amazon BodyM (CC BY-NC 4.0)**, **Myntra product size charts** (proprietary source), and **DeepFashion2 (non-commercial research & educational use)**. Accordingly, those weight files are provided for **non-commercial research and educational use only**, unless the respective upstream dataset/model licences allow broader use.
