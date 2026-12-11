<<<<<<< HEAD
# Skin Burn Severity Classification from Photographs

3rd Year Mini Project — classifies burn-wound photos by depth/severity
(first / second / third degree) and outputs a triage-priority
recommendation (routine / urgent / immediate) for use in emergency and
tele-medicine triage settings.

---

## 1. Project structure

```
burn_severity_project/
├── data/
│   ├── raw/                # put the downloaded dataset here (unzipped)
│   └── processed/          # auto-created: train/val/test split, class folders
├── src/
│   ├── prepare_data.py     # converts raw dataset -> classification folder structure + splits
│   ├── dataset.py          # PyTorch Dataset + transforms + augmentation
│   ├── model.py            # EfficientNet-B0 transfer-learning model
│   ├── train.py            # training loop, class-weighted loss, checkpointing
│   ├── evaluate.py         # confusion matrix, per-class recall, under-triage analysis
│   └── triage.py           # maps model prediction -> triage priority
├── app/
│   └── streamlit_app.py    # upload image -> prediction + confidence + triage
├── models/                 # saved model checkpoints land here
├── outputs/                # confusion matrices, plots, metrics.json land here
├── requirements.txt
└── README.md
```

## 2. Getting the dataset

This project cannot download data automatically in this environment —
you need to grab it yourself (takes 2 minutes):

1. Go to: https://www.kaggle.com/datasets/shubhambaid/skin-burn-dataset
   (~1,300 images, first/second/third degree, YOLO-format labels)
2. Download and unzip it.
3. (Optional, recommended) Also grab the Papers-With-Code "Skin Burn
   Dataset" (https://paperswithcode.com/dataset/skin-burn-dataset) and
   merge its files into the same folder to boost your sample size —
   single burn datasets are small, and third-degree images especially
   are rare.

**Expected raw layout — one FLAT folder** with each image sitting next
to its matching YOLO `.txt` label file (this is how the Kaggle export
above comes, e.g. `img97.jpg` + `img97.txt`):

```
data/raw/archive/
├── img1.jpg
├── img1.txt        # YOLO format: "<class_id> x y w h", e.g. "2 0.5 0.5 0.3 0.4"
├── img2.jpg
├── img2.txt
└── ...
```

class_id 0/1/2 = first/second/third degree.

Just unzip the downloaded dataset so its contents land in
`data/raw/archive/` (create that folder if needed) and you're done —
`prepare_data.py` defaults to reading from there.

If your dataset instead has separate `images/` and `labels/`
subfolders, point the script at them explicitly:
```bash
python src/prepare_data.py --raw-images path/to/images --raw-labels path/to/labels
```

## 3. Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Works identically in Google Colab — just `!pip install -r requirements.txt`
and mount Google Drive for persistence, or clone this folder into your
Colab runtime.

## 4. Run the pipeline

```bash
# 1. Turn YOLO-labeled raw data into class folders + train/val/test split
python src/prepare_data.py

# 2. Train (EfficientNet-B0, transfer learning, class-weighted loss)
python src/train.py --epochs 20 --batch-size 32

# 3. Evaluate — confusion matrix + recall-focused report (saved to outputs/)
python src/evaluate.py --checkpoint models/best_model.pt

# 4. Launch the triage app
streamlit run app/streamlit_app.py
```

## 5. Design notes (for your project report)

- **Why EfficientNet-B0, not a bigger model:** dataset is small
  (~1-2k images after merging sources), so a lighter backbone with
  strong ImageNet features + fine-tuning avoids overfitting compared
  to EfficientNet-B4/B7.
- **Why class-weighted loss:** third-degree images are the rarest
  class but the most clinically important to catch — undersampling
  them naively would bias the model toward predicting "first/second
  degree" for everything.
- **Why we report recall, not just accuracy:** the abstract's whole
  point is avoiding under-triage. A model that's 85% accurate but
  misses 40% of third-degree cases as "first-degree" is dangerous in
  this application. `evaluate.py` reports per-class recall and flags
  the under-triage rate explicitly (severe case predicted as less
  severe).
- **Why the triage layer is rule-based, not learned:** keeps the
  safety-critical mapping (severity → urgency) transparent and
  auditable rather than another learned black box, and lets you argue
  in your viva that a human can inspect/adjust the rule table.
- **Confidence-based escalation:** the triage function auto-escalates
  low-confidence predictions to a higher urgency tier — safer default
  when the model is unsure.

## 6. Limitations to state explicitly in your report

- Small, web-scraped dataset — not clinically validated, likely skin-tone
  and lighting biases. Say this explicitly; it's expected and fine for
  a mini project, but claiming clinical readiness would be inaccurate.
- This is a decision-support prototype, not a diagnostic device — the
  Streamlit app should show a disclaimer to this effect (already included).
=======
# burn-skin-sensitivity
>>>>>>> ad0a972b5442bf4cbf8f7b085cdad154bdf627c4
