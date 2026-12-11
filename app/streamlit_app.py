"""
streamlit_app.py
----------------
Upload a burn-wound photo -> get predicted severity, confidence, and
a triage-priority recommendation.

Run with:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

# Allow importing from src/ regardless of where streamlit is launched from
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from dataset import eval_transforms, CLASS_NAMES  # noqa: E402
from model import build_model  # noqa: E402
from triage import get_triage_priority  # noqa: E402

CHECKPOINT_PATH = Path(__file__).resolve().parent.parent / "models" / "best_model.pt"

PRIORITY_COLOR = {
    "routine": "🟢",
    "urgent": "🟠",
    "immediate": "🔴",
}


@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model()
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, device


def predict(image: Image.Image, model, device):
    tensor = eval_transforms(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
    confidence, pred_idx = probs.max(dim=0)
    return CLASS_NAMES[pred_idx.item()], confidence.item(), probs.tolist()


def main():
    st.set_page_config(page_title="Burn Severity Triage Assistant", page_icon="🩹")
    st.title("🩹 Burn Severity Triage Assistant")
    st.caption("3rd Year Mini Project — Skin Burn Severity Classification from Photographs")

    st.warning(
        "⚠️ **Decision-support prototype only — not a diagnostic device.** "
        "Trained on a small, web-scraped dataset for academic purposes. "
        "Always confirm with a qualified clinician.",
        icon="⚠️",
    )

    if not CHECKPOINT_PATH.exists():
        st.error(
            f"No trained model found at `{CHECKPOINT_PATH}`. "
            f"Run `python src/prepare_data.py` then `python src/train.py` first."
        )
        return

    model, device = load_model()

    uploaded_file = st.file_uploader("Upload a burn-wound photo", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        col1, col2 = st.columns([1, 1])

        with col1:
            st.image(image, caption="Uploaded image", use_container_width=True)

        with col2:
            with st.spinner("Analyzing..."):
                pred_class, confidence, all_probs = predict(image, model, device)
                triage = get_triage_priority(pred_class, confidence)

            display_name = pred_class.replace("_", "-").title()
            st.subheader(f"Predicted: {display_name}")
            st.metric("Confidence", f"{confidence:.1%}")

            st.markdown(f"### {PRIORITY_COLOR[triage['priority']]} Triage priority: **{triage['priority'].upper()}**")
            st.caption(triage["reason"])

            st.markdown("**Class probabilities:**")
            for class_name, prob in zip(CLASS_NAMES, all_probs):
                st.progress(prob, text=f"{class_name.replace('_', '-')}: {prob:.1%}")

    st.divider()
    with st.expander("About this tool"):
        st.markdown(
            "- **Model:** EfficientNet-B0, transfer learning from ImageNet, "
            "fine-tuned on labeled burn-wound images.\n"
            "- **Triage logic:** first-degree -> routine, second-degree -> urgent, "
            "third-degree -> immediate referral, with automatic escalation when "
            "model confidence is low (safety margin against under-triage).\n"
            "- **Evaluation focus:** the project prioritizes catching severe "
            "(third-degree) cases over raw accuracy — see the project report "
            "for the full confusion matrix and under-triage analysis."
        )


if __name__ == "__main__":
    main()
