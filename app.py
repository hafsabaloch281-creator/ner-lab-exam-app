import html
import pandas as pd
import streamlit as st
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

MODEL_ID = "Ahm-d18/Lab-Examination-Model"

st.set_page_config(
    page_title="Named Entity Recognition (NER)",
    page_icon="🏷️",
    layout="wide",
)

# Entity badge styling & human-readable labels
ENTITY_META = {
    "PER": {
        "label": "Person",
        "bg": "#DBEAFE",
        "text": "#1E40AF",
        "border": "#93C5FD",
    },
    "ORG": {
        "label": "Organization",
        "bg": "#DCFCE7",
        "text": "#166534",
        "border": "#86EFAC",
    },
    "LOC": {
        "label": "Location",
        "bg": "#FEF3C7",
        "text": "#92400E",
        "border": "#FCD34D",
    },
    "MISC": {
        "label": "Miscellaneous",
        "bg": "#F3E8FF",
        "text": "#6B21A8",
        "border": "#D8B4FE",
    },
}

SAMPLES = {
    "Tech & Business": (
        "Satya Nadella visited London and met with researchers from Google."
    ),
    "Global Politics": (
        "Barack Obama spoke at the United Nations headquarters in New York."
    ),
    "Sports & Travel": (
        "Cristiano Ronaldo arrived in Riyadh after playing a match in"
        " Portugal."
    ),
}

# Sidebar with model info & legend
with st.sidebar:
  st.header("🤖 Model Information")
  st.markdown(f"**Model:** [`{MODEL_ID}`](https://huggingface.co/{MODEL_ID})")
  st.markdown("**Architecture:** `distilbert-base-cased`")
  st.markdown("**Dataset:** `lhoestq/conll2003`")
  st.markdown("**Validation Accuracy:** `98.96%`")

  st.divider()
  st.subheader("🎨 Entity Legend")
  for code, meta in ENTITY_META.items():
    st.markdown(
        f"<div style='margin-bottom:8px;'>"
        f"<span style='background:{meta['bg']}; color:{meta['text']}; "
        f"border:1px solid {meta['border']}; padding:3px 10px; "
        f"border-radius:12px; font-weight:600; font-size:0.85rem;'>"
        f"{code} — {meta['label']}</span></div>",
        unsafe_allow_html=True,
    )

  st.divider()
  min_conf = st.slider(
      "Minimum Confidence Threshold",
      min_value=0.0,
      max_value=1.0,
      value=0.50,
      step=0.05,
  )


@st.cache_resource
def load_ner_pipeline():
  tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
  model = AutoModelForTokenClassification.from_pretrained(MODEL_ID)
  return pipeline(
      "token-classification",
      model=model,
      tokenizer=tokenizer,
      aggregation_strategy="first",
  )


def merge_adjacent_entities(text: str, raw_entities: list) -> list:
  """Merge adjacent subwords/tokens belonging to the same entity type."""
  filtered = [
      e
      for e in raw_entities
      if e["entity_group"] != "O" and e["score"] >= min_conf
  ]
  if not filtered:
    return []

  merged = []
  for ent in filtered:
    if (
        merged
        and ent["entity_group"] == merged[-1]["entity_group"]
        and ent["start"] <= merged[-1]["end"] + 1
    ):
      prev = merged[-1]
      prev["end"] = ent["end"]
      prev["word"] = text[prev["start"] : prev["end"]]
      prev["scores"].append(ent["score"])
      prev["score"] = sum(prev["scores"]) / len(prev["scores"])
    else:
      merged.append({
          "word": text[ent["start"] : ent["end"]],
          "entity_group": ent["entity_group"],
          "start": ent["start"],
          "end": ent["end"],
          "score": ent["score"],
          "scores": [ent["score"]],
      })
  return merged


def render_highlighted_text(text: str, entities: list) -> str:
  """Build HTML string with inline colored entity badges."""
  parts = []
  last_idx = 0
  for ent in entities:
    parts.append(html.escape(text[last_idx : ent["start"]]))
    meta = ENTITY_META.get(
        ent["entity_group"],
        {
            "label": ent["entity_group"],
            "bg": "#E5E7EB",
            "text": "#1F2937",
            "border": "#9CA3AF",
        },
    )
    span_text = html.escape(text[ent["start"] : ent["end"]])
    parts.append(
        f"<mark style='background:{meta['bg']}; color:{meta['text']}; "
        f"border:1px solid {meta['border']}; padding:2px 8px; "
        f"border-radius:8px; font-weight:600; margin:0 2px;'>"
        f"{span_text} <span style='font-size:0.72rem; opacity:0.85;'>"
        f"[{ent['entity_group']}]</span></mark>"
    )
    last_idx = ent["end"]
  parts.append(html.escape(text[last_idx:]))
  return "".join(parts)


# Main Header
st.title("🏷️ Named Entity Recognition (NER) Explorer")
st.caption(
    "Interactive token classification powered by a fine-tuned DistilBERT model"
    " on CoNLL-2003."
)

if "input_text" not in st.session_state:
  st.session_state.input_text = SAMPLES["Tech & Business"]

# Quick sample buttons
st.write("**Try a sample sentence:**")
sample_cols = st.columns(len(SAMPLES))
for idx, (label, sample_sentence) in enumerate(SAMPLES.items()):
  if sample_cols[idx].button(label, use_container_width=True):
    st.session_state.input_text = sample_sentence

user_text = st.text_area(
    "Enter text to analyze:",
    key="input_text",
    height=120,
    placeholder="Type or paste any English paragraph here...",
)

col_btn1, col_btn2 = st.columns([1, 5])
analyze_clicked = col_btn1.button(
    "✨ Extract Entities", type="primary", use_container_width=True
)
if col_btn2.button("🗑️ Clear"):
  st.session_state.input_text = ""
  st.rerun()

with st.spinner("Loading fine-tuned NER model from Hugging Face..."):
  ner_pipe = load_ner_pipeline()

if analyze_clicked or user_text.strip():
  if not user_text.strip():
    st.warning("Please enter some text or click a sample button above.")
  else:
    raw_results = ner_pipe(user_text)
    entities = merge_adjacent_entities(user_text, raw_results)

    st.divider()
    if not entities:
      st.info("No named entities detected above the selected confidence threshold.")
    else:
      # Summary metrics row
      m1, m2, m3, m4, m5 = st.columns(5)
      m1.metric("Total Entities", len(entities))
      m2.metric(
          "Persons (PER)",
          sum(1 for e in entities if e["entity_group"] == "PER"),
      )
      m3.metric(
          "Organizations (ORG)",
          sum(1 for e in entities if e["entity_group"] == "ORG"),
      )
      m4.metric(
          "Locations (LOC)",
          sum(1 for e in entities if e["entity_group"] == "LOC"),
      )
      m5.metric(
          "Misc (MISC)",
          sum(1 for e in entities if e["entity_group"] == "MISC"),
      )

      # Highlighted text card
      st.subheader("🖍️ Highlighted Entities in Context")
      highlighted_html = render_highlighted_text(user_text, entities)
      st.markdown(
          "<div style='background-color: rgba(255,255,255,0.04); "
          "border: 1px solid rgba(255,255,255,0.15); border-radius: 12px; "
          "padding: 18px; font-size: 1.15rem; line-height: 2.1;'>"
          f"{highlighted_html}</div>",
          unsafe_allow_html=True,
      )

      # Detailed table + CSV download
      st.subheader("📊 Extracted Entity Breakdown")
      df = pd.DataFrame([
          {
              "Entity": ent["word"],
              "Tag": ent["entity_group"],
              "Category": ENTITY_META.get(ent["entity_group"], {}).get(
                  "label", ent["entity_group"]
              ),
              "Confidence": round(ent["score"], 4),
          }
          for ent in entities
      ])

      st.dataframe(
          df,
          use_container_width=True,
          hide_index=True,
          column_config={
              "Confidence": st.column_config.ProgressColumn(
                  "Confidence",
                  format="%.2f",
                  min_value=0.0,
                  max_value=1.0,
              )
          },
      )

      st.download_button(
          label="⬇️ Download Results as CSV",
          data=df.to_csv(index=False).encode("utf-8"),
          file_name="ner_extracted_entities.csv",
          mime="text/csv",
      )
