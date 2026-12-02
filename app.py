import streamlit as st
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

MODEL_ID = "Ahm-d18/Lab-Examination-Model"

st.set_page_config(
    page_title="Named Entity Recognition (NER)", page_icon="🏷️", layout="centered"
)
st.title("🏷️ Named Entity Recognition (NER) App")
st.write(
    "Extract **Person (`PER`)**, **Organization (`ORG`)**, **Location"
    " (`LOC`)**, and **Miscellaneous (`MISC`)** entities using a fine-tuned"
    " `distilbert-base-cased` model."
)


@st.cache_resource
def load_ner_pipeline():
  tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
  model = AutoModelForTokenClassification.from_pretrained(MODEL_ID)
  return pipeline(
      "token-classification",
      model=model,
      tokenizer=tokenizer,
      aggregation_strategy="simple",
  )


with st.spinner("Loading fine-tuned NER model from Hugging Face..."):
  ner_pipe = load_ner_pipeline()

default_text = (
    "Satya Nadella visited London and met with researchers from Google."
)
user_text = st.text_area(
    "Enter text to analyze:", value=default_text, height=130
)

if st.button("Extract Entities", type="primary"):
  if not user_text.strip():
    st.warning("Please enter some text first.")
  else:
    entities = ner_pipe(user_text)
    detected = [ent for ent in entities if ent["entity_group"] != "O"]

    if not detected:
      st.info("No named entities were detected in the text.")
    else:
      st.subheader("Detected Entities")
      rows = [
          {
              "Entity": ent["word"],
              "Type": ent["entity_group"],
              "Confidence": f"{ent['score']:.4f}",
          }
          for ent in detected
      ]
      st.dataframe(rows, use_container_width=True)
