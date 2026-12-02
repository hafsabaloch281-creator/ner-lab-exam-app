# ner-lab-exam-app
# Named Entity Recognition (NER) Web Application

## Purpose of the Project
This project provides an interactive web application for **Named Entity Recognition (NER)** using a `distilbert-base-cased` encoder-only transformer fine-tuned on the `lhoestq/conll2003` dataset. It identifies entities such as **Person (`PER`)**, **Organization (`ORG`)**, **Location (`LOC`)**, and **Miscellaneous (`MISC`)** from user-provided text.

- **Hugging Face Model:** `Ahm-d18/Lab-Examination-Model`
- **Base Model:** `distilbert-base-cased`
- **Dataset:** `lhoestq/conll2003`

## Repository Contents
- `app.py` — Streamlit web application that loads the fine-tuned NER model from Hugging Face and displays extracted entities.
- `requirements.txt` — Python dependencies required to run the app.
- `README.md` — Project overview and setup instructions.

## How to Run the Application

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-github-username>/ner-lab-exam-app.git
   cd ner-lab-exam-app
