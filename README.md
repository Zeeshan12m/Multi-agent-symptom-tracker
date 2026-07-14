# Multi-Agent Symptom Checker

A multi-agent NLP pipeline that takes a free-text description of symptoms and returns a structured, RAG-grounded assessment: extracted symptoms, possible conditions, severity level, and safety-focused guidance. Built as a semester project for a Deep NLP course.

**This is an educational project. It is not a medical device, has not been clinically validated, and is not a substitute for professional medical advice.**

## What it does

The system runs user input through five sequential agents:

1. **Symptom Extraction** — Parses free-text input into structured JSON (symptom, severity, duration, body part) using an LLM prompt.
2. **Medical Context Retrieval (RAG)** — Embeds the extracted symptoms and retrieves relevant passages from a FAISS vector index built over a medical knowledge base.
3. **Disease Prediction** — Uses the retrieved context to suggest 2–4 possible conditions, phrased as possibilities ("may suggest"), not diagnoses.
4. **Medication Guidance** — Suggests OTC medicines and home remedies only. The prompt explicitly excludes antibiotics and prescription drugs.
5. **Recommendation & Safety** — Summarizes everything into an action plan, including when to seek emergency care, plus a disclaimer.

A separate rule-based severity classifier (`classify_severity`) scans for red-flag keywords (e.g. chest pain, difficulty breathing) and flags cases as EMERGENCY / HIGH / MODERATE / MILD independently of the LLM output.

## Tech stack

- **LLM**: Groq (`llama-3.3-70b-versatile`) via `langchain-groq`
- **Orchestration**: LangChain (`PromptTemplate`, chains)
- **Retrieval**: FAISS vector store
- **Embeddings**: HuggingFace `sentence-transformers/all-MiniLM-L6-v2`
- **UI**: Gradio (`gr.Blocks`)
- **Environment**: Google Colab (uses Google Drive for the FAISS index and dataset)

## Project structure

This project is a single Jupyter notebook (`DNLP_Project_Deployment_and_UI.ipynb`) organized into sections:

- Deployment setup (installs dependencies, mounts Drive)
- Library imports
- Backend: the 5-agent pipeline
- Frontend: Gradio UI wired to the pipeline

## Setup

1. Open the notebook in Google Colab.
2. Run the setup cell to install dependencies and mount your Google Drive.
3. Set your Groq API key as an environment variable — **do not hardcode it in the notebook**:
   ```python
   from google.colab import userdata
   os.environ["GROQ_API_KEY"] = userdata.get('GROQ_API_KEY')
   ```
   Add `GROQ_API_KEY` under Colab's Secrets (key icon in the sidebar) first.
4. Update the FAISS index path in `retrive_medical_context` to point to your own index location on Drive.
5. Run all cells. The last cell launches the Gradio interface.

## Known limitations

- No clinical validation — outputs are LLM-generated suggestions grounded in retrieved documents, not verified medical facts.
- Depends on a pre-built FAISS index and dataset (`dataset.csv`) that must be provided separately; the index-building step is not included in this notebook.
- Severity classification is keyword-based and will miss symptom descriptions that don't use the listed red-flag phrases.
- Designed to run in Google Colab; adapting it to run elsewhere requires replacing the Drive mount and path handling.

## Disclaimer

This project is for educational purposes only. It does not provide medical diagnoses and should never be used as a substitute for consulting a qualified healthcare professional.
