# ProductOps AI

**ProductOps AI** is a lightweight SaaS-style operations assistant built with **Python**, **Streamlit**, and an **LLM API** (OpenAI or Google Gemini).

This repository implements **Feature 1: AI Meeting Action-Item Extractor**.

---

## Architecture & File Structure

Each file has one clear job so the project stays easy to understand and extend:

```text
Productops-ai/
├── app.py                          # Streamlit web interface (inputs, editable table, downloads)
├── src/
│   ├── __init__.py
│   ├── config.py                   # Reads API keys securely from st.secrets or .env
│   ├── models.py                   # Pydantic schemas & "Not specified" normalization
│   ├── prompts.py                  # Grounded LLM prompt rules & sample meeting transcript
│   ├── llm_client.py               # OpenAI / Gemini API calls & JSON validation
│   └── exporters.py                # Syncs table edits and exports JSON / CSV files
├── tests/
│   ├── __init__.py
│   └── test_extractor.py           # Automated unit tests
├── .streamlit/
│   ├── config.toml                 # Clean SaaS theme colors
│   └── secrets.toml.example        # Template for Streamlit secrets
├── .env.example                    # Template for environment variables
├── .gitignore                      # Keeps API keys and cache files out of Git
├── requirements.txt                # Python packages needed to run the app
└── README.md                       # Project documentation
```

### How Data Flows

1. **User Input (`app.py`)**: You enter a meeting title, date, and transcript (or click **Load Sample Transcript**).
2. **Configuration (`src/config.py`)**: Safely loads your API key from `.streamlit/secrets.toml` or `.env`.
3. **LLM Extraction (`src/prompts.py` + `src/llm_client.py`)**: Sends the transcript with strict grounding instructions (`temperature=0`, JSON mode) so the model never invents missing details.
4. **Validation (`src/models.py`)**: Pydantic checks every field and converts missing owners, deadlines, priorities, or statuses to `"Not specified"`.
5. **Review & Export (`app.py` + `src/exporters.py`)**: You review or edit action items in an interactive table and download the updated results as **JSON** or **CSV**.

---

## Setup Instructions

### 1. Prerequisites
- Python **3.10+** installed on your machine.
- An API key from **OpenAI** (`OPENAI_API_KEY`) or **Google Gemini** (`GEMINI_API_KEY`).

### 2. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv
```

Activate it:
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Install packages:
```bash
pip install -r requirements.txt
```

### 3. Add Your API Key (Choose One Method)

**Option A — Streamlit Secrets (Recommended for Streamlit):**
1. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.
2. Replace the placeholder with your real key:
   ```toml
   LLM_PROVIDER = "openai"
   OPENAI_API_KEY = "sk-..."
   ```

**Option B — Environment Variable / `.env` File:**
1. Copy `.env.example` to `.env`.
2. Replace the placeholder with your real key:
   ```env
   LLM_PROVIDER=openai
   OPENAI_API_KEY=sk-...
   ```

> Never commit `.streamlit/secrets.toml` or `.env` to Git. Both are listed in `.gitignore`.

### 4. Run the App

```bash
streamlit run app.py
```

Open the local URL printed in your terminal (typically `http://localhost:8501`).

### 5. Run Automated Tests

```bash
pytest
```
