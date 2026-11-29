# ProductOps AI

**ProductOps AI** is a lightweight SaaS-style operations assistant built with **Python**, **Streamlit**, an **LLM API** (OpenAI or Google Gemini), and **Google Sheets**.

### Implemented Features
1. **Feature 1 — AI Meeting Action-Item Extractor**: Converts raw meeting transcripts into validated JSON summaries, editable action items, blockers, key decisions, follow-ups, and JSON/CSV exports.
2. **Feature 2 — Automated Task Tracker**: Saves extracted action items to Google Sheets with unique IDs (`TSK-0001`), duplicate detection, inline editing (`Owner`, `Deadline`, `Priority`, `Status`), multi-filtering, automatic overdue detection, summary metrics, and CSV export.

---

## Architecture & File Structure

```text
Productops-ai/
├── app.py                          # Streamlit workspace (Extractor tab + Task Tracker tab)
├── src/
│   ├── __init__.py
│   ├── config.py                   # Loads LLM keys & Google Sheets credentials securely
│   ├── models.py                   # Pydantic schemas (ActionItem, TrackedTask, validation)
│   ├── prompts.py                  # Grounded LLM prompts & sample meeting transcript
│   ├── llm_client.py               # OpenAI / Gemini API calls & JSON validation
│   ├── exporters.py                # Extractor table sync & JSON/CSV export helpers
│   ├── task_tracker.py             # Task IDs, dedup, overdue checks, filters, metrics, CSV
│   └── sheets_client.py            # Google Sheets read/append/update persistence store
├── tests/
│   ├── __init__.py
│   ├── test_extractor.py           # Feature 1 unit tests
│   └── test_task_tracker.py        # Feature 2 unit tests
├── .streamlit/
│   ├── config.toml                 # Clean SaaS theme colors
│   └── secrets.toml.example        # Template for LLM keys & Google Sheets credentials
├── .env.example                    # Template for environment variables
├── .gitignore                      # Keeps API keys, JSON keys, and caches out of Git
├── requirements.txt                # Python packages needed to run the app
└── README.md                       # Project documentation
```

### How Feature 1 & Feature 2 Work Together

1. **Extract (`app.py` + `src/llm_client.py` + `src/models.py`)**: Paste a transcript (or click **Load Sample Transcript**) and click **Extract Action Items**. Missing fields normalize to `"Not specified"`.
2. **Save to Google Sheets (`src/task_tracker.py` + `src/sheets_client.py`)**: Click **Save to Task Tracker**. New tasks receive sequential IDs (`TSK-0001`, `TSK-0002`, ...) and duplicates (matching meeting title + task description) are automatically skipped.
3. **Track, Filter & Edit (`app.py` + `src/task_tracker.py`)**: Switch to **Automated Task Tracker** to view summary KPIs (`Total`, `Completed`, `Pending`, `Blocked`, `Overdue`), filter by owner/status/priority, edit `Owner`/`Deadline`/`Priority`/`Status`, save back to Google Sheets, or export CSV.

---

## Setup Instructions

### 1. Create Virtual Environment & Install Dependencies

```bash
python -m venv .venv
```

Activate on Windows (PowerShell):
```powershell
.\.venv\Scripts\Activate.ps1
```

Install packages:
```bash
pip install -r requirements.txt
```

### 2. Configure LLM API Key (`.streamlit/secrets.toml`)

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add either your OpenAI or Google Gemini API key:

```toml
LLM_PROVIDER = "gemini"
GEMINI_API_KEY = "your_real_gemini_key"
```

### 3. Configure Google Sheets for Feature 2

1. Go to [Google Cloud Console](https://console.cloud.google.com/) and create or select a project.
2. Open **APIs & Services → Library**, search for **Google Sheets API**, and click **Enable**.
3. Go to **APIs & Services → Credentials → Create Credentials → Service Account**.
4. Open the created Service Account → **Keys** tab → **Add Key → Create new key → JSON** and download the JSON file.
5. Create a blank **Google Sheet** in Google Drive and copy its URL (or Spreadsheet ID from `/spreadsheets/d/<ID>/edit`).
6. Click **Share** on the Google Sheet and share it as **Editor** with the `client_email` inside your downloaded JSON file.
7. Add `GOOGLE_SHEET_ID` and `[gcp_service_account]` to `.streamlit/secrets.toml` (see `.streamlit/secrets.toml.example` for the exact fields).

> Never commit `.streamlit/secrets.toml`, `.env`, or any `service_account.json` file to Git. They are all excluded by `.gitignore`.

### 4. Run the App & Tests

Run the Streamlit app:
```bash
streamlit run app.py
```

Run the automated test suite:
```bash
pytest -v
```
