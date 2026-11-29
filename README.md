# ProductOps AI

**ProductOps AI** is a SaaS-style operations workspace built with **Python**, **Streamlit**, an **LLM API** (OpenAI or Google Gemini), and **Google Sheets**.

### Implemented Features
1. **Feature 1 — AI Meeting Action-Item Extractor**: Converts raw meeting transcripts into validated JSON summaries, editable action items, blockers, key decisions, follow-ups, and JSON/CSV exports.
2. **Feature 2 — Automated Task Tracker**: Saves extracted action items to Google Sheets with unique IDs (`TSK-0001`), duplicate detection, inline editing (`Owner`, `Deadline`, `Priority`, `Status`, plus Sprint fields), multi-filtering, automatic overdue detection, summary metrics, and CSV export.
3. **Feature 3 — AI-Powered Sprint Health Report Generator**: Analyzes tasks by Sprint ID, separates Planned vs Added Mid-Sprint scope, tracks spillover and story-point velocity, renders status/scope/workload charts, generates a grounded AI health summary, and exports executive **PDF** and **CSV** reports.
4. **Feature 4 — AI Product Status Assistant**: Conversational Q&A interface across tasks, sprints, and meeting records. Routes questions to the right data sources, computes numerical answers in Python, cites supporting Task IDs/Owners/Meetings/Sprints, handles missing data honestly, and maintains session chat history.

---

## Architecture & File Structure

```text
Productops-ai/
├── app.py                          # Streamlit 4-tab workspace (Extractor, Tracker, Sprint Report, Assistant)
├── src/
│   ├── __init__.py
│   ├── config.py                   # Loads LLM keys & Google Sheets credentials securely
│   ├── models.py                   # Pydantic schemas (ActionItem, TrackedTask, MeetingRecord, etc.)
│   ├── prompts.py                  # Grounded LLM prompts & sample meeting transcript
│   ├── llm_client.py               # OpenAI / Gemini API calls & JSON schema validation
│   ├── exporters.py                # Extractor table sync & JSON/CSV export helpers
│   ├── task_tracker.py             # Task IDs, dedup, overdue checks, filters, metrics, CSV
│   ├── sheets_client.py            # Google Sheets persistence (`Tasks` and `Meetings` tabs)
│   ├── sprint_report.py            # Sprint analytics, Altair charts, sample sprint, PDF/CSV exports
│   └── status_assistant.py         # Query router, Python retriever, sample meetings & citations
├── tests/
│   ├── __init__.py
│   ├── test_extractor.py           # Feature 1 unit tests
│   ├── test_task_tracker.py        # Feature 2 unit tests
│   ├── test_sprint_report.py       # Feature 3 unit tests
│   └── test_status_assistant.py    # Feature 4 unit tests (10+ sample questions)
├── .streamlit/
│   ├── config.toml                 # Clean SaaS theme colors
│   └── secrets.toml.example        # Template for LLM keys & Google Sheets credentials
├── .env.example                    # Template for environment variables
├── .gitignore                      # Keeps API keys, JSON keys, and caches out of Git
├── requirements.txt                # Python packages needed to run the app
└── README.md                       # Project documentation
```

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

### 2. Configure Secrets (`.streamlit/secrets.toml`)

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and configure:
- Your **OpenAI** or **Google Gemini** API key (`LLM_PROVIDER`, `GEMINI_API_KEY` or `OPENAI_API_KEY`).
- Your **Google Sheet URL/ID** (`GOOGLE_SHEET_ID`) and Google Cloud **Service Account** (`GOOGLE_SERVICE_ACCOUNT_FILE = "service_account.json"` locally, or `[gcp_service_account]` for Streamlit Cloud).

> Never commit `.streamlit/secrets.toml`, `.env`, or `service_account.json` to Git. All three are excluded in `.gitignore`.

### 3. Run the App & Tests

Run the Streamlit app:
```bash
streamlit run app.py
```

Run the automated test suite:
```bash
pytest -v
```
