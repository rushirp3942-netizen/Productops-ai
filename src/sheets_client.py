"""Google Sheets persistence layer for Feature 2: Automated Task Tracker."""

from __future__ import annotations

from datetime import date
from typing import Any

from src.config import SheetsConfig
from src.models import NOT_SPECIFIED, TrackedTask
from src.task_tracker import TRACKER_HEADERS

SHEETS_SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]
_TRUSTSTORE_INJECTED = False


def _use_system_trust_store() -> None:
    """Use the OS certificate store so enterprise/antivirus root CAs validate cleanly."""
    global _TRUSTSTORE_INJECTED
    if _TRUSTSTORE_INJECTED:
        return
    try:
        import truststore

        truststore.inject_into_ssl()
        _TRUSTSTORE_INJECTED = True
    except Exception:
        pass


class SheetsError(Exception):
    """Base exception for Google Sheets task tracker operations."""


class SheetsConfigurationError(SheetsError):
    """Raised when Google Sheets credentials, ID, or sharing permissions are invalid."""


class SheetsAPIError(SheetsError):
    """Raised when the Google Sheets API rejects or fails a request."""


def _task_to_row(task: TrackedTask) -> list[str]:
    """Serialize a `TrackedTask` into a Google Sheets row aligned with `TRACKER_HEADERS`."""
    return [
        task.task_id,
        task.meeting_title,
        task.task_description,
        task.owner,
        task.deadline,
        task.priority,
        task.status,
        task.blocker,
        task.created_date,
        task.sprint_id,
        task.sprint_name,
        "" if task.story_points is None else str(task.story_points),
        task.completion_date,
        task.sprint_scope,
        task.spillover,
    ]


def _row_to_task(row: list[str], col_index: dict[str, int]) -> TrackedTask | None:
    """Parse a raw Google Sheets row into a validated `TrackedTask`.

    Supports both legacy 9-column rows and extended 15-column sprint rows.
    Returns `None` for empty rows or rows missing both task_id and description.
    """
    if not any(str(cell).strip() for cell in row):
        return None

    def _cell(header: str, default: str = "") -> str:
        idx = col_index.get(header.lower())
        if idx is None or idx >= len(row):
            return default
        val = str(row[idx]).strip()
        return val if val else default

    task_id = _cell("task id")
    task_description = _cell("task description")
    if not task_id or not task_description:
        return None

    return TrackedTask(
        task_id=task_id,
        meeting_title=_cell("meeting title", "Untitled Meeting"),
        task_description=task_description,
        owner=_cell("owner", NOT_SPECIFIED),
        deadline=_cell("deadline", NOT_SPECIFIED),
        priority=_cell("priority", NOT_SPECIFIED),
        status=_cell("status", NOT_SPECIFIED),
        blocker=_cell("blocker", "None"),
        created_date=_cell("created date", date.today().isoformat()),
        sprint_id=_cell("sprint id", NOT_SPECIFIED),
        sprint_name=_cell("sprint name", NOT_SPECIFIED),
        story_points=_cell("story points", "") or None,
        completion_date=_cell("completion date", NOT_SPECIFIED),
        sprint_scope=_cell("sprint scope", NOT_SPECIFIED),
        spillover=_cell("spillover", "No"),
    )


class GoogleSheetsTaskStore:
    """Read/write task repository backed by a Google Sheets worksheet."""

    def __init__(self, config: SheetsConfig | None) -> None:
        self.config = config

    def _connect_worksheet(self) -> Any:
        """Authenticate with Google Sheets and return the target worksheet."""
        if self.config is None:
            raise SheetsConfigurationError(
                "Google Sheets is not configured yet. Add `GOOGLE_SHEET_ID` and "
                "`[gcp_service_account]` to `.streamlit/secrets.toml` (or `.env`)."
            )

        try:
            _use_system_trust_store()
            import gspread
            from google.auth.exceptions import GoogleAuthError, TransportError
            from google.oauth2.service_account import Credentials
            from gspread.exceptions import APIError, SpreadsheetNotFound, WorksheetNotFound
        except ImportError as exc:
            raise SheetsConfigurationError(
                "Google Sheets packages are not installed. Run `pip install -r requirements.txt`."
            ) from exc

        client_email = self.config.service_account_info.get("client_email", "the service account email")

        try:
            creds = Credentials.from_service_account_info(
                self.config.service_account_info,
                scopes=SHEETS_SCOPES,
            )
            client = gspread.authorize(creds)
            spreadsheet = client.open_by_key(self.config.sheet_id)
        except TransportError as exc:
            raise SheetsAPIError(
                f"Network or TLS error connecting to Google Sheets: {exc}"
            ) from exc
        except (ValueError, GoogleAuthError) as exc:
            raise SheetsConfigurationError(
                f"Invalid Google service-account credentials: {exc}"
            ) from exc
        except SpreadsheetNotFound as exc:
            raise SheetsConfigurationError(
                "Could not open that Google Sheet. Check `GOOGLE_SHEET_ID` and make sure "
                f"you shared the sheet with `{client_email}` as **Editor**."
            ) from exc
        except APIError as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if status_code == 403:
                raise SheetsConfigurationError(
                    f"Permission denied (403). Share the Google Sheet with `{client_email}` as "
                    "**Editor**, and ensure the Google Sheets API is enabled in Google Cloud."
                ) from exc
            if status_code == 429:
                raise SheetsAPIError("Google Sheets rate limit reached. Wait a few seconds and retry.") from exc
            raise SheetsAPIError(f"Google Sheets API error: {exc}") from exc
        except Exception as exc:
            raise SheetsAPIError(f"Could not connect to Google Sheets: {exc}") from exc

        try:
            worksheet = spreadsheet.worksheet(self.config.worksheet_name)
        except WorksheetNotFound:
            try:
                worksheet = spreadsheet.add_worksheet(
                    title=self.config.worksheet_name,
                    rows=200,
                    cols=len(TRACKER_HEADERS),
                )
                worksheet.update(range_name="A1", values=[TRACKER_HEADERS], value_input_option="USER_ENTERED")
                return worksheet
            except Exception as exc:
                raise SheetsAPIError(
                    f"Could not create worksheet `{self.config.worksheet_name}`: {exc}"
                ) from exc
        except APIError as exc:
            raise SheetsAPIError(f"Error opening worksheet `{self.config.worksheet_name}`: {exc}") from exc

        return worksheet

    def _ensure_headers(self, worksheet: Any, rows: list[list[str]]) -> list[list[str]]:
        """Ensure row 1 contains all current headers, upgrading legacy sheets cleanly."""
        if not rows or not any(cell.strip() for cell in rows[0]):
            worksheet.update(range_name="A1", values=[TRACKER_HEADERS], value_input_option="USER_ENTERED")
            return [TRACKER_HEADERS]
        existing_headers = [c.strip().lower() for c in rows[0] if c.strip()]
        expected_headers = [h.lower() for h in TRACKER_HEADERS]
        if existing_headers != expected_headers and len(existing_headers) < len(expected_headers):
            worksheet.update(range_name="A1", values=[TRACKER_HEADERS], value_input_option="USER_ENTERED")
            rows[0] = TRACKER_HEADERS
        return rows

    def load_tasks(self) -> list[TrackedTask]:
        """Load and validate all tracked tasks from Google Sheets."""
        worksheet = self._connect_worksheet()
        try:
            raw_rows: list[list[str]] = worksheet.get_all_values()
        except Exception as exc:
            raise SheetsAPIError(f"Failed to read tasks from Google Sheets: {exc}") from exc

        rows = self._ensure_headers(worksheet, raw_rows)
        if len(rows) <= 1:
            return []

        header_row = rows[0]
        col_index = {h.strip().lower(): i for i, h in enumerate(header_row) if h.strip()}

        tasks: list[TrackedTask] = []
        for row in rows[1:]:
            parsed = _row_to_task(row, col_index)
            if parsed is not None:
                tasks.append(parsed)
        return tasks

    def append_tasks(self, new_tasks: list[TrackedTask]) -> None:
        """Append newly extracted tasks to the Google Sheet."""
        if not new_tasks:
            return

        worksheet = self._connect_worksheet()
        try:
            existing_rows = worksheet.get_all_values()
            self._ensure_headers(worksheet, existing_rows)
            payload = [_task_to_row(task) for task in new_tasks]
            worksheet.append_rows(payload, value_input_option="USER_ENTERED")
        except SheetsError:
            raise
        except Exception as exc:
            raise SheetsAPIError(f"Failed to save tasks to Google Sheets: {exc}") from exc

    def save_all_tasks(self, all_tasks: list[TrackedTask]) -> None:
        """Persist the full updated task list back to Google Sheets."""
        worksheet = self._connect_worksheet()
        try:
            existing_rows = worksheet.get_all_values()
            matrix = [TRACKER_HEADERS, *(_task_to_row(task) for task in all_tasks)]
            worksheet.update(range_name="A1", values=matrix, value_input_option="USER_ENTERED")

            if len(existing_rows) > len(matrix):
                start_row = len(matrix) + 1
                end_row = len(existing_rows)
                end_col_letter = chr(ord("A") + len(TRACKER_HEADERS) - 1)
                worksheet.batch_clear([f"A{start_row}:{end_col_letter}{end_row}"])
        except SheetsError:
            raise
        except Exception as exc:
            raise SheetsAPIError(f"Failed to update tasks in Google Sheets: {exc}") from exc
