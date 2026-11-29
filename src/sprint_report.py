"""Sprint analytics, charts, sample data, and PDF/CSV exports for Feature 3."""

from __future__ import annotations

import csv
import io
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from typing import Any

import altair as alt
import pandas as pd

from src.models import NOT_SPECIFIED, SprintHealthReportAI, TrackedTask
from src.task_tracker import is_task_overdue, parse_deadline_date


@dataclass(frozen=True)
class SprintOption:
    """Selectable sprint summary found in the task dataset."""

    sprint_id: str
    sprint_name: str
    task_count: int

    @property
    def label(self) -> str:
        if self.sprint_name and self.sprint_name != NOT_SPECIFIED:
            return f"{self.sprint_id} — {self.sprint_name} ({self.task_count} tasks)"
        return f"{self.sprint_id} ({self.task_count} tasks)"


@dataclass(frozen=True)
class SprintMetrics:
    """Calculated metrics grounded strictly in actual sprint task records."""

    sprint_id: str
    sprint_name: str
    report_date: str
    total_tasks: int
    completed_tasks: int
    in_progress_tasks: int
    pending_tasks: int
    blocked_tasks: int
    unspecified_status_tasks: int
    overdue_tasks: int
    spillover_tasks: int
    completion_rate: float
    pending_rate: float
    blocked_rate: float
    spillover_rate: float
    on_time_completion_rate: float | None
    on_time_evaluable_count: int
    on_time_count: int
    late_count: int
    planned_tasks: int
    planned_completed_tasks: int
    planned_completion_rate: float | None
    added_mid_sprint_tasks: int
    added_completed_tasks: int
    unspecified_scope_tasks: int
    scope_creep_rate: float | None
    has_story_points: bool
    total_story_points: int
    completed_story_points: int
    story_point_completion_rate: float | None
    planned_story_points: int
    added_story_points: int
    story_points_missing_count: int
    workload_rows: list[dict[str, Any]]

    def to_prompt_dict(self) -> dict[str, Any]:
        """Serialize metrics cleanly for grounded LLM analysis."""
        return asdict(self)


def _pct(part: int, whole: int) -> float:
    """Calculate percentage rounded to 1 decimal place, returning 0.0 when whole == 0."""
    if whole <= 0:
        return 0.0
    return round((part / whole) * 100, 1)


def list_available_sprints(tasks: list[TrackedTask]) -> list[SprintOption]:
    """Discover distinct sprints present in `tasks`, excluding unassigned tasks."""
    grouped: dict[str, dict[str, Any]] = {}
    for task in tasks:
        sid = task.sprint_id.strip()
        if not sid or sid == NOT_SPECIFIED:
            continue
        if sid not in grouped:
            grouped[sid] = {
                "sprint_name": task.sprint_name if task.sprint_name != NOT_SPECIFIED else NOT_SPECIFIED,
                "count": 0,
            }
        elif grouped[sid]["sprint_name"] == NOT_SPECIFIED and task.sprint_name != NOT_SPECIFIED:
            grouped[sid]["sprint_name"] = task.sprint_name
        grouped[sid]["count"] += 1

    return [
        SprintOption(sprint_id=sid, sprint_name=info["sprint_name"], task_count=info["count"])
        for sid, info in sorted(grouped.items())
    ]


def analyze_sprint(
    tasks: list[TrackedTask],
    sprint_id: str,
    sprint_name: str = NOT_SPECIFIED,
    reference_date: date | None = None,
) -> tuple[SprintMetrics, list[TrackedTask]]:
    """Filter `tasks` for `sprint_id` and compute all sprint health metrics."""
    ref = reference_date or date.today()
    sprint_tasks = [t for t in tasks if t.sprint_id.strip() == sprint_id.strip()]

    resolved_name = sprint_name
    if resolved_name == NOT_SPECIFIED:
        for task in sprint_tasks:
            if task.sprint_name != NOT_SPECIFIED:
                resolved_name = task.sprint_name
                break

    total = len(sprint_tasks)
    completed = sum(1 for t in sprint_tasks if t.status == "Done")
    in_progress = sum(1 for t in sprint_tasks if t.status == "In Progress")
    pending = sum(1 for t in sprint_tasks if t.status == "Pending")
    blocked = sum(1 for t in sprint_tasks if t.status == "Blocked")
    known_sum = completed + in_progress + pending + blocked
    unspecified_status = max(total - known_sum, 0)

    overdue = sum(1 for t in sprint_tasks if is_task_overdue(t, reference_date=ref))
    spillover = sum(1 for t in sprint_tasks if t.spillover == "Moved to Next Sprint")

    # On-time completion: only evaluate completed tasks with parseable deadline AND completion_date.
    on_time_count = 0
    late_count = 0
    for task in sprint_tasks:
        if task.status != "Done":
            continue
        due_dt = parse_deadline_date(task.deadline, reference_date=ref)
        done_dt = parse_deadline_date(task.completion_date, reference_date=ref)
        if due_dt is None or done_dt is None:
            continue
        if done_dt <= due_dt:
            on_time_count += 1
        else:
            late_count += 1
    evaluable_on_time = on_time_count + late_count
    on_time_rate = _pct(on_time_count, evaluable_on_time) if evaluable_on_time > 0 else None

    # Scope breakdown: Planned vs Added Mid-Sprint vs Unspecified.
    planned_list = [t for t in sprint_tasks if t.sprint_scope == "Planned"]
    added_list = [t for t in sprint_tasks if t.sprint_scope == "Added Mid-Sprint"]
    unspecified_scope_count = total - len(planned_list) - len(added_list)

    planned_completed = sum(1 for t in planned_list if t.status == "Done")
    added_completed = sum(1 for t in added_list if t.status == "Done")
    planned_completion_rate = _pct(planned_completed, len(planned_list)) if planned_list else None
    scope_creep_rate = _pct(len(added_list), len(planned_list)) if planned_list else None

    # Story points & velocity.
    pointed_tasks = [t for t in sprint_tasks if t.story_points is not None]
    has_points = len(pointed_tasks) > 0
    total_points = sum(t.story_points or 0 for t in pointed_tasks)
    completed_points = sum(t.story_points or 0 for t in pointed_tasks if t.status == "Done")
    sp_rate = _pct(completed_points, total_points) if total_points > 0 else (0.0 if has_points else None)
    planned_points = sum(t.story_points or 0 for t in planned_list if t.story_points is not None)
    added_points = sum(t.story_points or 0 for t in added_list if t.story_points is not None)
    missing_points_count = total - len(pointed_tasks)

    # Team-member workload breakdown.
    by_owner: dict[str, dict[str, Any]] = {}
    for task in sprint_tasks:
        owner = task.owner or NOT_SPECIFIED
        if owner not in by_owner:
            by_owner[owner] = {
                "owner": owner,
                "total": 0,
                "completed": 0,
                "in_progress": 0,
                "pending": 0,
                "blocked": 0,
                "overdue": 0,
                "spillover": 0,
                "story_points_total": 0,
                "story_points_completed": 0,
            }
        bucket = by_owner[owner]
        bucket["total"] += 1
        if task.status == "Done":
            bucket["completed"] += 1
        elif task.status == "In Progress":
            bucket["in_progress"] += 1
        elif task.status == "Pending":
            bucket["pending"] += 1
        elif task.status == "Blocked":
            bucket["blocked"] += 1
        if is_task_overdue(task, reference_date=ref):
            bucket["overdue"] += 1
        if task.spillover == "Moved to Next Sprint":
            bucket["spillover"] += 1
        if task.story_points is not None:
            bucket["story_points_total"] += task.story_points
            if task.status == "Done":
                bucket["story_points_completed"] += task.story_points

    workload_rows = sorted(by_owner.values(), key=lambda r: (-r["total"], r["owner"]))

    metrics = SprintMetrics(
        sprint_id=sprint_id,
        sprint_name=resolved_name,
        report_date=ref.isoformat(),
        total_tasks=total,
        completed_tasks=completed,
        in_progress_tasks=in_progress,
        pending_tasks=pending,
        blocked_tasks=blocked,
        unspecified_status_tasks=unspecified_status,
        overdue_tasks=overdue,
        spillover_tasks=spillover,
        completion_rate=_pct(completed, total),
        pending_rate=_pct(pending, total),
        blocked_rate=_pct(blocked, total),
        spillover_rate=_pct(spillover, total),
        on_time_completion_rate=on_time_rate,
        on_time_evaluable_count=evaluable_on_time,
        on_time_count=on_time_count,
        late_count=late_count,
        planned_tasks=len(planned_list),
        planned_completed_tasks=planned_completed,
        planned_completion_rate=planned_completion_rate,
        added_mid_sprint_tasks=len(added_list),
        added_completed_tasks=added_completed,
        unspecified_scope_tasks=unspecified_scope_count,
        scope_creep_rate=scope_creep_rate,
        has_story_points=has_points,
        total_story_points=total_points,
        completed_story_points=completed_points,
        story_point_completion_rate=sp_rate,
        planned_story_points=planned_points,
        added_story_points=added_points,
        story_points_missing_count=missing_points_count,
        workload_rows=workload_rows,
    )
    return metrics, sprint_tasks


def build_status_chart(metrics: SprintMetrics) -> alt.Chart:
    """Create a clean Altair bar chart of sprint task status counts."""
    data = [
        {"Status": "Done", "Tasks": metrics.completed_tasks},
        {"Status": "In Progress", "Tasks": metrics.in_progress_tasks},
        {"Status": "Pending", "Tasks": metrics.pending_tasks},
        {"Status": "Blocked", "Tasks": metrics.blocked_tasks},
    ]
    if metrics.unspecified_status_tasks > 0:
        data.append({"Status": "Not specified", "Tasks": metrics.unspecified_status_tasks})

    df = pd.DataFrame(data)
    color_scale = alt.Scale(
        domain=["Done", "In Progress", "Pending", "Blocked", "Not specified"],
        range=["#16A34A", "#2563EB", "#F59E0B", "#DC2626", "#94A3B8"],
    )
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
        .encode(
            y=alt.Y("Status:N", sort=["Done", "In Progress", "Pending", "Blocked", "Not specified"], title=None),
            x=alt.X("Tasks:Q", title="Task Count", axis=alt.Axis(tickMinStep=1)),
            color=alt.Color("Status:N", scale=color_scale, legend=None),
            tooltip=["Status", "Tasks"],
        )
        .properties(height=220, title="Sprint Status Distribution")
    )


def build_scope_completion_chart(metrics: SprintMetrics) -> alt.Chart:
    """Create a stacked bar chart showing Completed vs Remaining across Sprint Scope."""
    rows = [
        {
            "Scope": "Planned",
            "Outcome": "Completed",
            "Tasks": metrics.planned_completed_tasks,
        },
        {
            "Scope": "Planned",
            "Outcome": "Remaining",
            "Tasks": max(metrics.planned_tasks - metrics.planned_completed_tasks, 0),
        },
        {
            "Scope": "Added Mid-Sprint",
            "Outcome": "Completed",
            "Tasks": metrics.added_completed_tasks,
        },
        {
            "Scope": "Added Mid-Sprint",
            "Outcome": "Remaining",
            "Tasks": max(metrics.added_mid_sprint_tasks - metrics.added_completed_tasks, 0),
        },
    ]
    if metrics.unspecified_scope_tasks > 0:
        unspec_done = max(
            metrics.completed_tasks - metrics.planned_completed_tasks - metrics.added_completed_tasks,
            0,
        )
        rows.extend(
            [
                {"Scope": "Not specified", "Outcome": "Completed", "Tasks": unspec_done},
                {
                    "Scope": "Not specified",
                    "Outcome": "Remaining",
                    "Tasks": max(metrics.unspecified_scope_tasks - unspec_done, 0),
                },
            ]
        )

    df = pd.DataFrame(rows)
    color_scale = alt.Scale(domain=["Completed", "Remaining"], range=["#16A34A", "#CBD5E1"])
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Scope:N", sort=["Planned", "Added Mid-Sprint", "Not specified"], title=None),
            y=alt.Y("Tasks:Q", title="Tasks", axis=alt.Axis(tickMinStep=1)),
            color=alt.Color("Outcome:N", scale=color_scale),
            tooltip=["Scope", "Outcome", "Tasks"],
        )
        .properties(height=220, title="Completion by Sprint Scope")
    )


def build_workload_chart(workload_rows: list[dict[str, Any]]) -> alt.Chart:
    """Create a stacked bar chart showing task workload by team member and status."""
    melted: list[dict[str, Any]] = []
    for row in workload_rows:
        owner = row["owner"]
        for status_label, key in (
            ("Done", "completed"),
            ("In Progress", "in_progress"),
            ("Pending", "pending"),
            ("Blocked", "blocked"),
        ):
            if row[key] > 0:
                melted.append({"Owner": owner, "Status": status_label, "Tasks": row[key]})
        known = row["completed"] + row["in_progress"] + row["pending"] + row["blocked"]
        other = max(row["total"] - known, 0)
        if other > 0:
            melted.append({"Owner": owner, "Status": "Not specified", "Tasks": other})

    if not melted:
        melted.append({"Owner": "No tasks", "Status": "Pending", "Tasks": 0})

    df = pd.DataFrame(melted)
    color_scale = alt.Scale(
        domain=["Done", "In Progress", "Pending", "Blocked", "Not specified"],
        range=["#16A34A", "#2563EB", "#F59E0B", "#DC2626", "#94A3B8"],
    )
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            y=alt.Y("Owner:N", sort="-x", title=None),
            x=alt.X("Tasks:Q", title="Assigned Tasks", axis=alt.Axis(tickMinStep=1)),
            color=alt.Color("Status:N", scale=color_scale),
            tooltip=["Owner", "Status", "Tasks"],
        )
        .properties(height=max(180, len(workload_rows) * 40), title="Team-Member Workload by Status")
    )


def get_sample_sprint_tasks(reference_date: date | None = None) -> list[TrackedTask]:
    """Return a realistic multi-sprint sample dataset for testing Feature 3."""
    today = reference_date or date.today()
    d = lambda delta: (today + timedelta(days=delta)).isoformat()  # noqa: E731

    return [
        # --- SPR-12: Active Sprint with rich edge cases ---
        TrackedTask(
            task_id="SPR12-01",
            meeting_title="Sprint 12 Planning",
            task_description="Finalize simplified 3-field signup form validation",
            owner="Liam",
            deadline=d(-6),
            priority="High",
            status="Done",
            blocker="None",
            created_date=d(-12),
            sprint_id="SPR-12",
            sprint_name="Sprint 12 - Checkout & Onboarding Hardening",
            story_points=5,
            completion_date=d(-7),  # On time
            sprint_scope="Planned",
            spillover="No",
        ),
        TrackedTask(
            task_id="SPR12-02",
            meeting_title="Sprint 12 Planning",
            task_description="Implement idempotency keys on checkout payment endpoint",
            owner="Priya",
            deadline=d(-4),
            priority="High",
            status="Done",
            blocker="None",
            created_date=d(-12),
            sprint_id="SPR-12",
            sprint_name="Sprint 12 - Checkout & Onboarding Hardening",
            story_points=8,
            completion_date=d(-2),  # Late
            sprint_scope="Planned",
            spillover="No",
        ),
        TrackedTask(
            task_id="SPR12-03",
            meeting_title="Sprint 12 Planning",
            task_description="Instrument step-1 and step-2 funnel analytics events",
            owner="Noah",
            deadline=d(-3),
            priority="Medium",
            status="Done",
            blocker="None",
            created_date=d(-12),
            sprint_id="SPR-12",
            sprint_name="Sprint 12 - Checkout & Onboarding Hardening",
            story_points=3,
            completion_date=d(-3),  # On time
            sprint_scope="Planned",
            spillover="No",
        ),
        TrackedTask(
            task_id="SPR12-04",
            meeting_title="Sprint 12 Planning",
            task_description="Migrate Stripe webhooks to new billing account",
            owner="Priya",
            deadline=d(-2),
            priority="High",
            status="Blocked",
            blocker="Waiting on Finance team for production Stripe webhook secret",
            created_date=d(-12),
            sprint_id="SPR-12",
            sprint_name="Sprint 12 - Checkout & Onboarding Hardening",
            story_points=5,
            completion_date=NOT_SPECIFIED,
            sprint_scope="Planned",
            spillover="Moved to Next Sprint",
        ),
        TrackedTask(
            task_id="SPR12-05",
            meeting_title="Sprint 12 Planning",
            task_description="QA regression pass on mobile Safari checkout flow",
            owner="Maya",
            deadline=d(2),
            priority="High",
            status="In Progress",
            blocker="None",
            created_date=d(-12),
            sprint_id="SPR-12",
            sprint_name="Sprint 12 - Checkout & Onboarding Hardening",
            story_points=3,
            completion_date=NOT_SPECIFIED,
            sprint_scope="Planned",
            spillover="No",
        ),
        TrackedTask(
            task_id="SPR12-06",
            meeting_title="Sprint 12 Planning",
            task_description="Update help center onboarding troubleshooting guide",
            owner="Liam",
            deadline=d(3),
            priority="Low",
            status="Pending",
            blocker="None",
            created_date=d(-12),
            sprint_id="SPR-12",
            sprint_name="Sprint 12 - Checkout & Onboarding Hardening",
            story_points=2,
            completion_date=NOT_SPECIFIED,
            sprint_scope="Planned",
            spillover="Moved to Next Sprint",
        ),
        TrackedTask(
            task_id="SPR12-07",
            meeting_title="Mid-Sprint Triage Sync",
            task_description="Hotfix password reset email link expiration copy",
            owner="Noah",
            deadline=d(-1),
            priority="High",
            status="Done",
            blocker="None",
            created_date=d(-5),
            sprint_id="SPR-12",
            sprint_name="Sprint 12 - Checkout & Onboarding Hardening",
            story_points=2,
            completion_date=d(-1),  # On time
            sprint_scope="Added Mid-Sprint",
            spillover="No",
        ),
        TrackedTask(
            task_id="SPR12-08",
            meeting_title="Mid-Sprint Triage Sync",
            task_description="Investigate duplicate invoice webhook retries reported by support",
            owner="Priya",
            deadline=d(-1),
            priority="High",
            status="Pending",  # Overdue & mid-sprint scope addition
            blocker="None",
            created_date=d(-4),
            sprint_id="SPR-12",
            sprint_name="Sprint 12 - Checkout & Onboarding Hardening",
            story_points=3,
            completion_date=NOT_SPECIFIED,
            sprint_scope="Added Mid-Sprint",
            spillover="No",
        ),
        TrackedTask(
            task_id="SPR12-09",
            meeting_title="Customer Escalation Review",
            task_description="Audit enterprise SSO redirect errors on custom subdomains",
            owner=NOT_SPECIFIED,
            deadline=d(4),
            priority="Medium",
            status="Pending",
            blocker="None",
            created_date=d(-3),
            sprint_id="SPR-12",
            sprint_name="Sprint 12 - Checkout & Onboarding Hardening",
            story_points=None,  # Intentionally missing story points
            completion_date=NOT_SPECIFIED,
            sprint_scope="Added Mid-Sprint",
            spillover="No",
        ),
        # --- SPR-13: Missing story points edge-case sprint ---
        TrackedTask(
            task_id="SPR13-01",
            meeting_title="Sprint 13 Kickoff",
            task_description="Review Q1 customer interview insights",
            owner="Maya",
            deadline=d(5),
            priority="Medium",
            status="Done",
            blocker="None",
            created_date=d(-2),
            sprint_id="SPR-13",
            sprint_name="Sprint 13 - Discovery (No Story Points)",
            story_points=None,
            completion_date=d(-1),
            sprint_scope="Planned",
            spillover="No",
        ),
        TrackedTask(
            task_id="SPR13-02",
            meeting_title="Sprint 13 Kickoff",
            task_description="Draft onboarding checklist spec for mobile app",
            owner="Liam",
            deadline=d(6),
            priority="High",
            status="In Progress",
            blocker="None",
            created_date=d(-2),
            sprint_id="SPR-13",
            sprint_name="Sprint 13 - Discovery (No Story Points)",
            story_points=None,
            completion_date=NOT_SPECIFIED,
            sprint_scope="Planned",
            spillover="No",
        ),
    ]


def sprint_report_to_csv_bytes(
    metrics: SprintMetrics,
    sprint_tasks: list[TrackedTask],
    ai_report: SprintHealthReportAI | None = None,
    reference_date: date | None = None,
) -> bytes:
    """Serialize sprint metrics, workload, optional AI summary, and tasks to UTF-8 CSV."""
    ref = reference_date or date.today()
    buffer = io.StringIO()
    writer = csv.writer(buffer)

    writer.writerow(["SECTION", "METRIC / FIELD", "VALUE"])
    writer.writerow(["Sprint Info", "Sprint ID", metrics.sprint_id])
    writer.writerow(["Sprint Info", "Sprint Name", metrics.sprint_name])
    writer.writerow(["Sprint Info", "Report Date", metrics.report_date])
    writer.writerow(["Task Counts", "Total Tasks", metrics.total_tasks])
    writer.writerow(["Task Counts", "Completed Tasks", metrics.completed_tasks])
    writer.writerow(["Task Counts", "In Progress Tasks", metrics.in_progress_tasks])
    writer.writerow(["Task Counts", "Pending Tasks", metrics.pending_tasks])
    writer.writerow(["Task Counts", "Blocked Tasks", metrics.blocked_tasks])
    writer.writerow(["Task Counts", "Overdue Tasks (Excl. Completed)", metrics.overdue_tasks])
    writer.writerow(["Task Counts", "Sprint Spillover (Moved to Next Sprint)", metrics.spillover_tasks])
    writer.writerow(["Rates", "Task Completion Rate (%)", f"{metrics.completion_rate}%"])
    writer.writerow(["Rates", "Pending Rate (%)", f"{metrics.pending_rate}%"])
    writer.writerow(["Rates", "Blocked Rate (%)", f"{metrics.blocked_rate}%"])
    writer.writerow(["Rates", "Spillover Rate (%)", f"{metrics.spillover_rate}%"])
    writer.writerow(
        [
            "Rates",
            "On-Time Completion Rate (%)",
            f"{metrics.on_time_completion_rate}%" if metrics.on_time_completion_rate is not None else "Not available",
        ]
    )
    writer.writerow(["Scope", "Originally Planned Tasks", metrics.planned_tasks])
    writer.writerow(["Scope", "Added Mid-Sprint Tasks", metrics.added_mid_sprint_tasks])
    writer.writerow(["Scope", "Unspecified Scope Tasks", metrics.unspecified_scope_tasks])
    writer.writerow(
        [
            "Story Points",
            "Completed / Total Story Points (Velocity)",
            f"{metrics.completed_story_points} / {metrics.total_story_points}"
            if metrics.has_story_points
            else "Not available",
        ]
    )

    if ai_report is not None:
        writer.writerow([])
        writer.writerow(["AI SPRINT SUMMARY", "Overall Performance", ai_report.overall_performance])
        for item in ai_report.key_observations:
            writer.writerow(["AI SPRINT SUMMARY", "Key Observation", item])
        for item in ai_report.risks:
            writer.writerow(["AI SPRINT SUMMARY", "Risk", item])
        for item in ai_report.blockers:
            writer.writerow(["AI SPRINT SUMMARY", "Blocker", item])
        for item in ai_report.recommended_next_actions:
            writer.writerow(["AI SPRINT SUMMARY", "Recommended Next Action", item])

    writer.writerow([])
    writer.writerow(
        [
            "Task ID",
            "Task Description",
            "Owner",
            "Priority",
            "Status",
            "Sprint Scope",
            "Story Points",
            "Deadline",
            "Completion Date",
            "Spillover",
            "Overdue",
            "Blocker",
        ]
    )
    for task in sprint_tasks:
        writer.writerow(
            [
                task.task_id,
                task.task_description,
                task.owner,
                task.priority,
                task.status,
                task.sprint_scope,
                "" if task.story_points is None else str(task.story_points),
                task.deadline,
                task.completion_date,
                task.spillover,
                "Yes" if is_task_overdue(task, reference_date=ref) else "No",
                task.blocker,
            ]
        )

    return buffer.getvalue().encode("utf-8")


def _pdf_safe(text: Any) -> str:
    """Convert text safely to Latin-1 for standard FPDF core fonts."""
    cleaned = str(text or "")
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "-",
        "\u2192": "->",
    }
    for src_ch, dst_ch in replacements.items():
        cleaned = cleaned.replace(src_ch, dst_ch)
    return cleaned.encode("latin-1", "replace").decode("latin-1")


def sprint_report_to_pdf_bytes(
    metrics: SprintMetrics,
    sprint_tasks: list[TrackedTask],
    ai_report: SprintHealthReportAI | None = None,
    data_source_label: str = "Live Google Sheets",
    reference_date: date | None = None,
) -> bytes:
    """Render an executive Sprint Health Report PDF document using `fpdf2`."""
    from fpdf import FPDF, XPos, YPos

    ref = reference_date or date.today()
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def _write_line(text: str, height: float = 6) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, height, _pdf_safe(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # Header
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(pdf.epw, 10, _pdf_safe("ProductOps AI - Sprint Health Report"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(71, 85, 105)
    _write_line(
        f"Sprint: {metrics.sprint_id} ({metrics.sprint_name}) | "
        f"Report Date: {metrics.report_date} | Source: {data_source_label}",
        height=6,
    )
    pdf.set_text_color(15, 23, 42)
    pdf.ln(4)

    def _section_heading(title: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_fill_color(241, 245, 249)
        pdf.cell(pdf.epw, 8, _pdf_safe(f"  {title}"), fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(2)
        pdf.set_font("Helvetica", "", 10)

    # Actual Metrics Section
    _section_heading("1. Actual Sprint Metrics (Calculated from Task Records)")
    on_time_str = (
        f"{metrics.on_time_completion_rate}% ({metrics.on_time_count}/{metrics.on_time_evaluable_count} evaluable)"
        if metrics.on_time_completion_rate is not None
        else "Not available (missing deadline or completion date)"
    )
    velocity_str = (
        f"{metrics.completed_story_points} / {metrics.total_story_points} pts ({metrics.story_point_completion_rate}%)"
        if metrics.has_story_points
        else "Not available (no story points recorded)"
    )
    metric_lines = [
        f"Total Tasks: {metrics.total_tasks} | Completed: {metrics.completed_tasks} ({metrics.completion_rate}%) | In Progress: {metrics.in_progress_tasks}",
        f"Pending: {metrics.pending_tasks} ({metrics.pending_rate}%) | Blocked: {metrics.blocked_tasks} ({metrics.blocked_rate}%) | Overdue (excl. Done): {metrics.overdue_tasks}",
        f"Sprint Spillover (Moved to Next Sprint): {metrics.spillover_tasks} ({metrics.spillover_rate}%)",
        f"On-Time Completion Rate: {on_time_str}",
        f"Scope Breakdown: Planned = {metrics.planned_tasks} (Done: {metrics.planned_completed_tasks}) | Added Mid-Sprint = {metrics.added_mid_sprint_tasks} | Unspecified = {metrics.unspecified_scope_tasks}",
        f"Story Points & Velocity: {velocity_str} (Tasks missing story points: {metrics.story_points_missing_count})",
    ]
    for line in metric_lines:
        _write_line(line)
    pdf.ln(3)

    # Team Workload Section
    _section_heading("2. Team-Member Workload")
    if not metrics.workload_rows:
        _write_line("No task records in this sprint.")
    else:
        for row in metrics.workload_rows:
            sp_part = (
                f", Story Pts: {row['story_points_completed']}/{row['story_points_total']}"
                if metrics.has_story_points
                else ""
            )
            _write_line(
                f"- {row['owner']}: Total {row['total']} | Done {row['completed']} | "
                f"In Progress {row['in_progress']} | Pending {row['pending']} | "
                f"Blocked {row['blocked']} | Overdue {row['overdue']}{sp_part}"
            )
    pdf.ln(3)

    # AI Summary Section (Clearly Separated)
    _section_heading("3. AI-Generated Sprint Summary & Recommendations")
    if ai_report is None:
        _write_line(
            "AI Sprint Summary was not generated prior to export. Click 'Generate AI Sprint Summary' in the app to include it."
        )
    else:
        pdf.set_font("Helvetica", "B", 10)
        _write_line("Overall Performance:")
        pdf.set_font("Helvetica", "", 10)
        _write_line(ai_report.overall_performance)
        pdf.ln(1)

        for label, items in (
            ("Key Observations:", ai_report.key_observations),
            ("Risks:", ai_report.risks),
            ("Blockers:", ai_report.blockers),
            ("Recommended Next Actions:", ai_report.recommended_next_actions),
        ):
            pdf.set_font("Helvetica", "B", 10)
            _write_line(label)
            pdf.set_font("Helvetica", "", 10)
            if not items:
                _write_line("- None identified.")
            else:
                for entry in items:
                    _write_line(f"- {entry}")
            pdf.ln(1)
    pdf.ln(2)

    # Task Appendix
    _section_heading("4. Sprint Task Records")
    if not sprint_tasks:
        _write_line("No tasks in this sprint.")
    else:
        for task in sprint_tasks:
            overdue_tag = " [OVERDUE]" if is_task_overdue(task, reference_date=ref) else ""
            spill_tag = " [SPILLOVER]" if task.spillover == "Moved to Next Sprint" else ""
            pts_tag = f" | {task.story_points} pts" if task.story_points is not None else ""
            _write_line(
                f"[{task.task_id}] {task.task_description} | Owner: {task.owner} | "
                f"Status: {task.status} | Scope: {task.sprint_scope}{pts_tag} | "
                f"Due: {task.deadline} | Done: {task.completion_date}{overdue_tag}{spill_tag}",
                height=5.5,
            )
            if task.blocker != "None":
                pdf.set_text_color(185, 28, 28)
                _write_line(f"    Blocker: {task.blocker}", height=5)
                pdf.set_text_color(15, 23, 42)

    raw_bytes = pdf.output()
    return bytes(raw_bytes)
