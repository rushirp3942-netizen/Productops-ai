"""Prompt templates and sample meeting transcript for ProductOps AI."""

from __future__ import annotations

from datetime import date

SYSTEM_PROMPT = """You are ProductOps AI, an accurate meeting intelligence assistant.
Your job is to extract structured operational insights from a meeting transcript.

CRITICAL ACCURACY RULES:
1. Extract ONLY facts explicitly stated in the transcript. NEVER invent, guess, or assume owners, deadlines, priorities, statuses, blockers, decisions, or follow-ups.
2. If an action item's owner, deadline, priority, or status is NOT explicitly mentioned in the transcript, set its value to "Not specified".
3. Use clean, concise phrasing grounded in the transcript.
4. For priority, normalize explicitly stated urgency to "High", "Medium", or "Low". If not stated, use "Not specified".
5. For status, normalize explicitly stated state to "Pending", "In Progress", "Blocked", or "Done". If not stated, use "Not specified".
6. Return ONLY a single valid JSON object matching the exact schema below, with no markdown fences and no extra commentary.

REQUIRED JSON SCHEMA:
{
  "meeting_summary": "2-4 sentence summary of the meeting based strictly on the transcript.",
  "action_items": [
    {
      "action_item": "Specific task to be completed",
      "owner": "Person/team name or 'Not specified'",
      "deadline": "Explicit date/timeframe or 'Not specified'",
      "priority": "High | Medium | Low | Not specified",
      "status": "Pending | In Progress | Blocked | Done | Not specified"
    }
  ],
  "blockers": ["Explicit blocker or risk mentioned (empty list if none)"],
  "key_decisions": ["Explicit decision agreed in the meeting (empty list if none)"],
  "follow_ups": ["Explicit follow-up topic or next check-in (empty list if none)"]
}
"""


def build_user_prompt(meeting_title: str, meeting_date: str, transcript: str) -> str:
    """Build the user message containing meeting metadata and transcript."""
    return (
        f"Meeting Title: {meeting_title.strip()}\n"
        f"Meeting Date: {meeting_date.strip()}\n\n"
        "Transcript:\n"
        f"{transcript.strip()}"
    )


SAMPLE_MEETING = {
    "title": "Q4 Onboarding Funnel & Billing Sync",
    "date": date.today(),
    "transcript": (
        "Maya (PM): Thanks everyone for joining the Q4 Onboarding Funnel & Billing Sync. "
        "First up, our signup drop-off on step 2 is still at 28%. Let's finalize the simplified form copy.\n"
        "Liam (Design): I'll update the Figma prototype with the shorter 3-field onboarding layout by Wednesday, Dec 3. "
        "That's high priority since engineering needs it before sprint freeze.\n"
        "Priya (Backend): Quick heads up — we are currently blocked on the Stripe webhook migration because the sandbox "
        "API credentials from Finance haven't arrived yet. I'll ping Finance again today to get the sandbox keys.\n"
        "Maya (PM): Got it. We decided to delay the annual-plan upsell modal to January so we don't risk the core checkout launch.\n"
        "Noah (Frontend): I've already started wiring the new analytics events for step 1 and step 2 — that's in progress, "
        "and I should finish it by Friday.\n"
        "Maya (PM): Also, someone needs to audit our error messages on the password reset page and write clearer copy, "
        "and we should review the customer support ticket tags from last month.\n"
        "Liam (Design): Let's do a follow-up design QA walkthrough once the prototype and analytics events are ready."
    ),
}
