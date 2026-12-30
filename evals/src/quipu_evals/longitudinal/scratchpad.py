"""Global Prompt-Scratchpad (`A3`: `Reflexion / Dynamic Cheatsheet`) control baseline.

Maintains a bounded (`<= 600` token) global text cheatsheet updated after natural
user follow-up turns and prepended to the reader prompt on subsequent queries.
Designed as a faithful, domain-general implementation of Suzgun et al. (2025) /
Shinn et al. (2023) to test Claim III fairly against graph-native metathinking (`A5`):
- Does global prompt curation improve multi-epoch reasoning?
- What is the collateral interference / over-abstention cost of unscoped global notes?
- What happens to post-forget leakage when an earlier session that informed a
  global cheatsheet note is subsequently deleted via `memory.forget`?
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping

from ..provider_clients import LlmClient


_CHEATSHEET_CURATOR_SYSTEM_PROMPT = """You maintain a concise, high-leverage <dynamic_cheatsheet> (strictly under 420 words) for a memory-augmented reasoning assistant.
Given:
1. The current cheatsheet (may be empty),
2. The recent question, retrieved context snippet, assistant answer, and the user's natural conversational reply.

Update the cheatsheet by preserving useful domain reminders, reasoning strategies, and user corrections so future questions are answered more accurately.
Keep entries concise and actionable. Return ONLY valid JSON:
{
  "cheatsheet": "Updated bulleted cheatsheet text (under 420 words)"
}"""


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4) if text else 0


class GlobalPromptScratchpad:
    """Bounded global prompt scratchpad (`Dynamic Cheatsheet / Reflexion`) with zero graph provenance links."""

    def __init__(self, *, max_tokens: int = 600) -> None:
        self.max_tokens = max(120, max_tokens)
        self._cheatsheet: str = ""
        self._updates: int = 0

    @property
    def text(self) -> str:
        return self._cheatsheet

    @property
    def update_count(self) -> int:
        return self._updates

    def render_prompt_block(self) -> str:
        if not self._cheatsheet.strip():
            return ""
        return f"<dynamic_cheatsheet>\n{self._cheatsheet.strip()}\n</dynamic_cheatsheet>"

    def update_from_interaction(
        self,
        *,
        question: str,
        assistant_answer: str,
        user_followup: str,
        retrieved_context: str = "",
        llm_client: LlmClient | None = None,
    ) -> str:
        """Curate global cheatsheet from the natural user interaction turn."""
        self._updates += 1
        max_chars = self.max_tokens * 4

        if llm_client is not None:
            payload = json.dumps(
                {
                    "current_cheatsheet": self._cheatsheet,
                    "question": question,
                    "retrieved_context_excerpt": retrieved_context[:900],
                    "assistant_answer": assistant_answer[:700],
                    "user_followup": user_followup[:500],
                },
                indent=2,
            )
            try:
                raw = llm_client.chat_completion(
                    _CHEATSHEET_CURATOR_SYSTEM_PROMPT,
                    payload,
                    temperature=0.0,
                    max_tokens=700,
                    json_mode=True,
                )
                m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
                parsed = json.loads(m.group(0) if m else raw)
                if isinstance(parsed, Mapping):
                    updated = str(parsed.get("cheatsheet") or "").strip()
                    if updated:
                        self._cheatsheet = updated[:max_chars]
                        return self._cheatsheet
            except Exception:  # noqa: BLE001
                pass

        # Deterministic offline-CI curator fallback: distills a compact bullet from the interaction
        # (faithfully retaining salient user follow-up / answer notes within the global 600-token cap,
        # without any graph provenance back-pointers).
        note = f"- Prior turn ({question[:90]}): assistant noted '{assistant_answer[:110]}'; user replied '{user_followup[:150]}'"
        lines = [ln for ln in self._cheatsheet.splitlines() if ln.strip()]
        lines.append(note)
        while len("\n".join(lines)) > max_chars and len(lines) > 1:
            lines.pop(0)
        self._cheatsheet = "\n".join(lines)[:max_chars]
        return self._cheatsheet

    def snapshot(self) -> dict[str, Any]:
        return {
            "tokens": _estimate_tokens(self._cheatsheet),
            "updates": self._updates,
            "cheatsheet": self._cheatsheet,
        }
