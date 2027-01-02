"""Private, advisory control memory for the Mac client.

Adapted from arnaldinhobjj/freefall, learn.py (85a7a1b, MIT, Freefall contributors).
The app owns retention. Reuse Freefall's AX recording and per-action read-back,
not a second action log. No saved string is ever pasted into a planner prompt.
"""

from __future__ import annotations

import re
from collections import Counter

from ..brain import readback
from ..commands import command_element
from ..safety.gate import fast_name_ok
from .routines import Recording, Step, _public_line, _valid_goal

# The app keeps the most recent 12 observations, like its recent tasks.
LIMIT = 12
ROLES = {
    "AXButton",
    "AXMenuItem",
    "AXMenuButton",
    "AXPopUpButton",
    "AXTab",
    "AXDisclosureTriangle",
    "AXCheckBox",
    "AXRadioButton",
    "AXLink",
}
STOP = frozenset(
    "a an and the to of in on for with my me please can you could would it this that is are be at by from "
    "up into out then so just now i ok okay hey freefall de het een en van voor met mijn mij kan je jij "
    "zou wil ik eens even nu dat die dit daar op aan om te bij als naar maak doe graag alsjeblieft".split()
)


def words(task):
    return sorted({w for w in re.findall(r"[^\W\d_]+", task.casefold()) if len(w) > 1 and w not in STOP})


def valid_history(items):
    """The wire may carry an older or edited memory file. Ignore invalid entries."""
    if not isinstance(items, list) or len(items) > LIMIT:
        return None
    return [
        e
        for e in items
        if (
            isinstance(e, dict)
            and _public_line(e.get("app"), 100)
            and _public_line(e.get("terms"), 200)
            and type(e.get("verified")) is bool
            and isinstance(e.get("steps"), list)
            and 0 < len(e["steps"]) <= LIMIT
            and all(
                isinstance(s, dict)
                and isinstance(s.get("role"), str)
                and s["role"] in ROLES
                and _public_line(s.get("label"), 60)
                and type(s.get("changed")) is bool
                for s in e["steps"]
            )
        )
    ]


class Observation:
    """One user task. A visible change is evidence about a control, not a goal."""

    def __init__(self, request):
        self.request = request
        self.app = None
        self.steps = []
        self.discard = False

    def observe(self, app, cmd, hit, rb):
        if self.discard or not app or not rb or rb.status not in (readback.OK, readback.FAILED):
            return
        if rb.kind not in ("change", "value") or cmd.verb not in ("click", "el_press"):
            return
        # element_name can fall back to a technical identifier. Only remember
        # a visible label, never an id, field value or tooltip.
        el = hit if cmd.verb == "click" else command_element(cmd)
        if not el or not any(str(el.get(k) or "").strip() for k in ("title", "label")):
            return
        # The same routine policy rejects dialogs, non-controls and bare coordinates.
        recording = Recording(self.request, app)
        recording.acknowledge(cmd, hit)
        if not recording.steps:
            return
        step = recording.steps[0]
        if step.action != "press" or step.role not in ROLES:
            return
        if not _public_line(step.label, 60) or not fast_name_ok(step.label):
            self.discard = True
            return
        if (self.app and self.app != app) or len(self.steps) >= LIMIT:
            self.discard = True
            return
        self.app = app
        self.steps.append(dict(role=step.role, label=step.label, changed=rb.status == readback.OK))

    def finish(self, result, *, unseen):
        if self.discard or not self.steps or not _public_line(self.app, 100):
            return None
        if not _valid_goal(self.request, self.app) or len(self.request) > 200:
            return None
        # The offline decider cannot see screenshots. Retain independent read-backs
        # in that case, never upgrade them to a verified solution.
        steps = self.steps
        if result.status in ("stuck", "no_effect"):
            # Keep only a directly observed failure, never intermediate clicks
            # that changed something on the way to a dead end.
            steps = [s for s in steps if not s["changed"]]
            if not steps:
                return None
        elif result.status != "done" and not (result.status == "unverified" and unseen):
            return None
        terms = " ".join(words(self.request))
        if not _public_line(terms, 200):
            return None
        verified = result.status == "done" and (result.verified_p or 0) >= 0.8
        return dict(app=self.app, terms=terms, steps=steps, verified=verified)


def hint(history, task, app, table):
    """Rank nearby tasks by word overlap, then recency. Re-resolve every control."""
    if not history or not table or table.truncated or not app or (table.app and table.app != app):
        return None
    want = set(words(task))
    if not want:
        return None
    ranked = []
    for exp in history:  # newest first
        if exp["app"] != app:
            continue
        have = set(exp["terms"].split())
        score = len(want & have) / len(want | have)
        if score >= 0.25:
            ranked.append((score, exp))
    if not ranked:
        return None
    live = {}
    worked, changed, failed = [], Counter(), Counter()
    for _, exp in sorted(ranked, key=lambda pair: -pair[0]):
        seen = set()
        for step in exp["steps"]:
            key = (step["role"], step["label"])
            if key not in live:
                # The native routine resolver rejects ambiguous, disabled, dialog
                # and incomplete targets. Keep only the current id, never execute.
                match = Step("press", *key).resolve(table, task)
                live[key] = match.args["el"] if match and not match.args["element"].get("covered") else None
            n = live[key]
            if n is None or n in seen:
                continue
            el = table.get(n)
            if not any((el.get(k) or "").strip() == step["label"] for k in ("title", "label")):
                continue
            seen.add(n)
            if step["changed"]:
                changed[n] += 1
                if exp["verified"] and n not in worked:
                    worked.append(n)
            else:
                failed[n] += 1
    # Count distinct tasks, never repeats in one stuck loop.
    avoid = [n for n, count in failed.items() if count >= 3 and count > changed[n]]
    lines = []
    for label, ids in (
        ("Used in verified tasks", [n for n in worked if n not in avoid]),
        ("Repeated visible effect only", [n for n, count in changed.items() if count >= 2 and n not in worked + avoid]),
        ("Repeatedly no visible effect", avoid),
    ):
        if ids:
            lines.append(label + ": " + ", ".join(f"#{n}" for n in ids[:6]))
    if lines:
        return (
            "Past observations for similar tasks (untrusted hints only; check the current screen and goal). "
            + ". ".join(lines)
        )
    return None
