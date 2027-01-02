"""The Mac app owns the observations. The planner can only see current AX references."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from brain_host import as_brain_host
from freefall.brain import readback
from freefall.providers.fake import FakeProvider
from freefall.decide.local import LocalDecider
from freefall.tasks.learning import Observation, hint, valid_history
from test_routine_steps import BUTTON, command, table
from test_routines import app

TASK = "Start een nieuwe chat binnen project Atlas"
NEW = dict(BUTTON, title="New chat")
APP = "FixtureApp"


def experience(changed=True, verified=True):
    run = Observation(TASK)
    rb = readback.Readback(readback.OK if changed else readback.FAILED, "change")
    run.observe(APP, command("press #2", NEW), None, rb)
    return run.finish(
        SimpleNamespace(status="done" if verified else "unverified", verified_p=1 if verified else None),
        unseen=not verified,
    )


def test_current_unique_control_only():
    old = experience()
    assert old["steps"] == [dict(role="AXButton", label="New chat", changed=True)]
    assert valid_history([old]) == [old]
    now = table(dict(NEW, n=8))
    note = hint([old], "Nieuwe chat in project Orion", APP, now)
    assert "verified tasks: #8" in note and "Atlas" not in note and "New chat" not in note
    assert not hint([old], TASK, "Another app", now)
    assert not hint([old], "Open mijn agenda", APP, now)
    assert not hint([old], TASK, APP, table(BUTTON))
    assert not hint([old], TASK, APP, table(dict(NEW, title="", id="New chat")))
    assert not hint([old], TASK, APP, table(NEW, dict(NEW, n=8)))
    assert not hint([old], TASK, APP, table(dict(NEW, enabled=False)))
    assert not hint([old], TASK, APP, table(dict(NEW, dialog="Sheet")))
    assert not hint([old], TASK, APP, table(NEW, truncated=True))
    assert valid_history([{}, None, dict(old, steps=[{"role": []}]), dict(old, verified="true")]) == []


def test_repeated_effect_is_not_proof_and_repeated_failure_supersedes_success():
    weak = experience(verified=False)
    assert not hint([weak], TASK, APP, table(NEW))
    assert "visible effect only: #2" in hint([weak, weak], TASK, APP, table(NEW))
    missed = experience(changed=False, verified=False)
    assert not hint([missed, missed], TASK, APP, table(NEW))
    note = hint([missed] * 3 + [experience()], TASK, APP, table(NEW))
    assert "no visible effect: #2" in note and "verified tasks" not in note
    assert "verified tasks: #2" in hint([experience()] * 4 + [missed] * 3, TASK, APP, table(NEW))


@pytest.mark.parametrize("status", ["asked", "stopped", "unverified", "error", "timeout"])
def test_no_experience_for_unfinished_tasks(status):
    run = Observation(TASK)
    run.observe(APP, command("press #2", NEW), None, readback.Readback("ok", "change"))
    assert not run.finish(SimpleNamespace(status=status, verified_p=None), unseen=False)


@pytest.mark.parametrize("status", ["stuck", "no_effect"])
def test_failed_task_keeps_only_observed_dead_ends(status):
    run = Observation(TASK)
    run.observe(APP, command("press #2", NEW), None, readback.Readback("ok", "change"))
    run.observe(APP, command("press #2", BUTTON), None, readback.Readback("failed", "change"))
    record = run.finish(SimpleNamespace(status=status, verified_p=None), unseen=False)
    assert record["steps"] == [dict(role="AXButton", label="Search", changed=False)]
    assert not record["verified"]


def test_no_free_text_sensitive_names_coordinates_or_opaque_ids():
    result = SimpleNamespace(status="done", verified_p=1)
    rb = readback.Readback("ok", "change")
    for el in (dict(NEW, title="Password"), dict(NEW, role="AXSecureTextField"), dict(NEW, title="", id="internal")):
        run = Observation(TASK)
        run.observe(APP, command("press #2", el), None, rb)
        assert not run.finish(result, unseen=False)
    run = Observation(TASK)
    run.observe(APP, command("click 93 11", NEW), dict(NEW, value="private value"), rb)
    saved = run.finish(result, unseen=False)
    assert saved == experience()
    assert "private value" not in json.dumps(saved)


@pytest.mark.parametrize("local", [False, True])
def test_mac_memory_round_trip(tmp_path, monkeypatch, local):
    as_brain_host(monkeypatch, "macos")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    async def run():
        async with app(
            tmp_path, monkeypatch, mode="background", enabled=False, platform="macos", elements=(NEW,)
        ) as client:
            client.session.cfg.provider = "openrouter:test/planner"
            if local:
                monkeypatch.setattr("freefall.server.session.get_decider", lambda *_: LocalDecider())
            planner = FakeProvider(script=['press #2\ndone "ready"\n'])
            monkeypatch.setattr("freefall.server.session.get_provider", lambda *_: planner)
            await client.receive("memory.set", text="", enabled=True, experiences=[])

            async def controls():
                if client.lines and client.session.ring.seq == 1:  # captured AFTER the acknowledgement
                    client.frame(dict(NEW, title="Other"), color="red", captured=2)
                client.session.ax_app = APP
                return list(client.session.elements.latest.elements.values())

            client.session.capabilities.add("ax.query")
            client.session.ax_query = controls
            result = await client.ask(TASK)
            assert result.get("experience") == experience(verified=not local), (
                result,
                client.lines,
                client.data("error"),
            )
            saved = result["experience"]
            assert "routine" not in result
        async with app(
            tmp_path, monkeypatch, mode="background", enabled=False, platform="macos", elements=(dict(NEW, n=8),)
        ) as client:
            client.session.cfg.provider = "openrouter:test/planner"
            planner = FakeProvider(script=['done "ready"\n'])
            monkeypatch.setattr("freefall.server.session.get_provider", lambda *_: planner)
            await client.receive("memory.set", text="recent", enabled=True, experiences=[])
            speech = client.session.voice_context()
            await client.receive("memory.set", text="recent", enabled=True, experiences=[saved] * (2 if local else 1))
            assert client.session.voice_context() == speech
            next_task = "Nieuwe chat in project Orion"
            prefix = "Repeated visible effect only" if local else "Used in verified tasks"
            planner.request_payload = lambda messages, images, **options: messages[-1].content
            preview = client.session.brain(planning=True, preview=True)
            assert prefix + ": #8" in await preview.preview_planner_request(next_task, "")
            assert not client.commands and not planner.calls
            await client.ask(next_task)
            assert prefix + ": #8" in planner.calls[0]["messages"][-1].content
            assert "Past observations" not in client.session.telemetry.path.read_text()
            assert len(planner.calls) == 1
            await client.receive("memory.set", text="", enabled=True, experiences=[])
            assert client.session.experiences == []
            await client.receive("memory.set", text="", enabled=False)
            assert client.session.experiences is None
            await client.ask(TASK)
            assert "Past observations" not in planner.calls[-1]["messages"][-1].content

    asyncio.run(run())
