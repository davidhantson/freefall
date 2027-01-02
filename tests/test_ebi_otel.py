from freefall.otel import TraceSink


class Span:
    def __init__(self, attrs):
        self.attrs = attrs
        self.events = []
        self.ended = False

    def set_attribute(self, key, value):
        self.attrs[key] = value

    def add_event(self, name, attributes):
        self.events.append((name, attributes))

    def end(self):
        self.ended = True


class Tracer:
    def start_span(self, name, attributes):
        assert name == "freefall.interaction"
        return Span(attributes)


class Propagator:
    def inject(self, carrier, context):
        carrier["traceparent"] = id(context)


def sink(session="session"):
    return TraceSink(session, Tracer(), lambda span: span, Propagator())


def test_voice_and_task_share_context_and_export_only_native_metrics():
    t = sink()
    t.event("voice_input", {"stage": "started", "transcript": "private text"})
    header = t.headers()
    span = t.voice
    assert header["traceparent"] == id(span)
    t.event("voice_anticipation", {"stage": "finished", "input_tokens": 123, "prompt": "private"})
    t.final_voice()
    t.event("task_start", {"task_id": 1, "mode": "guide", "title": "private"})
    assert t.task is span and t.voice is None
    t.event("turn", {"planner_images": 1, "encode_ms": 3.2, "context": "private screen"})
    t.event("turn_done", {"planner_model": "local-model", "ttft_ms": 112, "text": "private reply"})
    t.event("timing", {"command": "type password", "clocks": {"dispatch": 1.2}, "extra": {"secret": 1}})
    t.event("run_done", {"status": "done"})
    assert span.ended and t.task is None
    assert span.attrs["freefall.task.id"] == 1
    assert span.attrs["freefall.status"] == "done"
    assert span.events[0][1] == {"freefall.stage": "started"}
    assert span.events[-2][1] == {"freefall.dispatch_ms": 1.2}
    assert "private" not in repr(span.events) and "password" not in repr(span.events)


def test_separate_sessions_and_discarded_voice():
    a, b = sink("a"), sink("b")
    assert a.headers() != b.headers()
    first = a.voice
    a.discard_voice()
    assert first.ended
    a.event("task_start", {"task_id": 2})
    assert a.task is not first and a.task is not b.voice
    a.close()
    assert b.voice is not None and not b.voice.ended


def test_trace_disabled_does_not_create_local_log(tmp_path):
    from freefall.clock import SessionClock
    from freefall.telemetry import Telemetry

    telemetry = Telemetry(tmp_path, SessionClock(), enabled=False)
    assert telemetry.trace is None
    telemetry.event("task_start", task_id=1)
    telemetry.close()
    assert not list(tmp_path.iterdir())
