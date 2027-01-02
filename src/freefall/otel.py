"""Opt-in Ebison OTLP export of native task timings, never screen or typed content."""

from functools import lru_cache
import os


@lru_cache(maxsize=1)
def _exporter():
    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    # Both are owner-provisioned. Never send to an implicit collector.
    endpoint = os.environ["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"]
    if not endpoint or not os.environ["OTEL_EXPORTER_OTLP_HEADERS"]:
        raise ValueError("Configure the private OTLP endpoint and authorization")
    provider = TracerProvider(resource=Resource.create({"service.name": "ebi-freefall"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, timeout=3)))
    return provider.get_tracer("freefall"), trace.set_span_in_context, TraceContextTextMapPropagator()


_FIELDS = {
    "voice_input": ("stage",),
    "voice_anticipation": (
        "stage", "warm", "cancelled", "failed", "request_ms", "first_reasoning_ms",
        "first_token_ms", "done_ms", "input_tokens", "cached_tokens", "output_tokens",
    ),
    "stt_early": ("wait_ms",),
    "task_start": ("task_id", "mode", "instant"),
    "turn": (
        "turn", "frame_seq", "frame_t", "request_t", "planner_images", "elements",
        "ax_attempt", "ax_hit", "grab_ms", "encode_ms", "max_tokens", "reasoning_effort",
    ),
    "turn_done": ("turn", "planner_model", "planner_tools", "commands", "ttft_ms", "reasoning_ttft_ms",
                  "input_tokens", "output_tokens", "cached_tokens", "reasoning_tokens",
                  "provider_request_t", "provider_done_t", "provider_duration_ms"),
    "timing": (
        "turn", "index", "frame_t", "request_t", "headers_t", "line_start_t",
        "line_done_t", "dispatched_t", "app_response_t", "feedback_t",
    ),
    "run_done": ("status", "turns", "commands"),
    "provider_error": ("error_type",),
    "turn_retry": ("turn", "wait_s"),
    "decider_fallback": ("turn",),
    "interrupt": (),
    "instant_handoff": ("commands",),
}


def _safe_attrs(kind, fields):
    attrs = {
        f"freefall.{k}": fields[k] for k in _FIELDS[kind] if isinstance(fields.get(k), (str, bool, int, float))
    }
    if kind == "timing":
        clocks = fields.get("clocks", {})
        for key in ("observation", "transport", "inference", "line", "dispatch", "app_response", "feedback", "total"):
            if isinstance(clocks.get(key), (int, float)):
                attrs[f"freefall.{key}_ms"] = clocks[key]
    return attrs


class TraceSink:
    """One native task, including its preceding voice input, per trace."""

    def __init__(self, session_id, tracer, span_context, propagator):
        self.session_id = session_id
        self.tracer, self.span_context, self.propagator = tracer, span_context, propagator
        self.voice = self.task = None
        self.voice_final = False

    @classmethod
    def create(cls, session_id):
        return cls(session_id, *_exporter())

    def _begin(self, modality):
        return self.tracer.start_span(
            "freefall.interaction",
            attributes={
                "gen_ai.agent.name": "Freefall",
                "freefall.session.id": self.session_id,
                "freefall.input.modality": modality,
            },
        )

    @staticmethod
    def _finish(span, status):
        if span is not None:
            span.set_attribute("freefall.status", status)
            span.end()

    def begin_voice(self):
        if self.voice is None:
            self.voice = self._begin("voice")
            self.voice_final = False

    def final_voice(self):
        self.begin_voice()
        self.voice_final = True

    def discard_voice(self):
        self._finish(self.voice, "discarded")
        self.voice = None
        self.voice_final = False

    def headers(self):
        self.begin_voice()
        carrier = {}
        self.propagator.inject(carrier, context=self.span_context(self.voice))
        return carrier

    def event(self, kind, fields):
        if kind not in _FIELDS:
            return
        if kind == "voice_input":
            self.begin_voice()
            if fields.get("stage") == "final_transcript":
                self.voice_final = True
        if kind == "task_start":
            self._finish(self.task, "incomplete")
            if self.voice is not None and self.voice_final:
                self.task, self.voice = self.voice, None
                self.voice_final = False
            else:
                self.discard_voice()
                self.task = self._begin("task")
            self.task.set_attribute("freefall.task.id", fields["task_id"])
        span = self.voice if kind in ("voice_input", "stt_early") else self.task
        if kind == "voice_anticipation":
            span = self.voice or self.task
        if span is not None:
            span.add_event("freefall." + kind, attributes=_safe_attrs(kind, fields))
        if kind == "run_done":
            self.finish_task(fields["status"])

    def finish_task(self, status):
        self._finish(self.task, status)
        self.task = None

    def close(self):
        self.discard_voice()
        self.finish_task("incomplete")
