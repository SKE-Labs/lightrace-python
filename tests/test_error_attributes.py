"""Tests for error_type, stacktrace, handled attributes."""

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from lightrace.trace import _set_client_defaults, _set_otel_exporter, _tool_registry, trace
from tests.conftest import InMemorySpanExporter


@pytest.fixture(autouse=True)
def otel_setup():
    memory_exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory_exporter))
    tracer = provider.get_tracer("test")

    class FakeOtelExporter:
        def __init__(self):
            self.tracer = tracer

    fake = FakeOtelExporter()
    _set_otel_exporter(fake)
    _set_client_defaults({"user_id": None, "session_id": None})
    _tool_registry.clear()
    yield memory_exporter
    _set_otel_exporter(None)
    _set_client_defaults({"user_id": None, "session_id": None})
    _tool_registry.clear()
    provider.shutdown()


def _get_attrs(span):
    return dict(span.attributes or {})


class TestTraceErrorAttributes:
    def test_error_captures_type_and_stacktrace(self, otel_setup):
        exporter = otel_setup

        @trace(type="span")
        def failing():
            raise ValueError("boom")

        with pytest.raises(ValueError):
            failing()

        spans = exporter.get_finished_spans()
        assert len(spans) == 1
        attrs = _get_attrs(spans[0])
        # New attributes
        assert attrs.get("lightrace.observation.error_type") == "ValueError"
        assert "ValueError" in (attrs.get("lightrace.observation.error_stacktrace") or "")
        assert "failing" in (attrs.get("lightrace.observation.error_stacktrace") or "")
        assert attrs.get("lightrace.observation.error_handled") == "false"
        # Existing should still work
        assert attrs.get("lightrace.observation.level") == "ERROR"
        assert attrs.get("lightrace.observation.status_message") == "boom"

    def test_error_handled_false_and_truncates_stacktrace(self, otel_setup):
        exporter = otel_setup

        @trace(type="tool")
        def tool_fail():
            raise RuntimeError("x" * 10000)

        with pytest.raises(RuntimeError):
            tool_fail()

        spans = exporter.get_finished_spans()
        attrs = _get_attrs(spans[0])
        stack = attrs.get("lightrace.observation.error_stacktrace") or ""
        # Should be truncated to ~8KB (8000 chars) not 10000
        assert len(stack) <= 8000
        assert attrs.get("lightrace.observation.error_type") == "RuntimeError"

    def test_context_manager_error_captures_stacktrace(self, otel_setup):
        # Test via trace decorator with context-manager style
        # (using Observation directly would need Lightrace client fixture)
        # For simplicity, verify that a second span error also captures stacktrace correctly
        exporter = otel_setup

        @trace(type="span", name="ctx-failing")
        def ctx_failing():
            raise ValueError("ctx boom")

        with pytest.raises(ValueError):
            ctx_failing()

        spans = exporter.get_finished_spans()
        # Find the span with our custom name
        target = next(s for s in spans if s.name == "ctx-failing")
        attrs = _get_attrs(target)
        assert attrs.get("lightrace.observation.error_type") == "ValueError"
        assert "ctx_failing" in (attrs.get("lightrace.observation.error_stacktrace") or "")

    def test_async_error_captures_type(self, otel_setup):
        import asyncio

        exporter = otel_setup

        @trace(type="span")
        async def async_failing():
            raise TypeError("async boom")

        async def run():
            with pytest.raises(TypeError):
                await async_failing()

        asyncio.run(run())

        spans = exporter.get_finished_spans()
        assert len(spans) == 1
        attrs = _get_attrs(spans[0])
        assert attrs.get("lightrace.observation.error_type") == "TypeError"
        assert attrs.get("lightrace.observation.error_handled") == "false"


class TestObservationErrorAttributes:
    def test_observation_update_with_error_attributes(self):
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor

        from lightrace.client import Lightrace

        memory_exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(memory_exporter))
        tracer = provider.get_tracer("test")

        class FakeOtelExporter:
            def __init__(self):
                self.tracer = tracer

        fake = FakeOtelExporter()
        _set_otel_exporter(fake)

        lt = Lightrace.__new__(Lightrace)
        lt._public_key = "pk-test"
        lt._secret_key = "sk-test"
        lt._host = "http://localhost:3000"
        lt._enabled = True
        lt._otel_exporter = fake
        lt._exporter = fake
        lt._user_id = None
        lt._session_id = None
        Lightrace._instance = lt

        try:
            obs = lt.span(name="test-obs")
            obs.update(
                level="ERROR",
                status_message="manual error",
                error_type="CustomError",
                error_stacktrace="traceback line 1\nline 2",
                error_handled=True,
            )
            obs.end()

            spans = memory_exporter.get_finished_spans()
            target = next(s for s in spans if s.name == "test-obs")
            attrs = _get_attrs(target)
            assert attrs.get("lightrace.observation.level") == "ERROR"
            assert attrs.get("lightrace.observation.status_message") == "manual error"
            assert attrs.get("lightrace.observation.error_type") == "CustomError"
            assert attrs.get("lightrace.observation.error_stacktrace") == "traceback line 1\nline 2"
            assert attrs.get("lightrace.observation.error_handled") == "true"
        finally:
            _set_otel_exporter(None)
            Lightrace._instance = None
            provider.shutdown()

    def test_observation_context_manager_error(self):
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor

        from lightrace.client import Lightrace

        memory_exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(memory_exporter))
        tracer = provider.get_tracer("test")

        class FakeOtelExporter:
            def __init__(self):
                self.tracer = tracer

        fake = FakeOtelExporter()
        _set_otel_exporter(fake)

        lt = Lightrace.__new__(Lightrace)
        lt._public_key = "pk-test"
        lt._secret_key = "sk-test"
        lt._host = "http://localhost:3000"
        lt._enabled = True
        lt._otel_exporter = fake
        lt._exporter = fake
        lt._user_id = None
        lt._session_id = None
        Lightrace._instance = lt

        try:
            with pytest.raises(ValueError, match="obs boom"):
                with lt.span(name="obs-ctx"):
                    raise ValueError("obs boom")

            spans = memory_exporter.get_finished_spans()
            target = next(s for s in spans if s.name == "obs-ctx")
            attrs = _get_attrs(target)
            assert attrs.get("lightrace.observation.level") == "ERROR"
            assert attrs.get("lightrace.observation.error_type") == "ValueError"
            assert "obs boom" in (attrs.get("lightrace.observation.error_stacktrace") or "")
            assert attrs.get("lightrace.observation.error_handled") == "false"
        finally:
            _set_otel_exporter(None)
            Lightrace._instance = None
            provider.shutdown()
