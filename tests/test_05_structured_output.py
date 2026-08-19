from typing import Any

import pytest
from langchain.agents.structured_output import ToolStrategy
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import ValidationError

import lessons.structured_output as lesson
from lessons.structured_output import (
    RemoteMonitoringEvent,
    create_structured_agent,
    create_structured_model,
)


VALID_EVENT = {
    "device_id": "DEV-ICM-1024",
    "event_type": "VT",
    "risk_level": "high",
    "requires_review": True,
    "summary": "室速高风险事件等待审核",
}


class RecordingChatModel:
    """只记录with_structured_output参数，不发送任何网络请求。"""

    def __init__(self) -> None:
        self.schema: type | None = None
        self.options: dict[str, Any] = {}

    def with_structured_output(self, schema: type, **kwargs: Any) -> Runnable:
        self.schema = schema
        self.options = kwargs
        return RunnableLambda(lambda _: schema.model_validate(VALID_EVENT))


def test_pydantic_schema_accepts_valid_event() -> None:
    event = RemoteMonitoringEvent.model_validate(VALID_EVENT)

    assert event.device_id == "DEV-ICM-1024"
    assert event.event_type == "VT"
    assert event.risk_level == "high"
    assert event.requires_review is True


def test_pydantic_schema_rejects_invalid_enum() -> None:
    invalid_event = {**VALID_EVENT, "risk_level": "urgent"}

    with pytest.raises(ValidationError):
        RemoteMonitoringEvent.model_validate(invalid_event)


def test_pydantic_strict_mode_rejects_string_boolean() -> None:
    invalid_event = {**VALID_EVENT, "requires_review": "true"}

    with pytest.raises(ValidationError):
        RemoteMonitoringEvent.model_validate(invalid_event)


def test_pydantic_schema_rejects_extra_field() -> None:
    invalid_event = {**VALID_EVENT, "diagnosis": "不应由提取模型生成"}

    with pytest.raises(ValidationError):
        RemoteMonitoringEvent.model_validate(invalid_event)


def test_create_structured_model_wraps_model_with_expected_strategy() -> None:
    model = RecordingChatModel()

    structured_model = create_structured_model(model)  # type: ignore[arg-type]
    result = structured_model.invoke("测试输入")

    assert model.schema is RemoteMonitoringEvent
    assert model.options == {
        "method": "function_calling",
        "include_raw": False,
    }
    assert isinstance(result, RemoteMonitoringEvent)


def test_create_structured_model_can_request_raw_response() -> None:
    model = RecordingChatModel()

    create_structured_model(model, include_raw=True)  # type: ignore[arg-type]

    assert model.options["include_raw"] is True


def test_structured_agent_uses_explicit_tool_strategy(monkeypatch) -> None:
    captured: dict[str, Any] = {}
    fake_agent = object()

    def fake_create_agent(**kwargs: Any) -> object:
        captured.update(kwargs)
        return fake_agent

    monkeypatch.setattr(lesson, "create_agent", fake_create_agent)
    result = create_structured_agent(model=object())  # type: ignore[arg-type]

    assert result is fake_agent
    assert captured["tools"] == []
    strategy = captured["response_format"]
    assert isinstance(strategy, ToolStrategy)
    assert strategy.schema is RemoteMonitoringEvent
