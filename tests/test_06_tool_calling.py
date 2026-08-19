from typing import Any

import pytest
from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from lessons.tool_calling import (
    DEVICE_TOOLS,
    bind_device_tools,
    execute_requested_tools,
    get_device_status,
    run_one_round_tool_loop,
)


def create_device_status_tool_call(call_id: str = "call-test-001") -> dict[str, Any]:
    return {
        "name": "get_device_status",
        "args": {"device_id": "DEV-ICM-1024"},
        "id": call_id,
        "type": "tool_call",
    }


def test_tool_decorator_generates_name_description_and_schema() -> None:
    assert get_device_status.name == "get_device_status"
    assert "心电设备" in get_device_status.description
    assert get_device_status.args_schema is not None

    schema = get_device_status.args_schema.model_json_schema()
    assert schema["properties"]["device_id"]["type"] == "string"
    assert "完整设备编号" in schema["properties"]["device_id"]["description"]
    assert schema["required"] == ["device_id"]


def test_direct_tool_invoke_returns_business_value() -> None:
    result = get_device_status.invoke({"device_id": "DEV-ICM-1024"})

    assert isinstance(result, dict)
    assert result["found"] is True
    assert result["online"] is True
    assert result["battery_percent"] == 82


def test_invoking_complete_tool_call_returns_correlated_tool_message() -> None:
    result = get_device_status.invoke(create_device_status_tool_call("call-123"))

    assert isinstance(result, ToolMessage)
    assert result.name == "get_device_status"
    assert result.tool_call_id == "call-123"
    assert '"online": true' in result.content


def test_execute_requested_tools_dispatches_from_allowlist() -> None:
    ai_message = AIMessage(
        content="",
        tool_calls=[create_device_status_tool_call("call-allowed")],
    )

    results = execute_requested_tools(ai_message)

    assert len(results) == 1
    assert results[0].tool_call_id == "call-allowed"


def test_execute_requested_tools_rejects_unknown_tool() -> None:
    ai_message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "delete_all_data",
                "args": {},
                "id": "call-unknown",
                "type": "tool_call",
            }
        ],
    )

    with pytest.raises(ValueError, match="未注册"):
        execute_requested_tools(ai_message)


def test_explicit_empty_registry_does_not_fall_back_to_default_tools() -> None:
    ai_message = AIMessage(
        content="",
        tool_calls=[create_device_status_tool_call("call-not-allowed")],
    )

    with pytest.raises(ValueError, match="未注册"):
        execute_requested_tools(ai_message, registry={})


class RecordingChatModel:
    def __init__(self) -> None:
        self.tools = None
        self.options: dict[str, Any] = {}

    def bind_tools(self, tools, **kwargs):
        self.tools = tools
        self.options = kwargs
        return RunnableLambda(lambda _: AIMessage(content="stub"))


def test_bind_device_tools_uses_auto_choice_without_invoking_model() -> None:
    model = RecordingChatModel()

    bound_model = bind_device_tools(model)  # type: ignore[arg-type]

    assert model.tools == DEVICE_TOOLS
    assert model.options == {"tool_choice": "auto"}
    assert isinstance(bound_model, RunnableLambda)


def test_manual_loop_preserves_required_message_order() -> None:
    responses = iter(
        [
            AIMessage(
                content="准备查询",
                tool_calls=[create_device_status_tool_call("call-loop")],
            ),
            AIMessage(content="设备当前在线，剩余电量82%。"),
        ]
    )
    fake_model = RunnableLambda(lambda _: next(responses))

    messages, final_response = run_one_round_tool_loop(fake_model)

    assert [type(message) for message in messages] == [
        SystemMessage,
        HumanMessage,
        AIMessage,
        ToolMessage,
        AIMessage,
    ]
    assert messages[3].tool_call_id == "call-loop"  # type: ignore[union-attr]
    assert final_response.text == "设备当前在线，剩余电量82%。"
