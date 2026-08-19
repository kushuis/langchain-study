from typing import Any

from langchain.messages import AIMessage, ToolMessage
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import BaseMessage

from lessons.streaming_middleware_tracing import (
    LessonTracingCallback,
    create_observable_agent,
    create_trace_config,
    device_query_input,
)


class ToolAwareFakeModel(FakeMessagesListChatModel):
    """支持Agent bind_tools的脚本化模型。"""

    def bind_tools(self, tools, *, tool_choice=None, **kwargs: Any):
        return self


def create_fake_tool_agent(*, middleware_sink=None):
    model = ToolAwareFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "inspect_device_status",
                        "args": {"device_id": "ICM-1001"},
                        "id": "call-device",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="设备在线，电量82%。"),
        ]
    )
    return create_observable_agent(model=model, middleware_sink=middleware_sink)


def test_v2_updates_stream_has_stable_envelope_and_agent_steps() -> None:
    agent = create_fake_tool_agent()

    parts = list(
        agent.stream(
            device_query_input(),
            stream_mode="updates",
            version="v2",
        )
    )

    assert all(set(part) == {"type", "ns", "data"} for part in parts)
    assert [part["type"] for part in parts] == ["updates", "updates", "updates"]
    assert [next(iter(part["data"])) for part in parts] == [
        "model",
        "tools",
        "model",
    ]
    assert isinstance(parts[1]["data"]["tools"]["messages"][0], ToolMessage)


def test_messages_stream_contains_message_and_node_metadata() -> None:
    agent = create_fake_tool_agent()

    parts = list(
        agent.stream(
            device_query_input(),
            stream_mode="messages",
            version="v2",
        )
    )
    messages_and_metadata = [part["data"] for part in parts]

    assert all(part["type"] == "messages" for part in parts)
    assert all(isinstance(item[0], BaseMessage) for item in messages_and_metadata)
    assert {item[1]["langgraph_node"] for item in messages_and_metadata} == {
        "model",
        "tools",
    }


def test_custom_stream_contains_tool_business_progress() -> None:
    agent = create_fake_tool_agent()

    parts = list(
        agent.stream(
            device_query_input(),
            stream_mode="custom",
            version="v2",
        )
    )

    assert [part["data"]["progress"] for part in parts] == [20, 100]
    assert all(part["data"]["device_id"] == "ICM-1001" for part in parts)
    assert all(part["type"] == "custom" for part in parts)


def test_middleware_lifecycle_wraps_each_model_call() -> None:
    lifecycle_events: list[str] = []
    agent = create_fake_tool_agent(middleware_sink=lifecycle_events.append)

    agent.invoke(device_query_input())

    assert lifecycle_events == [
        "middleware:before_agent",
        "middleware:before_model(messages=1)",
        "middleware:wrap_model_call:before",
        "middleware:wrap_model_call:after",
        "middleware:after_model",
        "middleware:before_model(messages=3)",
        "middleware:wrap_model_call:before",
        "middleware:wrap_model_call:after",
        "middleware:after_model",
        "middleware:after_agent",
    ]


def test_callback_observes_model_and_tool_without_changing_result() -> None:
    callback_events: list[str] = []
    callback = LessonTracingCallback(callback_events.append)
    agent = create_fake_tool_agent()

    result = agent.invoke(
        device_query_input(),
        config=create_trace_config(callback),
    )

    assert sum(event.startswith("callback:model_start") for event in callback_events) == 2
    assert sum(event.startswith("callback:model_end") for event in callback_events) == 2
    assert sum(event.startswith("callback:tool_start") for event in callback_events) == 1
    assert sum(event.startswith("callback:tool_end") for event in callback_events) == 1
    assert "lesson10" in next(
        event for event in callback_events if event.startswith("callback:model_start")
    )
    assert result["messages"][-1].text == "设备在线，电量82%。"
