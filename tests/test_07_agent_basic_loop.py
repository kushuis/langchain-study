from typing import Any

import pytest
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.runnables import Runnable
from langgraph.errors import GraphRecursionError

from lessons.agent_basic_loop import create_agent_input, create_device_agent


class ToolAwareFakeModel(FakeMessagesListChatModel):
    """支持bind_tools的脚本化ChatModel，不发送网络请求。"""

    bound_tool_names: list[str] = []

    def bind_tools(self, tools, *, tool_choice=None, **kwargs: Any):
        self.bound_tool_names = [current_tool.name for current_tool in tools]
        return self


def create_tool_calling_fake_model() -> ToolAwareFakeModel:
    return ToolAwareFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_device_status",
                        "args": {"device_id": "DEV-ICM-1024"},
                        "id": "call-agent-test",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="设备当前在线，剩余电量82%。"),
        ]
    )


def test_create_agent_returns_runnable_compiled_graph() -> None:
    agent = create_device_agent(create_tool_calling_fake_model())

    assert isinstance(agent, Runnable)
    assert type(agent).__name__ == "CompiledStateGraph"

    graph = agent.get_graph()
    assert set(graph.nodes) == {"__start__", "model", "tools", "__end__"}


def test_agent_automatically_executes_tool_and_returns_full_state() -> None:
    model = create_tool_calling_fake_model()
    agent = create_device_agent(model)

    result = agent.invoke(create_agent_input("查询设备状态"))
    messages = result["messages"]

    assert model.bound_tool_names == [
        "get_device_status",
        "get_recent_event_count",
    ]
    assert [type(message) for message in messages] == [
        HumanMessage,
        AIMessage,
        ToolMessage,
        AIMessage,
    ]
    assert messages[2].tool_call_id == "call-agent-test"
    assert '"online": true' in messages[2].content
    assert messages[-1].text == "设备当前在线，剩余电量82%。"


def test_agent_ends_after_model_response_without_tool_calls() -> None:
    model = ToolAwareFakeModel(
        responses=[AIMessage(content="离线不一定代表患者发生异常。")]
    )
    agent = create_device_agent(model)

    result = agent.invoke(create_agent_input("设备离线代表什么？"))

    assert [type(message) for message in result["messages"]] == [
        HumanMessage,
        AIMessage,
    ]
    assert result["messages"][-1].tool_calls == []


def test_recursion_limit_stops_agent_that_never_finishes() -> None:
    endlessly_calling_model = ToolAwareFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_device_status",
                        "args": {"device_id": "DEV-ICM-1024"},
                        "id": "call-endless",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    )
    agent = create_device_agent(endlessly_calling_model)

    with pytest.raises(GraphRecursionError):
        agent.invoke(
            create_agent_input("一直查询"),
            # 两个图步骤只够执行model和tools，仍未到END，因此稳定触发上限。
            config={"recursion_limit": 2},
        )
