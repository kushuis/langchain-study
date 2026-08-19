from typing import Any

from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.runnables import Runnable
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from lessons.state_memory_runtime import (
    UserRuntimeContext,
    create_long_term_memory_agent,
    create_short_term_memory_agent,
    create_thread_config,
    get_user_preference,
    preference_namespace,
    put_user_preference,
    read_user_preference,
    save_user_preference,
)


class ToolAwareFakeModel(FakeMessagesListChatModel):
    """让脚本化Fake Model支持Agent绑定Tool。"""

    def bind_tools(self, tools, *, tool_choice=None, **kwargs: Any):
        return self


def test_same_thread_restores_and_appends_message_state() -> None:
    model = FakeMessagesListChatModel(
        responses=[
            AIMessage(content="已记住"),
            AIMessage(content="DEV-ICM-1024"),
        ]
    )
    agent = create_short_term_memory_agent(model=model, checkpointer=InMemorySaver())
    config = create_thread_config("same-thread")

    agent.invoke(
        {"messages": [{"role": "user", "content": "设备编号是DEV-ICM-1024"}]},
        config=config,
    )
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "设备编号是什么？"}]},
        config=config,
    )

    assert isinstance(agent, Runnable)
    assert [type(message) for message in result["messages"]] == [
        HumanMessage,
        AIMessage,
        HumanMessage,
        AIMessage,
    ]
    assert agent.get_state(config).values["messages"][-1].text == "DEV-ICM-1024"


def test_different_thread_ids_have_isolated_short_term_state() -> None:
    model = FakeMessagesListChatModel(
        responses=[AIMessage(content="线程A"), AIMessage(content="线程B")]
    )
    agent = create_short_term_memory_agent(model=model, checkpointer=InMemorySaver())

    agent.invoke(
        {"messages": [{"role": "user", "content": "A消息"}]},
        config=create_thread_config("thread-a"),
    )
    result_b = agent.invoke(
        {"messages": [{"role": "user", "content": "B消息"}]},
        config=create_thread_config("thread-b"),
    )

    assert len(result_b["messages"]) == 2
    assert result_b["messages"][0].text == "B消息"


def test_store_uses_namespace_to_isolate_users() -> None:
    store = InMemoryStore()

    put_user_preference(store, "doctor-007", "answer_style", "简洁")

    assert preference_namespace("doctor-007") == (
        "users",
        "doctor-007",
        "preferences",
    )
    assert read_user_preference(store, "doctor-007", "answer_style") == "简洁"
    assert read_user_preference(store, "doctor-008", "answer_style") is None


def test_runtime_parameter_is_hidden_from_model_tool_schema() -> None:
    # args_schema是Tool内部完整校验模型；tool_call_schema才是发送给LLM的定义，
    # 框架注入的runtime会在这里被过滤掉。
    save_properties = save_user_preference.tool_call_schema.model_json_schema()[
        "properties"
    ]
    get_properties = get_user_preference.tool_call_schema.model_json_schema()[
        "properties"
    ]

    assert set(save_properties) == {"preference_name", "preference_value"}
    assert set(get_properties) == {"preference_name"}
    assert "runtime" not in save_properties


def test_store_shares_long_term_memory_across_threads() -> None:
    model = ToolAwareFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "save_user_preference",
                        "args": {
                            "preference_name": "answer_style",
                            "preference_value": "简洁",
                        },
                        "id": "call-save",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="已长期记住。"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_user_preference",
                        "args": {"preference_name": "answer_style"},
                        "id": "call-get",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="你的回答风格偏好是简洁。"),
        ]
    )
    store = InMemoryStore()
    agent = create_long_term_memory_agent(
        model=model,
        checkpointer=InMemorySaver(),
        store=store,
    )
    context = UserRuntimeContext(user_id="doctor-007")

    save_result = agent.invoke(
        {"messages": [{"role": "user", "content": "记住我的偏好"}]},
        config=create_thread_config("thread-a"),
        context=context,
    )
    read_result = agent.invoke(
        {"messages": [{"role": "user", "content": "查询我的偏好"}]},
        config=create_thread_config("thread-b"),
        context=context,
    )

    assert isinstance(save_result["messages"][2], ToolMessage)
    assert save_result["messages"][2].tool_call_id == "call-save"
    assert len(read_result["messages"]) == 4  # 没有混入thread-a的短期消息
    assert isinstance(read_result["messages"][2], ToolMessage)
    assert read_result["messages"][2].content == "answer_style=简洁"
    assert read_user_preference(store, "doctor-007", "answer_style") == "简洁"
