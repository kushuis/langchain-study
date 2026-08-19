from langchain.messages import AIMessage
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import Runnable

from lessons.prompt_and_context import (
    AgentRuntimeContext,
    build_context_agent,
    build_prompt_chain,
    build_role_system_prompt,
    create_prompt_template,
)


def test_prompt_template_is_runnable_and_renders_messages() -> None:
    prompt = create_prompt_template()
    prompt_value = prompt.invoke(
        {
            "audience": "Java开发者",
            "answer_style": "简洁",
            "question": "什么是Prompt？",
        }
    )

    assert isinstance(prompt, Runnable)
    messages = prompt_value.to_messages()
    assert len(messages) == 2
    assert "Java开发者" in messages[0].text
    assert messages[1].text == "什么是Prompt？"


def test_messages_placeholder_inserts_existing_history() -> None:
    prompt_value = create_prompt_template().invoke(
        {
            "audience": "开发者",
            "answer_style": "简洁",
            "history": [("human", "历史问题"), ("ai", "历史回答")],
            "question": "当前问题",
        }
    )

    messages = prompt_value.to_messages()
    assert [message.text for message in messages] == [
        "你正在向开发者解释AI应用。使用简洁风格回答。",
        "历史问题",
        "历史回答",
        "当前问题",
    ]


def test_prompt_chain_returns_ai_message() -> None:
    chain = build_prompt_chain(FakeListChatModel(responses=["模板回答"]))
    response = chain.invoke(
        {
            "audience": "开发者",
            "answer_style": "简洁",
            "question": "测试问题",
        }
    )

    assert isinstance(response, AIMessage)
    assert response.text == "模板回答"


def test_runtime_context_selects_role_prompt_without_tenant_leak() -> None:
    context: AgentRuntimeContext = {
        "user_role": "doctor",
        "tenant_id": "sensitive-tenant-id",
        "language": "zh-CN",
    }

    system_prompt = build_role_system_prompt(context)
    assert "医生" in system_prompt
    assert "使用中文" in system_prompt
    assert context["tenant_id"] not in system_prompt


def test_context_agent_uses_dynamic_prompt_with_fake_model() -> None:
    agent = build_context_agent(FakeListChatModel(responses=["上下文回答"]))
    context: AgentRuntimeContext = {
        "user_role": "operator",
        "tenant_id": "tenant-test",
        "language": "zh-CN",
    }

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "测试"}]},
        context=context,
    )

    assert result["messages"][-1].text == "上下文回答"
