import asyncio

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import Runnable

from lessons.runnable_invocation import (
    build_chain,
    create_config,
    demo_ainvoke,
    demo_batch,
    demo_invoke,
    demo_stream,
    question_to_messages,
)


def test_question_to_messages_builds_two_roles() -> None:
    messages = question_to_messages("测试问题")

    assert len(messages) == 2
    assert messages[0].type == "system"
    assert messages[1].type == "human"


def test_chain_is_runnable_and_supports_invoke() -> None:
    chain = build_chain(FakeListChatModel(responses=["invoke完成"]))

    assert isinstance(chain, Runnable)
    assert demo_invoke(chain).text == "invoke完成"


def test_chain_supports_ainvoke() -> None:
    chain = build_chain(FakeListChatModel(responses=["ainvoke完成"]))

    response = asyncio.run(demo_ainvoke(chain))
    assert response.text == "ainvoke完成"


def test_chain_supports_batch() -> None:
    chain = build_chain(FakeListChatModel(responses=["batch-A", "batch-B"]))

    responses = demo_batch(chain)
    assert [response.text for response in responses] == ["batch-A", "batch-B"]


def test_chain_supports_stream_and_chunk_merge() -> None:
    chain = build_chain(FakeListChatModel(responses=["stream完成"]))

    response = demo_stream(chain)
    assert response.text == "stream完成"


def test_runnable_config_separates_trace_data_from_model_input() -> None:
    config = create_config("test-run", max_concurrency=2)

    assert config["run_name"] == "test-run"
    assert config["tags"] == ["lesson-03", "kimi"]
    assert config["metadata"]["lesson"] == 3
    assert config["max_concurrency"] == 2
