from typing import Any

from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
    FakeMessagesListChatModel,
)
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable

from lessons.retriever_integration import (
    DemoKeywordEmbeddings,
    create_device_retriever,
    create_rag_agent,
    create_retriever_tool,
    create_two_step_rag_chain,
    format_documents,
)


class ToolAwareFakeModel(FakeMessagesListChatModel):
    """支持bind_tools的脚本化ChatModel。"""

    def bind_tools(self, tools, *, tool_choice=None, **kwargs: Any):
        return self


def test_demo_embeddings_return_stable_same_length_vectors() -> None:
    embeddings = DemoKeywordEmbeddings()

    document_vector = embeddings.embed_documents(["设备离线并检查网络"])[0]
    query_vector = embeddings.embed_query("离线怎么办")

    assert len(document_vector) == len(embeddings.vocabulary)
    assert len(query_vector) == len(document_vector)
    assert query_vector[0] == 1.0


def test_vector_store_retriever_is_runnable_and_returns_documents() -> None:
    retriever = create_device_retriever(k=1)

    documents = retriever.invoke("设备离线后首先检查什么？")

    assert isinstance(retriever, BaseRetriever)
    assert isinstance(retriever, Runnable)
    assert len(documents) == 1
    assert isinstance(documents[0], Document)
    assert documents[0].metadata["section"] == "设备离线排查"


def test_format_documents_selects_source_section_and_content() -> None:
    documents = create_device_retriever(k=1).invoke("VT事件怎么处理？")

    context = format_documents(documents)

    assert "event-review-manual.md" in context
    assert "VT事件处理" in context
    assert "医生审核队列" in context
    assert "tenant" not in context


def test_two_step_rag_chain_returns_ai_message() -> None:
    model = FakeListChatModel(responses=["先检查网络、蓝牙信号和设备电量。"])
    chain = create_two_step_rag_chain(
        model=model,
        retriever=create_device_retriever(k=1),
    )

    response = chain.invoke({"question": "设备离线后检查什么？"})

    assert isinstance(response, AIMessage)
    assert "网络" in response.text


def test_retriever_tool_returns_formatted_knowledge() -> None:
    retriever_tool = create_retriever_tool(create_device_retriever(k=1))

    result = retriever_tool.invoke({"query": "上传失败如何处理？"})

    assert retriever_tool.name == "search_device_knowledge"
    assert isinstance(result, str)
    assert "自动重传三次" in result


def test_agentic_rag_executes_retriever_as_tool() -> None:
    model = ToolAwareFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_device_knowledge",
                        "args": {"query": "设备离线排查"},
                        "id": "call-retriever",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="先检查网络、蓝牙信号和设备电量。"),
        ]
    )
    agent = create_rag_agent(
        model=model,
        retriever=create_device_retriever(k=1),
    )

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "设备离线后检查什么？"}]}
    )

    assert [type(message) for message in result["messages"]] == [
        HumanMessage,
        AIMessage,
        ToolMessage,
        AIMessage,
    ]
    assert result["messages"][2].tool_call_id == "call-retriever"
    assert "设备离线排查" in result["messages"][2].content
    assert result["messages"][-1].text == "先检查网络、蓝牙信号和设备电量。"
