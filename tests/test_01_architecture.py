from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from lessons.architecture import create_demo_model, create_messages, run_demo


def test_demo_model_implements_langchain_interfaces() -> None:
    model = create_demo_model()

    assert isinstance(model, BaseChatModel)


def test_messages_keep_their_roles() -> None:
    messages = create_messages()

    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)


def test_invoke_returns_an_ai_message() -> None:
    response = run_demo()

    assert isinstance(response, AIMessage)
    assert response.text.startswith("ICD远程监测系统")
