from langchain.messages import AIMessage, HumanMessage, SystemMessage

from lessons.model_and_messages import create_kimi_model, create_messages


def test_messages_preserve_roles_and_order() -> None:
    messages = create_messages()

    assert len(messages) == 2
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)


def test_ai_message_keeps_text_and_metadata_separately() -> None:
    response = AIMessage(
        content="示例回答",
        usage_metadata={
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
        },
        response_metadata={"finish_reason": "stop", "model_name": "test-model"},
    )

    assert response.text == "示例回答"
    assert response.usage_metadata["total_tokens"] == 15
    assert response.response_metadata["finish_reason"] == "stop"
    assert response.tool_calls == []


def test_kimi_model_applies_vendor_thinking_parameters(monkeypatch) -> None:
    monkeypatch.setenv("MOONSHOT_API_KEY", "test-key-not-used-for-network")

    thinking_model = create_kimi_model(thinking="enabled")
    non_thinking_model = create_kimi_model(thinking="disabled")

    assert thinking_model.temperature == 1
    assert thinking_model.extra_body == {"thinking": {"type": "enabled"}}
    assert non_thinking_model.temperature == 0.6
    assert non_thinking_model.extra_body == {"thinking": {"type": "disabled"}}
