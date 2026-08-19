"""第 02 课：使用 LangChain 调用真实 Kimi 模型，并观察 Message 对象。

本课只使用同步 invoke。ainvoke、batch 和 stream 留到下一课 Runnable，
避免同时学习模型、消息、异步和流式处理。
"""

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI


# 无论从项目根目录还是 PyCharm 中运行，都明确加载本项目根目录下的 .env。
# 这里只把密钥读入当前进程，不会输出密钥。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def create_kimi_model(
    *,
    thinking: Literal["enabled", "disabled"] = "enabled",
) -> ChatOpenAI:
    """通过OpenAI兼容协议创建Kimi的LangChain ChatModel适配器。

    Args:
        thinking: 是否启用Kimi K2.6的Thinking能力。普通问答默认开启；
            强制Tool Calling时需要关闭，具体原因见第05课。
    """

    api_key = os.getenv("MOONSHOT_API_KEY")
    if not api_key:
        raise RuntimeError("未找到MOONSHOT_API_KEY，请检查项目根目录下的.env文件")

    # ChatOpenAI不代表底层一定是OpenAI模型。
    # 这里复用的是OpenAI兼容协议，真正的服务地址和模型都来自Moonshot。
    return ChatOpenAI(
        model="kimi-k2.6",
        base_url="https://api.moonshot.cn/v1",
        api_key=api_key,
        # K2.6思考模式固定为1，非思考模式固定为0.6。
        # 统一的ChatOpenAI接口并不代表不同厂商的参数限制完全一致。
        temperature=1 if thinking == "enabled" else 0.6,
        # Kimi可能先消耗reasoning tokens；上限过小会导致最终正文被截断。
        max_tokens=600,
        timeout=30,
        max_retries=2,
        # thinking是Moonshot扩展参数，不属于标准OpenAI参数，
        # 因此通过extra_body放进最终HTTP请求体。
        extra_body={"thinking": {"type": thinking}},
    )


def create_messages() -> list[BaseMessage]:
    """构造本次请求的角色消息。"""

    return [
        # SystemMessage不会直接显示给最终用户，主要用于规定模型行为。
        SystemMessage(
            content=(
                "你是一名AI应用开发老师。回答准确、简洁，不扩展用户没有问的内容。"
            )
        ),

        # HumanMessage代表本轮用户输入。
        HumanMessage(
            content="请用两点说明：为什么聊天模型要区分System消息和Human消息？"
        ),
    ]


def print_input_messages(messages: list[BaseMessage]) -> None:
    """观察发送给模型的标准Message，而不是厂商原始JSON。"""

    print("=== 1. 输入消息 ===")
    for index, message in enumerate(messages, start=1):
        print(f"[{index}] {type(message).__name__}")
        print(message.text)


def print_ai_message(response: AIMessage) -> None:
    """只打印本课需要理解的AIMessage字段。"""

    print("\n=== 2. AIMessage正文 ===")
    print(f"对象类型: {type(response).__name__}")
    print(response.text)

    print("\n=== 3. AIMessage结构化字段 ===")
    print(f"message id: {response.id}")
    print(f"tool_calls: {response.tool_calls}")
    print(f"usage_metadata: {response.usage_metadata}")

    # response_metadata保存模型厂商返回、但不属于通用正文的附加信息。
    # 不打印整个字典，避免一开始被大量厂商字段干扰。
    print(f"finish_reason: {response.response_metadata.get('finish_reason')}")
    print(f"model_name: {response.response_metadata.get('model_name')}")


def run_demo() -> AIMessage:
    """执行一次真实Kimi请求：Message列表 -> ChatModel -> AIMessage。"""

    model = create_kimi_model()
    messages = create_messages()

    print_input_messages(messages)

    # LangChain在内部完成两次转换：
    # 1. 把Message对象转换成OpenAI兼容的messages JSON；
    # 2. 把Moonshot响应转换成统一的AIMessage。
    response = model.invoke(messages)

    print_ai_message(response)
    return response


if __name__ == "__main__":
    run_demo()
