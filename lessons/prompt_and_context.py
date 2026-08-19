"""第 04 课：ChatPromptTemplate与Runtime Context。

运行方式：

    python -m lessons.prompt_and_context --mode template
    python -m lessons.prompt_and_context --mode context
"""

import argparse
from typing import Literal, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain.messages import AIMessage
from langchain_core.messages import BaseMessage
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnableConfig

from lessons.model_and_messages import create_kimi_model


class AgentRuntimeContext(TypedDict):
    """一次Agent运行期间保持不变的静态上下文。"""

    user_role: Literal["doctor", "operator"]
    tenant_id: str
    language: Literal["zh-CN", "en-US"]


def create_prompt_template() -> ChatPromptTemplate:
    """创建一个带必填变量和可选历史消息的Chat Prompt模板。"""

    return ChatPromptTemplate.from_messages(
        [
            # 花括号变量会在invoke时被真实值替换，并进入模型上下文。
            (
                "system",
                "你正在向{audience}解释AI应用。使用{answer_style}风格回答。",
            ),

            # MessagesPlaceholder只负责把已有消息插进来，不会自动保存历史。
            MessagesPlaceholder(variable_name="history", optional=True),

            # question同样是Prompt变量，会成为HumanMessage内容。
            ("human", "{question}"),
        ]
    )


def build_prompt_chain(
    model: BaseChatModel | None = None,
) -> Runnable[dict, AIMessage]:
    """组合PromptTemplate与ChatModel。"""

    return create_prompt_template() | (model or create_kimi_model())


def create_run_config(run_name: str) -> RunnableConfig:
    """创建追踪配置；这些值默认不会进入Prompt。"""

    return {
        "run_name": run_name,
        "tags": ["lesson-04", "prompt-context"],
        "metadata": {"lesson": 4, "environment": "study"},
    }


def demo_prompt_template() -> AIMessage:
    """先观察PromptValue，再调用真实Kimi。"""

    inputs = {
        "audience": "有Java经验的开发者",
        "answer_style": "简洁且包含一个准确类比",
        "history": [
            ("human", "我已经理解Runnable。"),
            ("ai", "好的，接下来学习Prompt。"),
        ],
        "question": "ChatPromptTemplate的主要作用是什么？只用两点回答。",
    }

    prompt = create_prompt_template()

    # PromptTemplate本身是Runnable。invoke只完成模板渲染，不调用模型。
    prompt_value = prompt.invoke(inputs)

    print("=== 1. 模板渲染后的Message ===")
    for message in prompt_value.to_messages():
        print(f"{type(message).__name__}: {message.text}")

    print("\n=== 2. 调用Kimi ===")
    chain = build_prompt_chain()
    response = chain.invoke(
        inputs,
        config=create_run_config("lesson04-template"),
    )
    print(response.text)
    return response


def build_role_system_prompt(context: AgentRuntimeContext) -> str:
    """根据代码可见的Runtime Context生成模型可见的System Prompt。"""

    language_rule = (
        "使用中文回答。" if context["language"] == "zh-CN" else "Answer in English."
    )

    if context["user_role"] == "doctor":
        role_rule = "面向医生回答，允许使用必要的临床和设备术语。"
    else:
        role_rule = "面向运营人员回答，避免给出诊断结论，侧重流程和设备状态。"

    # tenant_id故意不拼进Prompt：它可供程序做数据隔离，但模型不需要知道。
    return f"你是心电设备远程系统助手。{role_rule}{language_rule}回答不超过两句话。"


@dynamic_prompt
def runtime_aware_system_prompt(request: ModelRequest) -> str:
    """在每次模型调用前，从Runtime读取本次调用的静态上下文。"""

    context: AgentRuntimeContext = request.runtime.context
    return build_role_system_prompt(context)


def build_context_agent(model: BaseChatModel | None = None):
    """创建一个无Tool的Agent，只用于观察动态System Prompt。"""

    return create_agent(
        model=model or create_kimi_model(),
        tools=[],
        middleware=[runtime_aware_system_prompt],
        context_schema=AgentRuntimeContext,
    )


def demo_runtime_context() -> AIMessage:
    """传入Runtime Context，并由Middleware选择性生成System Prompt。"""

    context: AgentRuntimeContext = {
        "user_role": "doctor",
        "tenant_id": "tenant-demo-001",
        "language": "zh-CN",
    }

    print("=== 1. 程序可见的Runtime Context ===")
    print(context)

    print("\n=== 2. 代码选择后真正进入模型的System Prompt ===")
    print(build_role_system_prompt(context))
    print("注意：tenant_id没有进入Prompt。")

    agent = build_context_agent()
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "远程监测系统收到新的心电事件后，一般如何处理？",
                }
            ]
        },
        context=context,
        config=create_run_config("lesson04-runtime-context"),
    )

    # create_agent返回的是Agent状态，最后一条消息才是模型的最终回答。
    response = result["messages"][-1]
    if not isinstance(response, AIMessage):
        raise TypeError(f"预期AIMessage，实际得到{type(response).__name__}")

    print("\n=== 3. Agent最终回答 ===")
    print(response.text)
    return response


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prompt与Runtime Context演示")
    parser.add_argument(
        "--mode",
        choices=["template", "context"],
        default="template",
        help="一次运行一种模式，避免连续调用触发API限流",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "template":
        demo_prompt_template()
    else:
        demo_runtime_context()
