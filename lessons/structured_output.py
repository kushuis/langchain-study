"""第05课：Structured Output（结构化输出）。

运行方式：

    python -m lessons.structured_output --mode model
    python -m lessons.structured_output --mode raw
    python -m lessons.structured_output --mode agent

一次只运行一种模式，避免连续调用触发API限流。
"""

import argparse
from typing import Any, Literal

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableConfig
from pydantic import BaseModel, ConfigDict, Field

from lessons.model_and_messages import create_kimi_model


class RemoteMonitoringEvent(BaseModel):
    """从心电设备远程监测记录中提取出的业务字段。"""

    # strict=True禁止把字符串"true"等值自动转换成其他类型；
    # extra="forbid"拒绝Schema之外的字段。
    model_config = ConfigDict(strict=True, extra="forbid")

    # Field的description会进入JSON Schema，帮助模型理解字段语义。
    device_id: str = Field(description="上报事件的设备编号", min_length=1)
    event_type: Literal["AF", "VT", "VF", "OTHER"] = Field(
        description="事件类型：房颤AF、室速VT、室颤VF或其他OTHER"
    )
    risk_level: Literal["low", "medium", "high"] = Field(
        description="记录中明确给出的风险等级"
    )
    requires_review: bool = Field(description="记录是否明确要求医生人工审核")
    summary: str = Field(description="不超过30个汉字的一句话摘要", max_length=30)


def create_extraction_messages() -> list[SystemMessage | HumanMessage]:
    """创建结构化信息提取请求。"""

    return [
        SystemMessage(
            content=(
                "你负责从远程监测记录中提取已有信息，不进行医学诊断，"
                "不得编造原文没有提供的结论。"
            )
        ),
        HumanMessage(
            content=(
                "记录：设备DEV-ICM-1024于09:30上报室性心动过速（VT）事件，"
                "系统标记为高风险，当前等待医生审核。"
            )
        ),
    ]


def create_structured_model(
    model: BaseChatModel | None = None,
    *,
    include_raw: bool = False,
) -> Runnable:
    """给ChatModel包一层结构化输出Runnable。

    with_structured_output不会修改原model，而是返回一个新的Runnable：

        Message列表 -> 模型调用 -> 解析 -> Pydantic校验 -> 业务对象

    Kimi通过OpenAI兼容协议接入，LangChain无法仅凭ChatOpenAI类型准确判断
    Moonshot的原生JSON Schema能力，因此这里显式选择function_calling。
    """

    # LangChain的function_calling策略会强制选择一个由Schema生成的“人工工具”。
    # Kimi K2.6的Thinking模式不允许指定tool_choice，所以本课显式关闭Thinking。
    chat_model = model or create_kimi_model(thinking="disabled")

    return chat_model.with_structured_output(
        RemoteMonitoringEvent,
        method="function_calling",
        include_raw=include_raw,
    )


def create_run_config(run_name: str) -> RunnableConfig:
    """创建本课调用的追踪配置。"""

    return {
        "run_name": run_name,
        "tags": ["lesson-05", "structured-output"],
        "metadata": {"lesson": 5},
    }


def demo_model_structured_output() -> RemoteMonitoringEvent:
    """直接在ChatModel上获得经过校验的Pydantic对象。"""

    structured_model = create_structured_model()
    result = structured_model.invoke(
        create_extraction_messages(),
        config=create_run_config("lesson05-model"),
    )

    # include_raw=False时，调用方拿到的不是AIMessage，也不是JSON字符串，
    # 而是已经完成解析和校验的RemoteMonitoringEvent对象。
    if not isinstance(result, RemoteMonitoringEvent):
        raise TypeError(f"预期RemoteMonitoringEvent，实际得到{type(result).__name__}")

    print("=== 结构化对象 ===")
    print(f"类型: {type(result).__name__}")
    print(f"device_id: {result.device_id}")
    print(f"event_type: {result.event_type}")
    print(f"risk_level: {result.risk_level}")
    print(f"requires_review: {result.requires_review}")
    print(f"summary: {result.summary}")

    print("\n=== 可供接口返回或持久化的dict ===")
    print(result.model_dump())
    return result


def demo_include_raw() -> dict[str, Any]:
    """同时观察厂商原始AIMessage、解析结果和解析异常。"""

    structured_model = create_structured_model(include_raw=True)
    result = structured_model.invoke(
        create_extraction_messages(),
        config=create_run_config("lesson05-raw"),
    )

    # include_raw=True固定返回三个关键字段：raw、parsed、parsing_error。
    raw = result["raw"]
    parsed = result["parsed"]
    parsing_error = result["parsing_error"]

    if not isinstance(raw, AIMessage):
        raise TypeError(f"预期AIMessage，实际得到{type(raw).__name__}")

    print("=== 1. 模型原始AIMessage ===")
    print(f"text: {raw.text!r}")
    print(f"tool_calls: {raw.tool_calls}")

    print("\n=== 2. LangChain解析后的对象 ===")
    print(parsed)

    print("\n=== 3. 解析异常 ===")
    print(parsing_error)
    return result


def create_structured_agent(model: BaseChatModel | None = None):
    """创建最终结果必须符合指定Schema的Agent。"""

    chat_model = model or create_kimi_model(thinking="disabled")
    return create_agent(
        model=chat_model,
        tools=[],
        system_prompt="只提取记录中明确给出的信息，不进行医学诊断。",
        # Kimi没有配置LangChain的厂商能力Profile，因此显式指定ToolStrategy，
        # 不让框架自动选择ProviderStrategy。
        response_format=ToolStrategy(RemoteMonitoringEvent),
    )


def demo_agent_structured_output() -> RemoteMonitoringEvent:
    """观察Agent状态中的structured_response。"""

    agent = create_structured_agent()
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "设备DEV-ICM-1024于09:30上报室性心动过速（VT）事件，"
                        "系统标记为高风险，当前等待医生审核。"
                    ),
                }
            ]
        },
        config=create_run_config("lesson05-agent"),
    )

    # Agent.invoke返回整个State，结构化最终结果位于固定字段中。
    structured_response = result["structured_response"]
    if not isinstance(structured_response, RemoteMonitoringEvent):
        raise TypeError(
            "预期RemoteMonitoringEvent，实际得到"
            f"{type(structured_response).__name__}"
        )

    print("=== Agent最终结构化结果 ===")
    print(structured_response)
    print("\nAgent消息类型：")
    print([type(message).__name__ for message in result["messages"]])
    return structured_response


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Structured Output演示")
    parser.add_argument(
        "--mode",
        choices=["model", "raw", "agent"],
        default="model",
        help="一次运行一种模式，避免连续调用触发API限流",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "model":
        demo_model_structured_output()
    elif args.mode == "raw":
        demo_include_raw()
    else:
        demo_agent_structured_output()
