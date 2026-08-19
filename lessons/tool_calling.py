"""第06课：Tool Calling。

运行方式：

    python -m lessons.tool_calling --mode schema
    python -m lessons.tool_calling --mode request
    python -m lessons.tool_calling --mode loop

schema模式不调用模型；request调用一次；loop完成两次模型调用和一次工具执行。
"""

import argparse
import json
from typing import Annotated, Any

from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain.tools import tool
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import BaseTool

from lessons.model_and_messages import create_kimi_model


# 这里用内存字典模拟真实的设备服务或数据库。
# 大模型不会看到这个字典；只有Python程序真正执行Tool时才会访问它。
DEVICE_STATUS_DB: dict[str, dict[str, str | int | bool]] = {
    "DEV-ICM-1024": {
        "online": True,
        "last_upload_at": "2026-08-18 09:30:00",
        "battery_percent": 82,
    },
    "DEV-ICD-2048": {
        "online": False,
        "last_upload_at": "2026-08-17 21:15:00",
        "battery_percent": 35,
    },
}


@tool
def get_device_status(
    device_id: Annotated[str, "完整设备编号，例如DEV-ICM-1024"],
) -> dict[str, Any]:
    """查询指定心电设备当前连接状态、最后上传时间和剩余电量。

    Args:
        device_id: 完整设备编号，例如DEV-ICM-1024。
    """

    status = DEVICE_STATUS_DB.get(device_id)
    if status is None:
        return {"found": False, "device_id": device_id, "message": "设备不存在"}

    return {"found": True, "device_id": device_id, **status}


@tool
def get_recent_event_count(
    device_id: Annotated[str, "完整设备编号，例如DEV-ICM-1024"],
    hours: Annotated[int, "向前统计的小时数"] = 24,
) -> dict[str, Any]:
    """统计指定心电设备最近若干小时内上报的事件数量。

    Args:
        device_id: 完整设备编号，例如DEV-ICM-1024。
        hours: 向前统计的小时数，默认24小时。
    """

    # 同样是固定Demo数据，不把是否“真实”交给模型决定。
    event_count = 3 if device_id == "DEV-ICM-1024" and hours == 24 else 0
    return {
        "device_id": device_id,
        "hours": hours,
        "event_count": event_count,
    }


DEVICE_TOOLS: list[BaseTool] = [get_device_status, get_recent_event_count]

# 只允许执行应用明确注册的Tool，绝不能对模型返回的name使用eval或任意反射。
DEVICE_TOOL_REGISTRY: dict[str, BaseTool] = {
    current_tool.name: current_tool for current_tool in DEVICE_TOOLS
}


def create_tool_calling_messages() -> list[BaseMessage]:
    """创建一个明显需要实时设备数据的问题。"""

    return [
        SystemMessage(
            content=(
                "你是心电设备运营助手。涉及设备实时状态或事件统计时必须调用工具，"
                "不能根据常识编造数据；拿到工具结果后再用中文简洁回答。"
            )
        ),
        HumanMessage(
            content=(
                "请查询设备DEV-ICM-1024当前是否在线、最后上传时间和剩余电量。"
            )
        ),
    ]


def bind_device_tools(
    model: BaseChatModel | None = None,
) -> Runnable:
    """把Tool定义绑定到ChatModel，返回新的Runnable包装器。

    bind_tools只把Tool的name、description和参数Schema加入模型请求；
    它不会执行Tool，也不会把Python函数实现发送给模型厂商。
    """

    # Kimi K2.6思考模式下的多轮Tool Calling需要额外保留reasoning_content。
    # 本课聚焦通用Tool协议，所以关闭Thinking，避免混入厂商特有字段。
    chat_model = model or create_kimi_model(thinking="disabled")
    return chat_model.bind_tools(DEVICE_TOOLS, tool_choice="auto")


def create_run_config(run_name: str) -> RunnableConfig:
    """创建本课调用的追踪配置。"""

    return {
        "run_name": run_name,
        "tags": ["lesson-06", "tool-calling"],
        "metadata": {"lesson": 6},
    }


def execute_requested_tools(
    ai_message: AIMessage,
    registry: dict[str, BaseTool] | None = None,
) -> list[ToolMessage]:
    """只执行白名单中的Tool Call，并返回与call id对应的ToolMessage。"""

    allowed_tools = DEVICE_TOOL_REGISTRY if registry is None else registry
    results: list[ToolMessage] = []

    for tool_call in ai_message.tool_calls:
        tool_name = tool_call["name"]
        selected_tool = allowed_tools.get(tool_name)
        if selected_tool is None:
            raise ValueError(f"模型请求了未注册的Tool：{tool_name}")

        # 传入完整tool_call，而不只是args。BaseTool会：
        # 1. 按Tool Schema校验args；
        # 2. 执行Python函数；
        # 3. 返回携带相同tool_call_id的ToolMessage。
        result = selected_tool.invoke(tool_call)
        if not isinstance(result, ToolMessage):
            raise TypeError(f"预期ToolMessage，实际得到{type(result).__name__}")
        results.append(result)

    return results


def run_one_round_tool_loop(
    model_with_tools: Runnable | None = None,
) -> tuple[list[BaseMessage], AIMessage]:
    """手写一轮“模型请求Tool -> 程序执行 -> 模型生成答案”。"""

    bound_model = model_with_tools or bind_device_tools()
    messages = create_tool_calling_messages()

    # 第一次模型调用：模型只返回“希望调用什么Tool、使用什么参数”。
    first_response = bound_model.invoke(
        messages,
        config=create_run_config("lesson06-first-model-call"),
    )
    if not isinstance(first_response, AIMessage):
        raise TypeError(f"预期AIMessage，实际得到{type(first_response).__name__}")
    if not first_response.tool_calls:
        raise RuntimeError("模型没有请求Tool，本Demo无法继续演示Tool执行")

    # AIMessage必须保留在历史中，因为ToolMessage要回答其中的tool_call。
    messages.append(first_response)

    # 这一步才是真正由我们的Python应用执行Tool。
    tool_messages = execute_requested_tools(first_response)
    messages.extend(tool_messages)

    # 第二次模型调用：模型读取ToolMessage，再组织面向用户的最终答案。
    final_response = bound_model.invoke(
        messages,
        config=create_run_config("lesson06-final-model-call"),
    )
    if not isinstance(final_response, AIMessage):
        raise TypeError(f"预期AIMessage，实际得到{type(final_response).__name__}")
    if final_response.tool_calls:
        raise RuntimeError("模型再次请求Tool；多轮循环将在下一章Agent中学习")

    messages.append(final_response)
    return messages, final_response


def demo_tool_schema() -> None:
    """不调用模型，观察@tool生成的元数据和参数Schema。"""

    for current_tool in DEVICE_TOOLS:
        print(f"=== {current_tool.name} ===")
        print(f"对象类型: {type(current_tool).__name__}")
        print(f"description:\n{current_tool.description}")

        if current_tool.args_schema is None:
            raise TypeError(f"{current_tool.name}没有生成args_schema")
        schema = current_tool.args_schema.model_json_schema()
        print("args_schema:")
        print(json.dumps(schema, ensure_ascii=False, indent=2))
        print()


def demo_tool_request() -> AIMessage:
    """只执行第一次模型调用，证明模型不会自动执行Tool。"""

    response = bind_device_tools().invoke(
        create_tool_calling_messages(),
        config=create_run_config("lesson06-tool-request"),
    )
    if not isinstance(response, AIMessage):
        raise TypeError(f"预期AIMessage，实际得到{type(response).__name__}")

    print("=== 模型返回的AIMessage ===")
    print(f"text: {response.text!r}")
    print(f"tool_calls: {response.tool_calls}")
    print("\n注意：此时Python Tool还没有执行。")
    return response


def demo_full_tool_loop() -> AIMessage:
    """执行完整的一轮Tool Calling并打印关键中间对象。"""

    messages, final_response = run_one_round_tool_loop()

    first_response = messages[2]
    tool_message = messages[3]
    if not isinstance(first_response, AIMessage):
        raise TypeError("第3条消息应为AIMessage")
    if not isinstance(tool_message, ToolMessage):
        raise TypeError("第4条消息应为ToolMessage")

    print("=== 1. 模型请求调用Tool ===")
    print(first_response.tool_calls)

    print("\n=== 2. Python执行后的ToolMessage ===")
    print(f"name: {tool_message.name}")
    print(f"tool_call_id: {tool_message.tool_call_id}")
    print(f"content: {tool_message.content}")

    print("\n=== 3. 模型根据Tool结果生成最终回答 ===")
    print(final_response.text)

    print("\n=== 4. 完整消息顺序 ===")
    print([type(message).__name__ for message in messages])
    return final_response


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tool Calling演示")
    parser.add_argument(
        "--mode",
        choices=["schema", "request", "loop"],
        default="schema",
        help="schema不调用模型；request调用一次；loop完成完整一轮",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "schema":
        demo_tool_schema()
    elif args.mode == "request":
        demo_tool_request()
    else:
        demo_full_tool_loop()
