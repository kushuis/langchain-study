"""第07课：create_agent与Agent基本循环。

运行方式：

    python -m lessons.agent_basic_loop --mode graph
    python -m lessons.agent_basic_loop --mode tool
    python -m lessons.agent_basic_loop --mode direct

graph模式不调用模型；tool模式会自动执行Tool循环；direct模式不需要Tool。
"""

import argparse
from typing import Any

from langchain.agents import create_agent
from langchain.messages import AIMessage, ToolMessage
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig

from lessons.model_and_messages import create_kimi_model
from lessons.tool_calling import DEVICE_TOOLS


AGENT_SYSTEM_PROMPT = (
    "你是心电设备运营助手。涉及设备实时状态或事件统计时必须调用工具，"
    "不能编造实时数据；普通概念问题直接回答。拿到工具结果后使用中文简洁回答。"
)


def create_device_agent(model: BaseChatModel | None = None):
    """创建一个由LangGraph驱动的标准Tool Calling Agent。

    注意：这里传入原始ChatModel和Tool列表。create_agent会在内部绑定Tool、
    创建model/tools节点并编译循环图，不需要我们先调用model.bind_tools()。
    """

    # 和第06课一致：关闭Kimi Thinking，避免多轮Tool Calling混入厂商特有的
    # reasoning_content保存规则。本章只观察LangChain通用Agent循环。
    chat_model = model or create_kimi_model(thinking="disabled")

    return create_agent(
        model=chat_model,
        tools=DEVICE_TOOLS,
        system_prompt=AGENT_SYSTEM_PROMPT,
        name="device_operations_agent",
    )


def create_run_config(run_name: str) -> RunnableConfig:
    """创建Agent运行配置，并给Demo设置较小的图步数上限。"""

    return {
        "run_name": run_name,
        "tags": ["lesson-07", "agent-loop"],
        "metadata": {"lesson": 7},
        # recursion_limit限制的是LangGraph图执行步数，不是Python函数递归深度，
        # 也不等于模型重试次数。它用于防止Agent无限循环。
        "recursion_limit": 10,
    }


def create_agent_input(question: str) -> dict[str, list[dict[str, str]]]:
    """Agent输入是对State的一次更新，最基本字段是messages。"""

    return {"messages": [{"role": "user", "content": question}]}


def print_agent_messages(messages: list[Any]) -> None:
    """按消息类型打印Agent自动维护的执行轨迹。"""

    for index, message in enumerate(messages, start=1):
        print(f"[{index}] {type(message).__name__}")

        if isinstance(message, AIMessage) and message.tool_calls:
            print(f"tool_calls: {message.tool_calls}")
        elif isinstance(message, ToolMessage):
            print(f"tool_call_id: {message.tool_call_id}")
            print(f"content: {message.content}")
        else:
            print(message.text)
        print()


def demo_graph_structure() -> None:
    """不执行Agent，只观察create_agent编译出的LangGraph。"""

    agent = create_device_agent()
    graph = agent.get_graph()

    print("=== create_agent返回类型 ===")
    print(type(agent).__name__)

    print("\n=== 图节点 ===")
    print(list(graph.nodes.keys()))

    print("\n=== 图边 ===")
    for edge in graph.edges:
        print(
            f"{edge.source} -> {edge.target}, "
            f"conditional={edge.conditional}"
        )

    print("\n=== Mermaid ===")
    print(graph.draw_mermaid())


def demo_agent_with_tool() -> dict[str, Any]:
    """一次invoke完成模型判断、Tool执行和最终回答。"""

    agent = create_device_agent()
    result = agent.invoke(
        create_agent_input(
            "请查询设备DEV-ICM-1024当前是否在线、最后上传时间和剩余电量。"
        ),
        config=create_run_config("lesson07-agent-with-tool"),
    )

    print("=== Agent返回的State字段 ===")
    print(list(result.keys()))

    print("\n=== Agent自动维护的消息轨迹 ===")
    print_agent_messages(result["messages"])

    final_message = result["messages"][-1]
    if not isinstance(final_message, AIMessage) or final_message.tool_calls:
        raise RuntimeError("Agent没有生成预期的最终AIMessage")

    print("=== 最终回答 ===")
    print(final_message.text)
    return result


def demo_agent_without_tool() -> dict[str, Any]:
    """概念问题不需要Tool，Agent在第一次模型调用后直接结束。"""

    agent = create_device_agent()
    result = agent.invoke(
        create_agent_input("用一句话解释：设备离线是否等于患者发生了异常？"),
        config=create_run_config("lesson07-agent-without-tool"),
    )

    print("=== Agent消息轨迹 ===")
    print_agent_messages(result["messages"])

    final_message = result["messages"][-1]
    if not isinstance(final_message, AIMessage) or final_message.tool_calls:
        raise RuntimeError("Agent没有直接生成最终回答")

    print("=== 最终回答 ===")
    print(final_message.text)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agent基本循环演示")
    parser.add_argument(
        "--mode",
        choices=["graph", "tool", "direct"],
        default="graph",
        help="graph看图结构；tool观察自动Tool循环；direct观察直接结束",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "graph":
        demo_graph_structure()
    elif args.mode == "tool":
        demo_agent_with_tool()
    else:
        demo_agent_without_tool()
