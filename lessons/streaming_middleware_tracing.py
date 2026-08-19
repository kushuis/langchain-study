"""第10课：Agent Streaming、Middleware与Callback/Tracing。

运行方式：

    python -m lessons.streaming_middleware_tracing --mode tokens
    python -m lessons.streaming_middleware_tracing --mode updates
    python -m lessons.streaming_middleware_tracing --mode custom
    python -m lessons.streaming_middleware_tracing --mode lifecycle

四个模式都会真实调用Kimi。代码统一使用stream version="v2"，每个流事件都具有
固定的{"type", "ns", "data"}结构。
"""

import argparse
from collections.abc import Callable
from typing import Any
from uuid import UUID

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
)
from langchain.messages import AIMessage
from langchain.tools import ToolRuntime, tool
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime

from lessons.model_and_messages import create_kimi_model


EventSink = Callable[[str], None]


@tool
def inspect_device_status(device_id: str, runtime: ToolRuntime) -> str:
    """查询心电设备的在线状态、最近上传时间和电量。"""

    # custom流不是模型Token，而是应用自己定义的业务进度协议。
    # ToolRuntime.stream_writer由LangGraph执行引擎注入，只有在图的stream执行
    # 上下文中才会把这些数据发送给调用方。
    runtime.stream_writer(
        {
            "event": "device_check_progress",
            "stage": "connecting",
            "device_id": device_id,
            "progress": 20,
        }
    )
    runtime.stream_writer(
        {
            "event": "device_check_progress",
            "stage": "query_completed",
            "device_id": device_id,
            "progress": 100,
        }
    )
    return (
        f"设备{device_id}当前在线；最近上传时间为2026-08-19 09:30；"
        "剩余电量82%。"
    )


class LifecycleLoggingMiddleware(AgentMiddleware):
    """演示Agent生命周期的可控制拦截点。

    sink默认使用print；测试时可以传入list.append。实际项目应接入结构化日志，
    不要把可变list放在单例Middleware里，否则并发请求之间会相互污染。
    """

    def __init__(self, sink: EventSink = print) -> None:
        self._sink = sink

    def before_agent(
        self,
        state: AgentState,
        runtime: Runtime,
    ) -> dict[str, Any] | None:
        self._sink("middleware:before_agent")
        return None

    def before_model(
        self,
        state: AgentState,
        runtime: Runtime,
    ) -> dict[str, Any] | None:
        self._sink(f"middleware:before_model(messages={len(state['messages'])})")
        return None

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        # wrap风格和Servlet Filter/AOP around advice相似：必须调用handler才能
        # 继续真实模型请求，也可以在此实现重试、模型路由或请求改写。
        self._sink("middleware:wrap_model_call:before")
        response = handler(request)
        self._sink("middleware:wrap_model_call:after")
        return response

    def after_model(
        self,
        state: AgentState,
        runtime: Runtime,
    ) -> dict[str, Any] | None:
        self._sink("middleware:after_model")
        return None

    def after_agent(
        self,
        state: AgentState,
        runtime: Runtime,
    ) -> dict[str, Any] | None:
        self._sink("middleware:after_agent")
        return None


class LessonTracingCallback(BaseCallbackHandler):
    """只观测Model与Tool事件，不修改Agent执行结果的本地Callback。"""

    def __init__(self, sink: EventSink = print) -> None:
        self._sink = sink

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._sink(
            "callback:model_start"
            f"(run_id={run_id}, tags={tags or []}, metadata={metadata or {}})"
        )

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._sink(f"callback:model_end(run_id={run_id})")

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._sink(
            f"callback:tool_start(name={serialized.get('name')}, run_id={run_id})"
        )

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._sink(f"callback:tool_end(run_id={run_id})")


def create_observable_agent(
    model: BaseChatModel | None = None,
    *,
    middleware_sink: EventSink | None = None,
):
    """创建支持Tool进度流，并可选择开启生命周期Middleware的Agent。"""

    chat_model = model or create_kimi_model(thinking="disabled")
    middleware = (
        [LifecycleLoggingMiddleware(middleware_sink)]
        if middleware_sink is not None
        else []
    )
    return create_agent(
        model=chat_model,
        tools=[inspect_device_status],
        middleware=middleware,
        system_prompt=(
            "你是设备状态助手。用户要求查询设备状态时，必须调用"
            "inspect_device_status；获得结果后用一句中文回答。"
        ),
    )


def create_trace_config(callback: BaseCallbackHandler | None = None) -> RunnableConfig:
    """创建本次调用的本地Callback、标签和元数据。"""

    callbacks = [callback] if callback is not None else []
    return {
        "callbacks": callbacks,
        "tags": ["lesson10", "device-agent"],
        "metadata": {
            "lesson": "streaming-middleware-tracing",
            # 生产中不要把Prompt、密钥、身份证号等敏感数据放入metadata。
            "business_scene": "device-status-demo",
        },
        "run_name": "lesson10-device-status",
    }


def device_query_input() -> dict[str, list[dict[str, str]]]:
    return {
        "messages": [
            {
                "role": "user",
                "content": "请查询设备ICM-1001的状态，必须使用设备查询工具。",
            }
        ]
    }


def run_token_stream() -> None:
    """messages模式：展示模型Token/消息片段和来源metadata。"""

    agent = create_observable_agent()
    print("模型输出：", end="", flush=True)
    for part in agent.stream(
        {"messages": [{"role": "user", "content": "只用一句话解释什么是Agent。"}]},
        stream_mode="messages",
        version="v2",
    ):
        message, metadata = part["data"]
        # messages流也可能包含ToolMessage、空chunk、usage metadata等；只有存在
        # 文本时才写到终端，但不能因此认为空chunk没有信息。
        if isinstance(message, AIMessage) and message.text:
            print(message.text, end="", flush=True)
    print()


def run_update_stream() -> None:
    """updates模式：观察Agent的model -> tools -> model步骤更新。"""

    agent = create_observable_agent()
    for part in agent.stream(
        device_query_input(),
        stream_mode="updates",
        version="v2",
    ):
        for node_name, update in part["data"].items():
            latest_message = update["messages"][-1]
            print(
                f"节点={node_name:<5} "
                f"消息类型={latest_message.__class__.__name__:<12} "
                f"内容={latest_message.text or latest_message.tool_calls}"
            )


def run_custom_stream() -> None:
    """custom模式：只接收Tool自己定义的业务进度。"""

    agent = create_observable_agent()
    for part in agent.stream(
        device_query_input(),
        stream_mode="custom",
        version="v2",
    ):
        print(part["data"])


def run_lifecycle_demo() -> None:
    """同时观察Middleware控制点与Callback旁路事件。"""

    callback = LessonTracingCallback()
    agent = create_observable_agent(middleware_sink=print)
    result = agent.invoke(
        device_query_input(),
        config=create_trace_config(callback),
    )
    print("最终回答：", result["messages"][-1].text)


def main() -> None:
    parser = argparse.ArgumentParser(description="LangChain第10课")
    parser.add_argument(
        "--mode",
        choices=("tokens", "updates", "custom", "lifecycle"),
        default="tokens",
    )
    args = parser.parse_args()

    if args.mode == "tokens":
        run_token_stream()
    elif args.mode == "updates":
        run_update_stream()
    elif args.mode == "custom":
        run_custom_stream()
    else:
        run_lifecycle_demo()


if __name__ == "__main__":
    main()
