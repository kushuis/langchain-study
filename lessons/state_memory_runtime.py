"""第09课：State、短期记忆、长期记忆与Runtime Context。

运行方式：

    python -m lessons.state_memory_runtime --mode short
    python -m lessons.state_memory_runtime --mode store
    python -m lessons.state_memory_runtime --mode long

short：真实调用Kimi两次，观察同一thread_id如何延续对话。
store：不调用模型，直接观察Store的namespace/key数据模型。
long：真实调用Kimi，让两个不同thread通过同一个Store共享用户偏好。
"""

import argparse
from dataclasses import dataclass
from typing import Annotated, Any

from langchain.agents import create_agent
from langchain.messages import AIMessage
from langchain.tools import ToolRuntime, tool
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from lessons.model_and_messages import create_kimi_model


@dataclass(frozen=True)
class UserRuntimeContext:
    """一次invoke的可信静态上下文。

    user_id应由登录态/JWT/API网关解析后传入，而不能让模型从用户文本中猜。
    frozen=True也表达了一个重要语义：同一次运行中不应修改Runtime Context。
    """

    user_id: str


def create_thread_config(thread_id: str) -> RunnableConfig:
    """创建Checkpointer识别会话所需的调用配置。

    thread_id类似会话主键。复用它会加载并继续该线程的State；更换它会得到
    隔离的新State。它不是user_id，同一个用户可以拥有多个thread。
    """

    return {
        "configurable": {"thread_id": thread_id},
        "tags": ["lesson09", "memory"],
        "metadata": {"lesson": "state-memory-runtime"},
    }


def create_short_term_memory_agent(
    model: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """创建带线程级短期记忆的Agent。

    Agent运行中的messages属于State。只有传入Checkpointer后，State才会按
    thread_id保存，并在下一次invoke开始时恢复。
    """

    chat_model = model or create_kimi_model(thinking="disabled")
    state_checkpointer = checkpointer or InMemorySaver()

    return create_agent(
        model=chat_model,
        tools=[],
        checkpointer=state_checkpointer,
        system_prompt="你是简洁的设备助手。只依据当前会话中已经出现的信息回答。",
    )


def preference_namespace(user_id: str) -> tuple[str, ...]:
    """用可信user_id划分长期记忆，防止不同用户的数据混在一起。"""

    return ("users", user_id, "preferences")


def put_user_preference(
    store: BaseStore,
    user_id: str,
    preference_name: str,
    preference_value: str,
) -> None:
    """写入一个JSON风格的长期记忆文档。"""

    store.put(
        preference_namespace(user_id),
        preference_name,
        {"value": preference_value},
    )


def read_user_preference(
    store: BaseStore,
    user_id: str,
    preference_name: str,
) -> str | None:
    """按namespace和key读取长期记忆。"""

    item = store.get(preference_namespace(user_id), preference_name)
    if item is None:
        return None
    return str(item.value["value"])


@tool
def save_user_preference(
    preference_name: Annotated[str, "偏好名称，例如answer_style"],
    preference_value: Annotated[str, "需要保存的偏好值，例如简洁"],
    runtime: ToolRuntime[UserRuntimeContext],
) -> str:
    """当用户明确要求记住长期偏好时，保存该偏好。"""

    # runtime由LangGraph执行引擎注入，不会暴露在模型看到的Tool Schema中。
    # Context提供可信user_id，Store提供跨thread的持久化能力。
    if runtime.store is None:
        return "长期记忆Store未配置，保存失败。"

    put_user_preference(
        runtime.store,
        runtime.context.user_id,
        preference_name,
        preference_value,
    )
    return f"已保存偏好：{preference_name}={preference_value}"


@tool
def get_user_preference(
    preference_name: Annotated[str, "需要查询的偏好名称，例如answer_style"],
    runtime: ToolRuntime[UserRuntimeContext],
) -> str:
    """查询当前登录用户以前保存的长期偏好。"""

    if runtime.store is None:
        return "长期记忆Store未配置。"

    value = read_user_preference(
        runtime.store,
        runtime.context.user_id,
        preference_name,
    )
    if value is None:
        return f"未找到偏好：{preference_name}"
    return f"{preference_name}={value}"


def create_long_term_memory_agent(
    model: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
):
    """创建同时具备短期State和跨线程Store的Agent。"""

    chat_model = model or create_kimi_model(thinking="disabled")
    state_checkpointer = checkpointer or InMemorySaver()
    long_term_store = store or InMemoryStore()

    return create_agent(
        model=chat_model,
        tools=[save_user_preference, get_user_preference],
        checkpointer=state_checkpointer,
        store=long_term_store,
        context_schema=UserRuntimeContext,
        system_prompt=(
            "你是用户偏好助手。用户明确要求记住偏好时调用保存工具；"
            "用户询问以前的偏好时调用查询工具。不要自行编造偏好。"
        ),
    )


def print_last_ai_message(result: dict[str, Any]) -> None:
    """打印Agent State中的最后一条模型回复。"""

    last_message = result["messages"][-1]
    if isinstance(last_message, AIMessage):
        print(last_message.text)
    else:
        print(last_message.content)


def run_short_term_demo() -> None:
    """用相同thread_id连续调用两次，验证State恢复。"""

    agent = create_short_term_memory_agent()
    config = create_thread_config("device-session-001")

    first_result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "请记住：本次会话设备编号是DEV-ICM-1024。只回复已记住。",
                }
            ]
        },
        config=config,
    )
    print("第一次调用：")
    print_last_ai_message(first_result)

    # 这里只提交了一个新问题；Checkpointer会先加载同一thread以前的messages，
    # 所以模型实际看到的是旧历史 + 本次HumanMessage。
    second_result = agent.invoke(
        {"messages": [{"role": "user", "content": "本次会话的设备编号是什么？"}]},
        config=config,
    )
    print("\n第二次调用：")
    print_last_ai_message(second_result)

    snapshot = agent.get_state(config)
    print(f"\nCheckpoint中的消息数：{len(snapshot.values['messages'])}")


def run_store_demo() -> None:
    """不经过模型，直接展示Store按用户namespace隔离。"""

    store = InMemoryStore()
    put_user_preference(store, "doctor-007", "answer_style", "简洁")

    print("doctor-007：", read_user_preference(store, "doctor-007", "answer_style"))
    print("doctor-008：", read_user_preference(store, "doctor-008", "answer_style"))
    print("说明：Store根本不依赖thread_id；相同Store和user namespace即可跨会话读取。")


def run_long_term_demo() -> None:
    """让同一用户在两个不同thread之间共享长期偏好。"""

    agent = create_long_term_memory_agent()
    context = UserRuntimeContext(user_id="doctor-007")

    save_result = agent.invoke(
        {"messages": [{"role": "user", "content": "请长期记住：我的回答风格偏好是简洁。"}]},
        config=create_thread_config("thread-a"),
        context=context,
    )
    print("thread-a：")
    print_last_ai_message(save_result)

    # thread-b没有thread-a的消息历史，但两次调用使用了同一个Agent Store，
    # 且Runtime Context中的user_id相同，因此仍能查到长期偏好。
    read_result = agent.invoke(
        {"messages": [{"role": "user", "content": "我以前保存的回答风格偏好是什么？"}]},
        config=create_thread_config("thread-b"),
        context=context,
    )
    print("\nthread-b：")
    print_last_ai_message(read_result)


def main() -> None:
    parser = argparse.ArgumentParser(description="LangChain第09课")
    parser.add_argument(
        "--mode",
        choices=("short", "store", "long"),
        default="short",
    )
    args = parser.parse_args()

    if args.mode == "short":
        run_short_term_demo()
    elif args.mode == "store":
        run_store_demo()
    else:
        run_long_term_demo()


if __name__ == "__main__":
    main()
