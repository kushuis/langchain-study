"""第 03 课：Runnable统一调用接口与RunnableConfig。

运行方式（建议一次只运行一种，避免重复产生API费用）：

    python -m lessons.runnable_invocation --mode invoke
    python -m lessons.runnable_invocation --mode ainvoke
    python -m lessons.runnable_invocation --mode batch
    python -m lessons.runnable_invocation --mode stream
"""

import argparse
import asyncio

from langchain.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda

from lessons.model_and_messages import create_kimi_model


def question_to_messages(question: str) -> list[BaseMessage]:
    """把普通字符串转换成ChatModel需要的Message列表。"""

    return [
        SystemMessage(content="严格按用户要求回答，不补充解释。"),
        HumanMessage(content=question),
    ]


def build_chain(model: BaseChatModel | None = None) -> Runnable[str, AIMessage]:
    """构建最小LCEL管道：str -> list[BaseMessage] -> AIMessage。"""

    actual_model = model or create_kimi_model()

    # RunnableLambda把普通Python函数包装成Runnable。
    # `|`不是Unix管道，而是LangChain Expression Language的组合运算符：
    # 左侧输出会成为右侧输入。
    message_builder = RunnableLambda(question_to_messages)
    return message_builder | actual_model


def create_config(run_name: str, *, max_concurrency: int | None = None) -> RunnableConfig:
    """创建本次运行的观测和执行配置；这些字段不会进入Prompt。"""

    config: RunnableConfig = {
        # run_name用于在Trace中识别本次根调用。
        "run_name": run_name,

        # tags和metadata会向子Runnable传播，便于检索和聚合运行记录。
        "tags": ["lesson-03", "kimi"],
        "metadata": {"lesson": 3, "purpose": "runnable-study"},
    }

    if max_concurrency is not None:
        # 控制batch在客户端同时发出的最大请求数，不是厂商的离线Batch API。
        config["max_concurrency"] = max_concurrency

    return config


def demo_invoke(chain: Runnable[str, AIMessage]) -> AIMessage:
    """同步执行一次：当前线程等待完整AIMessage后继续。"""

    response = chain.invoke(
        "只回复这五个字符：invoke完成",
        config=create_config("lesson03-invoke"),
    )
    print(f"invoke返回类型: {type(response).__name__}")
    print(f"invoke结果: {response.text}")
    return response


async def demo_ainvoke(chain: Runnable[str, AIMessage]) -> AIMessage:
    """异步执行一次：使用await等待，不阻塞事件循环中的其他协程。"""

    response = await chain.ainvoke(
        "只回复这六个字符：ainvoke完成",
        config=create_config("lesson03-ainvoke"),
    )
    print(f"ainvoke返回类型: {type(response).__name__}")
    print(f"ainvoke结果: {response.text}")
    return response


def demo_batch(chain: Runnable[str, AIMessage]) -> list[AIMessage]:
    """批量处理多个彼此独立的输入，并按输入顺序返回最终结果。"""

    responses = chain.batch(
        [
            "只回复：batch-A",
            "只回复：batch-B",
        ],
        # 当前Kimi账户RPM配额较低，示例默认串行发送；配额允许时再提高。
        config=create_config("lesson03-batch", max_concurrency=1),
    )

    for index, response in enumerate(responses):
        print(f"batch[{index}]: {response.text}")
    return responses


def demo_stream(chain: Runnable[str, AIMessage]) -> AIMessageChunk:
    """逐块消费输出，并把AIMessageChunk重新合并成完整消息。"""

    full_message: AIMessageChunk | None = None
    chunk_count = 0

    print("stream实时输出: ", end="", flush=True)
    for chunk in chain.stream(
        "只回复这五个字符：stream完成",
        config=create_config("lesson03-stream"),
    ):
        chunk_count += 1

        # 流中可能存在只携带元数据、不携带文本的Chunk，因此不能假设每块都有文字。
        print(chunk.text, end="", flush=True)

        # AIMessageChunk实现了可加语义，可以累计为完整消息。
        full_message = chunk if full_message is None else full_message + chunk

    print(f"\n收到Chunk数量: {chunk_count}")

    if full_message is None:
        raise RuntimeError("模型没有返回任何流式Chunk")

    print(f"合并后的完整文本: {full_message.text}")
    return full_message


def run_selected_mode(mode: str) -> None:
    """运行一种执行语义，避免短时间内重复消耗配额。"""

    chain = build_chain()

    print(f"\n===== {mode} =====")
    if mode == "invoke":
        demo_invoke(chain)
    elif mode == "ainvoke":
        asyncio.run(demo_ainvoke(chain))
    elif mode == "batch":
        demo_batch(chain)
    elif mode == "stream":
        demo_stream(chain)
    else:
        raise ValueError(f"未知模式: {mode}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LangChain Runnable调用方式演示")
    parser.add_argument(
        "--mode",
        choices=["invoke", "ainvoke", "batch", "stream"],
        default="invoke",
        help="一次选择一种调用方式，避免短时间内触发模型API限流",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_selected_mode(args.mode)
