"""第 01 课：用一次最小模型调用认识 LangChain v1 的基本分层。

本课故意不连接真实模型，也不创建 Agent。先看懂最底层的三件事：
Message 是输入协议，ChatModel 是模型抽象，invoke 是统一调用入口。
"""

from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage


def create_demo_model() -> BaseChatModel:
    """创建一个假的聊天模型，避免第一课就引入 API Key 和网络请求。"""

    # FakeListChatModel 会按照 responses 的顺序返回预设文本。
    # 它不会理解问题，也不会进行推理，只是一个测试替身（test double）。
    #
    # 关键点：它和真实的 ChatOpenAI 等模型都继承 BaseChatModel，
    # 所以业务代码可以使用相同的 invoke/stream/batch 等调用方式。
    return FakeListChatModel(
        responses=[
            "ICD远程监测系统接收植入设备数据，并将数据提供给医生查看。"
        ]
    )


def create_messages() -> list[BaseMessage]:
    """创建一次模型请求所需的消息列表。"""

    return [
        # SystemMessage：给模型规定角色、目标和行为边界。
        # 可以近似理解为 Spring AI 中的 SystemMessage。
        SystemMessage(content="你是医疗设备系统助手，请用一句话回答。"),

        # HumanMessage：用户本轮真正提出的问题。
        # Spring AI 对应的类型名是 UserMessage，不是 HumanMessage。
        HumanMessage(content="ICD远程监测系统是做什么的？"),
    ]


def run_demo() -> AIMessage:
    """执行一次完整但不包含工具调用的 Chat Model 请求。"""

    # 第 1 步：得到一个实现了 LangChain ChatModel 接口的模型对象。
    model = create_demo_model()

    # 第 2 步：把角色说明和用户问题封装成标准 Message 对象。
    messages = create_messages()

    # 第 3 步：通过统一的 invoke 方法调用模型。
    # 输入：list[BaseMessage]
    # 输出：AIMessage
    # 换成真实模型后，主要变化发生在 create_demo_model()，这里的调用形态不变。
    response = model.invoke(messages)

    # 下面这些输出用于观察对象，而不是项目中的正式日志写法。
    print("=== 1. 输入消息 ===")
    for message in messages:
        print(f"{type(message).__name__}: {message.text}")

    print("\n=== 2. 模型输出 ===")
    print(f"返回对象类型: {type(response).__name__}")
    print(f"回答文本: {response.text}")

    print("\n=== 3. LangChain 抽象关系 ===")
    print(f"model 是 BaseChatModel: {isinstance(model, BaseChatModel)}")
    print(f"response 是 AIMessage: {isinstance(response, AIMessage)}")

    print("\n注意：本课只执行了一次 Model Call，还没有创建 Agent。")
    return response


if __name__ == "__main__":
    run_demo()
