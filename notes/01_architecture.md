# 01. 先看懂 LangChain v1 到底在做什么

## 先说人话版结论

你可以暂时把 LangChain 理解成一套 **AI应用开发接口和现成Agent外壳**：

- 它用统一的 `ChatModel` 接口屏蔽不同模型厂商的调用差异；
- 它用 `Message` 表达系统指令、用户问题、模型回答和工具结果；
- 它用 `Tool` 把普通函数暴露给模型；
- 它提供 `create_agent`，帮我们搭好最常见的“模型判断—调用工具—继续判断”循环；
- 这个 Agent 的底层执行器是 LangGraph。

第一课只讲最下面这一段：

```text
Message 列表 → ChatModel.invoke(...) → AIMessage
```

现在还没有Retriever、Tool、Memory和Agent，不要一次把所有概念混在一起。

## 1. 一次普通模型请求发生了什么

运行：

```bash
python lessons/architecture.py
```

执行过程是：

```text
SystemMessage：你是医疗设备系统助手
HumanMessage：ICD远程监测系统是做什么的？
                     ↓
              ChatModel.invoke
                     ↓
AIMessage：ICD远程监测系统接收植入设备数据……
```

代码中的三个核心对象：

### Message：模型的标准输入和输出协议

消息不只是字符串，它还表达“谁说的”和其他元数据。

```text
SystemMessage  系统规定角色与边界
HumanMessage   用户输入
AIMessage      模型输出
ToolMessage    工具执行结果（后面学习）
```

如果只拼接字符串，框架和模型很难稳定区分系统规则、用户内容、历史回答与工具结果。Message把这些内容结构化。

### ChatModel：对不同模型厂商的统一抽象

示例使用的是 `FakeListChatModel`。它不会推理，只会返回预设答案，但它仍然是一个 `BaseChatModel`。

后续接入真实模型时，通常替换模型创建部分：

```python
model = FakeListChatModel(...)

# 以后可能换成：
# model = ChatOpenAI(...)
# model = ChatAnthropic(...)
```

消息构造和 `model.invoke(messages)` 的基本调用形式不需要跟着模型厂商重写。这就是抽象接口的价值。

### invoke：执行一次调用

```python
response = model.invoke(messages)
```

这一行表达的是：给当前组件一个输入，等待它执行完成并返回一个完整结果。

你熟悉Java，可以把它理解成“调用接口方法”，但不要误认为LangChain内部就是Spring的实现方式。

## 2. LangChain v1的实际分层

```text
我们的业务代码
    │
    │ 创建Message、Tool，调用create_agent
    ▼
LangChain
    │  提供统一组件和预制Agent
    ▼
LangGraph
    │  负责Agent状态、节点执行、循环、持久化等运行机制
    ▼
模型API / 数据库 / 搜索 / 业务系统
```

要点只有两个：

1. 直接调用 `ChatModel` 不等于Agent，只是一次模型请求；
2. 调用 `create_agent` 才会得到一个能在模型与工具之间循环的Agent，而它底层由LangGraph运行。

## 3. 官方Agent循环原理图

下面是LangChain官方文档中的 **Core Agent Loop**：

![LangChain官方Core Agent Loop](https://mintcdn.com/langchain-5e9cc07a/Tazq8zGc0yYUYrDl/oss/images/core_agent_loop.png)

图片来源：[LangChain v1官方发布说明](https://docs.langchain.com/oss/python/releases/langchain-v1)

逐步解释：

```text
开始
  ↓
调用模型（Model）
  ↓
模型有没有请求调用工具？
  ├─ 没有 → 模型已经给出最终答案 → 结束
  │
  └─ 有 → 执行工具（Tools）
             ↓
         把工具结果作为ToolMessage加入上下文
             ↓
         再次调用模型
```

例如以后做设备Agent：

```text
用户：查询设备A当前状态
  ↓
模型：我需要调用 get_device_status(device_id="A")
  ↓
程序执行工具，得到“在线，最后上传时间10:32”
  ↓
工具结果交回模型
  ↓
模型：设备A当前在线，最后上传时间为10:32
```

模型本身并没有直接访问数据库。它只产生“想调用哪个工具、传什么参数”的结构化请求；真正执行数据库查询的是我们的程序。

本课代码还没有进入这个循环，只执行了图中的一次 `Model`。等学习Tool Calling和`create_agent`时，我们会让这张图真正运行起来。

## 4. 为什么`create_agent`下面还有LangGraph

LangChain官方把 `create_agent` 定位为高层入口。它把标准Agent循环预先搭好，让开发者不必先手写状态图。

LangGraph更底层，适合需要自己决定这些事情的场景：

- 哪些节点固定执行；
- 什么条件走哪条分支；
- 在哪里循环；
- 在哪里保存Checkpoint；
- 在哪里暂停等待人工审批；
- 失败后从哪里恢复。

所以我们的学习顺序才是：

```text
先学LangChain：看懂标准Agent由哪些零件组成
        ↓
再学LangGraph：自己控制状态和执行流程
```

## 5. 与Spring AI的有限对照

这里确实可以对照，因为两边都在做“模型接口标准化”：

| Python / LangChain | Java / Spring AI | 作用 |
|---|---|---|
| `BaseChatModel` | `ChatModel` | 模型调用抽象 |
| `SystemMessage` | `SystemMessage` | 系统指令 |
| `HumanMessage` | `UserMessage` | 用户输入 |
| `AIMessage` | `AssistantMessage` | 模型返回 |
| `model.invoke(...)` | `chatModel.call(...)` | 同步调用模型 |

可以把 `FakeListChatModel` 类比成Java测试里的Fake实现：它实现同一个接口，用固定数据替代真实外部服务。

到Agent编排层就不再强行类比：

- LangChain的标准Agent底层是LangGraph；
- Spring AI有Tool Calling、Advisor等机制；
- Advisor不是LangGraph Node；
- 两者可以解决部分相似问题，但执行模型并不相同。

## 6. 当前代码每部分的职责

| 函数 | 职责 |
|---|---|
| `create_demo_model()` | 创建符合统一接口的Fake模型 |
| `create_messages()` | 构造系统消息和用户消息 |
| `run_demo()` | 调用模型并观察输入、输出与类型关系 |

代码最后打印两个判断：

```text
model 是 BaseChatModel: True
response 是 AIMessage: True
```

它们分别说明：

- 当前对象符合LangChain的聊天模型抽象；
- 模型返回的是结构化消息对象，而不只是裸字符串。

Runnable及其统一调用能力会在第3课单独讲，本课先不引入。

## 7. 本课只需要记住三句话

1. **Message是模型交互的标准数据结构。**
2. **ChatModel屏蔽不同模型厂商的调用差异。**
3. **LangChain的`create_agent`提供标准Agent循环，底层由LangGraph运行。**

## 学习讨论补充：本章实际遇到的疑惑

### 1. 为什么示例没有产生Agent？

因为代码只创建并调用了ChatModel，没有调用 `create_agent`。ChatModel调用和Agent执行是两层能力：

```text
model.invoke(messages)
→ 只进行一次模型调用

create_agent(model, tools).invoke(state)
→ 运行model/tool循环，直到模型给出最终答案
```

有没有出现 `create_agent`，是判断当前代码是否真正创建Agent的直接依据。

### 2. ChatModel为什么可以调用多个厂商的模型？

LangChain定义了统一的ChatModel抽象，不同集成负责把统一的Message和参数转换为各厂商API协议。切换模型时，主要修改创建模型的工厂函数，例如 `create_demo_model` 或 `create_kimi_model`，上层 `invoke`、Prompt和Chain通常可以保持不变。

但“统一接口”不代表厂商能力完全相同。Tool Calling、Structured Output、Thinking、Token统计等能力仍然受具体模型和API支持情况影响。

### 3. 模型与Agent是什么关系？

可以暂时记成：

```text
模型：根据当前上下文判断下一步，生成文本或tool_calls
Agent：保存执行状态，调用模型，执行Tool，并决定是否继续循环
```

“模型是大脑、Agent负责执行”可以帮助入门，但不是严格架构定义。Agent本身不理解业务语义，它主要按照图和程序规则编排；选择Tool通常仍来自模型输出，权限和安全边界则必须由程序控制。

### 4. create_agent与LangGraph是什么关系？

LangChain的 `create_agent` 提供开箱即用的Agent接口，底层创建的是可执行图。LangGraph负责State、节点、路由、循环、持久化和中断恢复等运行机制。当前阶段先会使用 `create_agent`；后续学习LangGraph，是为了显式设计和优化这个执行图，而不是因为普通Agent完全不能运行。

## 8. 自测

先不用背定义，请用自己的话回答：

1. 为什么本课代码还不能称为Agent？
2. Fake模型不能推理，为什么它仍然适合本课？
3. 如果以后换成真实模型，哪些代码应该变化，哪些代码基本不变？
4. Agent为什么需要把工具结果重新交给模型？
5. LangChain与LangGraph分别解决哪一层问题？

如果前3题能够清楚回答，就可以进入下一课；第4、5题暂时能说出大意即可。
