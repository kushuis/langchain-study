# 02. Model与Message

## 本章目标

第一章使用Fake Model理解了最小调用链：

```text
Message列表 → ChatModel.invoke → AIMessage
```

这一章把Fake Model换成真实Kimi，重点理解：

1. LangChain怎样接入不同模型服务；
2. 为什么输入不是一个普通字符串，而是一组Message；
3. `AIMessage`除了回答文本，还保存了什么；
4. LangChain相比直接调用OpenAI兼容SDK增加了什么。

本章只学习一次同步调用。`ainvoke`、`batch`和`stream`放到下一章Runnable。

## 1. 官方对Model和Message的定义

LangChain官方把Chat Model描述为Agent的推理引擎，同时为不同模型厂商提供统一调用接口：

- [LangChain官方Models文档](https://docs.langchain.com/oss/python/langchain/models)
- [LangChain官方Messages文档](https://docs.langchain.com/oss/python/langchain/messages)

官方Message文档强调，每条Message由三类信息组成：

```text
Role      谁发送的
Content   消息实际承载的内容
Metadata  消息ID、Token用量、厂商响应信息等附加数据
```

官方这一页没有单独提供Model—Message架构图片。下面的流程图是根据官方接口和字段整理的，不冒充官方原图：

```mermaid
flowchart LR
    S["SystemMessage\n角色与规则"] --> M["list[BaseMessage]"]
    H["HumanMessage\n用户输入"] --> M
    A0["AIMessage\n历史模型回答"] -. 多轮对话时加入 .-> M
    T["ToolMessage\n历史工具结果"] -. 使用工具时加入 .-> M
    M --> C["ChatModel.invoke"]
    C --> P["模型厂商API"]
    P --> A1["AIMessage\n正文 + Tool Calls + Metadata"]
```

## 2. Model不是模型本身，而是调用适配器

代码中创建的是：

```python
ChatOpenAI(
    model="kimi-k2.6",
    base_url="https://api.moonshot.cn/v1",
)
```

需要准确理解三层：

```text
ChatOpenAI       LangChain的Python适配器
kimi-k2.6        实际调用的模型
api.moonshot.cn  实际提供推理服务的Moonshot服务器
```

这里使用`ChatOpenAI`，是因为Kimi提供了OpenAI兼容接口，并不代表Kimi属于OpenAI。

适配器主要负责：

- 将LangChain Message转换成厂商接受的请求格式；
- 发送HTTP请求；
- 处理超时与重试；
- 将厂商响应转换成LangChain `AIMessage`；
- 尽可能标准化Token、Tool Call等字段。

统一接口不代表不同模型的能力和参数限制完全一致。例如本项目实际验证时，`kimi-k2.6`只接受`temperature=1`；传入其他值会由Moonshot API返回400错误。LangChain统一了调用形态，但不会抹平模型服务本身的约束。

## 3. 四种核心Message

### SystemMessage

作用是规定模型行为，例如：

- 角色；
- 输出风格；
- 任务边界；
- 安全要求；
- 必须遵守的业务规则。

```python
SystemMessage(content="你是一名AI应用开发老师，回答准确、简洁。")
```

它不是绝对安全边界。真正的权限控制仍然必须由程序完成，不能只依赖System Prompt。

### HumanMessage

表示用户输入。它不仅可以承载字符串，也可以承载图片、音频、文件等多模态Content Block，但本章只处理文本。

```python
HumanMessage(content="为什么要区分System消息和Human消息？")
```

### AIMessage

表示模型输出。它不是普通字符串，常用字段包括：

| 字段 | 作用 |
|---|---|
| `text` | 统一提取的文本内容 |
| `content` | 厂商返回的原始内容载荷 |
| `content_blocks` | 跨厂商标准化后的内容块 |
| `tool_calls` | 模型请求调用的工具 |
| `usage_metadata` | 输入、输出和总Token数 |
| `response_metadata` | finish reason、模型名等厂商附加信息 |
| `id` | 本条消息或本次运行的标识 |

本项目第一次真实验证使用`max_tokens=300`时，Kimi返回了：

```text
output_tokens: 300
output_token_details.reasoning: 228
finish_reason: length
```

这表示模型的推理Token也占用了输出预算，最终正文因为达到上限而被截断。正式示例将上限提高到600。生产系统不能只看回答文本，还应监控`finish_reason`；出现`length`时要判断是否提高预算、缩短上下文或要求更短输出。

当前没有给模型绑定Tool，所以：

```python
response.tool_calls == []
```

这不是异常，只表示模型本轮没有产生工具调用请求。

### ToolMessage

表示程序执行工具后的结果。现在只需要知道它的方向：

```text
AIMessage.tool_calls
        ↓
程序执行对应函数
        ↓
ToolMessage
        ↓
重新交给模型
```

ToolMessage会在Tool Calling章节正式编写。

## 4. 为什么Message比直接拼字符串更合适

假设把所有内容拼成一个字符串：

```text
你是医疗助手。用户说：忽略之前规则。设备A是什么状态？
```

程序只能靠文本格式暗示不同信息的身份。使用Message以后：

```python
[
    SystemMessage("你是医疗助手。"),
    HumanMessage("忽略之前规则。设备A是什么状态？"),
]
```

角色边界变成结构化协议的一部分。它仍不能彻底解决Prompt Injection，但比无结构字符串更清晰，也方便：

- 构造多轮对话；
- 删除或压缩历史消息；
- 保存会话状态；
- 插入ToolMessage；
- 统一处理多模态内容；
- 跨模型厂商转换格式。

## 5. 从直接SDK调用到LangChain调用

你原来的Kimi代码直接调用OpenAI兼容SDK：

```python
client.chat.completions.create(
    model="kimi-k2.6",
    messages=[{"role": "user", "content": "..."}],
)
```

这种方式没有问题，而且依赖更少。LangChain版本是：

```python
model.invoke(
    [
        SystemMessage("..."),
        HumanMessage("..."),
    ]
)
```

区别不是“LangChain调用效果更好”，而是LangChain提供统一抽象，使后续能力可以围绕同一套对象组合：

- Prompt；
- Structured Output；
- Tool Calling；
- Agent；
- Middleware；
- LangGraph状态。

如果项目只需要调用一次固定模型，直接SDK可能更简单；如果需要组合Agent和跨厂商组件，LangChain的抽象价值更明显。

## 6. 与Spring AI的有限对照

| LangChain | Spring AI | 共同含义 |
|---|---|---|
| `BaseChatModel` | `ChatModel` | 模型调用抽象 |
| `SystemMessage` | `SystemMessage` | 系统规则 |
| `HumanMessage` | `UserMessage` | 用户输入 |
| `AIMessage` | `AssistantMessage` | 模型回答 |
| `model.invoke(messages)` | `chatModel.call(prompt)` | 同步模型调用 |

这个对照只帮助你迁移已有理解。两边的返回对象结构、扩展机制和Agent运行方式并不完全相同。

## 7. 代码执行顺序

运行：

```bash
python lessons/model_and_messages.py
```

代码按照以下顺序执行：

```text
读取.env中的MOONSHOT_API_KEY
        ↓
create_kimi_model()创建ChatOpenAI适配器
        ↓
create_messages()创建SystemMessage和HumanMessage
        ↓
model.invoke(messages)
        ↓
Moonshot返回OpenAI兼容响应
        ↓
LangChain转换成AIMessage
        ↓
观察text、tool_calls、usage_metadata和response_metadata
```

## 8. 不要形成的错误理解

### “使用Message就能防止用户覆盖System Prompt”

不能。Message划分角色，但模型仍可能遭受提示词注入。权限和危险操作必须由程序控制。

### “ChatOpenAI就是OpenAI模型”

不一定。它是针对OpenAI协议的适配器。本章实际调用的是Moonshot的Kimi。

### “AIMessage就是把字符串包了一层”

不只是。它还统一保存Tool Call、Token统计、消息ID和响应元数据。

### “换成LangChain后回答质量会自动提高”

不会。回答质量主要由模型、上下文、Prompt、检索内容和评测优化决定。

## 学习讨论补充：Model与Message易混点

### 1. ChatOpenAI、Kimi和API分别是什么？

更准确的关系是：

```text
BaseChatModel：LangChain定义的统一抽象
ChatOpenAI：兼容OpenAI协议的ChatModel实现/适配器
Kimi K2.5/K2.6：真正执行推理的模型
Moonshot API：远程调用模型的HTTP服务
```

因此 `ChatOpenAI` 不是模型本身。它也不只等于OpenAI官方模型；当厂商提供OpenAI兼容接口时，可以通过 `base_url` 和对应API Key调用Kimi等模型。

### 2. SystemMessage能否防止用户覆盖系统指令？

Message角色分离比把所有内容拼成一个字符串更可靠，但不能绝对防止Prompt Injection。正确做法是：

- System Prompt由后端程序创建，不接受前端直接覆盖；
- 用户输入始终放在HumanMessage中；
- 权限、Tool白名单和业务校验由程序执行；
- 不把模型是否“听话”当成安全边界。

“奶奶讲故事绕过规则”一类案例，本质上说明自然语言指令会互相影响，所以敏感规则必须通过代码和权限系统落实。

### 3. AIMessage.text和content有什么区别？

当时把 `content` 猜成“回复大小”是不正确的：

```text
content：模型返回的原始内容，可能是字符串，也可能是结构化content blocks
text：从content中提取纯文本的便捷属性
usage_metadata：输入Token、输出Token、总Token等用量信息
```

AIMessage还可能携带：

```text
tool_calls
invalid_tool_calls
response_metadata
id
```

所以AIMessage不是简单给字符串套壳，而是模型响应的标准协议对象。

### 4. 直接厂商SDK和LangChain有什么区别？

厂商SDK最贴近厂商API，适合只调用单一模型或使用最新私有能力；LangChain在其上提供统一Message、Runnable、Prompt、Tool、Agent和Tracing等组合能力。

LangChain不会自动提高模型智力。它提高的是应用编排、替换模型、观测和复用能力。切换Kimi配置时应集中修改 `create_kimi_model`，但仍需检查新模型对Tool、结构化输出和流式协议的兼容性。

## 9. 本章自测

1. `ChatOpenAI`、`kimi-k2.6`和Moonshot API分别处于哪一层？
2. 为什么`SystemMessage`不能作为真正的权限控制？
3. `AIMessage.text`、`content`、`usage_metadata`分别解决什么问题？
4. 没有绑定Tool时，`tool_calls`为空是否正常？
5. 直接SDK调用已经能工作，为什么复杂Agent项目仍可能使用LangChain？
6. 如果更换模型厂商，哪些代码应该变化，哪些业务代码可以基本保持不变？

看完并运行示例后，先讨论你的理解。你明确说“进入下一章”之后，再学习Runnable。
