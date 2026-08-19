# 第10课：Streaming、Middleware 与 Callback/Tracing

这三个概念分别回答三个问题：

```text
Streaming：执行结果怎样逐步返回给调用方？
Middleware：Agent执行流程可以在哪里被拦截、修改或阻止？
Callback/Tracing：怎样旁路记录执行过程，而不改变业务结果？
```

Spring/Java开发者可以先建立一个不完全等价的对应关系：

```text
Streaming  ≈ WebFlux Flux / SSE数据流
Middleware ≈ Advisor + Filter + Interceptor + Around AOP
Callback   ≈ 事件监听器 + Micrometer Observation
Tracing    ≈ 一次请求下的Trace和多个Span
```

## 1. invoke和stream的区别

`invoke` 等到整个Agent执行结束后返回最终 State：

```python
result = agent.invoke(inputs)
```

假设Agent执行了：

```text
模型判断 → Tool查询 → 模型生成答案
```

调用方只能在最后一次性得到结果。

`stream` 返回一个同步迭代器：

```python
for part in agent.stream(inputs, stream_mode="updates", version="v2"):
    print(part)
```

每出现一个可流式事件，循环就处理一次，不需要等完整Agent结束。

注意：**stream不等于异步。**

- `stream()`：同步迭代器，当前线程在等待下一个chunk时仍会阻塞；
- `astream()`：异步迭代器，配合 `async for`；
- Streaming解决“逐步返回”；
- async解决“等待期间是否占用当前执行线程”。

这和Java非常相似：返回多个元素不代表内部一定由多个线程执行。

## 2. Agent最重要的三种Stream Mode

LangChain官方把Agent常用流分成三种：

| stream_mode | 返回内容 | 典型前端展示 |
|---|---|---|
| `updates` | 每个Agent步骤产生的State更新 | 正在思考、正在调用工具、工具完成 |
| `messages` | 模型消息/Token片段和metadata | 打字机式回答、Tool Call JSON片段 |
| `custom` | Tool或节点主动发送的自定义数据 | 查询进度20%、已处理80条记录 |

官方说明见 [LangChain Streaming](https://docs.langchain.com/oss/python/langchain/streaming)。

### 2.1 updates：看Agent走到哪一步

一个调用一次Tool的Agent通常产生：

```text
model → tools → model
```

代码：

```python
for part in agent.stream(
    inputs,
    stream_mode="updates",
    version="v2",
):
    print(part["data"])
```

事件大致是：

```python
{"model": {"messages": [AIMessage(tool_calls=[...])]}}
{"tools": {"messages": [ToolMessage(...)]}}
{"model": {"messages": [AIMessage("最终回答")]}}
```

`updates` 返回的是节点对 State 的增量更新，不是模型逐字Token。

### 2.2 messages：看模型输出片段

```python
for part in agent.stream(
    inputs,
    stream_mode="messages",
    version="v2",
):
    message_chunk, metadata = part["data"]
```

其中：

- `message_chunk`：模型Token、消息片段、Tool Call参数片段或ToolMessage；
- `metadata`：来源节点、执行步骤、模型信息等。

常用来源字段：

```python
metadata["langgraph_node"]  # model或tools
metadata["langgraph_step"]
```

不要假定一个chunk一定有文本。它也可能包含：

- 空文本但有usage metadata；
- 推理内容；
- Tool Call名称片段；
- Tool参数JSON片段；
- 完成原因。

这也是为什么前面学习流式调用时，空chunk不能直接当作无效数据丢弃。

### 2.3 custom：业务自己定义进度协议

Tool中：

```python
@tool
def inspect_device_status(device_id: str, runtime: ToolRuntime) -> str:
    runtime.stream_writer({
        "event": "device_check_progress",
        "progress": 20,
        "device_id": device_id,
    })
    ...
    runtime.stream_writer({
        "event": "device_check_progress",
        "progress": 100,
        "device_id": device_id,
    })
    return "设备在线"
```

调用方：

```python
for part in agent.stream(
    inputs,
    stream_mode="custom",
    version="v2",
):
    send_sse_to_frontend(part["data"])
```

`custom` 数据不是模型生成的，而是应用程序确定性发送的。生产环境最好设计稳定事件协议：

```json
{
  "event": "device_check_progress",
  "task_id": "task-1001",
  "stage": "query_completed",
  "progress": 100
}
```

不要把终端日志字符串直接当成前端协议。

## 3. 为什么统一使用version="v2"

旧版v1返回格式会随着单模式、多模式和subgraph选项变化。当前v2统一为：

```python
{
    "type": "updates" | "messages" | "custom",
    "ns": (),
    "data": ...,
}
```

- `type`：流类型；
- `ns`：子图命名空间，当前顶层Agent通常为 `()`；
- `data`：不同流模式的实际载荷。

多个模式也保持相同结构：

```python
for part in agent.stream(
    inputs,
    stream_mode=["updates", "messages", "custom"],
    version="v2",
):
    if part["type"] == "messages":
        ...
    elif part["type"] == "updates":
        ...
    elif part["type"] == "custom":
        ...
```

## 4. 从Agent到前端的真实Streaming链路

```mermaid
sequenceDiagram
    participant Browser as 浏览器
    participant API as Python/Java API
    participant Agent as LangChain Agent
    participant Model as Kimi
    participant Tool as Device Tool

    Browser->>API: POST /agent/run
    API->>Agent: astream(...)
    Agent->>Model: 第一次模型请求
    Model-->>Agent: tool_call chunks
    Agent-->>API: messages/updates事件
    API-->>Browser: SSE事件
    Agent->>Tool: 查询设备
    Tool-->>API: custom进度20%
    API-->>Browser: SSE进度事件
    Tool-->>Agent: ToolMessage
    Agent-->>API: tools update
    Agent->>Model: 第二次模型请求
    Model-->>Agent: 最终Token chunks
    Agent-->>API: messages事件
    API-->>Browser: SSE文本事件
```

LangChain只负责生成Python流事件，不会自动替你建立浏览器SSE或WebSocket。HTTP层仍要由FastAPI、Spring WebFlux等框架完成。

## 5. Middleware：改变或控制Agent生命周期

Middleware不是模型可选择的Tool。它由程序配置，并在固定生命周期位置执行。

官方主要Hook：

```text
before_agent：每次invoke开始前执行一次
before_model：每次模型调用前执行
wrap_model_call：包裹每次真实模型调用
after_model：每次模型返回后执行
after_agent：整个Agent结束后执行一次
wrap_tool_call：包裹每次Tool执行
dynamic_prompt：模型调用前生成System Prompt
```

本课的执行顺序：

```text
before_agent
  before_model
    wrap_model_call:before
      第一次模型调用
    wrap_model_call:after
  after_model

  Tool执行

  before_model
    wrap_model_call:before
      第二次模型调用
    wrap_model_call:after
  after_model
after_agent
```

Middleware可以：

- 读取或更新 State；
- 修改 System Prompt和模型请求；
- 根据角色过滤可见Tools；
- 模型失败后重试或切换备用模型；
- Tool执行前做权限校验；
- 裁剪或摘要历史消息；
- 阻止危险操作并提前结束。

### node风格和wrap风格

Node风格：

```python
@before_model
def before_model_hook(state, runtime):
    return {"some_state_field": "new value"}
```

它像额外图节点，返回字典后由State reducer合并。

Wrap风格：

```python
@wrap_model_call
def around_model(request, handler):
    before()
    response = handler(request)
    after()
    return response
```

它像Filter/AOP。忘记调用 `handler(request)`，真实模型就不会执行。

## 6. Callback：旁路观测，不控制业务

Callback通过 `RunnableConfig` 传入：

```python
config = {
    "callbacks": [LessonTracingCallback()],
    "tags": ["lesson10", "device-agent"],
    "metadata": {"business_scene": "device-status-demo"},
    "run_name": "lesson10-device-status",
}

agent.invoke(inputs, config=config)
```

常见事件：

```text
on_chat_model_start
on_llm_new_token
on_llm_end
on_llm_error
on_tool_start
on_tool_end
on_tool_error
on_retriever_start
on_retriever_end
```

Callback适合：

- 记录耗时和Token；
- 统计模型和Tool调用次数；
- 记录run_id；
- 接入日志、指标、APM或Tracing系统；
- 在本地调试执行顺序。

设计上应让Callback保持“旁路观测”：Callback失败不应该改变扣款、设备修改等核心业务结果，也不要在Callback中偷偷修改Agent State。

## 7. Middleware与Callback怎么区分

| 问题 | Middleware | Callback |
|---|---|---|
| 是否属于执行控制链 | 是 | 否，旁路通知 |
| 能否修改请求/State | 可以 | 不应该 |
| 能否阻止Tool | 可以 | 不应该 |
| 是否适合权限校验 | 适合 | 不适合 |
| 是否适合统计耗时 | 可以但不是首选 | 适合 |
| Java类比 | Filter/Interceptor/Advisor | Listener/Observation |

一句话：

```text
Middleware决定“怎么执行”；Callback记录“执行了什么”。
```

## 8. Callback、Tracing与LangSmith的关系

Callback是一种本地生命周期接口；Tracing是把一次Agent调用组织成父子运行链路；LangSmith是LangChain官方的可视化观测平台。

典型Trace：

```text
Agent run
├── Model run 1
├── Tool run: inspect_device_status
└── Model run 2
```

如果以后要接入LangSmith，可配置：

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY="..."
export LANGSMITH_PROJECT="langchain-study"
```

本课不要求注册LangSmith，也不会上传Trace，只使用本地Callback理解机制。官方接入说明见 [Trace LangChain applications](https://docs.langchain.com/langsmith/trace-with-langchain)。

生产环境要注意Trace可能包含Prompt、Tool参数、用户信息和模型输出。必须进行脱敏、权限控制、采样和数据保留设计，不能把API Key或医疗隐私写入tags/metadata。

## 9. Streaming生产注意事项

### 9.1 客户端断开

浏览器关闭后，要考虑是否取消Agent任务。普通问答可以取消；扣款或设备配置等任务不能仅因为SSE断开就随意中止，需要独立任务状态和幂等控制。

### 9.2 慢消费者与背压

如果模型每秒产生100个chunk，而前端每秒只能处理10个，服务端需要缓冲、合并Token或限速，不能无限堆积内存。

### 9.3 不要只拼接text

`messages` 流还包含Tool Call、metadata、usage和结束信息。前端协议应该区分：

```text
text_delta
tool_started
tool_finished
progress
error
completed
```

### 9.4 错误也是流协议的一部分

HTTP已经返回200并开始SSE后，后续异常不能再改成HTTP 500。需要发送结构化错误事件，然后正常关闭流。

## 10. 运行本课

```bash
# 模型输出片段
python -m lessons.streaming_middleware_tracing --mode tokens

# model -> tools -> model步骤
python -m lessons.streaming_middleware_tracing --mode updates

# Tool自定义业务进度
python -m lessons.streaming_middleware_tracing --mode custom

# Middleware生命周期和本地Callback
python -m lessons.streaming_middleware_tracing --mode lifecycle

# Fake Model测试，不消耗Token
pytest -q tests/test_10_streaming_middleware_tracing.py
```

## 学习讨论补充：Streaming与三种生命周期能力

### 1. Streaming到底是什么意思？

Streaming表示任务尚未全部结束，就把已经产生的部分结果持续交给调用方：

```text
invoke：等待5秒 → 一次得到完整结果
stream：第1秒得到一部分 → 第2秒再得到一部分 → ... → 完成
```

`stream()` 是同步迭代，等待下一个事件时会阻塞当前执行流程；`astream()` 是异步迭代，可以在等待I/O时让事件循环处理其他任务。Streaming解决“逐步返回”，async解决“等待方式”，两者不是同一概念。

LangChain产生stream也不代表浏览器自动获得流式体验。后端还要用SSE、WebSocket或流式HTTP把事件逐步发送；如果先收集成List再返回JSON，前端仍然是非流式。

### 2. updates是不是逐个返回HumanMessage和AIMessage？

不是。`updates` 表示每个图节点执行完成后，对State产生的增量更新：

```text
model节点完成 → {model: {messages: [AIMessage(tool_calls=...)]}}
tools节点完成 → {tools: {messages: [ToolMessage(...)]}}
model节点完成 → {model: {messages: [AIMessage(最终答案)]}}
```

因为Agent节点经常更新messages，所以表面看起来像“逐Message返回”；但它也可以更新approved、current_step等其他State字段。初始HumanMessage是输入State，不一定作为独立update出现。

### 3. 为什么updates不能逐Token展示？

模型生成整段回答属于一次model节点执行。`updates` 通常等这个节点结束后才得到完整AIMessage；`messages` 在model节点尚未结束时，就持续返回AIMessageChunk、Tool Call参数片段和metadata。

```text
messages："设备" → "当前" → "在线"
updates：model节点完成 → AIMessage("设备当前在线")
```

### 4. messages metadata有什么用？

它用于识别chunk来源和执行位置，例如 `langgraph_node`、`langgraph_step`。多模型、子Agent场景中，可以只向前端展示最终回答节点的Token，而不暴露内部摘要或分类模型输出。

空chunk也不一定无效，它可能携带Tool Call片段、usage、finish reason、推理块或response metadata。

### 5. custom只表示进度吗？

不是。custom是业务代码通过 `runtime.stream_writer()` 主动发送的任意应用事件，进度只是常见形式。它可以表示文件完成、等待审批、任务重试等。数据由程序确定性产生，不是模型生成。

### 6. Tool、Middleware与Callback再次区分

```text
Tool：提供“Agent能做什么”，通常由模型通过tool_calls选择；
Middleware：控制“执行前后必须经过什么”，由程序自动运行，可以修改或阻止；
Callback：旁路记录“执行了什么”，用于日志、指标和Trace，不应改变业务结果。
```

例如：

```text
Tool：修改设备配置
Middleware：执行前检查医生权限并要求审批
Callback：记录Tool名称、耗时、run_id和成功失败
```

### 7. before_model为什么可能执行两次？

调用一次Tool的Agent通常是：

```text
before_model → model产生tool_calls
→ Tool执行
→ before_model → model根据ToolMessage生成答案
```

所以会执行两次。准确规则不是固定两次，而是Agent实际调用模型几次，`before_model` 就执行几次。

### 8. Tracing为什么不能随便记录敏感信息？

Trace可能上传到外部平台、被开发运维人员查看、导出或长期保存。API Key、患者身份、原始心电数据、Token等必须脱敏或禁止记录，并配置访问权限、采样和保留期限。

最终记忆：

```text
updates：Agent执行到了哪一步
messages：模型在这一步中正在输出什么
custom：业务代码还想主动告诉调用方什么

Middleware：决定怎么执行
Callback：记录执行了什么
```

## 11. 本章自测

1. `stream()` 与 `astream()` 分别解决什么问题？Streaming是否必然异步？
2. `updates`、`messages`、`custom` 三种模式分别返回什么？
3. 为什么 `updates` 不能用于逐Token展示最终回答？
4. `messages` 返回的metadata有什么作用？
5. 为什么空的message chunk不一定是无效数据？
6. `runtime.stream_writer()` 产生的数据由模型生成吗？
7. Middleware与Tool的区别是什么？
8. Middleware与Callback最核心的区别是什么？
9. 一个调用一次Tool的Agent，`before_model`通常会执行几次？为什么？
10. 为什么不能把医疗隐私、API Key直接放进Tracing metadata？

## 12. 官方资料

- [LangChain：Streaming](https://docs.langchain.com/oss/python/langchain/streaming)
- [LangGraph：Streaming](https://docs.langchain.com/oss/python/langgraph/streaming)
- [LangChain：Custom middleware](https://docs.langchain.com/oss/python/langchain/middleware/custom)
- [LangChain：Prebuilt middleware](https://docs.langchain.com/oss/python/langchain/middleware/built-in)
- [LangSmith：Trace LangChain applications](https://docs.langchain.com/langsmith/trace-with-langchain)
