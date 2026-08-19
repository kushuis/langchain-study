# 03. Runnable与调用配置

## 本章目标

本章不是为了背四个方法，而是理解LangChain为什么可以把Model、Retriever、Tool和处理函数组合成统一管道。

学完需要能够回答：

1. Runnable是什么抽象；
2. `invoke`、`ainvoke`、`batch`、`stream`的执行语义有什么区别；
3. `RunnableConfig`和模型参数有什么区别；
4. 为什么`batch()`不等于模型厂商的Batch API；
5. `AIMessageChunk`为什么可以重新合并成完整消息。

官方参考：

- [LangChain Chat Model调用方式](https://docs.langchain.com/oss/python/langchain/models)
- [Runnable核心API参考](https://reference.langchain.com/python/langchain-core/runnables/base)
- [RunnableConfig参考](https://reference.langchain.com/python/langchain-core/runnables/config/RunnableConfig)

官方当前没有提供一张专门解释Runnable统一接口的原理图。下面的图依据官方接口整理，不冒充官方原图。

## 1. Runnable是什么

可以先把Runnable理解成：

> 一个明确规定输入类型、输出类型，并支持统一执行方式的可运行组件。

例如：

```text
ChatModel    Message列表 → AIMessage
Retriever    查询字符串 → Document列表
Tool         工具参数 → 工具结果
Prompt       参数字典 → PromptValue
```

它们业务含义不同，但都可以暴露统一的运行入口：

```text
invoke      同步执行一个输入
ainvoke     异步执行一个输入
batch       批量执行多个独立输入
stream      流式取得一次执行的输出
```

这是一种“执行协议”，不是说所有组件内部实现都相同。

```mermaid
flowchart TB
    I["一个输入"] --> INV["invoke / ainvoke"]
    IS["多个独立输入"] --> BAT["batch / abatch"]
    INV --> O["一个完整输出"]
    BAT --> OS["多个完整输出"]
    I --> STR["stream / astream"]
    STR --> C["连续输出Chunk"]
```

## 2. 本章的最小LCEL管道

代码构建了：

```python
message_builder | model
```

完整数据流是：

```text
str
 │
 ▼
question_to_messages
 │
 ▼
list[BaseMessage]
 │
 ▼
ChatOpenAI（调用Kimi）
 │
 ▼
AIMessage
```

`question_to_messages`原本只是普通Python函数：

```python
def question_to_messages(question: str) -> list[BaseMessage]:
    ...
```

使用下面的包装后，它成为Runnable：

```python
message_builder = RunnableLambda(question_to_messages)
```

然后用`|`组合：

```python
chain = message_builder | model
```

`|`表示左侧输出成为右侧输入。它属于LangChain Expression Language（LCEL），不是Python或操作系统自动提供的数据管道。

本路线只要求会看懂、会写简单串行组合，不学习复杂LCEL技巧。

## 3. invoke：同步取得完整结果

```python
response = chain.invoke(input)
```

语义：

```text
发起调用
  ↓
当前线程等待
  ↓
完整结果返回
  ↓
继续执行下一行代码
```

适合：

- 命令行脚本；
- 简单后台任务；
- 不需要流式体验的内部调用；
- 当前线程等待可以接受的场景。

`invoke`返回完整`AIMessage`，不是Token流。

## 4. ainvoke：异步取得完整结果

```python
response = await chain.ainvoke(input)
```

它最终仍然返回一个完整`AIMessage`，和`invoke`的主要差别是等待方式。

```text
invoke：等待期间阻塞当前线程
ainvoke：等待期间把执行机会交给事件循环中的其他协程
```

异步不等于：

- 一定更快；
- 自动创建多个模型请求；
- 自动变成流式输出；
- 不需要等待结果。

它适合服务端需要同时等待多个网络I/O的场景。

Java没有必要强行一一类比。可以从“非阻塞等待”理解它，具体到Spring项目通常会涉及`CompletableFuture`或Reactor，但二者运行模型不同。

## 5. batch：批量执行独立输入

```python
responses = chain.batch(
    [input_a, input_b],
    config={"max_concurrency": 1},
)
```

LangChain Chat Model的默认`batch()`通常是在客户端并行发出多次普通请求。

```text
input A ─→ API请求A ─→ output A
input B ─→ API请求B ─→ output B
```

它不是厂商那种“上传大文件，稍后异步取结果”的离线Batch API。

`batch()`返回结果时保持输入顺序。另一个接口`batch_as_completed()`会按完成顺序产出，因此可能乱序，并同时返回原输入索引用于匹配。本章只实践`batch()`。

`max_concurrency`的意义是限制客户端同时发送的请求数量，防止：

- 超过模型API限流；
- 瞬间占满连接池；
- 造成不可控费用；
- 给下游服务带来突发压力。

本项目实际验证时，当前Moonshot账户的RPM配额较低。短时间连续运行invoke、ainvoke并让batch并发两个请求会返回429，因此示例默认使用`max_concurrency=1`。这只能减少并发突发；完整限流方案还需要根据RPM配额控制时间窗口内的总请求数。

## 6. stream：逐块取得一次输出

```python
for chunk in chain.stream(input):
    print(chunk.text, end="")
```

Chat Model的流式返回类型通常是`AIMessageChunk`。

```text
AIMessageChunk("你")
AIMessageChunk("好")
AIMessageChunk("，")
AIMessageChunk("世界")
```

Chunk不保证一个汉字对应一块，也不保证每块都有文本。有些Chunk只携带：

- Message ID；
- Token统计；
- Tool Call的部分参数；
- 结束原因；
- 其他元数据。

因此正式代码不能写成“空文本Chunk就是异常”。

LangChain的`AIMessageChunk`支持相加：

```python
full = chunk if full is None else full + chunk
```

这样既能实时显示，也能在流结束后得到完整消息。

## 7. RunnableConfig是什么

本章配置：

```python
config = {
    "run_name": "lesson03-invoke",
    "tags": ["lesson-03", "kimi"],
    "metadata": {"lesson": 3, "purpose": "runnable-study"},
}
```

它描述“这次运行应该如何被执行、追踪和识别”，不是发送给模型的Prompt。

| 字段 | 作用 |
|---|---|
| `run_name` | Trace中本次运行的名称 |
| `tags` | 用于过滤、分类运行记录，会向子调用传播 |
| `metadata` | 附加业务追踪信息，会向子调用传播 |
| `callbacks` | 接收执行生命周期事件 |
| `max_concurrency` | 控制批量调用最大并发数 |
| `recursion_limit` | 限制复杂Runnable或Graph递归次数 |
| `configurable` | 给提前声明为可配置的字段传入运行时值 |

不要把密钥、完整Prompt、患者信息等敏感内容随意写入metadata，因为Tracing和Callback可能记录这些数据。

## 8. RunnableConfig与模型参数的区别

模型参数：

```python
ChatOpenAI(
    model="kimi-k2.6",
    temperature=1,
    max_tokens=600,
    timeout=30,
    max_retries=2,
)
```

这些参数控制模型请求和HTTP适配器行为。

RunnableConfig：

```python
chain.invoke(
    input,
    config={
        "run_name": "device-question",
        "tags": ["production"],
        "metadata": {"tenant_id": "demo"},
    },
)
```

这些参数控制本次Runnable运行的追踪与执行环境。

特别注意：

```text
max_retries     模型HTTP调用失败后的重试次数
recursion_limit Runnable/Graph允许递归执行的上限
```

两者不能混淆。`recursion_limit`不是网络重试次数。

## 9. 与Spring AI的有限对照

自然对应的只有：

| LangChain | Spring AI | 含义 |
|---|---|---|
| `invoke` | `ChatModel.call` / `ChatClient.call` | 同步取得完整结果 |
| `stream` | `ChatModel.stream` / `ChatClient.stream` | 流式取得结果 |

LangChain的Runnable是多个组件共同遵守的统一执行协议；不要为了类比，硬说Spring AI中的所有组件也实现了同一个Runnable接口。

## 10. 运行代码

建议分别运行：

```bash
python -m lessons.runnable_invocation --mode invoke
python -m lessons.runnable_invocation --mode ainvoke
python -m lessons.runnable_invocation --mode batch
python -m lessons.runnable_invocation --mode stream
```

一次只运行一种模式。连续运行所有模式会在短时间内产生5次真实请求，可能触发当前Kimi账户的RPM限制。

## 学习讨论补充：Runnable、异步与重试

### 1. invoke传入的config只对这一次调用生效吗？

是的：

```python
chain.invoke(input, config=create_config("lesson03-invoke"))
```

这里的config属于本次运行以及它的下游子调用。下一次 `invoke` 不会自动沿用，除非通过 `with_config(...)` 预先给Runnable包装默认配置，或再次显式传入。

### 2. Runnable相当于Java Runnable线程接口吗？

不相当。Java `Runnable` 重点是“一个可在线程中执行、没有返回值的任务”；LangChain Runnable是“具有标准输入输出调用协议的计算组件”：

```text
invoke(input) -> output
ainvoke(input) -> output
batch(inputs) -> outputs
stream(input) -> chunks
```

更接近带泛型输入输出的可组合函数接口，而不是线程接口。LCEL中的 `|` 用于把前一个Runnable的输出连接到后一个Runnable的输入。

### 3. 创建chain以后会自动异步执行吗？

不会。Chain只描述组件连接关系，调用方法决定执行方式：

```text
invoke：同步等待完整结果
ainvoke：异步等待完整结果
stream：同步迭代流式片段
astream：异步迭代流式片段
batch：批量处理多个独立输入，底层可能使用并发优化
```

因此不能把LCEL Chain直接理解成WebFlux。是否异步、是否流式、是否并发是不同维度。

### 4. 为什么model可以with_retry？它也是Runnable吗？

是。ChatModel继承了LangChain的Runnable体系，所以拥有 `invoke`、`ainvoke`、`stream`、`with_retry` 等能力。Retriever、PromptTemplate、BaseTool等也属于Runnable；Message和Document只是数据对象，不是Runnable。

可以用以下方式判断：

```python
isinstance(model, Runnable)
```

或者查看类继承关系和IDE方法定义。

`with_retry` 返回的是包装后的新Runnable：

```python
reliable_model = model.with_retry(stop_after_attempt=3)
```

它只会在调用抛出符合条件的异常时重试，例如超时或临时网络失败；模型正常返回一个错误答案不会触发重试。有副作用的Tool不能随便重试，否则可能造成重复发送、重复扣款等问题。

### 5. batch、max_concurrency与recursion_limit不要混淆

`batch` 表示一批相互独立的输入，不等于Agent循环；实现可能使用线程池并发执行。`RunnableConfig.max_concurrency` 限制该批次并发度，`recursion_limit` 限制图的最大执行步数。通用的“重试次数”不是RunnableConfig固定字段，而通常由 `with_retry` 或Middleware的重试策略配置。

`tags`、`metadata`、`run_name` 主要服务于Callback和Tracing，通常不会改变模型回答；但其中仍不能放API Key或敏感业务数据。

## 11. 本章自测

1. 为什么普通Python函数经过`RunnableLambda`包装后可以和Model通过`|`组合？
2. `ainvoke`和`stream`最根本的区别是什么？
3. `batch()`是否只向模型服务器发送一个HTTP请求？
4. 为什么流式Chunk没有文本也不一定是异常？
5. `max_concurrency`、`max_retries`、`recursion_limit`分别限制什么？
6. `tags`和`metadata`会不会自动成为Prompt的一部分？
7. 为什么不能把患者姓名、病历等信息随意放进RunnableConfig的metadata？

看完并运行后，先讨论你的理解。你明确说“进入下一章”以后，再学习Prompt与Runtime Context。
