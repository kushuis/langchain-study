# 05. Structured Output（结构化输出）

## 本章先记住一句话

```text
Structured Output = Schema约束 + 模型生成 + 解析 + 程序校验
```

它的目标不是让模型“输出一段看起来像JSON的文本”，而是让应用最终拿到一个可以直接使用、经过类型校验的业务对象。

官方参考：

- [LangChain Models：Structured output](https://docs.langchain.com/oss/python/langchain/models#structured-output)
- [LangChain Agents：Structured output](https://docs.langchain.com/oss/python/langchain/structured-output)
- [ChatOpenAI.with_structured_output API](https://reference.langchain.com/python/langchain-openai/chat_models/base/ChatOpenAI/with_structured_output)
- [Kimi K2.6：Tool Use参数兼容性](https://platform.kimi.com/docs/guide/kimi-k2-6-quickstart)

官方页面目前没有覆盖“Schema到业务对象”全过程的原理图，下面根据官方接口行为整理：

```mermaid
flowchart LR
    INPUT["Message列表"] --> WRAPPER["with_structured_output包装器"]
    SCHEMA["Pydantic Schema"] --> JSON_SCHEMA["JSON Schema / Tool定义"]
    JSON_SCHEMA --> WRAPPER
    WRAPPER --> MODEL["ChatModel"]
    MODEL --> RAW["AIMessage / Tool Call参数"]
    RAW --> PARSER["LangChain解析器"]
    PARSER --> VALIDATE["Pydantic校验"]
    VALIDATE --> OBJECT["RemoteMonitoringEvent对象"]
```

## 1. 为什么不要直接让模型返回JSON字符串

最简单但不可靠的写法是：

```python
response = model.invoke("请返回JSON")
data = json.loads(response.text)
```

模型可能返回：

````text
好的，结果如下：
```json
{"risk_level": "high"}
```
````

这时整段文本不是合法JSON。即使能够`json.loads`，也仍可能存在：

- 缺少必填字段；
- 字段名写错；
- `bool`返回成字符串`"true"`；
- 枚举值超出业务范围；
- 数值超出允许区间；
- 模型额外编造字段。

只在Prompt中写“请严格输出JSON”，属于格式要求，不等于程序约束。

## 2. Pydantic Schema同时承担什么职责

本章定义：

```python
class RemoteMonitoringEvent(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    device_id: str = Field(description="上报事件的设备编号", min_length=1)
    event_type: Literal["AF", "VT", "VF", "OTHER"]
    risk_level: Literal["low", "medium", "high"]
    requires_review: bool
    summary: str = Field(max_length=30)
```

它同时提供：

1. **给模型的格式说明**：LangChain可以把它转换成JSON Schema或Tool参数Schema。
2. **给程序的类型定义**：Python代码通过属性访问字段。
3. **运行时校验**：Pydantic检查必填字段、枚举、长度等规则。

`Field(description=...)`不是普通代码注释。它会成为Schema的一部分，模型能够看到，所以应该写清楚业务语义。

本章还启用了`strict=True`和`extra="forbid"`，分别用于拒绝隐式类型转换和Schema之外的额外字段。Pydantic默认允许部分合理的类型转换；是否启用严格模式应根据业务容错要求决定。

## 3. with_structured_output做了什么

```python
structured_model = model.with_structured_output(
    RemoteMonitoringEvent,
    method="function_calling",
)
```

原来的`model`：

```text
Message列表 -> AIMessage
```

包装后的`structured_model`：

```text
Message列表 -> RemoteMonitoringEvent
```

它仍然是Runnable，可以继续使用：

- `invoke`；
- `ainvoke`；
- `batch`；
- `stream`能力取决于具体结构化策略和模型支持；
- `with_retry`；
- `|`组合。

`with_structured_output`不会修改原来的Model，而是返回一个新的Runnable包装器。这和前面`model.with_retry()`返回新Runnable是同一种包装思想。

## 4. 返回的不是AIMessage

默认`include_raw=False`：

```python
result = structured_model.invoke(messages)
```

`result`直接是：

```python
RemoteMonitoringEvent(
    device_id="DEV-ICM-1024",
    event_type="VT",
    risk_level="high",
    requires_review=True,
    summary="……",
)
```

因此业务代码可以直接使用：

```python
if result.risk_level == "high" and result.requires_review:
    create_review_task(result.device_id)
```

不再需要从`AIMessage.text`中手动截取JSON。

## 5. include_raw=True有什么用

调试阶段可以写：

```python
structured_model = model.with_structured_output(
    RemoteMonitoringEvent,
    method="function_calling",
    include_raw=True,
)
```

返回值变成：

```python
{
    "raw": AIMessage(...),
    "parsed": RemoteMonitoringEvent(...),
    "parsing_error": None,
}
```

三个字段分别表示：

| 字段 | 含义 |
|---|---|
| `raw` | 模型原始`AIMessage`，用于排查厂商响应 |
| `parsed` | 解析和校验成功后的业务对象 |
| `parsing_error` | 解析或校验失败时的异常；成功时为`None` |

默认模式更适合正常业务调用；`include_raw=True`更适合调试、观测或自己设计降级逻辑。

## 6. 三种method不要混淆

`ChatOpenAI.with_structured_output`当前提供三种主要方法：

| method | 原理 | 依赖 |
|---|---|---|
| `json_schema` | 使用模型厂商原生Structured Output | 厂商必须真正支持对应API |
| `function_calling` | 把Schema转成一个人工Tool，读取Tool Call参数 | 模型必须支持Tool Calling |
| `json_mode` | 要求厂商只返回合法JSON | 厂商支持JSON Mode，Prompt仍需说明Schema |

这里的`ChatOpenAI`只是OpenAI兼容协议适配器，底层实际是Moonshot Kimi。不能因为Python类型叫`ChatOpenAI`，就认为Kimi支持OpenAI模型的所有原生能力。

因此本项目显式使用：

```python
method="function_calling"
```

本章只需要知道它会借用Tool参数传递结构化数据。Tool定义、`tool_calls`和Agent工具循环在下一章专门学习。

## 7. 为什么Kimi结构化输出要关闭Thinking

Kimi K2.6默认开启Thinking。Moonshot官方说明：Thinking开启时，`tool_choice`只能是`auto`或`none`。

LangChain的`function_calling`结构化输出为了保证模型提交指定Schema，会强制选择生成的结构化Tool。这和Kimi的限制冲突，服务端会拒绝请求。

所以本课创建模型时使用：

```python
create_kimi_model(thinking="disabled")
```

最终请求体包含：

```json
{
  "thinking": {"type": "disabled"}
}
```

这是**模型厂商参数兼容问题**，不是LangChain结构化输出概念本身要求关闭思考。换成其他模型时，应重新查看对应厂商文档。

## 8. Structured Output不保证业务事实正确

结构化输出能提高的是：

- 字段格式稳定性；
- 类型正确性；
- 枚举和范围约束；
- 下游程序接入便利性。

它不能自动保证：

- 模型没有幻觉；
- 提取内容一定符合原文；
- 医疗判断一定正确；
- 用户拥有相应权限；
- 数据可以直接写入生产数据库。

例如模型返回：

```python
risk_level="high"
```

Pydantic只能证明`high`是允许的枚举值，不能证明患者实际就是高风险。

因此重要业务仍需要：

- 在Prompt中要求“不确定时不要编造”；
- 让Schema能够表达`unknown`或`None`；
- 对关键字段做业务规则校验；
- 医疗、资金、权限等高风险动作进行人工确认。

## 9. Agent中的response_format

直接调用Model时：

```python
structured_model = model.with_structured_output(RemoteMonitoringEvent)
result = structured_model.invoke(messages)
```

使用Agent时：

```python
agent = create_agent(
    model=model,
    tools=[],
    response_format=ToolStrategy(RemoteMonitoringEvent),
)

result = agent.invoke({"messages": [...]})
event = result["structured_response"]
```

区别是：

| 场景 | 返回位置 |
|---|---|
| Model的`with_structured_output` | `invoke()`直接返回业务对象 |
| Agent的`response_format` | Agent State的`structured_response`字段 |

Agent当前主要有两种策略：

- `ProviderStrategy`：使用厂商原生Structured Output；
- `ToolStrategy`：使用Tool Calling完成结构化输出。

当模型通过兼容协议接入、能力Profile不明确时，生产代码最好显式选择已验证的策略，不要仅依赖自动推断。

## 10. 与Java / Spring AI的适度对照

概念上可以这样对应：

```text
Pydantic BaseModel
    ≈ Java DTO + Bean Validation约束

with_structured_output(Schema)
    ≈ 调用模型 + StructuredOutputConverter + DTO反序列化
```

例如Python业务代码：

```python
event: RemoteMonitoringEvent = structured_model.invoke(messages)
```

接近Java中希望得到的效果：

```java
RemoteMonitoringEvent event = chatClient.prompt()
        .user(record)
        .call()
        .entity(RemoteMonitoringEvent.class);
```

这里只类比最终开发体验。不同版本Spring AI在底层是Prompt格式指令、原生Structured Output还是Converter处理，需要结合所用Model和Advisor配置判断。

## 学习讨论补充：Schema、JSON与三种结构化策略

### 1. Schema和JSON有什么区别？

JSON是一份具体数据：

```json
{"device_id": "ICM-1001", "online": true}
```

Schema是描述这类数据应该具有什么字段、类型和约束的规则：

```text
device_id：必填字符串
online：必填布尔值
battery：可选整数，0到100
```

Java中可以近似理解为“JSON实例”与“DTO类定义/校验规则”的区别，但JSON Schema还能表达required、枚举、范围、嵌套结构等约束。

### 2. “厂商支持json_schema”里的厂商是谁？

指提供模型和推理API的大模型厂商，例如OpenAI、Moonshot、Anthropic等。`json_schema` 不只是把Schema写进Prompt，而是通过模型厂商的HTTP API参数把Schema传入，由厂商的推理服务按其原生结构化输出能力处理。

### 3. function_calling、json_mode、json_schema有什么区别？

```text
function_calling：把DTO Schema包装成一个虚拟Tool定义，模型返回Tool参数；
                 LangChain提取参数并用Pydantic校验，不执行真实业务Tool。

json_mode：只要求模型返回合法JSON；Schema通常仍通过Prompt告诉模型，
           能保证“像JSON”，但未必完全符合DTO字段。

json_schema：通过厂商原生API提交Schema，由厂商能力约束输出结构；
             通常约束更直接，但依赖厂商和具体模型支持。
```

无论哪一种，应用侧仍要校验返回结果，也不能认为字段结构正确就代表业务事实正确。

### 4. json_schema是Map、Set那类类型吗？

不是。`json_schema` 是传递和约束输出结构的方式，不代表只能返回Map，也与Java `Set` 没有直接关系。Pydantic类、嵌套对象、数组、枚举等都可以转换为Schema；最终LangChain可以再解析回对应对象。

### 5. function_calling和json_schema应该选哪个？

`function_calling` 兼容范围通常更广，而且可以复用Tool Calling能力；`json_schema` 在厂商原生支持可靠时通常能提供更直接的结构约束。选择取决于模型支持、稳定性测试和业务要求，不是“能自定义所以function_calling永远更好”。两者都能使用自定义DTO Schema。

Spring AI的Structured Output Converter中，Prompt指导模型输出并在应用侧转换的思路更接近Prompt/JSON方式；如果底层模型API支持原生结构化输出，也可以使用更强的厂商能力。不要只看Java返回类型，要看Schema究竟是写入Prompt、包装成Tool，还是通过厂商API提交。

## 本章验收问题

看完代码后，请先回答这些问题，我们再讨论，不急着进入下一章：

1. 为什么“Prompt里要求返回JSON”不等于Structured Output？
2. `RemoteMonitoringEvent`这个Pydantic类同时承担哪三类职责？
3. 默认模式下，`structured_model.invoke()`返回的是`AIMessage`还是业务对象？
4. `include_raw=True`时，`raw`、`parsed`和`parsing_error`分别是什么？
5. `function_calling`和`ProviderStrategy/json_schema`的主要差别是什么？
6. 为什么这个Kimi示例需要关闭Thinking？这是所有模型的统一要求吗？
7. Pydantic校验通过，能否证明模型提取的业务事实一定正确？
8. Model与Agent的结构化结果分别从哪里取得？
