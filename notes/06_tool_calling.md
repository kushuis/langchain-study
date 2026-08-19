# 06. Tool Calling

## 本章先记住一句话

```text
模型只负责决定“调用哪个Tool、传什么参数”；应用程序才负责真正执行Tool。
```

Tool可以连接模型不知道或无权直接访问的能力，例如：

- 数据库和内部业务服务；
- 天气、搜索、地图等外部API；
- 文件系统；
- 计算器和代码执行环境；
- 创建工单、发送消息、退款等业务动作。

官方参考：

- [LangChain Models：Tool calling](https://docs.langchain.com/oss/python/langchain/models#tool-calling)
- [LangChain Tools](https://docs.langchain.com/oss/python/langchain/tools)
- [LangChain ToolMessage API](https://reference.langchain.com/python/langchain-core/messages/tool/ToolMessage)
- [Kimi K2.6：Tool Use参数兼容性](https://platform.kimi.com/docs/guide/kimi-k2-6-quickstart)
- [Spring AI Tool Calling](https://docs.spring.io/spring-ai/reference/api/tools.html)

LangChain官方Model文档给出了相同的基础Tool Calling流程。下面把它展开成与本章代码一一对应的消息过程：

```mermaid
sequenceDiagram
    participant U as 用户
    participant A as Python应用
    participant M as 大模型
    participant T as get_device_status

    U->>A: 查询设备当前状态
    A->>M: Messages + Tool定义
    M-->>A: AIMessage(tool_calls=[name,args,id])
    Note over M,T: 模型没有执行Python函数
    A->>T: 根据白名单找到Tool并传入args
    T-->>A: 查询结果
    A->>M: 原AIMessage + ToolMessage(result, tool_call_id)
    M-->>A: 最终AIMessage
    A-->>U: 自然语言答案
```

## 1. Tool到底是什么

官方将Tool描述为两部分的组合：

```text
Tool = 给模型看的定义 + 给应用执行的函数
```

给模型看的定义包含：

- `name`：工具名称；
- `description`：什么时候应该使用；
- `args_schema`：参数名、类型和说明。

给应用执行的是：

- Python函数或协程；
- 其中可以调用数据库、HTTP API或其他业务代码。

模型只会收到第一部分，不会收到Python源代码、数据库连接或API Key。

## 2. @tool装饰器做了什么

代码：

```python
from typing import Annotated

@tool
def get_device_status(
    device_id: Annotated[str, "完整设备编号，例如DEV-ICM-1024"],
) -> dict[str, Any]:
    """查询指定心电设备当前连接状态、最后上传时间和剩余电量。"""
    ...
```

和前面的`@dynamic_prompt`一样，`@tool`是Python装饰器，不只是添加一个标记。

可以简化理解为：

```python
原始函数 = get_device_status
get_device_status = tool(原始函数)
```

装饰后，`get_device_status`是一个`StructuredTool`对象。LangChain根据：

- 函数名生成Tool name；
- docstring生成description；
- 参数类型注解生成JSON Schema；
- `Annotated`中的文字生成参数description；
- 原函数保存为真正的执行逻辑。

因此`get_device_status`本身也是Runnable，可以：

```python
get_device_status.invoke({"device_id": "DEV-ICM-1024"})
```

## 3. Tool Schema为什么重要

模型看到的大致定义是：

```json
{
  "name": "get_device_status",
  "description": "查询指定心电设备当前连接状态、最后上传时间和剩余电量。",
  "parameters": {
    "type": "object",
    "properties": {
      "device_id": {
        "type": "string",
        "description": "完整设备编号，例如DEV-ICM-1024"
      }
    },
    "required": ["device_id"]
  }
}
```

模型依靠name、description和Schema判断：

1. 用户的问题是否需要这个Tool；
2. 应该从问题中提取哪些参数；
3. 参数使用什么JSON类型。

Tool描述不是写给开发者看的普通注释，它会进入模型上下文。描述模糊会直接导致：

- 选错Tool；
- 不该调用时调用；
- 应该调用时不调用；
- 参数提取错误。

## 4. bind_tools做了什么

```python
model_with_tools = model.bind_tools(
    [get_device_status, get_recent_event_count],
    tool_choice="auto",
)
```

`bind_tools()`会：

1. 将LangChain Tool转换成厂商Tool协议；
2. 在后续模型请求中携带Tool定义；
3. 将厂商返回转换成统一的`AIMessage.tool_calls`。

它不会：

- 立即调用模型；
- 执行Python函数；
- 创建完整Agent；
- 自动循环到最终答案。

它也不会修改原Model，而是返回一个新的Runnable包装器：

```text
原model：Messages -> AIMessage

model.bind_tools(...)：
Messages + 自动附带Tool定义 -> AIMessage（可能包含tool_calls）
```

## 5. tool_choice="auto"是什么意思

```python
tool_choice="auto"
```

表示模型可以：

- 直接回答，不调用Tool；
- 调用一个Tool；
- 在厂商支持时调用多个Tool。

它不是说每次必须调用。

常见选择还有：

```text
auto：模型自行决定
any：必须调用某个Tool
指定Tool名称：必须调用指定Tool
none：不允许调用Tool
```

具体取值和并行调用能力需要查看模型厂商文档。

## 6. 第一次模型调用返回了什么

```python
first_response = model_with_tools.invoke(messages)
```

模型可能返回：

```python
AIMessage(
    content="我来查询设备状态。",
    tool_calls=[
        {
            "name": "get_device_status",
            "args": {"device_id": "DEV-ICM-1024"},
            "id": "get_device_status_0",
            "type": "tool_call",
        }
    ],
)
```

注意：

```text
AIMessage.tool_calls表示模型请求应用执行Tool
不表示Tool已经执行成功
```

普通Tool Calling中，`AIMessage`可能同时存在文本和`tool_calls`；第5章强制结构化输出时，正文通常为空。不要使用`response.text == ""`判断有没有Tool Call，应该检查：

```python
if response.tool_calls:
    ...
```

## 7. 谁来执行Tool

我们的程序根据模型返回的name，从白名单中选择Tool：

```python
registry = {
    "get_device_status": get_device_status,
    "get_recent_event_count": get_recent_event_count,
}

selected_tool = registry[tool_call["name"]]
tool_message = selected_tool.invoke(tool_call)
```

这里传入完整`tool_call`，LangChain会：

1. 使用Schema校验`args`；
2. 执行Python函数；
3. 将返回值序列化；
4. 创建`ToolMessage`；
5. 保留原来的`tool_call_id`。

如果只传参数：

```python
get_device_status.invoke({"device_id": "DEV-ICM-1024"})
```

得到的是函数业务返回值。传入完整Tool Call时：

```python
get_device_status.invoke({
    "name": "get_device_status",
    "args": {"device_id": "DEV-ICM-1024"},
    "id": "call-001",
    "type": "tool_call",
})
```

得到的是用于回传模型的`ToolMessage`。

## 8. ToolMessage为什么必须有tool_call_id

结果示例：

```python
ToolMessage(
    content='{"device_id":"DEV-ICM-1024","online":true}',
    name="get_device_status",
    tool_call_id="get_device_status_0",
)
```

对应关系：

```text
AIMessage.tool_calls[0].id
             =
ToolMessage.tool_call_id
```

如果模型一次请求两个Tool，可能同时存在两个结果。`tool_call_id`告诉模型每个结果对应哪个请求，类似异步请求的Correlation ID。

消息顺序也不能丢：

```text
HumanMessage
AIMessage（包含Tool Call请求）
ToolMessage（包含对应执行结果）
AIMessage（最终回答）
```

不能只把`ToolMessage`单独发回模型，因为模型需要看到它之前发起过哪个调用。

## 9. 为什么还要第二次调用模型

Tool返回的是业务数据：

```json
{
  "online": true,
  "last_upload_at": "2026-08-18 09:30:00",
  "battery_percent": 82
}
```

用户希望看到的是自然语言答案。把`ToolMessage`加入消息历史后再次调用模型：

```python
final_response = model_with_tools.invoke(messages)
```

模型才能生成：

```text
设备DEV-ICM-1024当前在线，最后上传时间为09:30，剩余电量82%。
```

完整过程需要两次模型调用：

```text
第一次：决定是否调用Tool并生成参数
程序：执行Tool
第二次：读取Tool结果并生成最终答案
```

## 10. Tool Calling与第5章Structured Output

第5章：

```text
RemoteMonitoringEvent Schema
        ↓
包装成人工Tool
        ↓
模型用Tool Call参数提交最终结构化结果
        ↓
这个人工Tool没有真正的业务函数需要执行
```

本章：

```text
get_device_status Tool
        ↓
模型请求调用
        ↓
Python真正查询设备服务
        ↓
结果通过ToolMessage返回模型
```

所以两者底层都可能使用Tool Calling协议，但目的不同：

| 场景 | Tool用途 | 是否执行真实业务逻辑 |
|---|---|---|
| Structured Output | 携带结构化最终结果 | 通常不执行 |
| 真正Tool Calling | 获取数据或执行动作 | 执行 |

## 11. 与Spring AI的对应关系

Python：

```python
@tool
def get_device_status(device_id: str) -> dict:
    ...

model_with_tools = model.bind_tools([get_device_status])
```

Spring AI大致对应：

```java
class DeviceTools {

    @Tool(description = "查询指定心电设备当前状态")
    DeviceStatus getDeviceStatus(
            @ToolParam(description = "完整设备编号") String deviceId
    ) {
        return deviceService.getStatus(deviceId);
    }
}

String answer = chatClient.prompt()
        .user("查询设备DEV-ICM-1024当前状态")
        .tools(new DeviceTools())
        .call()
        .content();
```

主要对应关系：

| LangChain | Spring AI |
|---|---|
| `@tool` | `@Tool` |
| `BaseTool` / `StructuredTool` | `ToolCallback` / Method Tool |
| `bind_tools()` | 给ChatModel传Tool定义 |
| 手写Tool循环 | User-Controlled Tool Execution |
| `create_agent`自动循环 | `ChatClient + ToolCallingAdvisor`自动循环 |
| `ToolMessage` | `ToolResponseMessage` |

Spring AI当前的`ChatClient`会通过自动注册的`ToolCallingAdvisor`处理完整循环；直接调用底层`ChatModel`时，Tool请求不会自动执行。这和LangChain“直接Model手写循环、Agent自动循环”的分层非常接近。

## 12. 安全边界

模型生成的Tool name和args都是不可信输入。

### 必须使用Tool白名单

正确：

```python
tool = registered_tools.get(tool_call["name"])
```

危险：

```python
eval(tool_call["name"])(**tool_call["args"])
```

### 权限必须由程序验证

不要让模型提供可信的`tenant_id`或用户权限。正确做法是：

```text
认证系统
  ↓
可信Runtime Context中的user_id / tenant_id
  ↓
Tool内部做租户过滤和权限检查
```

### 有副作用的Tool要额外保护

例如：

- 退款；
- 删除数据；
- 发送通知；
- 创建设备指令；
- 修改患者状态。

应该考虑：

- 人工确认；
- 参数二次校验；
- 幂等键；
- 最大调用次数；
- 超时和重试边界；
- 审计日志。

“模型选择了Tool”不等于“程序必须无条件执行”。

## 学习讨论补充：Tool Calling完整协议

### 1. 一个Tool包含哪几部分？

模型看到的是声明：

```text
name
description
参数名称与描述
参数JSON Schema
```

应用持有的是真正可执行函数。`@tool` 会读取函数签名和docstring，构造BaseTool，使普通函数进入LangChain的Runnable/Tool调用体系。模型不会看到函数源码，也不会自己执行Python代码。

### 2. bind_tools会不会执行Tool或创建Agent？

不会。`model.bind_tools(tools)` 只是把Tool Schema绑定到下一次模型请求，让模型知道有哪些能力。模型可能返回：

```python
AIMessage(tool_calls=[...])
```

这仍然只是“请求调用工具”。真正执行必须由应用代码、ToolNode或 `create_agent` 完成。

### 3. 有tool_calls是否表示Tool执行成功？

不表示。它只说明模型生成了调用意图和参数。后续仍可能发生：

- Tool名称不在白名单；
- 参数校验失败；
- 权限不足；
- 业务函数异常；
- 网络超时；
- 执行成功但响应丢失。

因此不能把 `bool(ai_message.tool_calls)` 当成业务成功标志。

### 4. 多个Tool Call如何返回结果？

一条AIMessage可以包含多个 `tool_calls`。应用可以按策略顺序或并行执行，但必须为每个调用生成对应的ToolMessage：

```text
AIMessage
├── tool_call id=call-1
└── tool_call id=call-2

ToolMessage(tool_call_id=call-1)
ToolMessage(tool_call_id=call-2)
```

`tool_call_id` 用于精确关联请求和结果，不只是记录调用顺序。完成当前AIMessage要求的Tool响应后，再把AIMessage与ToolMessages一起交给模型继续分析。

### 5. 为什么还要第二次模型调用？

第一次模型调用通常只负责决定：

```text
调用哪个Tool
传入什么参数
```

应用执行后得到的是ToolMessage。第二次模型调用负责理解工具结果，并生成自然语言最终答案。如果第二次又返回新的tool_calls，循环还会继续。

### 6. Structured Output借Tool Schema与真实Tool有什么区别？

Structured Output的 `function_calling` 策略借用Tool Schema约束模型返回参数，LangChain通常只解析并校验这份结构，不执行真实业务函数。真实Tool则会访问数据库、调用接口或产生业务结果，可能具有副作用。

### 7. 为什么必须使用Tool白名单？

模型返回的Tool名称和参数都是不可信输入。应用只能从已注册映射中查找并执行：

```python
allowed_tools = {
    "get_device_status": get_device_status,
}
```

不能根据模型输出动态import函数或执行任意方法。即使Tool名称合法，Tool内部仍要进行参数校验、权限认证、幂等和审计。

Spring AI中的Tool Calling自动执行能力可以帮助完成“模型 → Tool → 模型”的循环，但和LangChain一样，自动编排不等于自动安全。

## 本章验收问题

看完并运行代码后，先回答这些问题：

1. 一个Tool包含哪两部分？模型实际能看到哪些内容？
2. `@tool`对普通Python函数做了什么？
3. `bind_tools()`会不会执行Tool或创建Agent？
4. `AIMessage.tool_calls`表示Tool已经执行成功了吗？
5. 为什么必须先把包含Tool Call的`AIMessage`加入历史，再加入`ToolMessage`？
6. `tool_call_id`解决了什么问题？
7. 为什么完整流程通常需要两次模型调用？
8. 第5章的人工结构化Tool和本章真实业务Tool有什么区别？
9. 为什么不能对模型返回的Tool name使用`eval`？
10. LangChain手写Tool循环与Spring AI的哪种执行模式对应？
