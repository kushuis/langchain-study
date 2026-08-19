# 07. create_agent与Agent基本循环

## 本章先记住一句话

```text
大模型负责决策，Tool负责执行，Agent负责维护State并循环调度二者。
```

第6章由我们手写：

```text
调用模型 → 检查tool_calls → 查找并执行Tool
→ 添加ToolMessage → 再调用模型 → 检查是否结束
```

第7章改为：

```python
agent = create_agent(model=model, tools=tools)
result = agent.invoke({"messages": [...]})
```

中间循环没有消失，只是交给了LangChain预制的LangGraph执行。

官方参考：

- [LangChain Agents](https://docs.langchain.com/oss/python/langchain/agents)
- [create_agent API](https://reference.langchain.com/python/langchain/agents/factory/create_agent)
- [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [LangGraph GRAPH_RECURSION_LIMIT](https://docs.langchain.com/oss/python/langgraph/errors/GRAPH_RECURSION_LIMIT)

## 1. 官方Core Agent Loop

下面是LangChain官方的Core Agent Loop：

![LangChain官方Core Agent Loop](https://mintcdn.com/langchain-5e9cc07a/Tazq8zGc0yYUYrDl/oss/images/core_agent_loop.png)

图片来源：[LangChain v1官方发布说明](https://docs.langchain.com/oss/python/releases/langchain-v1)

它对应的图结构可以简化为：

```mermaid
flowchart LR
    START([START]) --> MODEL[model节点]
    MODEL -->|AIMessage没有tool_calls| END([END])
    MODEL -->|AIMessage包含tool_calls| TOOLS[tools节点]
    TOOLS -->|添加ToolMessage| MODEL
```

停止条件不是“Agent觉得差不多了”，而是一个明确的程序判断：

```python
if ai_message.tool_calls:
    # 去tools节点
else:
    # 去END
```

## 2. create_agent到底创建了什么

```python
agent = create_agent(
    model=model,
    tools=DEVICE_TOOLS,
    system_prompt=AGENT_SYSTEM_PROMPT,
)
```

当前LangChain v1中，它返回：

```text
CompiledStateGraph
```

也就是一个已经编译、可以执行的LangGraph状态图。它不是新的大模型，也没有第二个“大脑”。

`create_agent`主要替我们完成：

1. 创建`model`节点；
2. 在内部把Tool绑定到Model；
3. 创建负责执行Tool的`tools`节点；
4. 创建“有Tool Call去tools、没有则结束”的条件边；
5. 创建`tools → model`循环边；
6. 定义基础Agent State；
7. 编译成可`invoke/stream`的Runnable图。

运行：

```bash
python -m lessons.agent_basic_loop --mode graph
```

可以直接看到：

```text
返回类型：CompiledStateGraph
节点：__start__、model、tools、__end__
```

## 3. 为什么传原始Model，不先bind_tools

第6章直接调用Model，所以我们写：

```python
model_with_tools = model.bind_tools(DEVICE_TOOLS)
```

第7章创建Agent时写：

```python
agent = create_agent(
    model=model,
    tools=DEVICE_TOOLS,
)
```

`create_agent`会在内部根据本次可用Tool完成绑定，并让`tools`节点知道如何执行这些Tool。因此这里不需要提前：

```python
model = model.bind_tools(DEVICE_TOOLS)
```

可以记成：

```text
直接调用Model：开发者bind_tools并手写循环
使用create_agent：传入原始Model和Tools，由Agent搭建循环
```

## 4. Agent的输入不是单纯Message列表

直接模型调用：

```python
model.invoke([HumanMessage(...)])
```

Agent调用：

```python
agent.invoke({
    "messages": [
        {"role": "user", "content": "查询设备状态"}
    ]
})
```

原因是Agent输入是一次State更新：

```text
AgentState
└── messages
```

以后State还可能包含：

- 结构化响应；
- 自定义步骤数据；
- Middleware添加的字段；
- `remaining_steps`等运行时管理数据。

当前只需要掌握`messages`。

## 5. Agent的输出为什么也是State

```python
result = agent.invoke({"messages": [...]})
```

返回的不是最后一条`AIMessage`，而是最终State：

```python
{
    "messages": [
        HumanMessage(...),
        AIMessage(tool_calls=[...]),
        ToolMessage(...),
        AIMessage("最终回答"),
    ]
}
```

所以获取最终回答通常写：

```python
final_message = result["messages"][-1]
print(final_message.text)
```

这和直接Model调用不同：

| 调用 | 返回值 |
|---|---|
| `model.invoke(messages)` | 本次模型调用的`AIMessage` |
| `agent.invoke({"messages": ...})` | 整个Agent最终State |

## 6. system_prompt在哪里

```python
agent = create_agent(
    model=model,
    tools=tools,
    system_prompt="你是设备运营助手……",
)
```

`system_prompt`由Agent的model节点在每次模型调用时加入模型请求。它通常不会作为一条普通历史消息保存在最终：

```python
result["messages"]
```

因此本章输出消息序列通常是：

```text
HumanMessage
AIMessage
ToolMessage
AIMessage
```

看不到`SystemMessage`不代表模型没有收到System Prompt。

第4章的`@dynamic_prompt` Middleware也运行在model节点调用模型之前，所以如果Agent循环调用模型两次，动态Prompt也会执行两次。

## 7. 有Tool时Agent如何运行

用户请求：

```text
查询设备DEV-ICM-1024当前状态
```

调用：

```python
result = agent.invoke({"messages": [...]})
```

内部过程：

```text
第1个图步骤：model节点
模型返回AIMessage(tool_calls=[get_device_status])
                    ↓
条件边检查到tool_calls不为空
                    ↓
第2个图步骤：tools节点
执行get_device_status
添加ToolMessage
                    ↓
tools → model固定边
                    ↓
第3个图步骤：model节点
模型读取ToolMessage，生成最终AIMessage
                    ↓
条件边检查到tool_calls为空
                    ↓
END
```

对调用方来说只有一次：

```python
agent.invoke(...)
```

但内部可能发生多次模型调用和多次Tool执行，因此一次Agent调用的Token、费用和耗时不能按“一次模型请求”估算。

## 8. 不需要Tool时如何结束

用户问题：

```text
设备离线是否一定代表患者异常？
```

模型可以直接回答：

```text
model节点
  ↓
AIMessage(tool_calls=[])
  ↓
END
```

消息State只有：

```text
HumanMessage
AIMessage
```

所以Agent不等于“每次都必须调用工具”。是否调用取决于：

- 用户问题；
- System Prompt；
- Tool名称和描述；
- 模型能力；
- `tool_choice`策略；
- Middleware动态暴露的Tool集合。

## 9. create_agent与第6章手写循环

| 能力 | 手写循环 | `create_agent` |
|---|---|---|
| 检查`tool_calls` | 自己写 | 条件边自动处理 |
| Tool name分发 | 自己写白名单 | tools节点根据注册列表处理 |
| 参数校验 | `BaseTool.invoke` | tools节点调用`BaseTool` |
| 生成`ToolMessage` | 自己处理 | 自动处理 |
| 再次调用模型 | 自己写 | `tools → model`边 |
| 多轮Tool调用 | 自己写循环 | 自动循环 |
| State维护 | 自己维护list | LangGraph State |
| Middleware | 自己设计 | Agent Middleware生命周期 |

`create_agent`减少的是通用编排代码，不会替你解决：

- Tool业务逻辑是否正确；
- 权限和租户校验；
- Tool描述是否清晰；
- 模型是否选对Tool；
- 有副作用动作是否需要人工确认；
- 成本、超时和业务降级。

## 10. recursion_limit是什么

Agent可能出现循环：

```text
model → tools → model → tools → model → ……
```

本章调用配置：

```python
config = {
    "recursion_limit": 10,
}
```

它限制的是LangGraph在本次运行中允许执行的最大图步骤数。超过限制仍没有达到END，会抛出：

```text
GraphRecursionError
```

不要混淆：

| 配置 | 限制对象 |
|---|---|
| `recursion_limit` | LangGraph图步骤 |
| `max_retries` | 模型HTTP请求失败重试 |
| `max_concurrency` | batch等并发执行数量 |

生产环境不能只把`recursion_limit`设置得很大。持续循环通常说明：

- Tool结果不能满足模型；
- Tool报错后模型重复调用；
- Prompt和Tool描述冲突；
- 缺少明确停止条件；
- 模型能力不足。

## 11. create_agent会自动保存多轮会话吗

不会。

一次`agent.invoke()`期间，Agent会维护本次State中的完整消息；但下一次独立调用：

```python
agent.invoke({"messages": [新问题]})
```

默认不会自动恢复上一次State。

要实现跨调用的线程级对话记忆，需要后续学习：

- Checkpointer；
- `thread_id`；
- 短期Memory。

因此：

```text
Agent内部维护State
≠ 自动持久化所有历史会话
```

## 12. 与Spring AI ToolCallingAdvisor的对照

第6章手写循环对应Spring AI的User-Controlled Tool Execution。

本章标准循环在开发体验上更接近：

```java
String answer = chatClient.prompt()
        .user("查询设备DEV-ICM-1024状态")
        .tools(new DeviceTools())
        .call()
        .content();
```

Spring AI的`ToolCallingAdvisor`自动处理：

```text
模型请求Tool → ToolCallingManager执行 → ToolResponseMessage回传 → 再调用模型
```

LangChain的`create_agent`自动处理相同的标准Tool循环，但它返回的是LangGraph编译图，因此还自然连接：

- State；
- Checkpointer；
- Store；
- Interrupt；
- Middleware；
- 图节点和条件边。

所以可以做有限类比：

```text
create_agent的基础Tool循环
≈ Spring AI ChatClient + ToolCallingAdvisor
```

但不要认为`ToolCallingAdvisor`就是LangGraph；两者的扩展模型和底层运行机制不同。

## 13. 安全边界没有因为Agent自动化而消失

`create_agent`会自动执行注册的Tool，所以注册什么Tool本身就是授权决策。

对查询类Tool：

- Tool内部校验用户和Tenant；
- 限制查询范围和返回字段；
- 不把数据库连接暴露给模型。

对有副作用Tool：

- 参数二次验证；
- 幂等控制；
- 审计日志；
- 人工审批；
- 必要时在Tool执行前Interrupt。

`create_agent(tools=[delete_all_data])`意味着它可能自动执行这个Tool。不能只依靠Prompt写“请谨慎”。

## 学习讨论补充：create_agent到底自动做了什么

### 1. create_agent返回什么？

它返回编译后的StateGraph执行对象，而不是一个只暴露 `run()` 的普通类。它仍属于Runnable体系，所以具有：

```text
invoke
ainvoke
stream
astream
batch
get_state（配置Checkpointer时）
```

这解释了为什么Agent可以像Chain一样调用，同时又具有图的State、节点和路由能力。

### 2. Agent怎样在tools和end之间选择？

核心判断来自最新AIMessage：

```text
存在tool_calls → 路由到tools节点
不存在tool_calls → 路由到end
```

tools节点执行调用并生成ToolMessage，随后通常再回到model节点。模型可能根据ToolMessage继续调用其他Tool，因此Agent需要循环，而不是固定执行一次。

### 3. 为什么create_agent传原始Model和Tools即可？

因为 `create_agent` 内部负责：

- 给Model绑定Tool Schema；
- 创建model和tools节点；
- 检查AIMessage中的tool_calls；
- 执行Tool并生成ToolMessage；
- 把消息写回State并继续路由。

手动先 `bind_tools` 再传入通常没有必要，也可能让Tool注册关系变得混乱。

### 4. 为什么Agent输入输出是State而不只是Message？

Message只是State最常用的一部分。真实Agent还可能需要：

```text
审批状态
当前任务阶段
检索文档
重试次数
用户选择
中间产物
```

因此 `create_agent.invoke(...)` 输入是State更新，输出也是执行结束时的State。

### 5. system_prompt何时使用？

静态 `system_prompt=` 会在每次模型调用时作为系统指令加入模型上下文；它不等于每轮都作为普通消息无限追加到State。需要根据Runtime、State或Store变化时，应使用动态Prompt Middleware。

### 6. recursion_limit与retry有什么区别？

```text
retry：某个模型/Tool调用失败后重新尝试同一操作
recursion_limit：整张图最多允许执行多少步，防止Agent无限循环
```

提高recursion limit不能修复模型选择错误，只会允许它运行更久；重试也不能解决模型正常返回错误决策的问题。

### 7. create_agent会自动保存多轮记忆吗？

不会。没有Checkpointer时，Agent只在当前一次invoke中维护State。要跨多次调用按 `thread_id` 恢复会话，需要配置Checkpointer；跨thread的长期用户记忆则需要Store和读取/写入逻辑。

### 8. 为什么敏感操作不能只让模型决定？

模型可能误判、被Prompt Injection影响或生成错误参数。扣款、删除、发送、设备配置等Tool必须有程序化权限校验、参数限制、幂等、审批和审计。Agent自动循环只减少编排代码，不会消除安全边界。

## 本章验收问题

看完并运行代码后，请回答：

1. `create_agent()`返回的是什么类型？为什么它仍然是Runnable？
2. `model`节点根据什么条件决定去`tools`还是`END`？
3. `tools`节点完成哪几件事？
4. 为什么创建Agent时传原始Model和Tools，而不是先手动`bind_tools()`？
5. `agent.invoke()`为什么输入和输出都是State，而不是直接的Message？
6. 为什么一次`agent.invoke()`可能产生多次模型API请求？
7. `system_prompt`为什么通常没有出现在最终`result["messages"]`中？
8. `recursion_limit`限制的是模型重试次数吗？
9. `create_agent`会不会自动记住下一次独立调用的历史？
10. `create_agent`自动执行Tool后，为什么权限和人工审批仍然必须由程序控制？
