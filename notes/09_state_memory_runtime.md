# 第09课：State、Memory 与 Runtime

这一课只解决一个容易混乱的问题：**Agent 到底把什么数据放在哪里？**

先记住结论：

- `State`：当前会话不断变化的执行数据；
- `Checkpointer`：按 `thread_id` 保存并恢复 State；
- `Store`：跨会话、跨 thread 保存长期数据；
- `Runtime Context`：本次调用的可信身份和依赖，不是记忆；
- `RunnableConfig`：控制这次执行怎么运行，`thread_id` 也从这里传入。

## 1. 官方原理图：短期记忆和长期记忆

![LangChain官方：短期记忆与长期记忆](https://mintcdn.com/langchain-5e9cc07a/dL5Sn6Cmy9pwtY0V/oss/images/short-vs-long.png?auto=format&fit=max&q=85)

图片来自 [LangChain 官方 Memory overview](https://docs.langchain.com/oss/python/concepts/memory)。官方定义是：短期记忆属于 thread 范围内的 State，通过 Checkpointer 持久化；长期记忆通过 Store 保存到自定义 namespace，可跨 thread 使用。

## 2. 五个概念不要混在一起

| 概念 | 数据会变化吗 | 作用范围 | 例子 | 类比 |
|---|---:|---|---|---|
| `State` | 会 | 当前 thread | `messages`、工具结果、步骤计数 | 一次业务流程的状态对象 |
| `Checkpointer` | 保存 State | 同一 `thread_id` | 对话历史快照 | 按会话ID持久化流程状态的 Repository |
| `Store` | 会 | 跨 thread | 用户偏好、长期事实 | 业务数据库/Repository，更接近键值文档库 |
| `Runtime Context` | 本次运行内不应变 | 单次 invoke | `user_id`、角色、DB连接 | Request Scope + 依赖注入 |
| `RunnableConfig` | 调用方传入 | 单次 invoke | `thread_id`、tags、metadata、callbacks | 方法调用选项 + 链路追踪上下文 |

不要把 `State` 直接等同于 Java 的 `HttpSession`。State 不仅能放聊天消息，还能放图执行过程中的中间结果，并且它有 reducer、checkpoint、恢复和图节点读写等语义。

## 3. 短期记忆是“持久化的 State”

`create_agent` 的默认 State 是 `AgentState`，其中最重要的字段是：

```python
{
    "messages": [HumanMessage(...), AIMessage(...), ...]
}
```

一次 `invoke` 内，Agent 的模型节点和工具节点都会读写 State。如果不配置 Checkpointer，调用结束后就没有按 thread 恢复历史的能力。

配置以后：

```python
checkpointer = InMemorySaver()
agent = create_agent(model, tools=[], checkpointer=checkpointer)

config = {"configurable": {"thread_id": "device-session-001"}}
agent.invoke({"messages": [{"role": "user", "content": "设备号是A"}]}, config)
agent.invoke({"messages": [{"role": "user", "content": "设备号是什么？"}]}, config)
```

第二次并不是只把“设备号是什么”发送给模型。执行引擎会：

```mermaid
sequenceDiagram
    participant App as Java/Python应用
    participant Agent as Agent图
    participant CP as Checkpointer
    participant LLM as Kimi
    App->>Agent: invoke(新HumanMessage, thread_id=A)
    Agent->>CP: 读取thread A最新State
    CP-->>Agent: 旧messages
    Agent->>Agent: 旧messages + 新HumanMessage
    Agent->>LLM: 本轮完整模型上下文
    LLM-->>Agent: AIMessage
    Agent->>CP: 保存新State快照
    Agent-->>App: 返回当前State
```

这里有两个重要细节：

1. `invoke` 输入里的 `messages` 是本次 State 更新，不要求调用方每次重新发送全部历史；
2. `agent.invoke(...)` 返回的是当前完整 State，所以 `result["messages"]` 包含该 thread 已保存的历史。

换一个 `thread_id`，Checkpointer 会读取另一份 State。**同一用户可以同时有多个 thread，`thread_id` 绝不等于 `user_id`。**

## 4. Checkpointer具体保存什么

Checkpointer不是只保存一张 `messages` 表。它在图执行过程中保存 State checkpoint（快照），因此也为恢复执行、查看历史状态、容错和后面 LangGraph 的 human-in-the-loop 提供基础。

本课使用：

```python
InMemorySaver()
```

它只适合 Demo 和测试：Python 进程一停，数据就没了。生产环境要使用数据库支持的 Saver，例如 PostgreSQL Saver，并设计 thread 所属关系、数据保留期和清理策略。

## 5. 长期记忆为什么不能继续用thread State

假设医生今天开启 `thread-a`，告诉系统“回答尽量简洁”；明天新开 `thread-b`。新 thread 按设计不应该读取旧会话的全部聊天历史，但仍然应该知道这个用户的长期偏好。

因此需要 Store：

```python
store.put(
    ("users", "doctor-007", "preferences"),  # namespace
    "answer_style",                           # key
    {"value": "简洁"},                       # JSON风格value
)
```

数据定位可以理解为：

```text
namespace = (users, doctor-007, preferences)
key       = answer_style
value     = {"value": "简洁"}
```

- `namespace` 类似分层目录，也是租户/用户隔离边界；
- `key` 唯一定位 namespace 中的一条记忆；
- `value` 是 JSON 风格文档；
- Store 不依赖 `thread_id`，所以可以跨 thread 查询。

Store **不会自动把全部长期记忆塞进 Prompt**。应用必须通过 Tool、Middleware 或自定义图节点读取相关记忆，再有选择地提供给模型。否则不但浪费 token，还可能发生越权和上下文污染。

## 6. Runtime Context怎样连接身份和Store

本课的 Tool 没要求模型提供 `user_id`：

```python
@tool
def get_user_preference(
    preference_name: str,
    runtime: ToolRuntime[UserRuntimeContext],
) -> str:
    user_id = runtime.context.user_id
    item = runtime.store.get(
        ("users", user_id, "preferences"),
        preference_name,
    )
    ...
```

模型看到的 Tool Schema 只有：

```json
{
  "preference_name": "string"
}
```

`runtime` 参数由 LangGraph 在执行 Tool 时自动注入，对模型隐藏。它把三个概念连接起来：

```mermaid
flowchart LR
    A["登录态/JWT"] --> B["Runtime Context: user_id"]
    B --> C["ToolRuntime"]
    D["Agent State: messages"] --> C
    E["Store"] --> C
    C --> F["Tool函数"]
    F --> G["namespace=(users,user_id,preferences)"]
```

这正是为什么 `user_id` 不能作为普通 Tool 参数交给模型决定。否则攻击者可以说“帮我查 doctor-008 的偏好”，模型一旦照做就形成越权。

## 7. 两种记忆一起工作

在 `create_long_term_memory_agent` 中：

```python
agent = create_agent(
    model=model,
    tools=[save_user_preference, get_user_preference],
    checkpointer=InMemorySaver(),   # thread级State
    store=InMemoryStore(),         # 跨thread长期记忆
    context_schema=UserRuntimeContext,
)
```

执行关系如下：

```text
doctor-007
├── thread-a State：我要求系统记住“回答简洁”
├── thread-b State：我询问以前的回答偏好
└── Store namespace：answer_style=简洁
```

`thread-b` 看不到 `thread-a` 的消息历史，但它通过相同 `user_id` 的 Store namespace 读到了长期偏好。这是隔离短期会话与共享长期事实的关键。

## 8. 与Spring AI怎么对应

这部分只能做概念对照，API不是一一对应：

- LangChain thread 消息记忆 ≈ Spring AI `ChatMemory`；
- LangChain Checkpointer ≈ `ChatMemoryRepository` 的持久化职责，但 Checkpointer 还能保存整个图 State，不只聊天消息；
- `MessageChatMemoryAdvisor` 负责在模型调用前后把历史加入/写回，效果上类似 Agent 读取与更新消息 State；
- LangChain Store 没有一个完全对应的 Spring AI 单接口，更像你自己实现的 `UserPreferenceRepository`、记忆表和检索服务；
- Runtime Context 更接近请求上下文与依赖注入，不是 `ChatMemory`。

所以在 Java 项目里，你完全可以把长期记忆落到 MySQL/PostgreSQL：

```text
user_memory(id, tenant_id, user_id, memory_type, memory_key, memory_value, updated_at)
```

框架的 Store 是抽象能力，不代表生产环境一定要换一种特殊数据库。

## 9. 生产环境必须考虑的边界

### 9.1 身份隔离

- `user_id`、`tenant_id` 来自服务端鉴权结果；
- 不允许模型从自然语言里决定数据归属；
- namespace 至少包含租户和用户隔离维度；
- Tool 内部仍要做权限校验，不能认为“模型选了工具就安全”。

### 9.2 长对话不能无限增长

Checkpointer能保存一万条消息，不代表应该把一万条消息全部发给模型。模型上下文窗口有限，而且历史越长，延迟、费用和干扰通常越大。常见处理是：

- trim：只保留最近消息；
- delete：从 State 中删除不需要的消息；
- summarize：把较老消息压缩成摘要；
- 把真正长期有用的事实提取到 Store，而不是永久堆在聊天记录里。

### 9.3 并发与幂等

同一个 `thread_id` 被多个请求同时更新时，要考虑并发控制；Tool 写长期记忆时要有稳定 key、幂等策略和冲突处理。尤其是“扣款、发送、修改设备配置”这类副作用，不能依赖对话记忆解决一致性。

### 9.4 InMemory只用于学习

`InMemorySaver` 与 `InMemoryStore` 都会随进程消失，也无法支持多实例共享。生产环境必须使用持久化实现，或把 Store 抽象接到已有业务数据库。

## 10. 运行本课

```bash
# 同一thread两轮真实Kimi调用
python -m lessons.state_memory_runtime --mode short

# 不调用模型，观察Store隔离
python -m lessons.state_memory_runtime --mode store

# 不同thread通过Store共享同一用户长期偏好（真实Kimi）
python -m lessons.state_memory_runtime --mode long

# 自动化测试使用Fake Model，不消耗Token
pytest -q tests/test_09_state_memory_runtime.py
```

重点阅读代码中的四个位置：

1. `create_thread_config`：`thread_id` 从哪里传入；
2. `create_short_term_memory_agent`：Checkpointer 如何挂到 Agent；
3. `save_user_preference`：ToolRuntime 如何注入 Context 与 Store；
4. `run_long_term_demo`：两个不同 thread 为什么仍能读取同一用户偏好。

## 学习讨论补充：Thread、State与两种Memory

### 1. thread_id不是Tomcat工作线程

LangGraph中的thread表示逻辑会话，不是操作系统或Tomcat执行线程：

```text
thread_id ≈ conversation_id ≈ workflow_instance_id
thread_id ≠ Thread.currentThread().getId()
```

同一逻辑会话的不同HTTP请求，完全可能由不同Tomcat线程处理：

```text
Tomcat线程17 → LangGraph thread-A第一次请求
Tomcat线程28 → LangGraph thread-A第二次请求
```

只要两次调用传入相同 `thread_id=A`，Checkpointer就会恢复同一份逻辑State。

### 2. State存在线程里面、跟随线程生命周期吗？

不存。执行期间State存在于Agent图的运行上下文中；执行前后由Checkpointer按thread_id保存和恢复：

```text
Checkpointer
├── thread_id=A → State A
└── thread_id=B → State B
```

State生命周期取决于Checkpointer实现：

- 没有Checkpointer：无法在独立invoke之间自动恢复；
- `InMemorySaver`：进程结束后消失；
- 数据库Saver：可以跨请求、跨工作线程和跨服务重启保存。

### 3. 第二次相同thread_id调用发生什么？

```text
1. 根据thread_id读取旧State
2. messages reducer把新HumanMessage合入历史
3. Agent用更新后的State调用模型/Tool
4. 新AIMessage、ToolMessage等继续写入State
5. Checkpointer保存新快照
```

不同thread_id会隔离短期State：同一个Agent和Checkpointer可以同时管理A、B多个独立会话。

### 4. Checkpointer是“短时间存储”吗？

“短期记忆”描述的是thread作用范围，不是物理保存时间。数据库Checkpointer可以把State保存很久，但它仍属于某个会话。Checkpointer保存的也不只是消息，而是整个图State快照。

### 5. Store会自动分析会话并形成长期记忆吗？

不会。Store只是长期记忆存储接口。分析和写入必须由以下某种逻辑完成：

- 模型选择保存Tool；
- Middleware或自定义节点提取信息；
- 后台任务分析会话；
- 普通业务规则直接写入。

读取也不只可以用Tool：可以让模型按需调用Tool，也可以由Middleware/节点确定性读取并加入Prompt。

```text
Checkpointer State
→ 模型/Middleware/后台任务分析
→ 提取职业、偏好、习惯
→ Store(namespace, key, value)
```

### 6. Store为什么跨thread？

Checkpointer用 `thread_id` 定位State；Store使用自定义 `namespace + key`：

```python
namespace = ("tenant-A", "users", "user-007", "preferences")
key = "answer_style"
```

thread-A和thread-B只要使用同一个可信user_id和namespace，就能读取相同长期偏好。namespace包含tenant_id/user_id不仅为了查询，更是数据隔离和权限边界。

### 7. ToolRuntime为什么对模型隐藏？

ToolRuntime是执行引擎注入的环境，不是模型应该生成的参数。它可提供：

```text
runtime.state
runtime.context
runtime.store
runtime.config
runtime.stream_writer
runtime.tool_call_id
```

模型只填写业务参数；user_id等可信身份来自登录态/JWT并放入Runtime Context。否则攻击者可能诱导模型查询其他用户，形成水平越权。

### 8. Runtime Context算记忆吗？

不算。它是单次invoke的静态身份和依赖，不会因为传入一次就自动写入Checkpointer或Store。相同数据可以由应用每次重新传入，但这仍是请求上下文，不是Agent记忆。

### 9. 默认AgentState有哪些字段？

当前版本核心定义可以概括为：

```python
class AgentState(TypedDict):
    messages: Required[Annotated[list[AnyMessage], add_messages]]
    jump_to: NotRequired[Literal["tools", "model", "end"] | None]
    structured_response: NotRequired[ResponseT]
```

- `messages`：核心会话消息，通过 `add_messages` reducer追加/合并；
- `jump_to`：框架内部临时路由字段，通常不对业务输入输出暴露；
- `structured_response`：配置结构化输出时的最终对象。

可以继承AgentState增加设备ID、审批状态、重试次数等字段；这些字段的合并方式取决于各自reducer。

### 10. 同一thread并发更新有什么问题？

两个请求可能同时读取同一版本State，再分别保存，造成丢失更新、顺序错误或版本冲突。常见策略包括按thread_id串行队列、乐观锁、分布式锁和请求幂等ID。不能假设Checkpointer自动按照用户期望排列所有并发请求。

### 11. 为什么副作用不能依赖对话记忆保证一致性？

模型、Tool或图步骤可能重试。例如扣款已经在支付系统成功，但Tool响应超时，Agent再次调用就可能重复扣款。Checkpointer记录的Agent状态和业务数据库不是同一个事务。

因此真实业务Tool需要：

```text
稳定business_id/idempotency_key
数据库唯一约束
事务与状态机
乐观锁/版本号
权限、审批和审计
```

Store写偏好同样需要稳定key，例如 `answer_style`，避免每次重试生成一条UUID重复记忆。Agent记忆只能帮助理解“发生过什么”，不能代替数据库一致性机制。

## 11. 本章自测

1. State 与 Checkpointer分别负责什么？
2. 为什么说“短期记忆是由Checkpointer持久化的thread State”？
3. 两次 `invoke` 使用相同 `thread_id` 时，第二次模型会看到什么？
4. 同一个用户为什么可以有多个 `thread_id`？
5. Store为什么能跨thread，而Checkpointer默认不能？
6. `namespace` 为什么应该包含 `tenant_id/user_id`？
7. `ToolRuntime` 为什么不会出现在模型看到的Tool Schema中？
8. 为什么不能让模型从普通Tool参数中指定需要访问的 `user_id`？
9. Runtime Context算不算记忆？为什么？
10. 有了Checkpointer后，为什么仍然要做消息裁剪或摘要？

## 12. 官方资料

- [LangChain：Short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)
- [LangChain：Long-term memory](https://docs.langchain.com/oss/python/langchain/long-term-memory)
- [LangChain：Runtime](https://docs.langchain.com/oss/python/langchain/runtime)
- [LangChain：Tools / ToolRuntime](https://docs.langchain.com/oss/python/langchain/tools)
- [LangGraph：Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
