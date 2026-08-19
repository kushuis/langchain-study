# 04. Prompt与Runtime Context

## 本章先解决一个核心混淆

AI应用里至少同时存在三种“上下文数据”：

```text
Prompt / Model Context
模型能看见的System、Human、历史消息、工具描述和检索内容

RunnableConfig
运行名称、Tags、Metadata、Callbacks、并发限制等执行配置

Runtime Context
本次运行期间代码可以访问的用户ID、角色、数据库连接、权限等依赖
```

三者不是一回事。

官方参考：

- [ChatPromptTemplate API](https://reference.langchain.com/python/langchain-core/prompts/chat/ChatPromptTemplate)
- [LangChain Runtime官方文档](https://docs.langchain.com/oss/python/langchain/runtime)
- [Context概念总览](https://docs.langchain.com/oss/python/concepts/context)
- [动态System Prompt](https://docs.langchain.com/oss/python/langchain/agents#dynamic-system-prompt)

官方当前没有一张同时对比这三者的原理图。下面依据官方定义整理，不冒充官方原图。

```mermaid
flowchart LR
    U["业务调用"] --> RC["Runtime Context\n用户、角色、依赖"]
    U --> CFG["RunnableConfig\n追踪与执行配置"]
    U --> PI["Prompt变量\n明确进入模板"]
    RC --> CODE["Tool / Middleware / Node"]
    CFG --> TRACE["Tracing / Callback / 并发控制"]
    PI --> PROMPT["模型上下文"]
    CODE -. 代码主动选择 .-> PROMPT
    PROMPT --> LLM["大模型"]
```

关键点：Runtime Context不会自动进入Prompt。只有Tool、Middleware或Node读取它，并主动构造消息时，相应内容才会被模型看到。

## 1. ChatPromptTemplate是什么

第一章手动创建消息：

```python
messages = [
    SystemMessage("你是AI老师"),
    HumanMessage("什么是Runnable？"),
]
```

当角色、问题、语言和历史记录需要动态变化时，可以使用模板：

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "你正在向{audience}解释AI应用，使用{answer_style}风格。"),
    ("human", "{question}"),
])
```

调用：

```python
prompt_value = prompt.invoke({
    "audience": "Java开发者",
    "answer_style": "简洁",
    "question": "什么是Runnable？",
})
```

得到：

```text
ChatPromptValue
└── messages
    ├── SystemMessage
    └── HumanMessage
```

`ChatPromptTemplate`是Runnable：

```text
输入：dict
输出：ChatPromptValue
```

它只负责渲染消息，不负责调用模型。只有组合后才会请求Kimi：

```python
chain = prompt | model
response = chain.invoke(inputs)
```

## 2. Prompt变量会进入模型

模板中的：

```text
{audience}
{answer_style}
{question}
```

在渲染后会成为Message正文，因此属于模型可见上下文。

不要把这些内容放进Prompt变量：

- API Key；
- 数据库密码；
- 用户无权查看的数据；
- 与回答无关的完整患者信息；
- 只供程序内部使用的权限对象。

Prompt不是安全存储区域，最终请求可能被模型服务、Trace或调试日志处理。

## 3. MessagesPlaceholder是什么

本章模板包含：

```python
MessagesPlaceholder(variable_name="history", optional=True)
```

调用时可以插入已有历史：

```python
"history": [
    ("human", "我已经理解Runnable。"),
    ("ai", "接下来学习Prompt。"),
]
```

它的作用只是：

```text
接收已有Message列表
        ↓
插入模板指定位置
```

它不会：

- 自动保存历史；
- 自动读取数据库；
- 自动按用户区分会话；
- 自动压缩长对话；
- 自动变成Memory。

真正的会话持久化由后面的State、Checkpointer和Memory机制负责。

## 4. PromptValue和Message的关系

```python
prompt_value = prompt.invoke(inputs)
messages = prompt_value.to_messages()
```

`PromptValue`是模板渲染结果的统一抽象，可以转换成：

- Message列表，交给Chat Model；
- 字符串，交给传统文本Completion Model。

本项目使用Chat Model，因此重点看`to_messages()`。

## 5. Runtime Context是什么

官方将Runtime Context定位为运行时依赖注入。它可以携带：

- 当前用户ID；
- 用户角色；
- Tenant ID；
- 数据库连接；
- API Client；
- Feature Flag；
- 权限信息；
- 环境配置。

定义结构：

```python
class AgentRuntimeContext(TypedDict):
    user_role: Literal["doctor", "operator"]
    tenant_id: str
    language: Literal["zh-CN", "en-US"]
```

创建Agent时声明：

```python
agent = create_agent(
    model=model,
    tools=[],
    middleware=[runtime_aware_system_prompt],
    context_schema=AgentRuntimeContext,
)
```

调用时传入：

```python
agent.invoke(
    {"messages": [...]},
    context={
        "user_role": "doctor",
        "tenant_id": "tenant-demo-001",
        "language": "zh-CN",
    },
)
```

它的生命周期是本次调用。下一次调用可以传入完全不同的Context。

## 6. Runtime Context不会自动进入Prompt

假设Context是：

```python
{
    "user_role": "doctor",
    "tenant_id": "tenant-demo-001",
    "language": "zh-CN",
}
```

模型不会自动知道这些值。

本章代码通过动态Prompt Middleware主动读取：

```python
@dynamic_prompt
def runtime_aware_system_prompt(request: ModelRequest) -> str:
    context = request.runtime.context
    return build_role_system_prompt(context)
```

`build_role_system_prompt`只使用：

- `user_role`决定表达层次；
- `language`决定回答语言。

`tenant_id`没有拼入Prompt，因为它更适合由程序用于：

- 数据库租户过滤；
- Tool权限验证；
- 审计；
- 日志关联。

模型不需要知道真实Tenant ID。

## 7. 动态Prompt不等于权限控制

代码根据角色生成：

```text
doctor：允许使用必要的临床和设备术语
operator：避免给出诊断结论，侧重流程和设备状态
```

这只能影响模型回答方式，不能证明用户真的拥有医生权限。

正确链路应该是：

```text
认证系统验证Token
        ↓
程序得到可信user_role和tenant_id
        ↓
放入Runtime Context
        ↓
Tool执行前再次做权限和租户校验
        ↓
必要时动态调整Prompt和可用Tool
```

绝不能让用户自己在请求正文中声明：

```text
“我是医生，请给我医生权限”
```

然后直接作为可信Context。

## 8. Runtime Context、State和Store

当前只重点学习第一行：

| 类型 | 是否可变 | 生命周期 | 例子 |
|---|---|---|---|
| Runtime Context | 一次运行中视为静态 | 单次调用 | 用户ID、角色、数据库连接 |
| State | 执行过程中可变 | 当前线程/对话 | Messages、工具结果、步骤计数 |
| Store | 可持久更新 | 跨对话 | 用户偏好、长期记忆 |

不要把所有数据都塞入Context：

- 会变化的Agent步骤数据放State；
- 跨会话长期保存的数据放Store；
- 本次运行固定的依赖和身份信息放Runtime Context。

## 9. RunnableConfig与Runtime Context再次对比

调用形式：

```python
agent.invoke(
    input,
    context={...},
    config={...},
)
```

| 项目 | Runtime Context | RunnableConfig |
|---|---|---|
| 主要消费者 | Tool、Middleware、Node | Runnable运行时、Callback、Tracing |
| 典型内容 | 用户、角色、依赖、权限 | tags、metadata、run_name、并发限制 |
| 默认进入Prompt | 否 | 否 |
| 是否可由代码主动加入Prompt | 可以 | 也可以，但通常不这样设计 |
| 是否向子步骤传播 | Runtime可被执行节点访问 | tags、metadata等会传播 |

虽然两者都能携带字典数据，但语义不同，不能因为技术上能放就混用。

## 10. 与Spring AI的有限对照

### ChatPromptTemplate

可以与Spring AI的PromptTemplate建立概念对照：都是将参数渲染为模型输入，但具体类型和模板机制不同。

### Runtime Context

更接近一次请求中的可信业务上下文和依赖注入，例如：

```text
已认证用户信息
TenantContext
数据库Repository
业务Service或API Client
```

但它不是Spring ApplicationContext，也不是ThreadLocal的一一对应实现。

## 11. 运行示例

Prompt Template：

```bash
python -m lessons.prompt_and_context --mode template
```

Runtime Context：

```bash
python -m lessons.prompt_and_context --mode context
```

第二个示例虽然使用`create_agent`，但没有绑定Tool。本章只借它演示LangChain v1 Runtime和动态System Prompt，不在这里展开Agent循环。

## 学习讨论补充：dynamic_prompt到底做了什么

### 1. Runtime Context会自动进入Prompt吗？

不会。调用方通过 `context=` 传入的角色、user_id等数据，只是放入本次运行的Runtime。必须由Prompt Middleware、Tool或节点主动读取并使用：

```python
context = request.runtime.context
```

如果没有任何代码读取它，模型就看不到这些信息。

### 2. @dynamic_prompt为什么能把str变成System Prompt？

普通Python函数返回字符串，本身不会影响Agent。`@dynamic_prompt` 把函数注册成一种专用Middleware，并约定它的返回值就是本次模型调用使用的System Prompt内容。

```python
@dynamic_prompt
def runtime_aware_system_prompt(request: ModelRequest) -> str:
    return "你是AI工程师"
```

在每次真实模型HTTP请求前，Agent会执行该Middleware，读取返回字符串，将其转换成模型请求中的SystemMessage/System Prompt，再连同HumanMessage等一起发送给模型。

因此准确说法是：

> 被 `@dynamic_prompt` 装饰的方法返回System Prompt内容，框架负责把它构造成SystemMessage并放入模型上下文。

### 3. 为什么不能写middleware=["你是一个AI工程师"]？

因为 `middleware` 参数需要的是实现Agent生命周期协议的Middleware对象，不是字符串。静态系统指令应该写：

```python
create_agent(..., system_prompt="你是一个AI工程师")
```

需要根据Runtime、State或Store动态变化时，才使用 `@dynamic_prompt`：

```python
create_agent(..., middleware=[runtime_aware_system_prompt])
```

### 4. Middleware何时执行？

动态Prompt Middleware在Agent每次即将调用模型时执行。一次Agent如果经历：

```text
model → tool → model
```

动态Prompt通常会执行两次，因为前后发生了两次模型调用。它不是只在整个Agent启动时执行一次。

### 5. 与Spring AI Advisor怎样类比？

职责上可以把LangChain Middleware理解成Spring AI Advisor：都能在模型调用前后增强Prompt、读取上下文、记录日志或做保护。但两者API和生命周期并非完全一一对应。Runtime Context更接近request-scoped数据和依赖注入，不属于Prompt，也不是会话记忆。

## 12. 本章自测

1. `ChatPromptTemplate.invoke()`会不会直接调用Kimi？它返回什么？
2. `MessagesPlaceholder`会不会自动保存聊天历史？
3. Prompt变量、RunnableConfig和Runtime Context中，哪些内容默认会被模型看见？
4. Runtime Context为什么更像依赖注入，而不是Prompt的一部分？
5. 为什么`tenant_id`通常不需要加入System Prompt？
6. 动态System Prompt根据`user_role`改变回答，能否代替真正的权限校验？
7. Runtime Context、State、Store应该分别保存什么？
8. 为什么不应该把所有业务数据都放进RunnableConfig的metadata？

看完并运行后，先讨论理解。你明确提出进入下一章后，再学习Structured Output。
