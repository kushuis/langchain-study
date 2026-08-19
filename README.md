# LangChain Study

面向 Java / Spring AI 开发者的 LangChain v1 学习项目。

学习目标不是记忆大量框架 API，而是理解 LangChain 的核心抽象，随后进入 LangGraph，最终将可靠的 Agent 设计应用到 Spring AI 项目。

## 学习顺序

1. LangChain v1 整体架构
2. Model 与 Message（真实Kimi调用）
3. Runnable 与调用配置（invoke / ainvoke / batch / stream）
4. Prompt 与 Runtime Context（动态System Prompt）
5. Structured Output
6. Tool Calling
7. Agent 基本循环
8. Retriever 接入
9. State、Memory 与 Runtime
10. Streaming、Middleware 与 Tracing

## 运行环境

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python lessons/architecture.py
python lessons/model_and_messages.py
python -m lessons.runnable_invocation --mode invoke
python -m lessons.prompt_and_context --mode template
python -m lessons.structured_output --mode model
python -m lessons.tool_calling --mode schema
python -m lessons.agent_basic_loop --mode graph
python -m lessons.retriever_integration --mode retrieve
python -m lessons.state_memory_runtime --mode short
python -m lessons.streaming_middleware_tracing --mode updates
```

每一课包含三部分：

- `notes/`：原理、边界以及与 Spring AI 的适度对照；
- `lessons/`：可以直接运行的最小代码；
- `tests/`：不依赖主观观察的验收测试。
