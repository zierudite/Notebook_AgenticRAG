"""
将 LangGraph 的异步事件流转换为 FastAPI 兼容的 SSE (Server-Sent Events) 格式。
"""

import json
import logging
from typing import AsyncGenerator, Any, Dict

try:
    from langchain_core.runnables.schema import StreamEvent
except ImportError:
    StreamEvent = Dict[str, Any]

logger = logging.getLogger(__name__)


def create_sse_message(event_type: str, data: Dict[str, Any]) -> str:
    """
    构造标准的 SSE 消息格式。
    格式: "data: {json_payload}\n\n"
    """
    payload = {
        "type": event_type,
        "data": data
    }
    # ensure_ascii=False 确保中文正常显示，不转义为 \uXXXX
    json_str = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
    return f"data: {json_str}\n\n"


async def langgraph_to_sse(
        event_stream: AsyncGenerator[StreamEvent, None],
        include_thoughts: bool = True
) -> AsyncGenerator[str, None]:
    """
    消费 LangGraph 的 astream_events，并将其 yield 为 SSE 格式的字符串。

    Args:
        event_stream: LangGraph graph.astream_events(...) 返回的异步生成器
        include_thoughts: 是否将 Agent 的中间状态（如“正在检索”、“正在评估”）发送给前端

    Yields:
        SSE 格式的字符串 (str)
    """
    try:
        async for event in event_stream:
            event_kind = event.get("event")
            node_name = event.get("name", "unknown_node")

            # 1. 捕获 LLM 的流式 Token 输出 (核心)
            # 注意：不同版本的 LangChain 可能是 'on_chat_model_stream' 或 'on_chain_stream'
            if event_kind == "on_chat_model_stream":
                chunk = event["data"].get("chunk")
                if chunk and hasattr(chunk, "content") and chunk.content:
                    yield create_sse_message(
                        event_type="token",
                        data={"content": chunk.content}
                    )

            # 2. 捕获 Agent 的中间状态 (用于前端展示“思考中...”的打字机效果)
            elif include_thoughts and event_kind == "on_chain_start":
                # 过滤掉一些过于底层的、不需要展示给用户的事件
                if node_name in ["preprocess", "retrieve", "grade_documents", "generate", "grade_hallucination"]:
                    status_map = {
                        "preprocess": "🧠 正在分析意图与优化查询...",
                        "retrieve": "🔍 正在知识库中检索相关信息...",
                        "grade_documents": "⚖️ 正在评估检索文档的相关性...",
                        "generate": "✍️ 正在生成最终答案...",
                        "grade_hallucination": "🛡️ 正在进行幻觉与准确性校验..."
                    }
                    status_msg = status_map.get(node_name, f"⚙️ 正在执行: {node_name}")
                    yield create_sse_message(
                        event_type="status",
                        data={"message": status_msg}
                    )

            # 3. 捕获 LangGraph 的最终 State 输出 (用于调试或前端需要完整结构化数据时)
            elif event_kind == "on_chain_end" and node_name == "LangGraph":
                # 通常我们不需要把整个 State 发给前端，除非有特殊需求
                # 这里可以选择性发送最终的结构化元数据，如引用的文档来源
                final_state = event["data"].get("output", {})
                if "citations" in final_state:
                    yield create_sse_message(
                        event_type="citations",
                        data={"sources": final_state["citations"]}
                    )

        # 流结束信号
        yield create_sse_message(event_type="done", data={"message": "Stream completed"})

    except Exception as e:
        logger.error(f"Error in SSE stream formatting: {str(e)}", exc_info=True)
        # 向前端发送友好的错误信息，而不是直接断开连接
        yield create_sse_message(
            event_type="error",
            data={"message": "处理请求时发生内部错误，请稍后重试。", "detail": str(e)}
        )
        yield create_sse_message(event_type="done", data={"message": "Stream terminated due to error"})