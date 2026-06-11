"""
chat.py
聊天接口路由。
支持 SSE 流式输出和常规 JSON 响应。
"""

import json
import logging
import time
import uuid
from typing import AsyncGenerator
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from app.api.schemas.chat import (
    ChatRequest,
    ChatResponse,
    ChatStreamChunk,
    Citation,
)
from app.api.schemas.common import APIResponse, ErrorResponse
from app.models import IntentType, GraphState, AgenticRAGState
from app.utils.stream_formatter import langgraph_to_sse
from app.services.retrieval_pipeline import retrieval_pipeline
from app.agents import (
    query_preprocessor_node,
    grade_documents_node,
    generator_node,
    grade_hallucination_node,
    grade_utility_node,
)
from app.core.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/chat", tags=["Chat"])


# 模拟 LangGraph 应用（实际项目中应该从 app.graph 导入）
class MockLangGraphApp:
    """模拟 LangGraph 应用用于演示"""

    async def astream_events(self, state: dict, version: str = "v2", config: dict = None):
        """模拟流式事件"""
        # 这里应该调用真实的 LangGraph app.astream_events
        # 为了演示，我们返回模拟的事件流
        yield {
            "event": "on_chain_start",
            "name": "preprocess",
            "data": {}
        }

        yield {
            "event": "on_chat_model_stream",
            "name": "generate",
            "data": {
                "chunk": type('obj', (object,), {"content": "根"})
            }
        }

        yield {
            "event": "on_chain_end",
            "name": "LangGraph",
            "data": {
                "output": {
                    "citations": []
                }
            }
        }


# 实际项目中应该使用真实的 LangGraph 应用
# from app.graph.app import app as langgraph_app
langgraph_app = MockLangGraphApp()


@router.post(
    "",
    response_model=APIResponse[ChatResponse],
    summary="聊天接口（非流式）",
    description="发送查询并获取完整的回答（非流式模式）"
)
async def chat(
        request: ChatRequest,
        http_request: Request
):
    """
    非流式聊天接口。

    适用于：
    - 简单查询
    - 需要完整答案的场景
    - 不支持流式输出的客户端
    """
    start_time = time.perf_counter()
    request_id = str(uuid.uuid4())

    try:
        logger.info(f"[{request_id}] Processing chat request: {request.query[:100]}...")

        # 1. 构建初始状态
        initial_state = AgenticRAGState.create_initial_state(request.query)
        initial_state["conversation_id"] = request.conversation_id or str(uuid.uuid4())
        initial_state["message_id"] = str(uuid.uuid4())

        # 2. 执行 LangGraph 工作流（同步版本）
        # 实际项目中应该使用 langgraph_app.invoke(initial_state)
        # 这里为了演示，模拟执行过程

        # 查询预处理
        preprocess_result = await _execute_preprocessing(request.query)

        # 检索
        retrieval_result = await _execute_retrieval(
            request.query,
            preprocess_result,
            request.top_k,
            request.use_hybrid_search
        )

        # 生成答案
        answer = await _generate_answer(
            request.query,
            retrieval_result,
            preprocess_result.intent,
            request.temperature,
            request.max_tokens
        )

        # 构建引用
        citations = []
        if request.include_citations:
            citations = await _build_citations(retrieval_result)

        processing_time = (time.perf_counter() - start_time) * 1000

        response_data = ChatResponse(
            answer=answer,
            conversation_id=initial_state["conversation_id"],
            message_id=initial_state["message_id"],
            citations=citations,
            processing_time_ms=processing_time,
            tokens_used=len(answer) // 4,  # 估算
            model_used="qwen-max",
            retrieval_info={
                "documents_retrieved": len(retrieval_result),
                "queries_used": preprocess_result.final_retrieval_queries
            }
        )

        logger.info(f"[{request_id}] Chat completed in {processing_time:.2f}ms")

        return APIResponse(
            data=response_data,
            request_id=request_id
        )

    except ValidationError as e:
        logger.error(f"[{request_id}] Validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"[{request_id}] Chat error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                error="InternalServerError",
                message="处理请求时发生错误",
                request_id=request_id
            ).model_dump()
        )


@router.post(
    "/stream",
    response_model=None,
    summary="聊天接口（流式）",
    description="发送查询并获取流式回答（SSE）"
)
async def chat_stream(
        request: ChatRequest,
        http_request: Request
):
    """
    流式聊天接口（Server-Sent Events）。

    适用于：
    - 需要实时显示回答的场景
    - 长文本生成
    - 提升用户体验
    """
    request_id = str(uuid.uuid4())
    conversation_id = request.conversation_id or str(uuid.uuid4())
    message_id = str(uuid.uuid4())

    logger.info(f"[{request_id}] Starting streaming chat: {request.query[:100]}...")

    async def event_generator() -> AsyncGenerator[str, None]:
        """SSE 事件生成器"""
        start_time = time.perf_counter()

        try:
            # 发送开始事件
            yield f"data: {ChatStreamChunk.start(conversation_id, message_id).model_dump_json()}\n\n"

            # 构建初始状态
            initial_state = {
                "original_query": request.query,
                "conversation_id": conversation_id,
                "message_id": message_id,
                "retry_count": 0
            }

            # 获取 LangGraph 事件流
            event_stream = langgraph_app.astream_events(
                initial_state,
                version="v2",
                config={
                    "configurable": {
                        "thread_id": conversation_id
                    }
                }
            )

            # 转换为 SSE 格式
            async for sse_message in langgraph_to_sse(
                    event_stream,
                    include_thoughts=request.include_thoughts
            ):
                # 检查客户端是否断开连接
                if await http_request.is_disconnected():
                    logger.info(f"[{request_id}] Client disconnected")
                    break

                yield sse_message

            # 发送结束事件
            processing_time = (time.perf_counter() - start_time) * 1000
            yield f"data: {ChatStreamChunk.end(processing_time, 0).model_dump_json()}\n\n"

            logger.info(f"[{request_id}] Streaming completed in {processing_time:.2f}ms")

        except Exception as e:
            logger.error(f"[{request_id}] Streaming error: {e}", exc_info=True)
            yield f"data: {ChatStreamChunk.error('StreamingError', str(e)).model_dump_json()}\n\n"
        finally:
            # SSE 结束标记
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 禁用 Nginx 缓冲
            "X-Request-ID": request_id
        }
    )


@router.get(
    "/conversations",
    response_model=APIResponse,
    summary="获取会话列表",
    description="获取用户的聊天会话列表"
)
async def list_conversations(
        page: int = 1,
        page_size: int = 20
):
    """获取会话列表"""
    # TODO: 从数据库查询会话列表
    return APIResponse(
        data={
            "conversations": [],
            "total": 0,
            "page": page,
            "page_size": page_size
        }
    )


@router.get(
    "/conversations/{conversation_id}",
    response_model=APIResponse,
    summary="获取会话详情",
    description="获取指定会话的详细信息和消息历史"
)
async def get_conversation(conversation_id: str):
    """获取会话详情"""
    # TODO: 从数据库查询会话详情
    return APIResponse(
        data={
            "conversation_id": conversation_id,
            "messages": []
        }
    )


@router.delete(
    "/conversations/{conversation_id}",
    response_model=APIResponse,
    summary="删除会话",
    description="删除指定的聊天会话"
)
async def delete_conversation(conversation_id: str):
    """删除会话"""
    # TODO: 删除会话
    return APIResponse(message="Conversation deleted successfully")


# ==================== 辅助函数 ====================

async def _execute_preprocessing(query: str):
    """执行查询预处理"""
    from app.models import ProcessedQueryState, IntentType

    # 模拟预处理结果
    return ProcessedQueryState(
        original_query=query,
        intent=IntentType.SIMPLE_QA,
        should_retrieve=True,
        final_retrieval_queries=[query]
    )


async def _execute_retrieval(
        query: str,
        processed_query,
        top_k: int,
        use_hybrid: bool
):
    """执行检索"""
    # 模拟检索结果
    return [
        {
            "content": "示例文档内容...",
            "metadata": {
                "source": "example.pdf",
                "score": 0.9
            }
        }
    ]


async def _generate_answer(
        query: str,
        documents: list,
        intent: IntentType,
        temperature: float,
        max_tokens: int
) -> str:
    """生成答案"""
    # 模拟生成结果
    return "这是基于检索到的文档生成的答案。"


async def _build_citations(retrieval_result: list) -> list:
    """构建引用列表"""
    citations = []
    for i, doc in enumerate(retrieval_result[:5]):
        citations.append(
            Citation(
                rank=i + 1,
                source=doc.get("metadata", {}).get("source", "unknown"),
                headers=doc.get("metadata", {}).get("headers", {}),
                score=doc.get("metadata", {}).get("score", 0.0),
                content_preview=doc.get("content", "")[:200]
            )
        )
    return citations