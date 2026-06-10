from typing import AsyncGenerator
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from loguru import logger
from sse_starlette.sse import EventSourceResponse

from rag.api.dependencies import get_rag_service
from rag.api.schemas import ChatRequest, ChatResponse
from rag.service.rag_service import RAGService

router = APIRouter(prefix="/chat", tags=["知识库问答"])


@router.post(
    "",
    summary="知识库问答",
    response_model=ChatResponse,
    responses={
        200: {"description": "问答成功"},
        400: {"description": "请求参数错误"},
        500: {"description": "服务器内部错误"}
    }
)
async def chat(
        request: ChatRequest,
        rag_service: RAGService = Depends(get_rag_service)
) -> ChatResponse:
    """
    基于知识库的普通问答。

    返回完整的 JSON 响应，包含答案和引用来源。
    适合不需要流式输出的场景。
    """
    try:
        logger.info(f"收到问答请求: user={request.user_id}, query='{request.query[:50]}...'")

        result = await rag_service.answer(
            user_id=request.user_id,
            query=request.query,
            top_k=request.top_k,
            include_sources=True
        )

        # 如果是降级响应（无知识库），返回友好提示
        if result.get('is_fallback'):
            logger.info(f"降级响应: user={request.user_id}")
            return ChatResponse(
                answer=result['answer'],
                sources=[],
                is_fallback=True
            )

        # 提取来源信息
        sources = []
        for source in result.get('sources', []):
            sources.append({
                "index": source.get('index', 0),
                "filename": source.get('filename', '未知文件'),
                "page": source.get('page', 0)
            })

        logger.info(f"问答完成: user={request.user_id}, answer_length={len(result['answer'])}")

        return ChatResponse(
            answer=result['answer'],
            sources=sources,
            is_fallback=False
        )

    except HTTPException:
        # 重新抛出 HTTP 异常（如 400、404）
        raise
    except Exception as e:
        logger.exception(f"问答失败: user={request.user_id}, query='{request.query[:30]}...'")
        # 返回友好的错误响应
        return ChatResponse(
            answer=f"抱歉，处理您的问题时出现了错误：{str(e)}",
            sources=[],
            is_fallback=True
        )


@router.post(
    "/stream",
    summary="知识库流式问答 (SSE)",
    response_class=StreamingResponse
)
async def chat_stream(
        request: ChatRequest,
        rag_service: RAGService = Depends(get_rag_service)
) -> EventSourceResponse:
    """
    基于知识库的流式问答。

    使用 Server-Sent Events (SSE) 实时输出答案。
    适合需要打字机效果的场景。
    """
    logger.info(f"收到流式问答请求: user={request.user_id}, query='{request.query[:50]}...'")

    try:
        # 返回 SSE 流
        return EventSourceResponse(
            rag_service.answer_stream(
                user_id=request.user_id,
                query=request.query,
                top_k=request.top_k
            ),
            media_type="text/event-stream",
            sep="\n"  # 使用换行符分隔
        )

    except Exception as e:
        logger.exception(f"流式问答失败: user={request.user_id}")

        # 返回错误事件流
        async def error_stream() -> AsyncGenerator[str, None]:
            yield f"data: {{"
            yield f'"error": "处理失败: {str(e)}",'
            yield f'"is_fallback": true'
            yield "}\n\n"
            yield "data: [DONE]\n\n"

        return EventSourceResponse(
            error_stream(),
            media_type="text/event-stream",
            sep="\n"
        )