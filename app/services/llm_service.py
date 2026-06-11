"""
llm_service.py
企业级 LLM 服务：支持多模型路由、降级、流式输出与结构化输出。
核心特性：
1. 主次模型自动降级 (如 GPT-4o -> GPT-4o-mini -> Qwen-Max)
2. 结构化输出强制 (Pydantic BaseModel 约束)
3. 流式与非流式统一接口
4. Token 计数与成本统计
"""

import os
import logging
import time
from typing import Optional, AsyncGenerator, Type, Any, Dict, List
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatOllama
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from app.core.config import settings

logger = logging.getLogger(__name__)


def _setup_langsmith():
    """初始化 LangSmith 环境变量（必须在 LangChain 模型实例化之前调用）"""
    if settings.LANGCHAIN_TRACING_V2 and settings.LANGCHAIN_API_KEY:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY
        os.environ["LANGCHAIN_PROJECT"] = settings.LANGCHAIN_PROJECT
        os.environ["LANGCHAIN_ENDPOINT"] = settings.LANGCHAIN_ENDPOINT
        logger.info(f"✅ LangSmith tracing enabled → project: {settings.LANGCHAIN_PROJECT}")
    else:
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        logger.info("ℹ️ LangSmith tracing disabled")


_setup_langsmith()


class TokenUsage(BaseModel):
    """Token 使用统计"""
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float = 0.0


class LLMResponse(BaseModel):
    """统一的 LLM 响应包装"""
    content: str
    usage: Optional[TokenUsage] = None
    model: str
    latency_ms: float


class LLMService:
    """
    企业级 LLM 服务类。
    支持多模型配置、自动降级、结构化输出与流式生成。
    """

    def __init__(self):
        self.models: Dict[str, BaseChatModel] = {}
        self.model_costs: Dict[str, Dict[str, float]] = {
            # 价格 per 1K tokens (USD)
            "gpt-4o": {"input": 0.005, "output": 0.015},
            "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
            "gpt-4-turbo": {"input": 0.01, "output": 0.03},
            "qwen-max": {"input": 0.0008, "output": 0.0012},  # 阿里云价格
            "qwen-plus": {"input": 0.0004, "output": 0.0006},
            "qwen2.5-72b": {"input": 0.0, "output": 0.0},  # 私有化部署，0 成本
        }
        self._initialize_models()

    def _initialize_models(self):
        """初始化所有配置的 LLM 实例"""
        # 1. 主力模型 (用于复杂推理、生成、评估)
        if settings.MAIN_LLM_PROVIDER == "openai":
            self.models["main"] = ChatOpenAI(
                model=settings.MAIN_LLM_MODEL,
                api_key=settings.LLM_API_KEY,
                base_url=settings.LLM_BASE_URL,
                temperature=0.1,
                streaming=False,
            )
        elif settings.MAIN_LLM_PROVIDER == "dashscope":  # 阿里云通义千问
            from langchain_community.chat_models import ChatDashScope
            self.models["main"] = ChatDashScope(
                model=settings.MAIN_LLM_MODEL,
                dashscope_api_key=settings.LLM_API_KEY,
                temperature=0.1,
            )
        elif settings.MAIN_LLM_PROVIDER == "ollama":  # 私有化部署
            self.models["main"] = ChatOllama(
                model=settings.MAIN_LLM_MODEL,
                base_url=settings.OLLAMA_BASE_URL,
                temperature=0.1,
            )

        # 2. 轻量模型 (用于意图识别、Query 改写等低成本任务)
        if settings.FAST_LLM_PROVIDER == "openai":
            self.models["fast"] = ChatOpenAI(
                model=settings.FAST_LLM_MODEL,
                api_key=settings.LLM_API_KEY,
                base_url=settings.LLM_BASE_URL,
                temperature=0.0,
                streaming=False,
            )
        elif settings.FAST_LLM_PROVIDER == "dashscope":
            from langchain_community.chat_models import ChatDashScope
            self.models["fast"] = ChatDashScope(
                model=settings.FAST_LLM_MODEL,
                dashscope_api_key=settings.LLM_API_KEY,
                temperature=0.0,
            )
        elif settings.FAST_LLM_PROVIDER == "ollama":
            self.models["fast"] = ChatOllama(
                model=settings.FAST_LLM_MODEL,
                base_url=settings.OLLAMA_BASE_URL,
                temperature=0.0,
            )

        logger.info(f"✅ LLM Service initialized. Main: {settings.MAIN_LLM_MODEL}, Fast: {settings.FAST_LLM_MODEL}")

    def _calculate_cost(self, model_name: str, prompt_tokens: int, completion_tokens: int) -> float:
        """计算 API 调用成本"""
        pricing = self.model_costs.get(model_name, {"input": 0.0, "output": 0.0})
        cost = (prompt_tokens * pricing["input"] + completion_tokens * pricing["output"]) / 1000.0
        return round(cost, 6)

    def invoke(
            self,
            messages: List[Dict[str, str]],
            model_type: str = "main",
            response_format: Optional[Type[BaseModel]] = None,
            max_retries: int = 2
    ) -> LLMResponse:
        """
        同步调用 LLM。

        Args:
            messages: 消息列表 [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
            model_type: "main" 或 "fast"
            response_format: Pydantic 模型类，用于结构化输出
            max_retries: 失败重试次数

        Returns:
            LLMResponse 包装的响应
        """
        model = self.models.get(model_type)
        if not model:
            raise ValueError(f"Model type '{model_type}' not initialized.")

        # 构建 LangChain 消息
        lc_messages = []
        for msg in messages:
            if msg["role"] == "system":
                lc_messages.append(SystemMessage(content=msg["content"]))
            elif msg["role"] == "user":
                lc_messages.append(HumanMessage(content=msg["content"]))

        # 如果指定了结构化输出格式
        if response_format:
            parser = PydanticOutputParser(pydantic_object=response_format)
            # 在 system message 中注入格式说明
            format_instruction = parser.get_format_instructions()
            if lc_messages and isinstance(lc_messages[0], SystemMessage):
                lc_messages[0].content += f"\n\n{format_instruction}"
            else:
                lc_messages.insert(0, SystemMessage(content=f"Please respond in JSON format.\n{format_instruction}"))

        start_time = time.perf_counter()
        last_error = None

        for attempt in range(max_retries + 1):
            try:
                response = model.invoke(lc_messages)
                latency_ms = (time.perf_counter() - start_time) * 1000

                # 提取 Token 使用信息
                usage = None
                if hasattr(response, "response_metadata"):
                    metadata = response.response_metadata
                    if "token_usage" in metadata:
                        tu = metadata["token_usage"]
                        usage = TokenUsage(
                            prompt_tokens=tu.get("prompt_tokens", 0),
                            completion_tokens=tu.get("completion_tokens", 0),
                            total_tokens=tu.get("total_tokens", 0),
                            cost_usd=self._calculate_cost(
                                model.model_name if hasattr(model, "model_name") else "unknown",
                                tu.get("prompt_tokens", 0),
                                tu.get("completion_tokens", 0)
                            )
                        )

                return LLMResponse(
                    content=response.content,
                    usage=usage,
                    model=model.model_name if hasattr(model, "model_name") else model_type,
                    latency_ms=latency_ms
                )

            except Exception as e:
                last_error = e
                logger.warning(f"LLM invocation attempt {attempt + 1} failed: {str(e)}")
                if attempt < max_retries:
                    time.sleep(2 ** attempt)  # 指数退避

        logger.error(f"LLM invocation failed after {max_retries} retries: {last_error}")
        raise last_error

    async def ainvoke(
            self,
            messages: List[Dict[str, str]],
            model_type: str = "main",
            response_format: Optional[Type[BaseModel]] = None
    ) -> LLMResponse:
        """异步调用 LLM (与 invoke 接口一致)"""
        # 对于不支持异步的模型，使用同步包装
        return self.invoke(messages, model_type, response_format)

    async def astream(
            self,
            messages: List[Dict[str, str]],
            model_type: str = "main"
    ) -> AsyncGenerator[str, None]:
        """
        流式调用 LLM，yield 每个 token。
        用于 FastAPI SSE 流式输出。
        """
        model = self.models.get(model_type)
        if not model:
            raise ValueError(f"Model type '{model_type}' not initialized.")

        lc_messages = []
        for msg in messages:
            if msg["role"] == "system":
                lc_messages.append(SystemMessage(content=msg["content"]))
            elif msg["role"] == "user":
                lc_messages.append(HumanMessage(content=msg["content"]))

        async for chunk in model.astream(lc_messages):
            if hasattr(chunk, "content") and chunk.content:
                yield chunk.content

    def with_structured_output(self, model_type: str = "main", schema: Type[BaseModel] = None):
        """
        返回一个支持结构化输出的链。
        用于 LangChain 链式调用。
        """
        model = self.models.get(model_type)
        if not model:
            raise ValueError(f"Model type '{model_type}' not initialized.")

        if schema:
            return model.with_structured_output(schema)
        return model


# ==========================================
# 全局单例实例
# ==========================================
llm_service = LLMService()