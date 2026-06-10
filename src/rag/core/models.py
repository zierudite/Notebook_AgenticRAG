import asyncio
import threading
from typing import Any, Optional
from loguru import logger
from sentence_transformers import CrossEncoder
from langchain.chat_models import init_chat_model
from langchain_huggingface import HuggingFaceEmbeddings

from rag.config import app_config


class ModelManager:
    """
    AI 模型单例管理器

    核心职责：
    1. 全局单例管理（确保模型只加载一次）
    2. 异步初始化（避免阻塞 FastAPI 启动）
    3. 线程安全获取（支持高并发访问）
    4. 优雅降级（支持关闭 Reranker）
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        """双重检查锁定单例模式"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    async def init_all_models(self):
        """
        在 FastAPI 启动时异步加载所有模型
        使用 asyncio.to_thread 将同步加载操作扔进线程池，避免阻塞事件循环
        """
        if self._initialized:
            logger.info("模型已初始化，跳过重复加载")
            return

        logger.info("开始异步初始化 RAG 三大核心模型...")

        try:
            # 1. 加载 Embedding 模型（必须）
            logger.info("正在加载 Embedding 模型...")
            await asyncio.to_thread(self._load_embedding)
            logger.info("Embedding 模型加载成功")

            # 2. 加载 Reranker 模型（可选，根据配置）
            if app_config.model.reranker.enabled:
                logger.info("正在加载 Reranker 模型...")
                await asyncio.to_thread(self._load_reranker)
                logger.info("Reranker 模型加载成功")
            else:
                logger.info("Reranker 已禁用，跳过加载")

            # 3. 加载 LLM 问答模型
            logger.info("正在初始化 LLM 模型...")
            await asyncio.to_thread(self._load_llm)
            logger.info("LLM 模型初始化成功")

            self._initialized = True
            logger.info("RAG 三大核心模型初始化完成！")

        except Exception as e:
            logger.exception(f"模型初始化失败：{e}")
            raise RuntimeError(f"模型初始化失败，请检查配置和网络连接：{e}")

    def _load_embedding(self):
        """
        加载 Embedding 模型（同步方法，在线程池中执行）
        """
        try:
            cfg = app_config.model.embedding

            # 验证配置
            if not cfg.model_name:
                raise ValueError("Embedding 模型名称未配置")

            logger.info(f"加载 Embedding 模型: {cfg.model_name} (device={cfg.device})")

            self.embedding_model = HuggingFaceEmbeddings(
                model_name=cfg.model_name,
                model_kwargs={'device': cfg.device},
                encode_kwargs={'normalize_embeddings': True}  # 标准化向量，提升相似度计算准确性
            )

            # 简单测试模型是否可用
            test_embedding = self.embedding_model.embed_query("test")
            if not test_embedding or len(test_embedding) == 0:
                raise RuntimeError("Embedding 模型测试失败，返回空向量")

            logger.debug(f"Embedding 维度：{len(test_embedding)}")

        except Exception as e:
            logger.exception(f"Embedding 模型加载失败")
            raise

    def _load_reranker(self):
        """
        加载 Reranker 模型（同步方法，在线程池中执行）
        """
        try:
            cfg = app_config.model.reranker

            # 双重检查配置
            if not cfg.enabled:
                logger.warning("Reranker 已禁用，跳过加载")
                return

            if not cfg.model_name:
                raise ValueError("Reranker 模型名称未配置")

            logger.info(f"加载 Reranker 模型: {cfg.model_name} (device={cfg.device})")

            self.reranker_model = CrossEncoder(
                model_name=cfg.model_name,
                device=cfg.device,
                automodel_args={'torch_dtype': 'auto'}  # 自动选择精度（fp16/fp32）
            )

            logger.debug(f"Reranker 模型加载成功")

        except Exception as e:
            logger.exception(f"Reranker 模型加载失败")
            raise

    def _load_llm(self):
        """
        加载 LLM 模型（同步方法，在线程池中执行）
        支持 OpenAI 兼容 API（包括智谱、通义、Ollama、vLLM 等）
        """
        try:
            cfg = app_config.model.llm

            # 验证必要配置
            if not cfg.model_name:
                raise ValueError("LLM 模型名称未配置")

            if not cfg.api_key:
                logger.warning(" LLM API Key 未配置，可能导致调用失败")

            logger.info(f"初始化 LLM: {cfg.model_name} (provider={cfg.provider}, base_url={cfg.base_url})")

            # 正确的参数传递方式
            self.llm_model = init_chat_model(
                model=cfg.model_name,
                model_provider=cfg.provider,
                base_url=cfg.base_url,
                api_key=cfg.api_key,
                temperature=cfg.temperature,
                max_tokens=cfg.max_tokens,
                # 可选：添加超时配置
                timeout=60,
                # 可选：添加重试配置
                max_retries=3
            )

            logger.debug(f"LLM 模型初始化成功")

        except Exception as e:
            logger.exception(f"LLM 模型初始化失败")
            raise

    # ================= 模型获取方法 =================

    def get_embedding(self):
        """
        获取 Embedding 模型实例
        """
        if not self._initialized:
            raise RuntimeError("模型管理器尚未初始化，请等待系统启动完毕！")

        if not hasattr(self, 'embedding_model'):
            raise RuntimeError("Embedding 模型未加载，请检查配置")

        return self.embedding_model

    def get_reranker(self) -> Optional[CrossEncoder]:
        """
        获取 Reranker 模型实例

        Returns:
            CrossEncoder 实例，如果禁用则返回 None
        """
        if not app_config.model.reranker.enabled:
            return None

        if not self._initialized:
            raise RuntimeError("模型管理器尚未初始化，请等待系统启动完毕！")

        if not hasattr(self, 'reranker_model'):
            raise RuntimeError("Reranker 模型未加载，请检查配置")

        return self.reranker_model

    def get_llm(self) -> Any:
        """
        获取 LLM 模型实例

        Returns:
            BaseChatModel 实例
        """
        if not self._initialized:
            raise RuntimeError("模型管理器尚未初始化，请等待系统启动完毕！")

        if not hasattr(self, 'llm_model'):
            raise RuntimeError("LLM 模型未加载，请检查配置")

        return self.llm_model

    def is_initialized(self) -> bool:
        """检查模型是否已初始化"""
        return self._initialized


# 全局单例实例
model_manager = ModelManager()