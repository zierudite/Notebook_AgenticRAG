from pydantic import BaseModel,Field
import torch

import os
from dotenv import load_dotenv;

load_dotenv()

#  嵌入模型配置
class EmbeddingConfig(BaseModel):
    model_name: str = r"D:\learn\AI_Large_Model\Notebook_RAG\src\model\bge-large-zh-v1___5"
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'

#    重排序模型配置
class RerankerConfig(BaseModel):
    model_name: str = r"D:\learn\AI_Large_Model\Notebook_RAG\src\model\bge-reranker-base"
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    enabled:bool = True

#   问答模型 (LLM) 配置
class LLMConfig(BaseModel):
    provider: str = "openai"
    model_name: str = "qwen-turbo"
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    api_key: str = Field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))
    temperature: float = 0.1  # 问答场景建议设低，减少幻觉
    max_tokens: int = 1024

class ModelConfig(BaseModel):
    embedding: EmbeddingConfig = EmbeddingConfig()
    reranker: RerankerConfig = RerankerConfig()
    llm: LLMConfig = LLMConfig()



class ChromaConfig(BaseModel):
    persist_directory: str = "./data/chroma_db"
    collection_name: str = "rag_collection"
    allow_knowledge_file_types: list = [".pdf", ".txt", ".md", ".docx", ".pptx"]
    separators: list = ["\n\n", "\n", "。", ".", " ", ""]

class RedisConfig(BaseModel):
    url: str = "redis://:123456@localhost:6379/0?protocol=2"
    task_timeout: int = 600  # 任务超时时间（秒）

class SqliteConfig(BaseModel):
    db_path: str = "./data/md5_store.db"


class AppConfig(BaseModel):
    chroma: ChromaConfig = ChromaConfig()
    redis: RedisConfig = RedisConfig()
    model: ModelConfig = ModelConfig()
    sqlite: SqliteConfig = SqliteConfig()
    data_path: str = "./data/user_data"
    max_file_size: int = 50 * 1024 * 1024
    log_level: str = Field(default="INFO")
    chunk_size : int = 4 * 1024 * 1024
    host: str = "127.0.0.1"  # 本地访问用 127.0.0.1，局域网访问可改为 0.0.0.0
    port: int = 8000  # 默认端口 8000


# 全局配置实例
app_config = AppConfig()