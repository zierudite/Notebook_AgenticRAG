from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ========== 应用配置 ==========
    APP_NAME: str = "AgenticRAG"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = False
    SERVER_HOST: str = "0.0.0.0"
    SERVER_PORT: int = 8000

    # ========== LLM 配置 ==========
    MAIN_LLM_PROVIDER: str = "dashscope"
    MAIN_LLM_MODEL: str = "qwen-max"
    FAST_LLM_PROVIDER: str = "dashscope"
    FAST_LLM_MODEL: str = "qwen-plus"
    LLM_API_KEY: str = ""
    LLM_BASE_URL: str = ""
    OLLAMA_BASE_URL: str = "http://localhost:11434"

    # ========== Embedding 配置 ==========
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-m3"
    EMBEDDING_DEVICE: str = ""
    EMBEDDING_BATCH_SIZE: int = 32
    EMBEDDING_USE_FP16: bool = True

    # ========== Reranker 配置 ==========
    RERANK_PROVIDER: str = "bge"
    RERANK_MODEL_NAME: str = "BAAI/bge-reranker-v2-m3"
    RERANK_USE_FP16: bool = True
    COHERE_API_KEY: str = ""
    JINA_API_KEY: str = ""

    # ========== Milvus 配置 ==========
    MILVUS_HOST: str = "localhost"
    MILVUS_PORT: str = "19530"
    MILVUS_COLLECTION_NAME: str = "agentic_rag_knowledge"
    MILVUS_DENSE_DIM: int = 1024

    # ========== PostgreSQL 配置 ==========
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "postgres"
    POSTGRES_DB: str = "agentic_rag"

    @property
    def DATABASE_URL(self) -> str:
        return f"postgresql+asyncpg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"

    @property
    def DATABASE_URL_SYNC(self) -> str:
        return f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"

    # ========== Redis / Celery 配置 ==========
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_PASSWORD: str = ""
    REDIS_DB: int = 0
    CELERY_BROKER_DB: int = 1
    CELERY_RESULT_DB: int = 2

    @property
    def CELERY_BROKER_URL(self) -> str:
        auth = f":{self.REDIS_PASSWORD}@" if self.REDIS_PASSWORD else ""
        return f"redis://{auth}{self.REDIS_HOST}:{self.REDIS_PORT}/{self.CELERY_BROKER_DB}"

    @property
    def CELERY_RESULT_BACKEND(self) -> str:
        auth = f":{self.REDIS_PASSWORD}@" if self.REDIS_PASSWORD else ""
        return f"redis://{auth}{self.REDIS_HOST}:{self.REDIS_PORT}/{self.CELERY_RESULT_DB}"

    @property
    def REDIS_URL(self) -> str:
        auth = f":{self.REDIS_PASSWORD}@" if self.REDIS_PASSWORD else ""
        return f"redis://{auth}{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"

    # ========== LangSmith 配置 ==========
    LANGCHAIN_TRACING_V2: bool = False
    LANGCHAIN_API_KEY: str = ""
    LANGCHAIN_PROJECT: str = "agentic-rag"
    LANGCHAIN_ENDPOINT: str = "https://api.smith.langchain.com"

    # ========== 检索配置 ==========
    PHASE1_TOP_K: int = 100
    PHASE2_TOP_K: int = 10
    USE_COLBERT: bool = True
    USE_RERANKER: bool = False

    # ========== 分块配置 ==========
    PARENT_CHUNK_SIZE: int = 1000
    PARENT_CHUNK_OVERLAP: int = 100
    CHILD_CHUNK_SIZE: int = 300
    CHILD_CHUNK_OVERLAP: int = 50

    # ========== 路径配置 ==========
    UPLOAD_DIR: str = "./uploads"
    STORAGE_DIR: str = "./storage/documents"
    TEMP_DIR: str = "./tmp/mineru"

    # ========== 文件上传配置 ==========
    MAX_FILE_SIZE_MB: int = 100

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()