from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # ... (原有的配置) ...

    # LLM 配置
    MAIN_LLM_PROVIDER: str = "dashscope"  # "openai", "dashscope", "ollama"
    FAST_LLM_PROVIDER: str = "dashscope"
    OLLAMA_BASE_URL: str = "http://localhost:11434"

    # Reranker 配置
    RERANK_PROVIDER: str = "bge"  # "bge", "cohere", "jina"
    RERANK_MODEL_NAME: str = "BAAI/bge-reranker-v2-m3"
    COHERE_API_KEY: str = ""
    JINA_API_KEY: str = ""

    # Embedding 配置
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-m3"

    # ... (其余配置) ...


settings = Settings()