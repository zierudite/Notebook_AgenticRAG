"""
Models 层初始化。
统一导出所有 Pydantic 数据模型，作为跨层传递的契约。

使用方式:
    from app.models import GraphState, DocumentChunk, IntentType
"""

# Document Models
from app.models.document_models import (
    ChunkType,
    ChunkMetadata,
    DocumentChunk,
    ParsedDocument,
    RetrievalResult,
)

# Query Models
from app.models.query_models import (
    IntentType,
    IntentResponse,
    SubQuery,
    DecompositionResponse,
    RewriteResponse,
    ProcessedQueryState,
    QueryRewriteHistory,
)

# Graph State
from app.models.graph_state import (
    GraphState,
    AgenticRAGState,
    merge_lists,
    merge_dicts,
    merge_retrieval_results,
)

__all__ = [
    # Document Models
    "ChunkType",
    "ChunkMetadata",
    "DocumentChunk",
    "ParsedDocument",
    "RetrievalResult",

    # Query Models
    "IntentType",
    "IntentResponse",
    "SubQuery",
    "DecompositionResponse",
    "RewriteResponse",
    "ProcessedQueryState",
    "QueryRewriteHistory",

    # Graph State
    "GraphState",
    "AgenticRAGState",
    "merge_lists",
    "merge_dicts",
    "merge_retrieval_results",
]

# 版本信息
__version__ = "1.0.0"


# 快速自检
def _self_check():
    """快速自检所有模型是否可导入"""
    try:
        # 测试 Document Models
        _ = ChunkType.PARENT
        _ = ChunkMetadata(source="test", chunk_type=ChunkType.PARENT, chunk_id="1", chunk_index=0)
        _ = DocumentChunk(content="test", metadata=_)

        # 测试 Query Models
        _ = IntentType.SIMPLE_QA
        _ = ProcessedQueryState(
            original_query="test",
            intent=IntentType.UNKNOWN,
            should_retrieve=False
        )

        # 测试 Graph State
        _ = AgenticRAGState.create_initial_state("test")

        print("✅ Models layer self-check passed")
        return True
    except Exception as e:
        print(f"❌ Models layer self-check failed: {e}")
        return False


# 模块加载时自动执行自检
if __name__ == "__main__":
    _self_check()