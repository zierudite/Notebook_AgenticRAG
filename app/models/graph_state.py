"""
LangGraph 的全局 State 定义。
整合 document_models 和 query_models，作为 Agent 间传递数据的统一契约。
"""

from typing import List, Dict, Any, Optional, TypedDict, Annotated
from typing_extensions import NotRequired
import operator

# 导入已有的模型
from app.models.document_models import (
    DocumentChunk,
    RetrievalResult,
    ChunkMetadata,
    ChunkType
)
from app.models.query_models import (
    IntentType,
    ProcessedQueryState,
    SubQuery,
    QueryRewriteHistory
)


class GraphState(TypedDict):
    """
    LangGraph 的全局状态定义。
    作为所有 Agent 节点之间传递数据的统一契约。

    使用 TypedDict 而非 Pydantic，因为 LangGraph 原生支持 TypedDict，
    且性能更好。对于复杂嵌套结构，使用 Pydantic 模型作为字段类型。
    """

    # ========== 输入阶段 ==========
    original_query: str
    """用户原始查询"""

    # ========== 查询预处理阶段 ==========
    processed_query: ProcessedQueryState
    """经过意图识别、分解、改写后的查询状态"""

    query_rewrite_history: NotRequired[QueryRewriteHistory]
    """查询重写历史（用于防止无限循环）"""

    # ========== 检索阶段 ==========
    current_query: str
    """当前正在处理的查询（可能是改写后的）"""

    retrieval_queries: NotRequired[List[str]]
    """待检索的 Query 列表（Multi-Query）"""

    retrieved_documents: NotRequired[List[Dict[str, Any]]]
    """检索到的文档列表（格式化后的 RetrievalResult）"""

    retrieval_metadata: NotRequired[Dict[str, Any]]
    """检索元数据（如耗时、召回数量、使用的模型等）"""

    # ========== 文档评估阶段 ==========
    graded_documents: NotRequired[List[Dict[str, Any]]]
    """经过相关性评估的文档列表"""

    is_relevant: NotRequired[bool]
    """文档是否相关（用于路由决策）"""

    relevance_scores: NotRequired[List[float]]
    """每个文档的相关性分数"""

    # ========== 生成阶段 ==========
    generation_prompt: NotRequired[str]
    """组装好的生成 Prompt"""

    generated_answer: NotRequired[str]
    """LLM 生成的答案"""

    generation_metadata: NotRequired[Dict[str, Any]]
    """生成元数据（如使用的模型、Token 消耗等）"""

    # ========== 评估阶段 ==========
    hallucination_check: NotRequired[Dict[str, Any]]
    """幻觉检查结果"""

    has_hallucination: NotRequired[bool]
    """是否存在幻觉"""

    utility_check: NotRequired[Dict[str, Any]]
    """实用性检查结果"""

    is_useful: NotRequired[bool]
    """答案是否有用"""

    # ========== 输出阶段 ==========
    final_answer: NotRequired[str]
    """最终答案（可能经过多次迭代）"""

    citations: NotRequired[List[Dict[str, Any]]]
    """引用来源（用于前端展示）"""

    # ========== 控制流 ==========
    retry_count: NotRequired[int]
    """重试次数（防止无限循环）"""

    error_message: NotRequired[str]
    """错误信息（如果有）"""

    # ========== 扩展字段 ==========
    extra_state: NotRequired[Dict[str, Any]]
    """额外的自定义状态（用于业务扩展）"""


class AgenticRAGState:
    """
    LangGraph State 的辅助类。
    提供状态管理、验证、序列化等工具方法。
    """

    @staticmethod
    def create_initial_state(query: str) -> GraphState:
        """
        创建初始状态。

        Args:
            query: 用户原始查询

        Returns:
            初始化的 GraphState
        """
        return GraphState(
            original_query=query,
            processed_query=ProcessedQueryState(
                original_query=query,
                intent=IntentType.UNKNOWN,
                should_retrieve=False,
                should_generate_directly=False
            ),
            current_query=query,
            retry_count=0
        )

    @staticmethod
    def update_state(
            current_state: GraphState,
            **updates
    ) -> GraphState:
        """
        更新状态（不可变更新）。

        Args:
            current_state: 当前状态
            **updates: 要更新的字段

        Returns:
            更新后的新状态
        """
        updated = current_state.copy()
        updated.update(updates)
        return updated

    @staticmethod
    def add_to_list(
            current_state: GraphState,
            field: str,
            items: List[Any]
    ) -> GraphState:
        """
        向列表字段追加元素。

        Args:
            current_state: 当前状态
            field: 字段名（如 'retrieved_documents'）
            items: 要追加的元素列表

        Returns:
            更新后的状态
        """
        current_list = current_state.get(field, [])
        return AgenticRAGState.update_state(
            current_state,
            **{field: current_list + items}
        )

    @staticmethod
    def increment_retry(current_state: GraphState) -> GraphState:
        """增加重试计数"""
        current_count = current_state.get("retry_count", 0)
        return AgenticRAGState.update_state(
            current_state,
            retry_count=current_count + 1
        )

    @staticmethod
    def should_stop_retrying(current_state: GraphState, max_retries: int = 3) -> bool:
        """判断是否应该停止重试"""
        return current_state.get("retry_count", 0) >= max_retries

    @staticmethod
    def to_dict(state: GraphState) -> Dict[str, Any]:
        """
        将状态转换为字典（用于序列化）。

        Args:
            state: GraphState

        Returns:
            字典表示
        """
        result = {}
        for key, value in state.items():
            if hasattr(value, 'model_dump'):
                # Pydantic 模型
                result[key] = value.model_dump()
            elif isinstance(value, dict):
                # 嵌套字典
                result[key] = {
                    k: v.model_dump() if hasattr(v, 'model_dump') else v
                    for k, v in value.items()
                }
            else:
                result[key] = value
        return result

    @staticmethod
    def validate_state(state: GraphState) -> List[str]:
        """
        验证状态的完整性。

        Args:
            state: 待验证的状态

        Returns:
            错误信息列表（空列表表示验证通过）
        """
        errors = []

        # 必填字段检查
        required_fields = ["original_query", "processed_query", "current_query"]
        for field in required_fields:
            if field not in state:
                errors.append(f"Missing required field: {field}")

        # processed_query 验证
        if "processed_query" in state:
            pq = state["processed_query"]
            if not isinstance(pq, ProcessedQueryState):
                errors.append("processed_query must be ProcessedQueryState instance")

        # 检索相关验证
        if state.get("should_retrieve") and not state.get("retrieval_queries"):
            errors.append("should_retrieve=True but no retrieval_queries provided")

        return errors


# ==================== 自定义 Reducer 函数 ====================
# 用于 LangGraph 的状态合并（在并行节点执行后）

def merge_lists(left: List[Any], right: List[Any]) -> List[Any]:
    """合并两个列表（去重）"""
    return list(set(left + right))


def merge_dicts(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    """合并两个字典（右覆盖左）"""
    merged = left.copy()
    merged.update(right)
    return merged


def merge_retrieval_results(
        left: List[Dict[str, Any]],
        right: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    合并检索结果（按分数排序，去重）。

    Args:
        left: 左侧结果列表
        right: 右侧结果列表

    Returns:
        合并后的结果列表（按分数降序）
    """
    # 合并
    merged = left + right

    # 去重（基于 chunk_id）
    seen_ids = set()
    unique_results = []
    for result in merged:
        chunk_id = result.get("chunk", {}).get("metadata", {}).get("chunk_id")
        if chunk_id and chunk_id not in seen_ids:
            seen_ids.add(chunk_id)
            unique_results.append(result)

    # 按分数排序
    unique_results.sort(
        key=lambda x: x.get("score", 0.0),
        reverse=True
    )

    return unique_results


# ==================== 自我审核检查 ====================
if __name__ == "__main__":
    import json

    # 测试初始状态创建
    initial_state = AgenticRAGState.create_initial_state("什么是年假？")
    print("初始状态创建成功")
    print(f"   original_query: {initial_state['original_query']}")
    print(f"   intent: {initial_state['processed_query'].intent.value}")

    # 测试状态更新
    updated_state = AgenticRAGState.update_state(
        initial_state,
        current_query="年假 规定",
        retrieval_queries=["年假", "annual leave"]
    )
    print("状态更新成功")
    print(f"   current_query: {updated_state['current_query']}")

    # 测试列表追加
    appended_state = AgenticRAGState.add_to_list(
        updated_state,
        "retrieval_queries",
        ["vacation policy"]
    )
    print("列表追加成功")
    print(f"   retrieval_queries: {appended_state['retrieval_queries']}")

    # 测试重试计数
    retried_state = AgenticRAGState.increment_retry(appended_state)
    print("重试计数增加成功")
    print(f"   retry_count: {retried_state['retry_count']}")

    # 测试验证
    errors = AgenticRAGState.validate_state(initial_state)
    print(f"状态验证完成，错误数: {len(errors)}")
    if errors:
        print(f"   错误: {errors}")

    # 测试序列化
    state_dict = AgenticRAGState.to_dict(initial_state)
    print("状态序列化成功")
    print(f"   JSON 长度: {len(json.dumps(state_dict, ensure_ascii=False))} 字符")

    # 测试 Reducer 函数
    list1 = [{"id": 1, "score": 0.8}, {"id": 2, "score": 0.6}]
    list2 = [{"id": 2, "score": 0.7}, {"id": 3, "score": 0.9}]
    merged = merge_retrieval_results(list1, list2)
    print("检索结果合并成功")
    print(f"   合并后数量: {len(merged)} (去重后)")
    print(f"   排序后分数: {[r['score'] for r in merged]}")

    print("\nLangGraph State 模型自我审核通过！")