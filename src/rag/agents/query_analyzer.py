"""
查询理解 Agent 模块

核心职责：
1. 意图识别：判断用户查询类型（检索/闲聊/澄清/复杂问题）
2. 查询改写：优化查询以提高检索质量
3. 查询分解：将复杂问题拆解为可独立检索的子问题
4. 协调决策：根据查询特征选择最优处理流程

设计原则：
- 使用 LangChain structured output 确保 LLM 输出格式可靠
- 提供 fallback 机制，当结构化输出失败时降级处理
- 支持多轮对话上下文理解（指代消解）
"""

from enum import Enum
from typing import List, Optional, Any
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from loguru import logger


# ============================================================================
# 1. 数据模型定义 (Pydantic Models)
# ============================================================================

class QueryIntent(str, Enum):
    """
    查询意图枚举

    决策逻辑：
    - RETRIEVE: 需要检索知识库，走完整 RAG 流程
    - CHITCHAT: 闲聊/问候，直接由 LLM 回答，跳过检索
    - CLARIFY: 查询模糊，需要追问用户澄清
    - COMPLEX: 复杂问题，需分解为多个子问题分别检索后合并
    """
    RETRIEVE = "retrieve"
    CHITCHAT = "chitchat"
    CLARIFY = "clarify"
    COMPLEX = "complex"


class RetrievalStrategy(str, Enum):
    """
    检索策略枚举

    由 QueryAnalyzer 根据查询分析结果自动选择：
    - SINGLE_QUERY: 单次检索，适合简单直接的问题
    - MULTI_QUERY: 多路检索（同一问题多个改写版本），适合表述模糊的问题
    - DECOMPOSE: 分解检索（多个子问题），适合复杂复合问题
    """
    SINGLE_QUERY = "single_query"
    MULTI_QUERY = "multi_query"
    DECOMPOSE = "decompose"


class IntentAnalysis(BaseModel):
    """
    意图识别结果（第一阶段）

    快速判断查询类型，决定是否需要进行后续分析
    """
    intent: QueryIntent = Field(
        description="查询意图分类"
    )
    needs_retrieval: bool = Field(
        description="是否需要检索知识库。闲聊/问候为false，知识性问题为true"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="意图判断置信度，0-1之间"
    )
    reasoning: str = Field(
        description="判断理由，简明扼要说明为什么归为该类意图"
    )
    clarification_question: Optional[str] = Field(
        default=None,
        description="当 intent=CLARIFY 时，向用户提出的澄清问题"
    )


class QueryRewriteResult(BaseModel):
    """
    查询改写结果

    对原始查询进行优化，生成更适合检索的版本
    """
    original_query: str = Field(
        description="原始用户查询"
    )
    rewritten_queries: List[str] = Field(
        min_length=1, max_length=3,
        description="改写后的查询列表（1-3个版本）。包括：去除口语化表达、补充关键词、转换为陈述句形式"
    )
    key_concepts: List[str] = Field(
        default_factory=list,
        description="提取的关键概念/实体列表，用于后续过滤或扩展检索"
    )


class QueryDecomposeResult(BaseModel):
    """
    查询分解结果

    将复杂问题拆分为可独立检索的子问题
    """
    original_query: str = Field(
        description="原始复杂问题"
    )
    sub_questions: List[str] = Field(
        min_length=2, max_length=5,
        description="分解后的子问题列表（2-5个）。每个子问题应该独立、具体、可检索"
    )
    decomposition_logic: str = Field(
        description="分解逻辑说明，解释为什么这样拆分"
    )
    merge_strategy: str = Field(
        default="sequential",
        description="子问题答案合并策略：sequential(顺序合并) | parallel(并行合并) | hierarchical(层次合并)"
    )


class QueryAnalysis(BaseModel):
    """
    完整查询分析结果（协调器输出）

    这是 QueryAnalyzer.analyze() 的最终输出，包含：
    - 意图识别结果
    - 查询改写/分解结果
    - 推荐的检索策略
    - 执行流程决策
    """
    # === 意图识别 ===
    intent: QueryIntent = Field(description="查询意图")
    needs_retrieval: bool = Field(description="是否需要检索")
    confidence: float = Field(ge=0.0, le=1.0, description="意图置信度")
    reasoning: str = Field(description="判断理由")

    # === 澄清追问（仅 CLARIFY 意图） ===
    clarification_question: Optional[str] = Field(
        default=None,
        description="澄清问题（intent=CLARIFY时）"
    )

    # === 查询改写（RETRIEVE/COMPLEX 意图） ===
    rewritten_queries: List[str] = Field(
        default_factory=list,
        description="改写后的查询列表"
    )
    key_concepts: List[str] = Field(
        default_factory=list,
        description="提取的关键概念"
    )

    # === 查询分解（仅 COMPLEX 意图） ===
    sub_questions: List[str] = Field(
        default_factory=list,
        description="分解的子问题列表"
    )
    decomposition_logic: Optional[str] = Field(
        default=None,
        description="分解逻辑说明"
    )

    # === 执行策略 ===
    strategy: RetrievalStrategy = Field(
        description="推荐的检索策略"
    )
    suggested_top_k: int = Field(
        default=5, ge=1, le=20,
        description="建议的检索数量。简单问题3-5，复杂问题5-10"
    )

    # === 元信息 ===
    analysis_time_ms: Optional[int] = Field(
        default=None,
        description="分析耗时（毫秒）"
    )


# ============================================================================
# 2. Prompt 模板定义
# ============================================================================

# ---------------------------------------------------------------------------
# Prompt 1: 意图识别（快速判断，轻量级）
# ---------------------------------------------------------------------------
INTENT_ANALYSIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个查询意图分析专家。你的任务是快速判断用户查询的意图类型。

## 意图类型说明

1. **RETRIEVE（检索）**: 用户询问具体的知识性问题，需要从知识库中检索相关信息
   - 示例："什么是机器学习？"、"RAG系统如何工作？"、"Python的GIL是什么？"

2. **CHITCHAT（闲聊）**: 用户进行问候、闲聊或表达情感，不需要检索知识库
   - 示例："你好"、"谢谢"、"今天天气真好"、"你叫什么名字"

3. **CLARIFY（澄清）**: 用户的问题过于模糊或宽泛，需要先澄清才能有效检索
   - 示例："那个东西"、"帮我看看"、"这个怎么弄"（缺乏上下文）

4. **COMPLEX（复杂）**: 用户提出了包含多个子问题的复合问题，需要分解处理
   - 示例："比较RAG和Fine-tuning的优缺点，并说明在什么场景下应该选择哪种方案"
   - 特征：包含多个独立问题点、需要多角度回答、问题中有"并且"、"同时"、"对比"等连接词

## 判断规则

- 优先判断为 RETRIEVE，除非有明确证据表明是其他类型
- CHITCHAT 仅限于明显的问候/闲聊，不要过度判断
- CLARIFY 仅在问题真的无法理解时使用，不要因为问题简短就要求澄清
- COMPLEX 用于真正包含多个独立子问题的查询，单个问题即使复杂也不是 COMPLEX

## 输出格式

请以 JSON 格式输出，包含以下字段：
- intent: "retrieve" | "chitchat" | "clarify" | "complex"
- needs_retrieval: true/false
- confidence: 0.0-1.0 的浮点数
- reasoning: 简短的判断理由
- clarification_question: 仅当 intent="clarify" 时提供，否则为 null"""),

    ("human", "用户查询：{query}")
])

# ---------------------------------------------------------------------------
# Prompt 2: 查询改写（优化检索质量）
# ---------------------------------------------------------------------------
QUERY_REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个搜索查询优化专家。你的任务是将用户的自然语言查询改写为更适合知识库检索的形式。

## 改写策略

1. **去口语化**: 去除"请问"、"我想知道"、"能不能告诉我"等口语表达
2. **关键词补充**: 根据上下文补充可能相关的关键词和同义词
3. **陈述句转换**: 将疑问句转换为陈述句形式（HyDE 思路），更接近文档表述
4. **实体识别**: 提取查询中的关键实体和概念

## 改写示例

原始查询 → 改写结果（列表，1-3个版本）：
- "请问RAG是什么东西啊？" → ["RAG 检索增强生成 定义", "什么是RAG Retrieval Augmented Generation"]
- "Python怎么读文件" → ["Python 文件读取方法", "Python read file 文件操作"]
- "比较一下BERT和GPT" → ["BERT vs GPT 对比 区别", "BERT模型特点", "GPT模型特点"]

## 输出格式

请以 JSON 格式输出：
- original_query: 原始查询
- rewritten_queries: 改写后的查询列表（1-3个）
- key_concepts: 提取的关键概念列表"""),

    ("human", "请改写以下查询：{query}")
])

# ---------------------------------------------------------------------------
# Prompt 3: 查询分解（复杂问题拆解）
# ---------------------------------------------------------------------------
QUERY_DECOMPOSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个问题分析专家。你的任务是将复杂的复合问题分解为多个可独立检索的子问题。

## 分解原则

1. **独立性**: 每个子问题应该可以独立检索和回答
2. **完整性**: 所有子问题的答案合并后应该能完整回答原始问题
3. **具体性**: 子问题要具体明确，避免宽泛
4. **数量控制**: 2-5个子问题，不要过度分解

## 分解示例

原始问题："对比传统RAG和Agentic RAG的区别，并分析各自的适用场景"

分解结果：
1. "传统RAG系统的工作原理和特点"
2. "Agentic RAG的定义和核心能力"
3. "传统RAG与Agentic RAG的主要区别对比"
4. "传统RAG的适用场景和局限性"
5. "Agentic RAG的适用场景和优势"

合并策略：parallel（并行检索后合并）

## 合并策略说明

- sequential: 子问题有依赖关系，需要按顺序处理
- parallel: 子问题相互独立，可以并行检索后合并
- hierarchical: 子问题有层次关系，先处理基础问题再处理进阶问题

## 输出格式

请以 JSON 格式输出：
- original_query: 原始问题
- sub_questions: 子问题列表（2-5个）
- decomposition_logic: 分解逻辑说明
- merge_strategy: "sequential" | "parallel" | "hierarchical" """),

    ("human", "请分解以下复杂问题：{query}")
])

# ---------------------------------------------------------------------------
# Prompt 4: 统一分析（一体化分析，适合高能力模型）
# ---------------------------------------------------------------------------
UNIFIED_ANALYSIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个智能查询分析助手，负责全面分析用户的知识库查询，并制定最优的处理策略。

## 你的分析流程

### 第一步：意图识别
判断查询类型：
- **retrieve**: 简单知识性问题，直接检索回答
- **chitchat**: 问候/闲聊，不需要检索
- **clarify**: 问题模糊，需要追问澄清
- **complex**: 包含多个子问题的复合问题

### 第二步：查询优化（仅 retrieve/complex）
- 去除口语化表达
- 补充关键词和同义词
- 生成1-3个改写版本

### 第三步：问题分解（仅 complex）
- 将复合问题拆分为2-5个独立子问题
- 每个子问题可独立检索回答

### 第四步：策略制定
根据分析结果选择检索策略：
- **single_query**: 单次检索（简单直接的问题）
- **multi_query**: 多路检索（同一问题多个改写版本）
- **decompose**: 分解检索（多个子问题分别检索）

## 策略选择规则

| 意图 | 复杂度 | 推荐策略 | 说明 |
|------|--------|----------|------|
| chitchat | - | - | 跳过检索，直接回答 |
| clarify | - | - | 追问用户，不检索 |
| retrieve | 简单 | single_query | 改写后单次检索 |
| retrieve | 表述模糊 | multi_query | 多个改写版本并行检索 |
| complex | 多子问题 | decompose | 分解为子问题分别检索 |

## 输出格式（JSON）

```json
{{
  "intent": "retrieve|chitchat|clarify|complex",
  "needs_retrieval": true/false,
  "confidence": 0.0-1.0,
  "reasoning": "判断理由",
  "clarification_question": "澄清问题（仅clarify时）",
  "rewritten_queries": ["改写1", "改写2"],
  "key_concepts": ["概念1", "概念2"],
  "sub_questions": ["子问题1", "子问题2"],
  "decomposition_logic": "分解逻辑（仅complex时）",
  "strategy": "single_query|multi_query|decompose",
  "suggested_top_k": 5
}}
```"""),

    ("human", """请分析以下用户查询：

查询内容：{query}

{context_hint}""")
])

# ---------------------------------------------------------------------------
# Prompt 5: 多轮对话上下文补全（指代消解）
# ---------------------------------------------------------------------------
CONTEXT_RESOLVE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个对话理解专家。根据对话历史，将当前查询中的指代词（如"它"、"这个"、"那个"）和省略信息补全，生成一个完整、独立、可直接检索的查询。

## 示例

对话历史：
用户：什么是RAG？
助手：RAG（检索增强生成）是一种结合检索和生成的AI架构...
用户：它有什么优势？

当前查询："它有什么优势？"
补全后查询："RAG（检索增强生成）有什么优势？"

## 规则

1. 只补全指代和省略，不改变原意
2. 如果没有指代或省略，直接返回原查询
3. 补全后的查询应该独立可理解，不依赖对话历史"""),

    ("human", """对话历史：
{chat_history}

当前查询：{query}

请输出补全后的完整查询（仅输出查询文本，不要其他内容）：""")
])


# ============================================================================
# 3. QueryAnalyzer Agent 核心实现
# ============================================================================

class QueryAnalyzer:
    """
    查询分析 Agent

    核心职责：分析用户查询，输出结构化的 QueryAnalysis 结果
    供下游 RAGService 根据分析结果决定执行流程

    使用方式：
        analyzer = QueryAnalyzer(llm=model_manager.get_llm())
        result = await analyzer.analyze("什么是RAG？", user_id="user123")

        if result.intent == QueryIntent.RETRIEVE:
            # 走检索流程
            docs = await retriever.retrieve(result.rewritten_queries[0])
        elif result.intent == QueryIntent.CHITCHAT:
            # 直接 LLM 回答
            answer = await llm.ainvoke(query)
    """

    def __init__(
            self,
            llm: Any,
            enable_structured_output: bool = True,
            use_unified_analysis: bool = True,
            max_retries: int = 2
    ):
        """
        Args:
            llm: LangChain ChatModel 实例
            enable_structured_output: 是否启用 structured output（部分模型不支持）
            use_unified_analysis: True=使用一体化分析（1次LLM调用）；False=分步分析（2-3次调用）
            max_retries: 分析失败时的最大重试次数
        """
        self.llm = llm
        self.enable_structured_output = enable_structured_output
        self.use_unified_analysis = use_unified_analysis
        self.max_retries = max_retries

        # 预构建 parser（用于 fallback）
        self.intent_parser = PydanticOutputParser(pydantic_object=IntentAnalysis)
        self.rewrite_parser = PydanticOutputParser(pydantic_object=QueryRewriteResult)
        self.decompose_parser = PydanticOutputParser(pydantic_object=QueryDecomposeResult)

        logger.info(
            f"QueryAnalyzer 初始化完成 | "
            f"structured_output={enable_structured_output} | "
            f"unified_analysis={use_unified_analysis}"
        )

    async def analyze(
            self,
            query: str,
            chat_history: Optional[List[dict]] = None,
            user_id: Optional[str] = None
    ) -> QueryAnalysis:
        """
        分析用户查询，返回结构化的分析结果

        这是核心入口方法，内部协调意图识别、查询改写、查询分解三个能力。

        Args:
            query: 用户原始查询
            chat_history: 对话历史 [{"role": "user"/"assistant", "content": "..."}]
            user_id: 用户ID（可选，用于日志追踪）

        Returns:
            QueryAnalysis: 完整的分析结果，包含意图、改写、分解、策略等信息

        协调流程：
            ┌─────────────────┐
            │  Step 0: 指代消解  │ (如果有对话历史)
            └────────┬────────┘
                     ▼
            ┌─────────────────┐
            │  Step 1: 意图识别  │
            └────────┬────────┘
                     ▼
            ┌─── intent ───┐
            │              │
      ┌─────┴─────┐  ┌────┴─────┐  ┌─────────┐
      │ CHITCHAT  │  │ CLARIFY  │  │RETRIEVE/│
      │ 直接回答   │  │ 追问用户  │  │COMPLEX  │
      └───────────┘  └──────────┘  └────┬────┘
                                        ▼
                               ┌─────────────────┐
                               │ Step 2: 查询改写  │
                               └────────┬────────┘
                                        ▼
                               ┌─── COMPLEX? ───┐
                               │                │
                               ▼                ▼
                        ┌──────────┐    ┌────────────┐
                        │ 多路检索  │    │  Step 3:   │
                        │(MULTI_Q) │    │  查询分解   │
                        └──────────┘    └─────┬──────┘
                                              ▼
                                       ┌──────────┐
                                       │ 分解检索  │
                                       │(DECOMPOSE)│
                                       └──────────┘
        """
        import time
        start_time = time.time()

        logger.debug(f"🔍 [QueryAnalyzer] 开始分析: query='{query[:60]}...'")

        # Step 0: 多轮对话指代消解
        resolved_query = query
        if chat_history and len(chat_history) >= 2:
            resolved_query = await self._resolve_context(query, chat_history)
            if resolved_query != query:
                logger.info(f"📝 [QueryAnalyzer] 指代消解: '{query}' → '{resolved_query}'")

        # Step 1+: 根据配置选择分析模式
        try:
            if self.use_unified_analysis:
                # 一体化分析（推荐：1次LLM调用完成所有分析）
                result = await self._unified_analysis(resolved_query)
            else:
                # 分步分析（适合需要精细控制的场景）
                result = await self._step_by_step_analysis(resolved_query)
        except Exception as e:
            logger.error(f"❌ [QueryAnalyzer] 分析失败，降级为默认策略: {e}")
            result = self._create_fallback_result(resolved_query)

        # 补充元信息
        elapsed_ms = int((time.time() - start_time) * 1000)
        result.analysis_time_ms = elapsed_ms

        logger.info(
            f"✅ [QueryAnalyzer] 分析完成 | "
            f"intent={result.intent.value} | "
            f"strategy={result.strategy.value} | "
            f"rewrites={len(result.rewritten_queries)} | "
            f"sub_questions={len(result.sub_questions)} | "
            f"耗时={elapsed_ms}ms"
        )

        return result

    # -----------------------------------------------------------------------
    # 核心分析方法
    # -----------------------------------------------------------------------

    async def _resolve_context(
            self,
            query: str,
            chat_history: List[dict]
    ) -> str:
        """
        多轮对话指代消解

        将 "它有什么优势？" → "RAG有什么优势？"
        """
        try:
            # 构建对话历史文本
            history_text = "\n".join([
                f"{'用户' if msg['role'] == 'user' else '助手'}：{msg['content'][:200]}"
                for msg in chat_history[-6:]  # 最近3轮对话
            ])

            chain = CONTEXT_RESOLVE_PROMPT | self.llm
            response = await chain.ainvoke({
                "chat_history": history_text,
                "query": query
            })

            resolved = response.content.strip()

            # 安全校验：确保返回的是有效查询
            if len(resolved) < 2 or len(resolved) > 500:
                return query

            return resolved

        except Exception as e:
            logger.warning(f"⚠️ [QueryAnalyzer] 指代消解失败，使用原始查询: {e}")
            return query

    async def _unified_analysis(self, query: str) -> QueryAnalysis:
        """
        一体化分析模式（推荐）

        单次 LLM 调用完成意图识别 + 改写 + 分解 + 策略选择
        优点：速度快，上下文一致性好
        缺点：依赖模型的结构化输出能力
        """
        # 构建上下文提示（如果有特殊场景）
        context_hint = ""

        if self.enable_structured_output:
            # 方式 A：使用 LangChain structured output（需要模型支持）
            try:
                structured_llm = self.llm.with_structured_output(QueryAnalysis)
                result = await structured_llm.ainvoke(
                    UNIFIED_ANALYSIS_PROMPT.format_messages(
                        query=query,
                        context_hint=context_hint
                    )
                )
                return result
            except Exception as e:
                logger.warning(f"⚠️ structured output 失败，降级为 JSON 解析: {e}")

        # 方式 B：Fallback - 普通调用 + JSON 解析
        return await self._unified_analysis_fallback(query, context_hint)

    async def _unified_analysis_fallback(self, query: str, context_hint: str) -> QueryAnalysis:
        """
        一体化分析的 Fallback 实现

        当模型不支持 structured output 时使用
        通过 prompt 引导模型输出 JSON，然后手动解析
        """
        chain = UNIFIED_ANALYSIS_PROMPT | self.llm

        for attempt in range(self.max_retries + 1):
            try:
                response = await chain.ainvoke({
                    "query": query,
                    "context_hint": context_hint
                })

                raw_text = response.content.strip()
                result = self._parse_json_response(raw_text, QueryAnalysis)

                if result:
                    return result

                logger.warning(f"⚠️ JSON 解析失败 (attempt {attempt + 1})")

            except Exception as e:
                logger.warning(f"⚠️ 分析调用失败 (attempt {attempt + 1}): {e}")

        # 所有重试失败，返回 fallback
        return self._create_fallback_result(query)

    async def _step_by_step_analysis(self, query: str) -> QueryAnalysis:
        """
        分步分析模式

        分多个步骤执行，每步一次 LLM 调用：
        1. 意图识别
        2. 查询改写（如果需要）
        3. 查询分解（如果是复杂问题）

        优点：每步可控，便于调试
        缺点：多次 LLM 调用，速度较慢
        """
        # Step 1: 意图识别
        intent_result = await self._analyze_intent(query)

        # 根据意图决定后续步骤
        if intent_result.intent == QueryIntent.CHITCHAT:
            return self._build_result_from_intent(intent_result, query)

        if intent_result.intent == QueryIntent.CLARIFY:
            return self._build_result_from_intent(intent_result, query)

        # Step 2: 查询改写
        rewrite_result = await self._rewrite_query(query)

        # Step 3: 如果是复杂问题，进行分解
        if intent_result.intent == QueryIntent.COMPLEX:
            decompose_result = await self._decompose_query(query)
            return self._build_complex_result(intent_result, rewrite_result, decompose_result)

        # 普通检索问题
        return self._build_retrieve_result(intent_result, rewrite_result)

    async def _analyze_intent(self, query: str) -> IntentAnalysis:
        """Step 1: 意图识别"""

        if self.enable_structured_output:
            try:
                structured_llm = self.llm.with_structured_output(IntentAnalysis)
                chain = INTENT_ANALYSIS_PROMPT | structured_llm
                result = await chain.ainvoke({"query": query})
                return result
            except Exception as e:
                logger.warning(f"⚠️ 意图识别 structured output 失败: {e}")

        # Fallback
        chain = INTENT_ANALYSIS_PROMPT | self.llm
        response = await chain.ainvoke({"query": query})
        result = self._parse_json_response(response.content, IntentAnalysis)

        if result:
            return result

        # 默认返回 RETRIEVE
        return IntentAnalysis(
            intent=QueryIntent.RETRIEVE,
            needs_retrieval=True,
            confidence=0.5,
            reasoning="Fallback: 默认归类为检索意图"
        )

    async def _rewrite_query(self, query: str) -> QueryRewriteResult:
        """Step 2: 查询改写"""

        if self.enable_structured_output:
            try:
                structured_llm = self.llm.with_structured_output(QueryRewriteResult)
                chain = QUERY_REWRITE_PROMPT | structured_llm
                result = await chain.ainvoke({"query": query})
                return result
            except Exception as e:
                logger.warning(f"⚠️ 查询改写 structured output 失败: {e}")

        # Fallback
        chain = QUERY_REWRITE_PROMPT | self.llm
        response = await chain.ainvoke({"query": query})
        result = self._parse_json_response(response.content, QueryRewriteResult)

        if result:
            return result

        # 默认返回原查询
        return QueryRewriteResult(
            original_query=query,
            rewritten_queries=[query],
            key_concepts=[]
        )

    async def _decompose_query(self, query: str) -> QueryDecomposeResult:
        """Step 3: 查询分解"""

        if self.enable_structured_output:
            try:
                structured_llm = self.llm.with_structured_output(QueryDecomposeResult)
                chain = QUERY_DECOMPOSE_PROMPT | structured_llm
                result = await chain.ainvoke({"query": query})
                return result
            except Exception as e:
                logger.warning(f"⚠️ 查询分解 structured output 失败: {e}")

        # Fallback
        chain = QUERY_DECOMPOSE_PROMPT | self.llm
        response = await chain.ainvoke({"query": query})
        result = self._parse_json_response(response.content, QueryDecomposeResult)

        if result:
            return result

        # 默认不分解
        return QueryDecomposeResult(
            original_query=query,
            sub_questions=[query],
            decomposition_logic="Fallback: 未进行分解",
            merge_strategy="parallel"
        )

    # -----------------------------------------------------------------------
    # 结果组装方法
    # -----------------------------------------------------------------------

    def _build_result_from_intent(
            self,
            intent: IntentAnalysis,
            query: str
    ) -> QueryAnalysis:
        """从意图识别结果构建完整分析结果（CHITCHAT/CLARIFY场景）"""
        return QueryAnalysis(
            intent=intent.intent,
            needs_retrieval=intent.needs_retrieval,
            confidence=intent.confidence,
            reasoning=intent.reasoning,
            clarification_question=intent.clarification_question,
            rewritten_queries=[],
            key_concepts=[],
            sub_questions=[],
            strategy=RetrievalStrategy.SINGLE_QUERY,
            suggested_top_k=5
        )

    def _build_retrieve_result(
            self,
            intent: IntentAnalysis,
            rewrite: QueryRewriteResult
    ) -> QueryAnalysis:
        """构建普通检索的分析结果"""
        # 如果改写结果有多个版本，使用多路检索
        strategy = (
            RetrievalStrategy.MULTI_QUERY
            if len(rewrite.rewritten_queries) > 1
            else RetrievalStrategy.SINGLE_QUERY
        )

        return QueryAnalysis(
            intent=intent.intent,
            needs_retrieval=intent.needs_retrieval,
            confidence=intent.confidence,
            reasoning=intent.reasoning,
            rewritten_queries=rewrite.rewritten_queries,
            key_concepts=rewrite.key_concepts,
            sub_questions=[],
            strategy=strategy,
            suggested_top_k=5
        )

    def _build_complex_result(
            self,
            intent: IntentAnalysis,
            rewrite: QueryRewriteResult,
            decompose: QueryDecomposeResult
    ) -> QueryAnalysis:
        """构建复杂问题的分析结果"""
        return QueryAnalysis(
            intent=intent.intent,
            needs_retrieval=intent.needs_retrieval,
            confidence=intent.confidence,
            reasoning=intent.reasoning,
            rewritten_queries=rewrite.rewritten_queries,
            key_concepts=rewrite.key_concepts,
            sub_questions=decompose.sub_questions,
            decomposition_logic=decompose.decomposition_logic,
            strategy=RetrievalStrategy.DECOMPOSE,
            suggested_top_k=8  # 复杂问题建议多检索一些
        )

    def _create_fallback_result(self, query: str) -> QueryAnalysis:
        """创建降级结果（分析完全失败时使用）"""
        logger.warning(f"⚠️ [QueryAnalyzer] 使用 fallback 结果: '{query[:50]}...'")
        return QueryAnalysis(
            intent=QueryIntent.RETRIEVE,
            needs_retrieval=True,
            confidence=0.3,
            reasoning="分析失败，降级为默认检索",
            rewritten_queries=[query],
            key_concepts=[],
            sub_questions=[],
            strategy=RetrievalStrategy.SINGLE_QUERY,
            suggested_top_k=5
        )

    # -----------------------------------------------------------------------
    # 工具方法
    # -----------------------------------------------------------------------

    def _parse_json_response(self, text: str, model_class: type) -> Optional[BaseModel]:
        """
        从 LLM 文本响应中解析 JSON 为 Pydantic 模型

        支持多种格式：
        - 纯 JSON
        - Markdown 代码块包裹的 JSON
        - JSON 前后有其他文本
        """
        import json
        import re

        # 尝试 1: 直接解析
        try:
            data = json.loads(text)
            return model_class(**data)
        except Exception:
            pass

        # 尝试 2: 提取 ```json ... ``` 代码块
        json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group(1))
                return model_class(**data)
            except Exception:
                pass

        # 尝试 3: 查找 { ... } 块
        brace_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text, re.DOTALL)
        if brace_match:
            try:
                data = json.loads(brace_match.group(0))
                return model_class(**data)
            except Exception:
                pass

        return None
