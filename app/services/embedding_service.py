"""
向量编码服务：基于 BGE-M3 实现 Dense(语义) + Sparse(BM25) 双路向量编码。
严格适配 Milvus 2.4+ Hybrid Search 与 Parent-Child 检索架构。
"""

import logging
import torch
from typing import List, Tuple, Dict, Any
from FlagEmbedding import BGEM3FlagModel
from app.core.config import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    BGE-M3 编码服务类
    提供批量文档编码与单 Query 编码，自动处理稀疏向量格式转换与向量归一化。
    """

    def __init__(
            self,
            model_name: str = "BAAI/bge-m3",
            device: str = None,
            use_fp16: bool = True,
            batch_size: int = 32
    ):
        self.model_name = model_name
        self.batch_size = batch_size

        # 自动检测设备
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        logger.info(f"Initializing BGE-M3 on device: {self.device} | FP16: {use_fp16} | Batch: {batch_size}")

        # 加载模型 (FlagEmbedding 官方优化库)
        try:
            self.model = BGEM3FlagModel(
                model_name_or_path=model_name,
                use_fp16=use_fp16,
                device=self.device,
                normalize_embeddings=True
            )
            logger.info("BGE-M3 model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load BGE-M3 model: {e}")
            raise

    # def _normalize_dense(self, vecs: torch.Tensor) -> List[List[float]]:
    #     """对 Dense 向量进行 L2 归一化，适配 Milvus IP (内积) 相似度计算"""
    #     # IP 相似度在向量归一化后等价于 Cosine 相似度，且计算更快
    #     norm = torch.norm(vecs, p=2, dim=1, keepdim=True)
    #     vecs = vecs / norm.clamp(min=1e-12)
    #     return vecs.tolist()
    #  加载模型的时候已经设置 normalize_embeddings=True 已经将向量单位化，不需要逻辑实现

    def _clean_sparse_types(self, sparse_vecs: List[Dict[int, float]]) -> List[Dict[int, float]]:
        """
        BGE-M3 返回的 key 通常是 numpy.int64，而 PyMilvus 严格要求 Python 原生 int。
        此方法确保所有 key 和 value 都是 Python 原生类型，防止 Milvus 插入报错。
        """
        clean_vecs = []
        for vec in sparse_vecs:
            # 强制转换为 Python 原生 int 和 float
            clean_vec = {int(k): float(v) for k, v in vec.items()}
            clean_vecs.append(clean_vec)
        return clean_vecs

    def embed_documents(self, texts: List[str]) -> Tuple[List[List[float]], List[Dict[int, float]]]:
        """
        批量编码文档块。（用于入库）
        返回: (Dense向量列表, Sparse向量列表)
        """
        if not texts:
            return [], []

        logger.debug(f"Encoding {len(texts)} document chunks...")
        with torch.no_grad():
            result = self.model.encode(
                texts,
                batch_size=self.batch_size,
                max_length=8192,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False
            )

        dense_vecs = result['dense_vecs'].tolist()
        sparse_vecs = self._clean_sparse_types(result['lexical_weights'])

        logger.debug(
            f"Encoding completed. Dense dim: {len(dense_vecs[0])} | Sparse avg terms: {sum(len(s) for s in sparse_vecs) / len(sparse_vecs):.1f}")
        return dense_vecs, sparse_vecs

    def embed_query(self, text: str) -> Tuple[List[float], Dict[int, float]]:
        """
        编码用户查询（用于检索）。
        返回: (Dense向量, Sparse向量)
        """
        if not text or not text.strip():
            raise ValueError("Query text cannot be empty.")

        with torch.no_grad():
            result = self.model.encode(
                [text],
                batch_size=1,
                max_length=8192,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False
            )

        dense_vec = result['dense_vecs'][0].tolist()
        sparse_vec = self._clean_sparse_types([result['lexical_weights'][0]])[0]

        return dense_vec, sparse_vec

    def embed_for_colbert_rerank(self, texts: List[str]) -> List[List[List[float]]]:
        """
        编码文本的 ColBERT 多向量（用于精细化重排序）。
        返回: List[List[List[float]]]，每个文本对应一组 token 级向量
        """
        if not texts:
            return []

        with torch.no_grad():
            result = self.model.encode(
                texts,
                batch_size=self.batch_size,
                max_length=8192,
                return_dense=False,
                return_sparse=False,
                return_colbert_vecs=True
            )

        colbert_vecs_list = []
        for vecs in result['colbert_vecs']:
            colbert_vecs_list.append(vecs.tolist())

        return colbert_vecs_list


# ==========================================
# 全局单例实例 (供 Agent/Service 层调用)
# ==========================================
embedding_service = EmbeddingService(
    model_name=settings.EMBEDDING_MODEL_NAME,
    device=settings.EMBEDDING_DEVICE or None,
    use_fp16=settings.EMBEDDING_USE_FP16,
    batch_size=settings.EMBEDDING_BATCH_SIZE,
)