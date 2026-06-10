import asyncio
import os
import shutil
from typing import List, Dict, Optional, Any
from loguru import logger

from rag.core.vector_db import VectorDB
from rag.core.md5_store import MD5Store
from rag.document_handler.processor import DocumentHandler
from rag.retrievers.base_retriever import BaseRetriever


class DocumentService:
    """
    文档业务服务层
    负责业务编排和查询（协调 VectorDB、MD5Store、DocumentHandler 和 Retriever）
    """

    def __init__(
            self,
            vector_db: VectorDB,
            md5_store: MD5Store,
            document_handler: DocumentHandler,
            retriever: Optional[BaseRetriever] = None
    ):
        self.vector_db = vector_db
        self.md5_store = md5_store
        self.handler = document_handler
        self.retriever = retriever

    # ================= 文档查询功能 =================

    async def get_user_documents(self, user_id: str) -> List[Dict[str, Any]]:
        """
        获取用户文档列表（直接查 SQLite，毫秒级返回）
        :param user_id: 用户id
        :return:[
                    {
                    'filename': r['filename'],
                    'md5': r['md5'],
                    'chunk_count': r.get('chunk_count', 0),
                    'file_size': r.get('file_size', 0),
                    'created_at': r.get('created_at')
                    },
                ]
        """
        try:
            records = await self.md5_store.get_user_documents(user_id)

            result = [
                {
                    'filename': r['filename'],
                    'md5': r['md5'],
                    'chunk_count': r.get('chunk_count', 0),
                    'file_size': r.get('file_size', 0),
                    'created_at': r.get('created_at')
                }
                for r in records
            ]

            logger.info(f"获取用户 {user_id} 的文档列表，共 {len(result)} 个文件")
            return result

        except Exception as e:
            logger.exception(f"获取用户 {user_id} 的文档列表失败")
            return []

    async def get_document_chunks(
            self,
            user_id: str,
            filename: str,
            include_content: bool = True
    ) -> Dict[str, Any]:
        """获取文档的切片信息"""
        try:
            # 1. 从关系型数据库获取 MD5
            md5_hex = await self.md5_store.get_md5_by_filename(user_id, filename)
            if not md5_hex:
                logger.warning(f"⚠️ 文件 {filename} 不存在于用户 {user_id} 的知识库中")
                return {'total_chunks': 0, 'chunks': [], 'filename': filename, 'md5': None}

            # 2. 从 ChromaDB 精准查询（使用 MD5 过滤）
            where_clause = {"$and": [{"user_id": user_id}, {"file_md5": md5_hex}]}
            include_fields = ['metadatas'] + (['documents'] if include_content else [])

            all_docs = await asyncio.to_thread(
                self.vector_db.store.get,
                include=include_fields,
                where=where_clause
            )

            # 3. 组装切片数据
            chunks = []
            for i, doc_id in enumerate(all_docs['ids']):
                metadata = all_docs['metadatas'][i]
                content = all_docs['documents'][i] if include_content and i < len(all_docs.get('documents', [])) else ""

                image_paths = metadata.get('image_paths', [])
                images = [f"/knowledge/image/{md5_hex}/{img}" for img in image_paths] if isinstance(image_paths,
                                                                                                    list) else []

                chunks.append({
                    'chunk_id': doc_id,
                    'index': metadata.get('chunk_index', i),
                    'content': content,
                    'page_number': metadata.get('page_number', 0),
                    'file_md5': metadata.get('file_md5', md5_hex),
                    'images': images,
                })

            # 按 chunk_index 排序
            chunks.sort(key=lambda x: x.get('index', 0))

            logger.info(f"📄 获取文档 {filename} 的切片信息，共 {len(chunks)} 个切片")

            return {
                'filename': filename,
                'md5': md5_hex,
                'total_chunks': len(chunks),
                'chunks': chunks
            }

        except Exception as e:
            logger.exception(f"❌ 获取文档 {filename} 的切片信息失败")
            return {'total_chunks': 0, 'chunks': [], 'filename': filename, 'md5': None}

    async def get_document_detail(self, user_id: str, filename: str) -> Dict[str, Any]:
        """获取文档的详细信息（聚合信息）"""
        try:
            # 1. 从 MD5Store 获取基础信息
            # ✅ 修复：使用正确的方法名
            md5_hex = await self.md5_store.get_md5_by_filename(user_id, filename)
            if not md5_hex:
                return {'exists': False}

            # 从元数据表获取详细信息
            records = await self.md5_store.get_user_documents(user_id)
            md5_info = next((r for r in records if r['md5'] == md5_hex), None)

            if not md5_info:
                return {'exists': False}

            # 2. 获取切片统计信息（不包含具体内容）
            chunks_info = await self.get_document_chunks(
                user_id=user_id,
                filename=filename,
                include_content=False
            )

            # 3. 组装详细信息
            detail = {
                'exists': True,
                'filename': filename,
                'original_filename': md5_info.get('original_filename', filename),
                'md5': md5_hex,
                'chunk_count': md5_info.get('chunk_count', chunks_info['total_chunks']),
                'file_size': md5_info.get('file_size', 0),
                'created_at': md5_info.get('created_at'),
                'total_chunks': chunks_info['total_chunks'],
            }

            logger.info(f"📊 获取文档详情: {filename}")
            return detail

        except Exception as e:
            logger.exception(f"❌ 获取文档详情 {filename} 失败")
            return {'exists': False, 'error': str(e)}

    # ================= 文档处理流程 (配合 RQ) =================

    async def process_and_store(
            self,
            file_path: str,
            md5_hex: str,
            filename: str,
            user_id: str,
            progress_callback=None
    ) -> Dict[str, Any]:
        """
        核心入库流程（供 RQ 任务调用）

        完整流程：
        1. 幂等性检查
        2. 加载文档 -> 标准化 Metadata -> 切分
        3. 批量写入 ChromaDB (向量检索)
        4. 🌟 批量写入 SQLite FTS5 (BM25 检索)
        5. 写入 SQLite 元数据表
        6. 清理临时文件
        """
        result = {
            'success': False,
            'chunk_count': 0,
            'message': ''
        }

        try:
            # 1. 检查是否已存在（幂等性检查）
            exists = await self.md5_store.check_exists(user_id, md5_hex)
            if exists:
                logger.info(f"⏭️ 文件 {filename} 已存在，跳过处理")
                result['message'] = '文件已存在'
                result['success'] = True
                return result

            # 2. 调用 Handler 处理文档（加载 -> 标准化 -> 切分）
            if progress_callback:
                await progress_callback({'step': 'processing', 'message': '正在解析文档...', 'progress': 20})

            logger.info(f"📥 开始处理文档: {filename} (user={user_id}, md5={md5_hex})")
            chunks = await self.handler.process_file_to_chunks(file_path, md5_hex, user_id)

            if not chunks:
                raise ValueError("文档切分后为空，可能是文件内容为空或格式不支持")

            logger.info(f"✂️ 文档切分完成，共 {len(chunks)} 个切片")

            if progress_callback:
                await progress_callback(
                    {'step': 'processing', 'message': f'切分完成，共 {len(chunks)} 个片段', 'progress': 50})

            # 3. 🌟 核心：双写逻辑 (同时写入 ChromaDB 和 SQLite FTS5)
            if progress_callback:
                await progress_callback({'step': 'storing', 'message': '正在存入数据库...', 'progress': 60})

            batch_size = 100
            total_batches = (len(chunks) + batch_size - 1) // batch_size

            for batch_idx in range(0, len(chunks), batch_size):
                batch = chunks[batch_idx:batch_idx + batch_size]

                # 3.1 写入 ChromaDB (向量检索用)
                await self.vector_db.add_documents(batch)

                # 3.2 🌟 同步写入 SQLite FTS5 (BM25 全文检索用)
                fts_data = [
                    {
                        "chunk_id": chunk.metadata.get("chunk_id", f"{md5_hex}_{i}"),
                        "content": chunk.page_content,
                        "user_id": user_id,
                        "file_md5": md5_hex
                    }
                    for i, chunk in enumerate(batch)
                ]
                await self.md5_store.save_chunks_to_fts_batch(fts_data)

                current_batch = batch_idx // batch_size + 1
                if progress_callback:
                    progress = 60 + int((current_batch / total_batches) * 30)
                    await progress_callback({
                        'step': 'storing',
                        'message': f'写入进度 ({current_batch}/{total_batches})',
                        'progress': progress
                    })

            # 4. 写入 SQLite 元数据表（统计信息）
            if progress_callback:
                await progress_callback({'step': 'finalizing', 'message': '正在保存元数据...', 'progress': 95})

            file_size = os.path.getsize(file_path) if os.path.exists(file_path) else 0
            await self.md5_store.save_document(
                user_id=user_id,
                md5=md5_hex,
                filename=filename,
                chunk_count=len(chunks),
                file_size=file_size
            )

            # 5. 清理临时文件
            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                    logger.debug(f"🗑️ 已删除临时文件: {file_path}")
                except Exception as cleanup_err:
                    logger.warning(f"⚠️ 清理临时文件失败: {cleanup_err}")

            # 6. 完成
            result['success'] = True
            result['chunk_count'] = len(chunks)
            result['message'] = f'成功处理 {len(chunks)} 个文本片段'

            logger.info(f"✅ 文档处理完成: {filename}, chunks={len(chunks)}")

            if progress_callback:
                await progress_callback({'step': 'completed', 'message': '处理完成', 'progress': 100})

            return result

        except Exception as e:
            logger.exception(f"❌ 文档处理失败: {filename}")
            result['success'] = False
            result['message'] = f'处理失败: {str(e)}'

            if progress_callback:
                await progress_callback({
                    'step': 'error',
                    'message': f'处理失败: {str(e)}',
                    'progress': 0,
                    'error': str(e)
                })

            # 失败时尝试清理临时文件
            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                except Exception:
                    pass

            raise  # 重新抛出异常，让 RQ 捕获

    # ================= 文档删除功能 =================

    async def delete_document(self, user_id: str, filename: str) -> bool:
        """
        删除用户文档（必须保证 向量库 + 元数据表 + FTS5表 三库一致性）
        """
        try:
            # 1. 获取 MD5
            md5_hex = await self.md5_store.get_md5_by_filename(user_id, filename)
            if not md5_hex:
                logger.warning(f"⚠️ 文件 {filename} 不存在，无法删除")
                return False

            # 2. 从 ChromaDB 删除向量数据
            await self.vector_db.delete_by_md5(user_id, md5_hex)
            logger.debug(f"🗑️ 已从向量库删除: {filename}")

            # 3. 🌟 从 SQLite FTS5 删除全文检索数据
            await self.md5_store.delete_chunks_from_fts(user_id, md5_hex)
            logger.debug(f"🗑️ 已从 FTS5 删除: {filename}")

            # 4. 从 SQLite 元数据表删除记录
            await self.md5_store.delete_by_md5(user_id, md5_hex)
            logger.debug(f"🗑️ 已从元数据库删除: {filename}")

            # 5. 清理关联的图片文件
            await self._cleanup_user_images(user_id, md5_hex)

            logger.info(f"✅ 文档及关联数据彻底删除成功: {filename}")
            return True

        except Exception as e:
            logger.exception(f"❌ 删除文档失败: {filename}")
            return False

    async def delete_all_user_documents(self, user_id: str) -> bool:
        """删除用户的所有文档"""
        try:
            documents = await self.get_user_documents(user_id)
            if not documents:
                logger.info(f"ℹ️ 用户 {user_id} 没有文档可删除")
                return True

            success_count = 0
            for doc in documents:
                if await self.delete_document(user_id, doc['filename']):
                    success_count += 1

            logger.info(f"✅ 批量删除完成: 成功 {success_count}/{len(documents)} 个文件")
            return True

        except Exception as e:
            logger.exception(f"❌ 批量删除用户 {user_id} 的文档失败")
            return False

    async def _cleanup_user_images(self, user_id: str, md5_hex: str):
        """清理用户文档关联的图片文件（多模态 PDF 提取的图片）"""
        try:
            image_dir = f"./data/extracted_images/{user_id}/{md5_hex}"
            if os.path.exists(image_dir):
                shutil.rmtree(image_dir)
                logger.debug(f"🗑️ 已清理图片目录: {image_dir}")
        except Exception as e:
            logger.warning(f"⚠️ 清理图片文件失败: {e}")

    # ================= 知识检索功能 =================

    async def search_knowledge(
            self,
            user_id: str,
            query: str,
            k: int = 5
    ) -> List[Dict[str, Any]]:
        """知识检索（协调 Retriever）"""
        if not self.retriever:
            logger.error("❌ Retriever 未初始化，无法执行检索")
            return []

        try:
            # 1. 检查用户是否有文档
            user_docs = await self.get_user_documents(user_id)
            if not user_docs:
                logger.info(f"ℹ️ 用户 {user_id} 暂无知识库文档")
                return []

            # 2. 执行检索
            # ✅ 修复：使用 filters 而不是 filter
            docs = await self.retriever.retrieve(
                query=query,
                k=k,
                filters={"user_id": user_id}
            )

            # 3. 转换为字典格式（方便序列化）
            results = [
                {
                    'content': doc.page_content,
                    'metadata': doc.metadata,
                    # 兼容 Reranker 分数或 RRF 分数
                    'score': doc.metadata.get('rerank_score', doc.metadata.get('rrf_score', 0.0))
                }
                for doc in docs
            ]

            logger.info(f"🔍 知识检索完成: query='{query[:50]}...', results={len(results)}")
            return results

        except Exception as e:
            logger.exception(f"❌ 知识检索失败: query='{query[:50]}...'")
            return []