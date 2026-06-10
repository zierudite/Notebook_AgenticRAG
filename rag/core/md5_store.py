import os
import aiosqlite
from datetime import datetime
from typing import List, Dict, Optional
from loguru import logger

from rag.config import app_config


class MD5Store:
    """
    文档元数据仓储层 (基于 SQLite + FTS5)
    负责管理“文档级别”的关系型数据，以及“切片级别”的 BM25 全文检索
    """

    def __init__(self, db_path: str = None):
        self.db_path = db_path or app_config.sqlite.db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

    async def init_db(self):
        """初始化 SQLite 表结构（在应用启动时调用）"""
        async with aiosqlite.connect(self.db_path) as db:
            # 1. 创建主元数据表
            await db.execute("""
                             CREATE TABLE IF NOT EXISTS documents( 
                                id INTEGER PRIMARY KEY AUTOINCREMENT,
                                user_id TEXT NOT NULL,
                                md5 TEXT NOT NULL,
                                filename TEXT NOT NULL,
                                original_filename TEXT,
                                chunk_count INTEGER DEFAULT 0,
                                file_size INTEGER DEFAULT 0,
                                created_at TEXT NOT NULL,
                            UNIQUE(user_id,md5)
                                 )
                             """)
            await db.execute("CREATE INDEX IF NOT EXISTS idx_user_id ON documents(user_id)")

            # 2. 创建 FTS5 全文检索虚拟表
            # 注意：如果后续发现中文分词效果不好，可以引入 jieba 并改为 tokenize='jieba'
            await db.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
                    chunk_id, 
                    content, 
                    user_id,  
                    file_md5,
                    tokenize='unicode61 remove_diacritics 2'
                )
            """)

            await db.commit()
        logger.info(f"SQLite 元数据表及 FTS5 索引初始化成功: {self.db_path}")

    # ================= 元数据表 CRUD =================

    async def check_exists(self, user_id: str, md5: str) -> bool:
        """检查文件是否已存在（用于去重）"""
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                    "SELECT 1 FROM documents WHERE user_id = ? AND md5 = ?",
                    (user_id, md5)
            ) as cursor:
                return await cursor.fetchone() is not None

    async def save_document(self, user_id: str, md5: str, filename: str, chunk_count: int, file_size: int = 0):
        """保存文档元数据"""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                INSERT OR REPLACE INTO documents 
                (user_id, md5, filename, original_filename, chunk_count, file_size, created_at) 
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                user_id, md5, filename, filename, chunk_count, file_size,
                datetime.utcnow().isoformat()
            ))
            await db.commit()

    async def get_user_documents(self, user_id: str) -> List[Dict]:
        """获取用户文档列表"""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                    "SELECT md5, filename, original_filename, chunk_count, created_at FROM documents WHERE user_id = ? ORDER BY created_at DESC",
                    (user_id,)
            ) as cursor:
                rows = await cursor.fetchall()
                return [dict(row) for row in rows]

    async def get_md5_by_filename(self, user_id: str, filename: str) -> Optional[str]:
        """根据文件名查 MD5"""
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                    "SELECT md5 FROM documents WHERE user_id = ? AND filename = ?",
                    (user_id, filename)
            ) as cursor:
                row = await cursor.fetchone()
                return row[0] if row else None

    async def delete_by_md5(self, user_id: str, md5: str):
        """删除文档记录"""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("DELETE FROM documents WHERE user_id = ? AND md5 = ?", (user_id, md5))
            await db.commit()

    async def delete_by_user(self, user_id: str):
        """清空用户所有文档记录"""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("DELETE FROM documents WHERE user_id = ?", (user_id,))
            await db.commit()

    # ================= FTS5 全文检索 (BM25) =================

    async def save_chunks_to_fts_batch(self, chunks_data: List[Dict]):
        """
        批量写入 FTS5 虚拟表
        chunks_data 格式: [{"chunk_id": "...", "content": "...", "user_id": "...", "file_md5": "..."}]
        """
        if not chunks_data:
            return

        async with aiosqlite.connect(self.db_path) as db:
            await db.executemany(
                "INSERT INTO documents_fts (chunk_id, content, user_id, file_md5) VALUES (:chunk_id, :content, :user_id, :file_md5)",
                chunks_data
            )
            await db.commit()

    async def bm25_search(self, query: str, user_id: str, k: int = 20) -> List[Dict]:
        """
        核心：执行原生支持 Filter 的 BM25 检索
        """
        if not query or not user_id:
            return []

        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row

            # 1. 转义用户输入中的双引号，防止 FTS5 语法崩溃
            safe_query = query.replace('"', '""')

            # 2. 构造 FTS5 专用的 MATCH 表达式：同时匹配内容和 user_id
            # 语法：'"用户查询" AND user_id:"用户ID"'
            match_expr = f'"{safe_query}" AND user_id:"{user_id}"'

            # 3. 执行查询
            # 注意：bm25() 函数返回的是负数，越接近 0 分数越高，所以用 ASC 升序
            sql = """
                  SELECT chunk_id, content, bm25(documents_fts) as score
                  FROM documents_fts
                  WHERE documents_fts MATCH ?
                  ORDER BY score ASC LIMIT ? \
                  """

            async with db.execute(sql, (match_expr, k)) as cursor:
                rows = await cursor.fetchall()
                return [dict(row) for row in rows]

    async def delete_chunks_from_fts(self, user_id: str, md5_hex: str):
        """
        根据 user_id 和 md5 删除 FTS5 表中的数据
        """
        async with aiosqlite.connect(self.db_path) as db:

            match_expr = f'file_md5:"{md5_hex}"'

            await db.execute(
                "DELETE FROM documents_fts WHERE documents_fts MATCH ?",
                (match_expr,)
            )
            await db.commit()