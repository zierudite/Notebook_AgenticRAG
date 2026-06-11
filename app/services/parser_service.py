"""
企业级文档解析服务：统一将 PDF, Word, PPT, TXT 等格式解析为高质量的 Markdown。
核心依赖：MinerU (Magic-PDF) 用于 PDF，Unstructured 用于 Office 文档。
"""

import os
import re
import time
import logging
import tempfile
import shutil
from pathlib import Path
from typing import Optional

# MinerU 导入
try:
    from magic_pdf.data.data_reader_writer import FileBasedDataWriter, FileBasedDataReader
    from magic_pdf.data.dataset import PymuDocDataset
    from magic_pdf.model.doc_analyze_by_custom_model import doc_analyze
    from magic_pdf.config.enums import SupportedPdfParseMethod
except ImportError:
    logging.warning("MinerU (magic-pdf) not installed. PDF parsing will fail.")

# Unstructured 导入 (用于处理 docx, pptx, xlsx)
try:
    from unstructured.partition.auto import partition
    from unstructured.staging.markdown import convert_to_markdown
except ImportError:
    logging.warning("Unstructured not installed. Office document parsing will fail.")

logger = logging.getLogger(__name__)


class ParserService:
    """
    文档解析服务类
    负责接收各种格式的文件，将其统一转换为 Markdown 格式的字符串。
    """

    def __init__(self, temp_dir: Optional[str] = None, storage_dir: Optional[str] = None):
        """
        Args:
            temp_dir: 临时目录（用于解析过程）
                MinerU 解析时使用的临时目录。如果不指定，将使用系统临时目录。
                注意：MinerU 会生成中间文件，必须确保该目录有读写权限且定期清理。
            storage_dir: 永久存储目录（用于保存图片）
        """
        self.temp_dir = Path(temp_dir) if temp_dir else Path(tempfile.gettempdir())
        self.storage_dir = Path(storage_dir) if storage_dir else Path("/app/storage/documents")
        self._ensure_dirs()

    def _ensure_dirs(self):
        """确保所需目录存在"""
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def parse_to_markdown(self, file_path: str, keep_images: bool = False) -> str:
        """
        统一入口：根据文件扩展名路由到对应的解析器，最终返回 Markdown 字符串。

        Args:
            file_path: 文件路径
            keep_images: 是否保留图片（默认False）

        Returns:
            解析后的 Markdown 格式字符串

        Raises:
            ValueError: 不支持的文件格式
            FileNotFoundError: 文件不存在
            Exception: 解析过程中的其他错误
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = path.suffix.lower()
        logger.info(f"Starting to parse file: {path.name} (Type: {ext})")
        start_time = time.perf_counter()

        try:
            if ext == '.pdf':
                markdown_content = self._parse_pdf_with_mineru(file_path, keep_images)
            elif ext in ['.docx', '.pptx', '.xlsx', '.html', '.txt']:
                markdown_content = self._parse_with_unstructured(file_path)
            else:
                raise ValueError(f"Unsupported file format: {ext}")

            elapsed_time = time.perf_counter() - start_time
            logger.info(
                f"Successfully parsed {path.name} to Markdown in {elapsed_time:.2f}s. Length: {len(markdown_content)} chars.")

            return markdown_content

        except Exception as e:
            logger.error(f"Failed to parse {file_path}: {str(e)}", exc_info=True)
            raise RuntimeError(f"Document parsing failed for {path.name}: {str(e)}")

    def _parse_pdf_with_mineru(self, file_path: str, keep_images: bool = False) -> str:
        """
        使用 MinerU (Magic-PDF) 解析 PDF 文件。
        """
        path = Path(file_path)
        # 为每次解析创建独立的临时子目录，防止并发冲突
        task_id = f"mineru_{path.stem}_{int(time.time())}"  # 输出：mineru_论文_1718023825
        work_dir = Path(self.temp_dir) / task_id
        work_dir.mkdir(parents=True, exist_ok=True)

        try:
            # 1. 初始化 Reader 和 Writer
            reader = FileBasedDataReader("")  # root
            writer = FileBasedDataWriter(str(work_dir))

            # 2. 读取 PDF 文件内容
            pdf_bytes = reader.read(file_path)

            # 3. 创建 Dataset
            ds = PymuDocDataset(pdf_bytes)

            # 4. 判断 PDF 类型并选择解析方法
            # 如果 PDF 是纯文本型，使用 OCR 模式可能更快且准确；如果是扫描版，必须用 OCR
            # 这里默认使用 auto 模式，MinerU 会自动判断
            infer_result = ds.apply(doc_analyze, ocr=True)

            # 5. 执行 Pipeline 解析
            pipe_result = infer_result.pipe_ocr_mode(writer)
            # 注：如果您的 PDF 都是高质量电子版，可尝试 pipe_txt_mode 提升速度

            # 6. 获取生成的 Markdown 内容
            # MinerU 会将 md 文件写入 work_dir，文件名通常与输入文件同名
            md_file_path = work_dir / f"{path.stem}.md"

            if not md_file_path.exists():
                # 兼容不同版本 MinerU 的输出文件名
                md_files = list(work_dir.glob("*.md"))
                if not md_files:
                    raise RuntimeError("MinerU failed to generate markdown file.")
                md_file_path = md_files[0]

            with open(md_file_path, 'r', encoding='utf-8') as f:
                markdown_content = f.read()

            if keep_images:
                markdown_content = self._process_and_save_images(
                    markdown_content=markdown_content,
                    work_dir=work_dir,
                    document_id=path.stem
                )

            logger.info(f"Successfully parsed {path.name} ({len(markdown_content)} chars)")
            return markdown_content

        except Exception as e:
            logger.error(f"Failed to parse {file_path}: {e}", exc_info=True)
            raise RuntimeError(f"PDF parsing failed: {str(e)}")

        finally:
            # 7. 清理临时文件 (企业级关键：防止磁盘被中间文件/图片撑爆)
            if keep_images:
                self._cleanup_non_images(work_dir)
            else:
                self._cleanup_dir(work_dir)

    def _parse_with_unstructured(self, file_path: str) -> str:
        """
        使用 Unstructured 解析 Office 文档 (docx, pptx, xlsx) 及文本文件。
        Unstructured 能很好地保留标题层级和表格结构，并输出为 Markdown。
        """
        try:
            # partition 会自动根据文件扩展名选择合适的解析器
            elements = partition(
                filename=file_path,
                strategy="auto",  # auto, hi_res, fast
                # hi_res 会使用 OCR，效果好但慢；auto 会根据文件类型自动选择
            )

            # 将解析出的 elements 转换为 Markdown 字符串
            markdown_content = convert_to_markdown(elements)
            return markdown_content

        except Exception as e:
            logger.error(f"Unstructured parsing failed for {file_path}: {str(e)}")
            # Fallback: 如果 unstructured 失败，尝试作为纯文本读取
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()

    def _cleanup_dir(self, dir_path: Path):
        """安全地删除临时目录及其所有内容"""
        try:
            if dir_path.exists() and dir_path.is_dir():
                shutil.rmtree(dir_path)
                logger.debug(f"Cleaned up temporary directory: {dir_path}")
        except Exception as e:
            logger.warning(f"Failed to cleanup temporary directory {dir_path}: {str(e)}")

    def _process_and_save_images(self, markdown_content: str, work_dir: Path, document_id: str) -> str:
        """
        处理并保存图片到永久存储，更新 Markdown 中的路径

        Returns:
            更新后的 Markdown 内容
        """
        images_dir = work_dir / "images"
        if not images_dir.exists():
            logger.warning(f"No images directory found in {work_dir}")
            return markdown_content

        # 生成永久存储路径
        # 例如：/app/storage/documents/{document_id}/images/
        permanent_images_dir = self.storage_dir / document_id / "images"
        permanent_images_dir.mkdir(parents=True, exist_ok=True)

        # 复制所有图片
        saved_images = []
        for img_file in images_dir.glob("*"):
            if img_file.is_file() and img_file.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                shutil.copy2(img_file, permanent_images_dir / img_file.name)
                saved_images.append(img_file.name)

        logger.info(f"Saved {len(saved_images)} images to {permanent_images_dir}")

        # 生成 URL 基础路径（用于前端访问）
        # 例如：/api/documents/{document_id}/images/
        url_base = f"/api/documents/{document_id}/images"

        # 更新 Markdown 中的图片路径
        updated_markdown = self._update_image_paths(
            markdown=markdown_content,
            old_base="images",
            new_base=url_base
        )

        return updated_markdown

    def _update_image_paths(self, markdown: str, old_base: str, new_base: str) -> str:
        """更新 Markdown 中的图片路径"""
        # 匹配 ![](images/xxx.png) 或 [](images/xxx.png)
        pattern = r'(!?\[.*?\])\(' + re.escape(old_base) + r'/(.*?)\)'
        replacement = r'\1(' + new_base + r'/\2)'
        return re.sub(pattern, replacement, markdown)

    def _cleanup_non_images(self, work_dir: Path):
        """清理非图片文件，保留 images 目录"""
        try:
            for item in work_dir.iterdir():
                if item.name != "images":
                    if item.is_file():
                        item.unlink()
                    elif item.is_dir():
                        shutil.rmtree(item)
            logger.debug(f"Cleaned up non-image files from: {work_dir}")
        except Exception as e:
            logger.warning(f"Failed to cleanup non-images: {e}")


# ==========================================
# 全局单例实例
# ==========================================
from app.core.config import settings as _settings

parser_service = ParserService(
    temp_dir=_settings.TEMP_DIR,
    storage_dir=_settings.STORAGE_DIR,
)
