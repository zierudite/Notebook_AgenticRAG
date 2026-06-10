"""
parser_service.py
企业级文档解析服务：统一将 PDF, Word, PPT, TXT 等格式解析为高质量的 Markdown。
核心依赖：MinerU (Magic-PDF) 用于 PDF，Unstructured 用于 Office 文档。
"""

import os
import time
import logging
import tempfile
import shutil
from pathlib import Path
from typing import Optional

# MinerU 相关导入 (需 pip install magic-pdf[full])
try:
    from magic_pdf.data.data_reader_writer import FileBasedDataWriter, FileBasedDataReader
    from magic_pdf.data.dataset import PymuDocDataset
    from magic_pdf.model.doc_analyze_by_custom_model import doc_analyze
    from magic_pdf.config.enums import SupportedPdfParseMethod
except ImportError:
    logging.warning("MinerU (magic-pdf) not installed. PDF parsing will fail.")

# Unstructured 相关导入 (用于处理 docx, pptx, xlsx)
# 需 pip install unstructured[docx,pptx,xlsx]
try:
    from unstructured.partition.auto import partition
    from unstructured.staging.markdown import convert_to_markdown
except ImportError:
    logging.warning("Unstructured not installed. Office document parsing will fail.")

logger = logging.getLogger(__name__)


class ParserService:
    """
    文档解析服务类。
    负责接收各种格式的文件，将其统一转换为 Markdown 格式的字符串。
    """

    def __init__(self, temp_dir: Optional[str] = None):
        """
        Args:
            temp_dir: MinerU 解析时使用的临时目录。如果不指定，将使用系统临时目录。
                      注意：MinerU 会生成中间文件，必须确保该目录有读写权限且定期清理。
        """
        self.temp_dir = temp_dir or tempfile.gettempdir()
        self._ensure_temp_dir()

    def _ensure_temp_dir(self):
        """确保临时目录存在"""
        os.makedirs(self.temp_dir, exist_ok=True)

    def parse_to_markdown(self, file_path: str) -> str:
        """
        统一入口：根据文件扩展名路由到对应的解析器，最终返回 Markdown 字符串。

        Args:
            file_path: 本地文件的绝对或相对路径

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
                markdown_content = self._parse_pdf_with_mineru(file_path)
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

    def _parse_pdf_with_mineru(self, file_path: str) -> str:
        """
        使用 MinerU (Magic-PDF) 解析 PDF 文件。
        这是目前开源界处理复杂排版、公式、表格的最佳方案。
        """
        path = Path(file_path)
        # 为每次解析创建独立的临时子目录，防止并发冲突
        task_id = f"mineru_{path.stem}_{int(time.time())}"
        work_dir = Path(self.temp_dir) / task_id
        work_dir.mkdir(parents=True, exist_ok=True)

        try:
            # 1. 初始化 Reader 和 Writer
            reader = FileBasedDataReader("")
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

            return markdown_content

        finally:
            # 7. 清理临时文件 (企业级关键：防止磁盘被中间文件/图片撑爆)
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


# ==========================================
# 全局单例实例 (供其他模块导入使用)
# ==========================================
parser_service = ParserService()