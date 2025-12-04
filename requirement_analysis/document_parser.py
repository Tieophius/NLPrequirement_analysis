import pdfplumber
from docx import Document
import re
import logging
from typing import List, Optional
import chardet

logger = logging.getLogger(__name__)


class DocumentParser:
    def __init__(self):
        self.supported_formats = ['.txt', '.docx', '.pdf']
        logger.info("文档解析器初始化完成")

    def parse_document(self, file_path: str) -> str:
        """解析文档并返回纯文本内容"""
        logger.info(f"开始解析文档: {file_path}")

        try:
            if file_path.endswith('.txt'):
                return self._parse_txt(file_path)
            elif file_path.endswith('.docx'):
                return self._parse_docx(file_path)
            elif file_path.endswith('.pdf'):
                return self._parse_pdf(file_path)
            else:
                raise ValueError(f"不支持的文件格式: {file_path}")
        except Exception as e:
            logger.error(f"文档解析失败: {str(e)}")
            raise

    def _parse_txt(self, file_path: str) -> str:
        """解析TXT文件"""
        try:
            # 检测文件编码
            with open(file_path, 'rb') as f:
                raw_data = f.read()
                encoding = chardet.detect(raw_data)['encoding'] or 'utf-8'

            # 使用检测到的编码读取文件
            with open(file_path, 'r', encoding=encoding, errors='replace') as f:
                content = f.read()

            logger.info(f"TXT文件解析成功，编码: {encoding}, 字符数: {len(content)}")
            return content

        except UnicodeDecodeError:
            # 如果自动检测失败，尝试常见编码
            encodings = ['utf-8', 'gbk', 'gb2312', 'latin1']
            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding, errors='replace') as f:
                        content = f.read()
                    logger.info(f"TXT文件解析成功，使用编码: {encoding}")
                    return content
                except UnicodeDecodeError:
                    continue

            logger.error("无法确定TXT文件编码")
            raise ValueError("无法解析TXT文件编码")

    def _parse_docx(self, file_path: str) -> str:
        """解析DOCX文件"""
        try:
            doc = Document(file_path)
            text = []

            # 提取段落文本
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text.append(paragraph.text.strip())

            # 提取表格文本
            for table in doc.tables:
                for row in table.rows:
                    row_text = []
                    for cell in row.cells:
                        if cell.text.strip():
                            row_text.append(cell.text.strip())
                    if row_text:
                        text.append(' | '.join(row_text))

            content = '\n'.join(text)
            logger.info(f"DOCX文件解析成功，段落数: {len(doc.paragraphs)}, 字符数: {len(content)}")
            return content

        except Exception as e:
            logger.error(f"DOCX文件解析失败: {str(e)}")
            raise

    def _parse_pdf(self, file_path: str) -> str:
        """解析PDF文件"""
        try:
            text = []
            with pdfplumber.open(file_path) as pdf:
                total_pages = len(pdf.pages)
                for page_num, page in enumerate(pdf.pages, 1):
                    try:
                        page_text = page.extract_text()
                        if page_text:
                            text.append(f"--- 第{page_num}页 ---\n{page_text}")
                        else:
                            logger.warning(f"PDF第{page_num}页无法提取文本")
                    except Exception as page_error:
                        logger.warning(f"PDF第{page_num}页处理失败: {str(page_error)}")
                        continue

            content = '\n'.join(text)
            logger.info(f"PDF文件解析成功，总页数: {total_pages}, 字符数: {len(content)}")
            return content

        except Exception as e:
            logger.error(f"PDF文件解析失败: {str(e)}")
            raise

    def preprocess_text(self, text: str) -> List[str]:
        """预处理文本，分割成句子 - 改进版本"""
        if not text or not text.strip():
            logger.warning("文本内容为空")
            return []

        # 清理文本
        text = self._clean_text(text)
        logger.info(f"清理后文本长度: {len(text)}")

        # 多种句子分割模式（同时处理中英文）
        sentence_endings = [
            r'(?<=[。！？!?])',  # 中文标点后分割
            r'(?<=[.!?])\s+',  # 英文标点后分割
            r'\n\s*\n',  # 空行分割
        ]

        sentences = []
        current_text = text

        for pattern in sentence_endings:
            parts = re.split(pattern, current_text)
            # 过滤空字符串
            parts = [part.strip() for part in parts if part.strip()]
            current_text = ' '.join(parts)  # 临时用空格连接，避免丢失内容

        # 最终分割结果
        final_sentences = []
        for segment in current_text.split('   '):  # 用多个空格分隔的段
            if segment.strip():
                # 进一步按标点分割
                small_parts = re.split(r'[。！？!?.;;]', segment)
                for part in small_parts:
                    cleaned = part.strip()
                    if self._is_valid_sentence(cleaned):
                        final_sentences.append(cleaned)

        # 如果没有分割出句子，尝试按逗号分割
        if not final_sentences:
            comma_parts = re.split(r'[，,]', text)
            for part in comma_parts:
                cleaned = part.strip()
                if self._is_valid_sentence(cleaned):
                    final_sentences.append(cleaned)

        # 如果还是没有句子，将整个文本作为一个句子
        if not final_sentences and text.strip():
            logger.warning("无法分割出句子，使用整个文本作为单个句子")
            final_sentences = [text.strip()]

        logger.info(f"文本预处理完成，原始字符数: {len(text)}, 有效句子数: {len(final_sentences)}")
        if final_sentences:
            logger.info(f"前3个句子: {final_sentences[:3]}")
        return final_sentences

    def _clean_text(self, text: str) -> str:
        """清理文本 - 改进版本"""
        # 移除多余的空白字符，但保留换行信息
        text = re.sub(r'\r\n', '\n', text)  # 统一换行符
        text = re.sub(r'\n+', '\n', text)  # 合并多个换行
        text = re.sub(r'[ \t]+', ' ', text)  # 合并空格和制表符

        # 移除特殊字符但保留中文标点和常用符号
        text = re.sub(r'[^\w\s\u4e00-\u9fff。！？，、；：""''（）《》【】\-\.]', ' ', text)

        return text.strip()

    def _is_valid_sentence(self, sentence: str) -> bool:
        """检查是否为有效句子 - 放宽条件"""
        if not sentence:
            return False

        # 放宽长度限制
        min_length = 3  # 从5降低到3
        max_length = 1000  # 从500增加到1000

        if len(sentence) < min_length or len(sentence) > max_length:
            return False

        # 放宽过滤条件，允许包含数字
        if re.match(r'^[\s\W]+$', sentence):  # 移除了\d
            return False

        # 减少无意义模式的过滤
        meaningless_patterns = [
            r'^第[一二三四五六七八九十\d]+[页章节]$',
            r'^目录$',
            r'^http[s]?://',  # URL
            r'^[\d\.]+$',  # 纯数字
        ]

        for pattern in meaningless_patterns:
            if re.match(pattern, sentence.strip()):
                return False

        return True

    def get_supported_formats(self) -> List[str]:
        """获取支持的文件格式"""
        return self.supported_formats