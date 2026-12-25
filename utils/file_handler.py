"""文件读取工具：MD5 去重、扫描知识库文件、加载 txt/md/pdf。"""

import hashlib
import os

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

from utils.logger_handler import logger


def get_file_md5_hex(filepath: str) -> str | None:
    """计算文件的 MD5 十六进制字符串，用于判断知识库文件是否已入库。"""
    if not os.path.exists(filepath):
        logger.error(f"[md5计算] 文件{filepath}不存在")
        return None
    if not os.path.isfile(filepath):
        logger.error(f"[md5计算] 路径{filepath}不是文件")
        return None

    md5_obj = hashlib.md5()
    chunk_size = 4096  # 4KB 分片，避免大文件占内存
    try:
        with open(filepath, "rb") as f:
            while chunk := f.read(chunk_size):
                md5_obj.update(chunk)
        return md5_obj.hexdigest()
    except Exception as e:
        logger.error(f"计算文件{filepath}的md5失败：{e}")
        return None


def listdir_with_allowed_type(path: str, allowed_types: tuple[str, ...]) -> tuple[str, ...]:
    """递归列出目录下所有允许后缀的文件（不区分大小写）。"""
    if not os.path.isdir(path):
        logger.error(f"[list_with_allowed_type]{path}不是文件夹")
        return ()

    allowed = tuple(t.lower().lstrip(".") for t in allowed_types)
    files: list[str] = []
    for root, _dirs, names in os.walk(path):
        for name in names:
            if name.lower().endswith(allowed):
                files.append(os.path.join(root, name))
    return tuple(sorted(files))


def pdf_loader(filepath: str, passwd=None) -> list[Document]:
    return PyPDFLoader(filepath, passwd).load()


def txt_loader(filepath: str) -> list[Document]:
    return TextLoader(filepath, encoding="utf-8").load()
