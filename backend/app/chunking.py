import re
from typing import List


def split_into_paragraphs(text: str) -> List[str]:
    """按自然段落分割"""
    paragraphs = re.split(r'\n\s*\n', text)
    return [p.strip() for p in paragraphs if p.strip()]


def create_parent_chunks(text: str, source_doc: str,
                         max_size: int = 500,
                         overlap: int = 50) -> List[dict]:
    """创建父块：按段落累积，超过max_size时输出并保留重叠"""
    paragraphs = split_into_paragraphs(text)
    chunks = []
    buffer = ""
    for para in paragraphs:
        if len(buffer) + len(para) < max_size:
            buffer += "\n\n" + para if buffer else para
        else:
            if buffer:
                chunks.append({"content": buffer.strip(), "source_doc": source_doc})
            # 保留末尾 overlap 字符作为下一块的前缀重叠
            overlap_text = buffer[-overlap:] if len(buffer) > overlap else ""
            buffer = (overlap_text + "\n\n" + para).strip() if overlap_text else para
    if buffer:
        chunks.append({"content": buffer.strip(), "source_doc": source_doc})
    return chunks


def split_sentences(text: str) -> List[str]:
    """按句子边界分割"""
    sentences = re.split(r'(?<=[。！？.!?])\s*', text)
    return [s.strip() for s in sentences if s.strip()]


def create_child_chunks(parent_content: str, parent_id: int,
                        chunk_size: int = 200,
                        overlap: int = 30) -> List[dict]:
    """在父块内创建子块：100-200 tokens，15%重叠"""
    sentences = split_sentences(parent_content)
    chunks = []
    buffer = ""
    for sent in sentences:
        if len(buffer) + len(sent) < chunk_size:
            buffer += sent
        else:
            if buffer:
                chunks.append({
                    "parent_id": parent_id,
                    "content": buffer.strip(),
                    "seq_order": len(chunks)
                })
            # 保留 overlap 字符作为重叠
            overlap_text = buffer[-overlap:] if len(buffer) > overlap else buffer
            buffer = overlap_text + sent
    if buffer:
        chunks.append({
            "parent_id": parent_id,
            "content": buffer.strip(),
            "seq_order": len(chunks)
        })
    return chunks


def parse_markdown_docs(filepath: str) -> List[dict]:
    """解析 markdown 知识库文档为结构化记录"""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    title = ""
    title_match = re.search(r'^#\s+(.+)$', content, re.MULTILINE)
    if title_match:
        title = title_match.group(1).strip()
    return [{"title": title, "content": content, "source_doc": filepath}]
