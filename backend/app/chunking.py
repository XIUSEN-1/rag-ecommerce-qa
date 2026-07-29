"""文本切片工具

实现父子分层切片策略：
- 父块（~500 字符）：按段落组织，为生成提供完整上下文
- 子块（~200 字符）：父块内按句子切分，为检索提供细粒度匹配
"""
import re


def split_into_paragraphs(text: str) -> list[str]:
    """按自然段落分割"""
    paragraphs = re.split(r'\n\s*\n', text)
    return [p.strip() for p in paragraphs if p.strip()]


def create_parent_chunks(text: str, source_doc: str,
                         max_size: int = 500,
                         overlap: int = 50) -> list[dict]:
    """创建父块

    按段落累积，超 max_size 字符时截断，保留 overlap 字符重叠。
    """
    paragraphs = split_into_paragraphs(text)
    chunks = []
    buffer = ""
    for para in paragraphs:
        if len(buffer) + len(para) < max_size:
            buffer += "\n\n" + para if buffer else para
        else:
            if buffer:
                chunks.append({"content": buffer.strip(), "source_doc": source_doc})
            overlap_text = buffer[-overlap:] if len(buffer) > overlap else ""
            buffer = (overlap_text + "\n\n" + para).strip() if overlap_text else para
    if buffer:
        chunks.append({"content": buffer.strip(), "source_doc": source_doc})
    return chunks


def split_sentences(text: str) -> list[str]:
    """按句子边界分割"""
    sentences = re.split(r'(?<=[。！？.!?])\s*', text)
    return [s.strip() for s in sentences if s.strip()]


def create_child_chunks(parent_content: str, parent_id: int,
                        chunk_size: int = 200,
                        overlap: int = 30) -> list[dict]:
    """在父块内创建子块

    按句子累积，控制每个子块 ~200 字符，15% 重叠。
    """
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
                    "seq_order": len(chunks),
                })
            overlap_text = buffer[-overlap:] if len(buffer) > overlap else buffer
            buffer = overlap_text + sent
    if buffer:
        chunks.append({
            "parent_id": parent_id,
            "content": buffer.strip(),
            "seq_order": len(chunks),
        })
    return chunks


def parse_markdown_docs(filepath: str) -> list[dict]:
    """解析 markdown 知识库文档

    返回: [{"title": str, "content": str, "source_doc": str}]
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    title = ""
    title_match = re.search(r'^#\s+(.+)$', content, re.MULTILINE)
    if title_match:
        title = title_match.group(1).strip()
    return [{"title": title, "content": content, "source_doc": filepath}]
