"""
Parent-child chunking.

Each document is cut into big "parent" sections, and each parent into small "child" pieces.
- The small children are what we search, because a small piece matches a question closely.
- The parent is what the LLM reads, because it has the full context around the match.
"""

from typing import List

import logfire
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings

# Try to cut at paragraphs first, then lines, sentences and words, so no piece is longer than its limit.
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.PARENT_CHUNK_SIZE,
    chunk_overlap=settings.PARENT_CHUNK_OVERLAP,
    separators=SEPARATORS,
)

child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.CHILD_CHUNK_SIZE,
    chunk_overlap=settings.CHILD_CHUNK_OVERLAP,
    separators=SEPARATORS,
)


def split_parent_child(text: str) -> List[dict]:
    """
    Cuts the text into parents (up to 1,600 characters) and each parent into children (up to 500 characters).

    Returns a list like: [{"parent": "...", "children": ["...", "..."]}, ...]
    """
    with logfire.span("✂️ Parent-child chunking", text_length=len(text)):
        if not text.strip():
            return []

        groups = []
        for parent in parent_splitter.split_text(text):
            children = [child for child in child_splitter.split_text(parent) if child.strip()]
            if children:
                groups.append({"parent": parent, "children": children})

        logfire.info(f"✅ {len(groups)} parents, {sum(len(g['children']) for g in groups)} children")
        return groups
