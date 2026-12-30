"""Installable MTEB SearchProtocol adapter for English FiQA retrieval."""
import os
from .adapter339 import RivalSearch,training_bank,devices

def load():
    """Only resource locations and the assigned GPU list come from the environment."""
    if not __debug__:raise RuntimeError("Run with assertions enabled")
    count=int(os.environ.get("WORKERS","4"))
    devices(count)
    return RivalSearch(giga=os.environ["GIGA_PATH"],qwen=os.environ["QWEN_PATH"],
        title=os.environ["TITLE_PATH"],bank=training_bank(os.environ["FIQA_ARCHIVE"]),
        workers=count,scratch=os.environ.get("SCRATCH"))
