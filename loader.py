"""Loading: used by both prepare.py and extract.py."""
import hashlib
import re
from datetime import datetime
from pathlib import Path

from llama_index.core import SimpleDirectoryReader

from config import FOLDERS


def load_documents():
    documents = []
    for tool, folder in FOLDERS.items():
        reader = SimpleDirectoryReader(input_dir=folder, required_exts=[".md", ".mdc"], recursive=True)
        for document in reader.load_data():
            path = Path(document.metadata["file_path"])
            heading = re.search(r"^#+\s+(.+)$", document.text, re.MULTILINE)
            document.metadata["tool"] = tool
            document.metadata["title"] = heading.group(1).strip() if heading else path.stem
            documents.append(document)
    return documents


def file_info(path):
    """When the file changed and a fingerprint of its content."""
    path = Path(path)
    modified = datetime.fromtimestamp(path.stat().st_mtime).astimezone()
    return {
        "path": path.as_posix(),
        "last_modified": modified.isoformat(timespec="seconds"),
        "hash": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
    }