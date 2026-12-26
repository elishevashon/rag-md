"""Stage 3: Structured Data Extraction from every md file into one JSON file."""
import json
from datetime import datetime
from pathlib import Path

from llama_index.core.program import LLMTextCompletionProgram

from config import DATA_FILE, FOLDERS, get_llm
from loader import file_info, load_documents
from schemas import Extraction

PROMPT = """Extract decisions, rules, warnings and changes from this file.
Use only what is written. Use empty lists when there is nothing.
Each line starts with its number.

{text}"""


def find_anchor(lines, line_number):
    """The closest heading above the item."""
    for line in reversed(lines[:line_number]):
        if line.startswith("#"):
            return line.strip()
    return None


def main():
    program = LLMTextCompletionProgram.from_defaults(
        output_cls=Extraction, llm=get_llm(), prompt_template_str=PROMPT
    )
    sources = {tool: {"tool": tool, "root_path": folder, "files": []} for tool, folder in FOLDERS.items()}
    items = {kind: [] for kind in Extraction.model_fields}

    for document in load_documents():
        tool = document.metadata["tool"]
        info = file_info(document.metadata["file_path"])
        print("Extracting:", tool, Path(info["path"]).name)
        sources[tool]["files"].append(info)

        # Read the original file so the line numbers are exact
        lines = Path(info["path"]).read_text(encoding="utf-8-sig").splitlines()
        numbered = "\n".join(f"{n}: {line}" for n, line in enumerate(lines, 1))
        result = program(text=numbered)

        for kind in items:
            for found in getattr(result, kind):
                item = found.model_dump(exclude={"start_line", "end_line"})
                item["id"] = f"{kind}-{len(items[kind]) + 1:03d}"
                item["source"] = {
                    "tool": tool,
                    "file": info["path"],
                    "anchor": find_anchor(lines, found.start_line),
                    "line_range": [found.start_line, found.end_line],
                }
                item["observed_at"] = info["last_modified"]
                items[kind].append(item)

    data = {
        "schema_version": "1.0",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "sources": list(sources.values()),
        "items": items,
    }
    Path(DATA_FILE).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved", sum(len(v) for v in items.values()), "items to", DATA_FILE)


if __name__ == "__main__":
    main()