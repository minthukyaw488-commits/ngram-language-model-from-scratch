"""Read sentence blocks and classify rows in the EWT CoNLL-U files."""

from pathlib import Path
import re


COLUMNS = "ID FORM LEMMA UPOS XPOS FEATS HEAD DEPREL DEPS MISC".split()
ROW_ID = re.compile(r"[1-9][0-9]*([.-][1-9][0-9]*)?|0\.[1-9][0-9]*")
DATA_DIR = Path(__file__).resolve().parent / "data" / "ud-english-ewt-v2.15"


def parse_sentences(text, source):
    """Yield the metadata and classified rows of each CoNLL-U sentence block."""
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        metadata = {}
        rows = []
        for line in block.split("\n"):
            if not line:
                continue
            if line.startswith("#"):
                if line.startswith("# "):
                    name, separator, value = line[2:].partition(" = ")
                    if separator:
                        metadata[name] = value
                continue

            fields = line.split("\t")
            row_id = fields[0]
            if len(fields) != len(COLUMNS) or not ROW_ID.fullmatch(row_id):
                raise ValueError(f"Invalid CoNLL-U row in {source}: {line!r}")
            if "-" in row_id:
                kind = "multiword_token"
            elif "." in row_id:
                kind = "empty_node"
            else:
                kind = "word"
            rows.append((kind, fields))
        yield metadata, rows
