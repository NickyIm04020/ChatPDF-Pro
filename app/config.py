import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


@dataclass
class Settings:
    data: Path = field(default_factory=lambda: Path(".data"))
    tokens: dict = field(default_factory=dict)
    model: str = ""
    index: str = ""
    max_bytes: int = 20 * 1024 * 1024

    @classmethod
    def from_env(cls):
        load_dotenv()
        return cls(
            data=Path(os.getenv("DATA_DIR", ".data")),
            tokens=json.loads(os.getenv("WORKSPACE_TOKENS", "{}")),
            model=os.getenv("OPENAI_MODEL", ""),
            index=os.getenv("PINECONE_INDEX_NAME", ""),
        )
