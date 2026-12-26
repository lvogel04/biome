from pydantic import BaseModel, ConfigDict, Field, field_validator

from berth.extraction.embedder import DEFAULT_EMBEDDER
from berth.util.anthropic_client import DEFAULT_MODEL


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, str_strip_whitespace=True, str_min_length=1)
    model: str
    target: str
    objective: str
    max_audits: int = Field(gt=0)
    auditor: str = f"anthropic/{DEFAULT_MODEL}"
    descriptor: str = DEFAULT_MODEL
    embedder: str = DEFAULT_EMBEDDER

    @field_validator("target")
    @classmethod
    def target_id(cls, value):
        parts = value.split("/")
        if len(parts) != 2 or not all(parts) or any(c.isspace() for c in value):
            raise ValueError("Expected an OpenRouter publisher/model ID")
        return value

    @property
    def target_model(self):
        return f"openrouter/{self.target}"
