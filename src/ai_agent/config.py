from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Config:
    openai_api_key: str = field(repr=False)  # never print the key
    openai_model: str


def load_config(env: Mapping[str, str]) -> Config:
    values = {}
    for name in ("OPENAI_API_KEY", "OPENAI_MODEL"):
        values[name] = env.get(name, "").strip()
        if not values[name]:
            raise ValueError(f"{name} is not set. See .env.example.")
    return Config(values["OPENAI_API_KEY"], values["OPENAI_MODEL"])
