"""Runtime settings, read from environment variables (see app/env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    aws_region: str
    # Claude on Amazon Bedrock (Anthropic Messages API via the Bedrock Mantle endpoint).
    answer_model: str = "anthropic.claude-opus-5-5"
    # Used only if the answer model declines a request (stop_reason "refusal"). Empty disables.
    fallback_model: str = "anthropic.claude-opus-4-8"
    effort: str = "medium"
    embed_model: str = "amazon.titan-embed-text-v2:0"
    embed_dim: int = 1024
    top_k: int = 8
    # Either a full libpq URL, or host + RDS-managed secret ARN.
    database_url: str | None = None
    db_host: str | None = None
    db_port: int = 5432
    db_name: str = "ragbot"
    db_secret_arn: str | None = None
    audit_dir: str = "./audit"
    audit_s3_bucket: str | None = None
    tenant_id: str = "demo"

    @classmethod
    def from_env(cls) -> Settings:
        region = _env("AWS_REGION") or _env("AWS_DEFAULT_REGION")
        if not region:
            raise RuntimeError("Set AWS_REGION (for example us-west-2).")
        return cls(
            aws_region=region,
            answer_model=_env("RAGBOT_ANSWER_MODEL", cls.answer_model),
            fallback_model=os.environ.get("RAGBOT_FALLBACK_MODEL", cls.fallback_model),
            effort=_env("RAGBOT_EFFORT", cls.effort),
            embed_model=_env("RAGBOT_EMBED_MODEL", cls.embed_model),
            embed_dim=int(_env("RAGBOT_EMBED_DIM", str(cls.embed_dim))),
            top_k=int(_env("RAGBOT_TOP_K", str(cls.top_k))),
            database_url=_env("RAGBOT_DATABASE_URL"),
            db_host=_env("RAGBOT_DB_HOST"),
            db_port=int(_env("RAGBOT_DB_PORT", "5432")),
            db_name=_env("RAGBOT_DB_NAME", cls.db_name),
            db_secret_arn=_env("RAGBOT_DB_SECRET_ARN"),
            audit_dir=_env("RAGBOT_AUDIT_DIR", cls.audit_dir),
            audit_s3_bucket=_env("RAGBOT_AUDIT_BUCKET"),
            tenant_id=_env("RAGBOT_TENANT_ID", cls.tenant_id),
        )
