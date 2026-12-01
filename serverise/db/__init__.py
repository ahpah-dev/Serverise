"""Database layer for Serverise metadata persistence and external SQL training connectors."""

from .connectors import (
    build_dataset_shard,
    format_row_template,
    introspect_connection,
    preview_sql_query,
)
from .metadata import MetadataStore, get_metadata_store
from .seed_samples import ensure_sample_databases

__all__ = [
    "MetadataStore",
    "build_dataset_shard",
    "ensure_sample_databases",
    "format_row_template",
    "get_metadata_store",
    "introspect_connection",
    "preview_sql_query",
]
