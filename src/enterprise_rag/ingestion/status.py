DOCUMENT_STATUSES = (
    "uploaded",
    "parsing",
    "chunking",
    "embedding",
    "indexing",
    "ready",
    "failed",
    "deleting",
    "deleted",
)

INGESTION_JOB_STATUSES = ("queued", "running", "succeeded", "failed", "cancelled")

INGESTION_JOB_STAGES = (
    "uploaded",
    "parsing",
    "chunking",
    "embedding",
    "indexing",
    "complete",
)
