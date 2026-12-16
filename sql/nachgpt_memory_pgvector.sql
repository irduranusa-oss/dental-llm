-- Opt-in schema only. Do not apply from application boot.
-- Requires a human to enable the pgvector extension on Railway Postgres.
-- CREATE EXTENSION must not be issued by the dental-llm service.

-- CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS nachgpt_memory_embeddings (
    laboratory_id TEXT NOT NULL,
    document_id TEXT NOT NULL,
    memory_role TEXT NOT NULL CHECK (memory_role IN ('semantic', 'procedural', 'episodic', 'operational')),
    excerpt TEXT NOT NULL,
    embedding vector(64),
    read_only BOOLEAN NOT NULL DEFAULT TRUE,
    PRIMARY KEY (laboratory_id, document_id)
);

-- CREATE INDEX IF NOT EXISTS nachgpt_memory_embeddings_ivfflat
--     ON nachgpt_memory_embeddings USING ivfflat (embedding vector_l2_ops);
