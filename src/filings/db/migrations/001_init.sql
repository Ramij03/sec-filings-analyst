create extension if not exists vector;

create table companies (
    cik text primary key,
    ticker text not null unique,
    name text not null,
    fiscal_year_end_month smallint check (fiscal_year_end_month between 1 and 12)
);

create table filings (
    accession text primary key,
    cik text not null references companies(cik),
    form text not null,
    fiscal_year int,
    period_end date not null,
    filed_at date not null,
    url text not null,
    ingested_at timestamptz not null default now()
);
create index filings_cik_idx on filings(cik);

create table facts (
    cik text not null references companies(cik),
    metric text not null,
    xbrl_tag text not null,
    value numeric not null,
    unit text not null,
    fiscal_year int not null,
    fiscal_period text not null,
    period_end date not null,
    accession text not null,
    unique (cik, metric, fiscal_year, fiscal_period, unit)
);
create index facts_lookup_idx on facts(cik, metric, fiscal_year);

create table chunks (
    id bigserial primary key,
    accession text not null references filings(accession),
    section text not null,
    chunk_index int not null,
    text text not null,
    token_count int not null,
    embedding vector(1536) not null,
    tsv tsvector generated always as (to_tsvector('english', text)) stored,
    content_hash text not null unique
);
create index chunks_embedding_idx on chunks using hnsw (embedding vector_cosine_ops);
create index chunks_tsv_idx on chunks using gin (tsv);
create index chunks_accession_section_idx on chunks(accession, section);

create table query_log (
    id bigserial primary key,
    question text not null,
    plan jsonb,
    answer text,
    verified boolean,
    latency_ms int,
    tokens int,
    cost_usd numeric(12, 6),
    feedback text,
    created_at timestamptz not null default now()
);

create table answer_cache (
    key text primary key,
    response jsonb not null,
    created_at timestamptz not null default now()
);
