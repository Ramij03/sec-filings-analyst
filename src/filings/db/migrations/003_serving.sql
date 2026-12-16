-- Serving: one query_log row per /ask (request id, outcome, tokens, cost, per-node timings) plus user feedback.
alter table query_log
    add column request_id uuid unique,
    add column abstained boolean,
    add column cached boolean,
    add column input_tokens int,
    add column output_tokens int,
    add column models text[],
    add column node_ms jsonb,
    add column error text,
    add column feedback_comment text;
create index query_log_created_at_idx on query_log(created_at);
