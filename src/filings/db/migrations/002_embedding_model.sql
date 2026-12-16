-- Which embedding model produced each vector: vectors from different models are not comparable,
-- so a model switch must re-embed, and search must only compare like with like.
alter table chunks add column embedding_model text;
