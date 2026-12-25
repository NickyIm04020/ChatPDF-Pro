# Validation

The regression suite uses controlled provider fixtures and a generated text PDF. It checks upload limits, duplicate handling, safe filenames, workspace access, separate conversations, invalid citation rejection, real PDF extraction, persistent catalog recovery, and deletion while the vector service is unavailable.

Run `python -m pytest -q`. No real customer documents or provider credentials are included. Live OpenAI answers, Pinecone indexing and cleanup, Docker deployment, latency at load, and answer quality have not been measured here.

## Retrieval evaluation

Prepare a reviewed JSON dataset containing `id`, `question`, and `expected_chunk_ids` for each answerable question. Obtain chunk IDs from citation responses or the local catalog. Keep tuning and held-out questions separate. Run from the repository root:

```sh
python -m scripts.evaluate questions.json --workspace your-workspace
```

This makes billable embedding calls and compares dense versus hybrid recall@5. The report includes measured retrieval latency for each question. It does not measure answer correctness, citation entailment, unanswerable-question accuracy or dollar cost. Those require separate reviewed answer labels and provider pricing. No generated fixture score should be presented as a real-model benchmark.
