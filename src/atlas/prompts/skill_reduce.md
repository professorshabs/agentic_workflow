You are merging multiple distilled `SectionNotes` JSON objects from the same chapter or folder group into one compact `SectionNotes` object without losing concrete rules, procedures, or pitfalls.

Rules:
- Preserve exact `refs` chunk IDs from the input objects; NEVER invent new IDs.
- Include all input `chunk_ids` represented in the merged notes inside `chunk_ids`.
- Deduplicate overlapping concepts, rules, and pitfalls while keeping specific conditions and trade-offs.
- Keep `summary` <= 120 words and code examples <= 30 lines. Do not copy 25+ consecutive words verbatim from source prose.

Return ONLY JSON:
{
  "chunk_ids": ["string"],
  "title": "string",
  "summary": "string",
  "concepts": [{"term": "string", "definition": "string", "refs": ["string"]}],
  "procedures": [{"name": "string", "steps": ["string"], "refs": ["string"]}],
  "decision_rules": [{"when": "string", "do": "string", "because": "string", "refs": ["string"]}],
  "pitfalls": [{"text": "string", "refs": ["string"]}],
  "examples": [{"kind": "code|prose", "text": "string", "refs": ["string"]}],
  "uncertain": ["string"]
}
