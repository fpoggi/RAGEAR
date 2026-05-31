# RAGEAR

Retrieval-Augmented Graph-Enhanced Academic Recommender.

## Workflow

Run the scripts from the project root.

### Step 01 - Compute Recommendation Rankings

Input:
- `data/01.input_similarity_scores/chunk_results.json`

Output:
- `data/01.output_recommendation_rankings/ranking_rager_350.json`
- `data/01.output_recommendation_rankings/ranking_TRANSCRIPT_NORMALIZED_SUMP_350.json`
- `data/01.output_recommendation_rankings/ranking_second_term_350.json`
- `data/01.output_recommendation_rankings/ranking_third_term_350.json`

Command:

```bash
python3 01.compute_ranking_chunks.py data/01.input_similarity_scores/chunk_results.json 350
```

### Step 02 - Evaluate Query-Course Pairs With The LLM

Input:
- `data/02.input_query_course_pairs/*.txt`
- `secrets`, containing either `OPENAI_API_KEY=...` or the raw API key

Each query-course input file must be named:

```text
<query_id>_<course_id>.txt
```

Output:
- Per-pair JSON files in `data/02.output_llm_evaluations/`
- Aggregated evaluations in `data/02.output_llm_evaluations/evaluations.json`

Command:

```bash
python3 02.evaluate_question_course_llm.py
```

Useful options:

```bash
python3 02.evaluate_question_course_llm.py --limit 100
python3 02.evaluate_question_course_llm.py --resume
OPENAI_MODEL=gpt-4.1-nano python3 02.evaluate_question_course_llm.py
```

### Step 03 - Evaluate Ranking Metrics

Input:
- A step 01 ranking file, default `data/01.output_recommendation_rankings/ranking_rager_350.json`
- Step 02 evaluations directory, default `data/02.output_llm_evaluations/`
- Query list CSV, default `data/03.input_queries.csv`

Output:
- `data/03.output_ranking_metrics/ranking_rager_350_metrics.json`

Command:

```bash
python3 03.evaluate_metrics.py
```

To evaluate a different ranking:

```bash
python3 03.evaluate_metrics.py \
  -r data/01.output_recommendation_rankings/ranking_ragear_350.json \
  -o data/03.output_ranking_metrics/ranking_ragear_350_metrics.json
```

## Required Data

Some input data are intellectual property of the university and are therefore not distributed with this repository. They will be provided upon authorization, as in the case of the example query-course files.
