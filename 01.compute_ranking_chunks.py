import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path.cwd()
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/01.output_recommendation_rankings"
DEFAULT_SCORE_KEY = "dense_score"

ITALIAN_STOPWORDS = {
    "anche",
    "avere",
    "come",
    "con",
    "che",
    "dei",
    "del",
    "della",
    "delle",
    "dello",
    "degli",
    "gli",
    "il",
    "in",
    "la",
    "le",
    "lo",
    "mi",
    "nel",
    "nella",
    "nelle",
    "per",
    "piu",
    "sul",
    "sulla",
    "un",
    "una",
    "vorrei",
    "sono",
    "essere",
    "modo",
    "corso",
    "corsi",
    "argomenti",
}

try:
    import spacy

    try:
        NLP = spacy.load("it_core_news_sm")
    except Exception:
        NLP = None
except Exception:
    NLP = None


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def validate_chunk_input(path):
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.name.startswith("chunk"):
        raise ValueError(f"The input filename must start with 'chunk': {path.name}")


def validate_score_key(raw_results, score_key, top_k):
    for query_result in raw_results:
        for chunk in select_top_chunks(query_result, top_k):
            if score_key in chunk:
                return
    raise ValueError(f"Score key not found in the selected chunks: {score_key}")


def get_chunk_rank(chunk, fallback_rank):
    for key in ("rank", "dense_rank"):
        value = chunk.get(key)
        if isinstance(value, int) and value > 0:
            return value
    return fallback_rank


def select_top_chunks(query_result, top_k):
    chunks = query_result.get("chunks", [])
    if top_k is None:
        return chunks
    return [
        chunk
        for fallback_rank, chunk in enumerate(chunks, start=1)
        if get_chunk_rank(chunk, fallback_rank) <= top_k
    ]


def compute_sum_chunk_scores_per_query(raw_results, score_key, top_k):
    sum_scores_by_query = {}
    for query_result in raw_results:
        query_id = query_result.get("query_id")
        total_score = sum(
            chunk.get(score_key, 0) for chunk in select_top_chunks(query_result, top_k)
        )
        sum_scores_by_query[query_id] = total_score
    return sum_scores_by_query


def compute_sum_chunk_score_per_query_per_course(raw_results, score_key, top_k):
    scores_by_query_course = {}
    for query_result in raw_results:
        query_id = query_result.get("query_id")
        course_scores = defaultdict(float)
        for chunk in select_top_chunks(query_result, top_k):
            course_id = chunk.get("COURSE_TITLE_NO_WS_TITLE")
            score = chunk.get(score_key, 0)
            if course_id is not None:
                course_scores[course_id] += score
        scores_by_query_course[query_id] = dict(course_scores)
    return scores_by_query_course


def calculate_query_k(question):
    if NLP is not None:
        doc = NLP(question)
        noun_chunks = [chunk.text for chunk in getattr(doc, "noun_chunks", [])]
        if noun_chunks:
            return max(1, len(noun_chunks))

    tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]{4,}", question.lower())
    informative_tokens = [token for token in tokens if token not in ITALIAN_STOPWORDS]
    return max(1, min(len(informative_tokens), 20))


def weighted_rank_sum(ranks, k):
    return sum(1 / (k + rank) for rank in ranks if isinstance(rank, int) and rank > 0)


def compute_chunk_rank_factor(raw_results, top_k):
    chunk_rank_factors_by_query = {}

    for query_result in raw_results:
        query_id = query_result.get("query_id")
        question = query_result.get("question", "")
        chunks = select_top_chunks(query_result, top_k)
        k = calculate_query_k(question)

        denominator_limit = top_k if top_k is not None else len(chunks)
        denominator = (
            weighted_rank_sum(range(1, denominator_limit + 1), k)
            if denominator_limit
            else 0.0
        )
        ranks_by_course = defaultdict(list)

        for fallback_rank, chunk in enumerate(chunks, start=1):
            course_id = chunk.get("COURSE_TITLE_NO_WS_TITLE")
            rank = get_chunk_rank(chunk, fallback_rank)
            if course_id is not None:
                ranks_by_course[course_id].append(rank)

        course_factors = {}
        for course_id, ranks in ranks_by_course.items():
            numerator = weighted_rank_sum(ranks, k)
            course_factors[course_id] = numerator / denominator if denominator else 0.0

        chunk_rank_factors_by_query[query_id] = {
            "question": question,
            "k": k,
            "courses": course_factors,
        }

    return chunk_rank_factors_by_query


def infer_total_lessons_by_course(raw_results):
    lessons_by_course = defaultdict(set)

    for query_result in raw_results:
        for chunk in query_result.get("chunks", []):
            course_id = chunk.get("COURSE_TITLE_NO_WS_TITLE")
            lesson_number = chunk.get("LESSON_NUMBER")
            if course_id is not None and lesson_number is not None:
                lessons_by_course[course_id].add(lesson_number)

    return {course_id: len(lessons) for course_id, lessons in lessons_by_course.items()}


def compute_lesson_rank_factor(raw_results, total_lessons_by_course, top_k):
    lesson_rank_factors_by_query = {}

    for query_result in raw_results:
        query_id = query_result.get("query_id")
        question = query_result.get("question", "")
        chunks = select_top_chunks(query_result, top_k)
        k = calculate_query_k(question)

        best_lesson_rank_by_course = defaultdict(dict)

        for fallback_rank, chunk in enumerate(chunks, start=1):
            course_id = chunk.get("COURSE_TITLE_NO_WS_TITLE")
            lesson_number = chunk.get("LESSON_NUMBER")
            rank = get_chunk_rank(chunk, fallback_rank)

            if course_id is None or lesson_number is None:
                continue

            best_lesson_rank = best_lesson_rank_by_course[course_id].get(lesson_number)
            if best_lesson_rank is None or rank < best_lesson_rank:
                best_lesson_rank_by_course[course_id][lesson_number] = rank

        course_factors = {}
        for course_id, best_lesson_ranks in best_lesson_rank_by_course.items():
            numerator = weighted_rank_sum(best_lesson_ranks.values(), k)
            denominator = total_lessons_by_course.get(course_id, 0)
            course_factors[course_id] = numerator / denominator if denominator else 0.0

        lesson_rank_factors_by_query[query_id] = {
            "question": question,
            "k": k,
            "courses": course_factors,
        }

    return lesson_rank_factors_by_query


def collect_course_titles(raw_results):
    course_titles = {}

    for query_result in raw_results:
        for chunk in query_result.get("chunks", []):
            course_id = chunk.get("COURSE_TITLE_NO_WS_TITLE")
            course_title = chunk.get("COURSE_TITLE") or course_id
            if course_id is not None and course_id not in course_titles:
                course_titles[course_id] = course_title

    return course_titles


def compute_course_recommendation_rankings(
    raw_results,
    total_lessons_by_course,
    method_name,
    score_key,
    terms,
    top_k,
):
    total_scores_by_query = compute_sum_chunk_scores_per_query(raw_results, score_key, top_k)
    scores_by_query_course = compute_sum_chunk_score_per_query_per_course(
        raw_results, score_key, top_k
    )
    chunk_rank_factors = compute_chunk_rank_factor(raw_results, top_k)
    lesson_rank_factors = compute_lesson_rank_factor(
        raw_results, total_lessons_by_course, top_k
    )
    course_titles = collect_course_titles(raw_results)

    rankings_by_query = []

    for query_result in raw_results:
        query_id = query_result.get("query_id")
        question = query_result.get("question", "")
        total_score = total_scores_by_query.get(query_id, 0.0)

        course_ids = set(scores_by_query_course.get(query_id, {}))
        course_ids.update(chunk_rank_factors.get(query_id, {}).get("courses", {}))
        course_ids.update(lesson_rank_factors.get(query_id, {}).get("courses", {}))

        course_scores = []
        for course_id in course_ids:
            course_score = scores_by_query_course.get(query_id, {}).get(course_id, 0.0)
            first_term = course_score / total_score if total_score else 0.0
            second_term = (
                chunk_rank_factors.get(query_id, {}).get("courses", {}).get(course_id, 0.0)
            )
            third_term = (
                lesson_rank_factors.get(query_id, {})
                .get("courses", {})
                .get(course_id, 0.0)
            )
            term_values = {
                "first": first_term,
                "second": second_term,
                "third": third_term,
            }

            recommendation_score = 1.0
            for term in terms:
                recommendation_score *= term_values[term]

            course_scores.append(
                {
                    "course_id": course_id,
                    "course_title": course_titles.get(course_id, course_id),
                    "recommendation_score": recommendation_score,
                }
            )

        course_scores.sort(key=lambda course: course["recommendation_score"], reverse=True)

        ranked_courses = []
        for rank, course in enumerate(course_scores, start=1):
            ranked_courses.append(
                {
                    "rank": rank,
                    "course_id": course["course_id"],
                    "course_title": course["course_title"],
                }
            )

        rankings_by_query.append(
            {
                "query_id": query_id,
                "question": question,
                "methods": {
                    method_name: ranked_courses,
                },
            }
        )

    return rankings_by_query


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute RAGER rankings and single-term rankings from chunk results."
    )
    parser.add_argument(
        "input_file",
        type=Path,
        help="Input JSON file. The filename must start with 'chunk'.",
    )
    parser.add_argument("top_k_chunks", type=int, help="Number of chunks to evaluate.")
    parser.add_argument(
        "score_key",
        nargs="?",
        default=DEFAULT_SCORE_KEY,
        help=f"Score key to use for the first term. Default: {DEFAULT_SCORE_KEY}.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory. Default: {DEFAULT_OUTPUT_DIR}.",
    )
    return parser.parse_args()


def build_output_filename(filename_prefix, top_k_chunks, score_key):
    if score_key == "final_score":
        return f"{filename_prefix}_elerag_{top_k_chunks}.json"
    return f"{filename_prefix}_{top_k_chunks}.json"


def main():
    args = parse_args()

    if args.top_k_chunks <= 0:
        raise ValueError("top_k_chunks must be greater than zero.")

    validate_chunk_input(args.input_file)
    raw_results = load_json(args.input_file)
    validate_score_key(raw_results, args.score_key, args.top_k_chunks)
    total_lessons_by_course = infer_total_lessons_by_course(raw_results)

    outputs = [
        ("ranking_rager", "rager", ("first", "second", "third")),
        ("ranking_TRANSCRIPT_NORMALIZED_SUMP", "first_term_only", ("first",)),
        ("ranking_second_term", "second_term_only", ("second",)),
        ("ranking_third_term", "third_term_only", ("third",)),
    ]

    for filename_prefix, method_name, terms in outputs:
        rankings = compute_course_recommendation_rankings(
            raw_results=raw_results,
            total_lessons_by_course=total_lessons_by_course,
            method_name=method_name,
            score_key=args.score_key,
            terms=terms,
            top_k=args.top_k_chunks,
        )
        output_path = args.output_dir / build_output_filename(
            filename_prefix, args.top_k_chunks, args.score_key
        )
        write_json(output_path, rankings)
        print(f"Saved {len(rankings)} rankings to {output_path}")


if __name__ == "__main__":
    main()
