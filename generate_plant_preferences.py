"""Generate the persona -> plant preference dataset for supervised learning.

For each of the 6000 persona-environment rows (expand_environments.py output),
one combined LLM call produces (1) a narrative persona and (2) a ranking of a
FIXED 10-plant candidate set. Candidate attributes (광도/관리난이도/독성) are
read directly from data/final_plant_database_02.csv's lighttdemanddoCodeNm /
managelevelCodeNm / toxctyInfo columns — same columns CLAUDE.md already
designates as the source for those axes.

CANDIDATE_PLANTS v2 (사용자 확정, 2026-08-24): the v1 set (선정 기준: sns
태그 인기도) produced a badly imbalanced label distribution — 마란타
류코뉴라와 아글라오네마 둘이 top1의 66%를 차지 — because both had wide
광도 내성(낮은~높은) *and* 초보자 난이도, so they dominated regardless of
persona. v2 instead selects for 광도 구간(가능한 한 단일 tier)과 난이도
조합이 서로 겹치지 않도록 구성 — 카탈로그에 "낮은 광도 전용" 식물이 없어
낮은 광도를 포함하는 식물은 1개(해마리아, 난이도=전문가로 둬서 "쉬운
광범위 내성" 재발 방지)만 사용. See v1 in git history if needed for
comparison.

Candidate Korean names were joined from lastplant_tags_1211.csv to
final_plant_database_02.csv by ROW INDEX, per CLAUDE.md's confirmed join rule
(both files list the same 217 plants in the same order; name-string matching
only covers 62/217).

Two response formats, both parsed programmatically:
    generation (build_prompt / PROMPT_TEMPLATE):
        [PERSONA] <narrative text> [RANKING] 1..5 [TOP1] <plant name>
    rerank-only (build_rerank_prompt / RERANK_PROMPT_TEMPLATE, reuses an
    existing persona_text so a candidate-set change doesn't require
    regenerating personas — 사용자 확정, 2026-08-24):
        [RANKING] 1..5 [TOP1] <plant name>
"""
import argparse
import csv
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

import config

sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔(cp949)이 한글 프롬프트 출력 시 깨지는 것 방지
load_dotenv()
_client = None

IN_PATH = Path("data/outputs/instances/archetype_instances_env6000.csv")
OUT_PATH = Path("data/outputs/plant_preferences/persona_plant_preferences.csv")

# Fixed candidate set v2 (사용자 확정, 2026-08-24 — 광도x난이도 중복 최소화).
# Each tuple: (한글명, 학명, 광도 요구, 관리난이도, 독성정보)
CANDIDATE_PLANTS = [
    ("자란", "Bletilla striata", "중간 광도(전용)", "초보자", "정보없음"),
    ("나도풍란", "Aerides japonica", "중간 광도(전용)", "경험자", "정보없음"),
    ("파피오페딜럼", "Paphiopedilum hybrids", "중간 광도(전용)", "전문가", "정보없음"),
    ("덕구리난", "Beaucarnea recurvata", "높은 광도(전용)", "초보자", "없음"),
    ("남천", "Nandina domestica", "높은 광도(전용)", "초보자", "있음"),
    ("동백", "Camellia japonica", "높은 광도(전용)", "경험자", "없음"),
    ("해마리아", "Haemaria discolor var. dawsoniana", "낮은~중간~높은 광도", "전문가", "정보없음"),
    ("러브체인", "Ceropegia woodii", "중간~높은 광도", "경험자", "없음"),
    ("군자란", "Clivia miniata", "중간~높은 광도", "경험자", "복용시 치명적 독성"),
    ("박쥐란", "Platycerium bifurcatum", "중간~높은 광도", "전문가", "정보없음"),
]

def build_candidate_block() -> str:
    """Render CANDIDATE_PLANTS as a numbered list in RANDOM order per call
    (사용자 확정, 2026-08-24: v2 재순위 결과가 덕구리난 79.6%로 v1보다 더
    쏠려서, 속성 중복이 아니라 6000건 전부 동일한 1~10번 고정 순서로 제시한
    것 자체가 원인(LLM의 위치/사전 편향)이었을 가능성이 큼 — 순서를 콜마다
    무작위화해 통제)."""
    shuffled = CANDIDATE_PLANTS.copy()
    random.shuffle(shuffled)
    return "\n".join(
        f"{i}. {kor} ({lat}) — 광도: {light}, 관리난이도: {manage}, 독성: {tox}"
        for i, (kor, lat, light, manage, tox) in enumerate(shuffled, 1)
    )

PROMPT_TEMPLATE = """\
다음은 한 사람의 원예 성향/생활/환경 데이터입니다.

[데이터]
- 나이: {age}세, 성별: {gender_label}
- 주거형태: {housing_type}
- 반려동물: 강아지와 {dog_clause}
- 집 안 평균 채광: {light_level}
- 원예 경험 수준(1~5): {garden_level}
- 원예 지식(1~5): {plant_knowledge}
- 성실성(1~5): {conscientiousness}, 개방성: {openness}, 우호성: {agreeableness}
- 자연 친밀도(1~5): {nature_relatedness}
- 자기효능감(1~5): {self_efficacy}
- 정서안정성(1~5, neuroticism 역채점): {neuroticism_R}
- 주당 원예 관리 시간: {management_hours}시간
- 자기보고 규칙성: {self_report_regularity}
- 식물 키우기 동기: {motivation_type}
- 식물에 대한 태도 점수(1~5): {plant_attitudes}

[작업]
1. 위 데이터만 근거로 1인칭 시점의 서사형 페르소나를 작성하세요. 데이터에 없는 정보를 추가하지 말고, 변수를 나열하지 말고 자연스러운 문단으로, 마크다운 헤딩 없이 작성하세요. 마지막 문단에는 이 사람이 어떤 식물을 선호할 것 같은지 본인의 바람을 담으세요.
2. 아래 10개 식물 후보 각각에 대해, 이 사람에게 얼마나 잘 맞을지 1~10점으로 점수를 매기세요. 성격/생활/환경(반려동물 유무 포함)을 고려하고, 독성이 있는 식물은 반려동물이 있는 경우 감점하세요.
3. 2번 점수를 기준으로 순위를 매겨 상위 5개를 나열하세요.

[식물 후보 10개]
{candidates}

[응답 형식 — 반드시 이 형식을 그대로 따르세요. 학명 없이 한글명만 쓰세요.]
[PERSONA]
<서사형 페르소나 문단들>
[SCORES]
<식물 한글명>: <1~10점>
<식물 한글명>: <1~10점>
(10개 후보 전부, 한 줄씩)
[RANKING]
1. <식물 한글명>
2. <식물 한글명>
3. <식물 한글명>
4. <식물 한글명>
5. <식물 한글명>
[TOP1] <가장 선호하는 식물 한글명>
"""

RERANK_PROMPT_TEMPLATE = """\
다음은 어떤 사람의 서사형 페르소나입니다.

[페르소나]
{persona}

[작업]
1. 아래 10개 식물 후보 각각에 대해, 이 사람에게 얼마나 잘 맞을지 1~10점으로 점수를 매기세요. 성격/생활/환경(반려동물 유무 포함)을 고려하고, 독성이 있는 식물은 반려동물이 있는 경우 감점하세요.
2. 1번 점수를 기준으로 순위를 매겨 상위 5개를 나열하세요.

[식물 후보 10개]
{candidates}

[응답 형식 — 반드시 이 형식을 그대로 따르세요. 학명 없이 한글명만 쓰세요.]
[SCORES]
<식물 한글명>: <1~10점>
<식물 한글명>: <1~10점>
(10개 후보 전부, 한 줄씩)
[RANKING]
1. <식물 한글명>
2. <식물 한글명>
3. <식물 한글명>
4. <식물 한글명>
5. <식물 한글명>
[TOP1] <가장 선호하는 식물 한글명>
"""

GENDER_LABEL = {"f": "여성", "m": "남성"}


def load_rows(path: Path) -> list[dict]:
    """Load the 6000-row expanded instance pool."""
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build_prompt(row: dict) -> str:
    """Build the combined persona+ranking prompt for one env row."""
    return PROMPT_TEMPLATE.format(
        age=row["age"],
        gender_label=GENDER_LABEL[row["gender"]],
        housing_type=row["housing_type"],
        dog_clause="함께 살고 있음" if row["dog_owner"] == "있음" else "함께 살지 않음",
        light_level=row["light_level"],
        garden_level=row["garden_level"],
        plant_knowledge=row["plant_knowledge"],
        conscientiousness=row["conscientiousness"],
        openness=row["openness"],
        agreeableness=row["agreeableness"],
        nature_relatedness=row["nature_relatedness"],
        self_efficacy=row["self_efficacy"],
        neuroticism_R=row["neuroticism_R"],
        management_hours=row["management_hours"],
        self_report_regularity=row["self_report_regularity"],
        motivation_type=row["motivation_type"],
        plant_attitudes=row["plant_attitudes"],
        candidates=build_candidate_block(),
    )


def _clean_name(name: str) -> str:
    """Strip a trailing ' (학명...)' the model sometimes echoes back despite
    being told not to (한글명만 요청해도 가끔 학명을 덧붙임)."""
    return name.split(" (", 1)[0].strip()


def build_rerank_prompt(persona_text: str) -> str:
    """Build the ranking-only prompt, reusing an already-generated persona_text."""
    return RERANK_PROMPT_TEMPLATE.format(persona=persona_text, candidates=build_candidate_block())


def _extract_scores_raw(text: str) -> str:
    """Pull the [SCORES]..[RANKING] block verbatim, if present (diagnostic
    column — lets us check the model actually differentiated the 10
    candidates instead of just naming a favorite)."""
    if "[SCORES]" not in text or "[RANKING]" not in text:
        return ""
    return text.split("[SCORES]", 1)[1].split("[RANKING]", 1)[0].strip().replace("\n", " | ")


def parse_rerank_response(text: str) -> dict:
    """Split a [SCORES]/[RANKING]/[TOP1] response into fields (no [PERSONA])."""
    if "[RANKING]" not in text or "[TOP1]" not in text:
        raise ValueError("response missing required markers")

    ranking_block = text.split("[RANKING]", 1)[1].split("[TOP1]", 1)[0].strip()
    top1 = _clean_name(text.split("[TOP1]", 1)[1].strip())
    scores_raw = _extract_scores_raw(text)

    ranked = []
    for line in ranking_block.splitlines():
        line = line.strip()
        if not line or "." not in line:
            continue
        name = _clean_name(line.split(".", 1)[1].strip())
        ranked.append(name)

    return {
        "rank_1": ranked[0] if len(ranked) > 0 else "",
        "rank_2": ranked[1] if len(ranked) > 1 else "",
        "rank_3": ranked[2] if len(ranked) > 2 else "",
        "rank_4": ranked[3] if len(ranked) > 3 else "",
        "rank_5": ranked[4] if len(ranked) > 4 else "",
        "top1": top1,
        "scores_raw": scores_raw,
    }


def parse_response(text: str) -> dict:
    """Split the [PERSONA]/[RANKING]/[TOP1] response into fields.
    Raises ValueError if the expected markers are missing (caller logs it)."""
    if "[PERSONA]" not in text or "[RANKING]" not in text or "[TOP1]" not in text:
        raise ValueError("response missing required markers")

    persona = text.split("[PERSONA]", 1)[1].split("[SCORES]" if "[SCORES]" in text else "[RANKING]", 1)[0].strip()
    ranking_block = text.split("[RANKING]", 1)[1].split("[TOP1]", 1)[0].strip()
    top1 = _clean_name(text.split("[TOP1]", 1)[1].strip())
    scores_raw = _extract_scores_raw(text)

    ranked = []
    for line in ranking_block.splitlines():
        line = line.strip()
        if not line or "." not in line:
            continue
        name = _clean_name(line.split(".", 1)[1].strip())
        ranked.append(name)

    return {
        "persona_text": persona,
        "rank_1": ranked[0] if len(ranked) > 0 else "",
        "rank_2": ranked[1] if len(ranked) > 1 else "",
        "rank_3": ranked[2] if len(ranked) > 2 else "",
        "rank_4": ranked[3] if len(ranked) > 3 else "",
        "rank_5": ranked[4] if len(ranked) > 4 else "",
        "top1": top1,
        "scores_raw": scores_raw,
    }


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY가 설정되지 않았습니다 (.env 확인).")
        _client = OpenAI(api_key=api_key)
    return _client


def call_llm(prompt: str) -> str:
    """Call the OpenAI API once. timeout=60 (2026-08-17 사고 방지, generate_synthetic.py와 동일 사유)."""
    response = _get_client().chat.completions.create(
        model=config.MODEL_NAME,
        max_tokens=1200,
        messages=[{"role": "user", "content": prompt}],
        timeout=60,
    )
    return response.choices[0].message.content.strip()


def process_row(row: dict) -> dict:
    """Build prompt, call LLM, parse response. Errors are logged, not swallowed."""
    prompt = build_prompt(row)
    try:
        raw = call_llm(prompt)
        parsed = parse_response(raw)
        parsed["error"] = ""
    except Exception as e:
        print(f"[ERROR] {row['env_id']}: {e}", flush=True)
        parsed = {
            "persona_text": "", "rank_1": "", "rank_2": "", "rank_3": "",
            "rank_4": "", "rank_5": "", "top1": "", "scores_raw": "", "error": str(e),
        }
    return {"env_id": row["env_id"], **parsed}


def process_rerank_row(row: dict) -> dict:
    """Re-rank one row's existing persona_text against the current CANDIDATE_PLANTS.
    Errors are logged, not swallowed. persona_text is carried over unchanged."""
    prompt = build_rerank_prompt(row["persona_text"])
    try:
        raw = call_llm(prompt)
        parsed = parse_rerank_response(raw)
        parsed["error"] = ""
    except Exception as e:
        print(f"[ERROR] {row['env_id']}: {e}", flush=True)
        parsed = {
            "rank_1": "", "rank_2": "", "rank_3": "", "rank_4": "", "rank_5": "",
            "top1": "", "scores_raw": "", "error": str(e),
        }
    return {"env_id": row["env_id"], "persona_text": row["persona_text"], **parsed}


FIELDNAMES = ["env_id", "persona_text", "rank_1", "rank_2", "rank_3", "rank_4", "rank_5", "top1", "scores_raw", "error"]


def collect(rows: list[dict], max_workers: int, process_fn=process_row) -> dict:
    """Run all rows through the LLM with a thread pool, return {env_id: result}."""
    results = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(process_fn, row): row["env_id"] for row in rows}
        done = 0
        for future in as_completed(futures):
            result = future.result()
            results[result["env_id"]] = result
            done += 1
            if done % 20 == 0 or done == len(rows):
                print(f"[{done}/{len(rows)}] done", flush=True)
    return results


def run(rows: list[dict], out_path: Path, max_workers: int) -> None:
    """Run all rows and write the output CSV in original row order."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = collect(rows, max_workers)
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(results[row["env_id"]])


def retry_errors(out_path: Path, in_path: Path, max_workers: int) -> None:
    """Re-run only the rows in out_path whose error column is non-empty,
    then overwrite out_path with the merged results (row order preserved)."""
    with open(out_path, encoding="utf-8-sig") as f:
        existing = list(csv.DictReader(f))

    failed_ids = [r["env_id"] for r in existing if r["error"]]
    print(f"retrying {len(failed_ids)} failed rows out of {len(existing)}", flush=True)
    if not failed_ids:
        return

    rows_by_id = {r["env_id"]: r for r in load_rows(in_path)}
    retry_rows = [rows_by_id[eid] for eid in failed_ids]
    new_results = collect(retry_rows, max_workers)

    still_failed = 0
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in existing:
            if row["env_id"] in new_results:
                row = new_results[row["env_id"]]
                if row["error"]:
                    still_failed += 1
            writer.writerow(row)

    print(f"retry done, still failing: {still_failed}", flush=True)


CHECKPOINT_EVERY = 50


def rerank(source_path: Path, out_path: Path, max_workers: int) -> None:
    """Re-rank existing persona_text values against the current CANDIDATE_PLANTS,
    without regenerating personas. Rows with empty persona_text (hard failures
    from the original generation run) are carried over unchanged — nothing to
    re-rank without a persona.

    Writes incrementally (flush every CHECKPOINT_EVERY rows) and, if out_path
    already has partial results from an earlier interrupted run, resumes by
    skipping env_ids already present instead of re-spending API calls on them
    (2026-08-24: an earlier run was killed mid-way and, because it only wrote
    the CSV once at the very end, lost all 300 completed calls — this fixes
    both problems)."""
    with open(source_path, encoding="utf-8-sig") as f:
        source_rows = list(csv.DictReader(f))

    file_exists = out_path.exists()
    done_ids = set()
    if file_exists:
        with open(out_path, encoding="utf-8-sig") as f:
            done_ids = {r["env_id"] for r in csv.DictReader(f)}
        print(f"resuming: {len(done_ids)} rows already done in {out_path}", flush=True)

    todo = [r for r in source_rows if r["env_id"] not in done_ids]
    to_rerank = [r for r in todo if r["persona_text"]]
    to_carry = [r for r in todo if not r["persona_text"]]
    print(f"{len(to_rerank)} to rerank, {len(to_carry)} carried over (no persona_text)", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a" if file_exists else "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not file_exists:
            writer.writeheader()

        for row in to_carry:
            writer.writerow({k: row.get(k, "") for k in FIELDNAMES})
        f.flush()

        if to_rerank:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {pool.submit(process_rerank_row, row): row["env_id"] for row in to_rerank}
                done = 0
                for future in as_completed(futures):
                    writer.writerow(future.result())
                    done += 1
                    if done % CHECKPOINT_EVERY == 0 or done == len(to_rerank):
                        f.flush()
                        print(f"[{done}/{len(to_rerank)}] done (checkpoint saved)", flush=True)

    print(f"rerank complete -> {out_path}", flush=True)


def retry_rerank_errors(out_path: Path, max_workers: int) -> None:
    """Re-run only the rows in a rerank() output whose error column is
    non-empty. Unlike retry_errors() (for the generation flow), no in_path
    lookup is needed — persona_text is already carried in each row."""
    with open(out_path, encoding="utf-8-sig") as f:
        existing = list(csv.DictReader(f))

    failed = [r for r in existing if r["error"]]
    print(f"retrying {len(failed)} failed rerank rows out of {len(existing)}", flush=True)
    if not failed:
        return

    new_results = collect(failed, max_workers, process_fn=process_rerank_row)

    still_failed = 0
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in existing:
            if row["env_id"] in new_results:
                row = new_results[row["env_id"]]
                if row["error"]:
                    still_failed += 1
            writer.writerow(row)

    print(f"retry done, still failing: {still_failed}", flush=True)


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="페르소나-환경 -> 식물 선호 순위 생성")
    parser.add_argument("--in", dest="in_path", default=str(IN_PATH))
    parser.add_argument("--out", dest="out_path", default=str(OUT_PATH))
    parser.add_argument("--limit", type=int, default=None, help="처음 N행만 처리 (dry-run/샘플용)")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true", help="API 호출 없이 처음 1건 프롬프트만 출력")
    parser.add_argument("--retry-errors", action="store_true",
                         help="--out의 기존 결과 중 error가 있는 행만 재시도해서 같은 파일에 병합")
    parser.add_argument("--rerank-from", dest="rerank_from", default=None,
                         help="기존 결과 CSV의 persona_text를 재사용해 현재 CANDIDATE_PLANTS로 순위만 재생성 (--out에 저장)")
    parser.add_argument("--retry-rerank-errors", action="store_true",
                         help="--out의 rerank 결과 중 error가 있는 행만 재시도 (rerank 전용, in_path 조회 불필요)")
    args = parser.parse_args()

    if args.rerank_from:
        rerank(Path(args.rerank_from), Path(args.out_path), args.workers)
        return

    if args.retry_rerank_errors:
        retry_rerank_errors(Path(args.out_path), args.workers)
        return

    if args.retry_errors:
        retry_errors(Path(args.out_path), Path(args.in_path), args.workers)
        return

    rows = load_rows(Path(args.in_path))
    if args.limit:
        rows = rows[: args.limit]

    if args.dry_run:
        print(build_prompt(rows[0]))
        return

    run(rows, Path(args.out_path), args.workers)
    print(f"Wrote {len(rows)} rows -> {args.out_path}")


if __name__ == "__main__":
    main()
