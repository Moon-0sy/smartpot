"""
Ask the LLM to role-play each of the 1000 sampled persona instances
(data/outputs/instances/archetype_instances.csv) and answer a single
plant-care-attitude survey question in character, then write the results
to new columns (W: survey_question, X: llm_answer — right after the
existing 22 data columns A-V) in an output .xlsx.

Reuses _build_block1() from the frozen prompts/persona_prompt_template.py
for the "당신은 이런 사람입니다" self-report+demographics description —
imported only, not modified (CLAUDE.md 절대 규칙 2).

Two things are intentionally left blank for the user to fill in
(CLAUDE.md 절대 규칙 1, 6 — research content and model call are not this
script's call to make):

  1. SURVEY_QUESTION below — paste the exact question wording from the paper.
  2. call_llm() below — wire up the actual Anthropic API call
     (model is fixed to config.MODEL_NAME, do not change).

Before a real 1000-call run, use --dry-run to inspect the first 2 built
prompts (no API calls made).
"""

import argparse
import csv
from pathlib import Path

from openpyxl import Workbook

import config
from prompts.persona_prompt_template import _build_block1
from prompts.verbalize import verbalize_scale, verbalize_mortality

# Fančovičová & Prokop (2010) Plant Attitude Questionnaire (PAQ) — Interest 하위척도
# 10문항 전체, 영문 원문 그대로 (사용자 확정, 2026-08-17). 5점 리커트(1=전혀 그렇지
# 않다 ~ 5=매우 그렇다), 원 논문과 동일.
SURVEY_QUESTION = """\
1. I am interested in reading books about plants
2. I would like to cultivate plants
3. I like visiting plant exhibitions
4. I enjoy house plants
5. I like spending time in the nature during my leisure time
6. I would like to have a small garden in the future
7. I am relaxed within plants
8. We should learn more about importance of plants in school
9. I like watching films about plants
10. I like walking in forest"""

# _build_block1이 int로 비교하는 1-5 척도 필드. CSV에서 읽으면 전부 문자열이라
# 캐스팅하지 않으면 verbalize_scale()의 `value not in [1,2,3,4,5]` 체크에서 깨진다.
INT_FIELDS = [
    "garden_level", "plant_knowledge", "conscientiousness",
    "self_efficacy", "neuroticism_R", "nature_relatedness", "plant_attitudes",
]

# archetype_instances.csv의 22개 열 전체에 대한 한글 라벨 (data/smartpot_persona_schema.xlsx
# + data/archetypes_v3.xlsx 헤더 기준). build_persona_summary_prompt()에서 사용.
COLUMN_LABELS = {
    "instance_id": "인스턴스 ID",
    "archetype_id": "아키타입",
    "conflict_type": "자기보고-센서 불일치 유형",
    "garden_level": "원예 경험",
    "management_hours": "주간 원예 관리 시간(시간)",
    "plant_knowledge": "식물 지식",
    "conscientiousness": "성실성",
    "openness": "개방성",
    "agreeableness": "우호성",
    "nature_relatedness": "자연친화도",
    "self_efficacy": "자기효능감",
    "plant_attitudes": "식물에 대한 태도",
    "neuroticism_R": "정서안정성",
    "income_education": "소득·교육 수준(1-4)",
    "age": "연령",
    "housing_type": "주거 형태",
    "regularity_tau": "잠재 관리 규칙성(0-1)",
    "self_report_regularity": "자기보고 관리 규칙성(0-1)",
    "gender": "성별",
    "occupation_type": "직업/생활 패턴",
    "mortality_rate": "식물 고사 경험",
    "motivation_type": "동기 유형",
}

# verbalize.py에 이미 정의된 1-5 척도 변수만 자연어로 풀어 쓰고, 나머지는 원값 그대로
# 반영한다 (없는 해석 규칙을 새로 지어내지 않기 위해 — CLAUDE.md 절대 규칙 1).
SCALE_VARS = set(INT_FIELDS)


def _describe(field: str, value) -> str:
    """Render one column's value for the summary prompt: verbalize known
    1-5 scale vars and mortality_rate, pass everything else through as-is."""
    if field in SCALE_VARS:
        return verbalize_scale(field, int(value))
    if field == "mortality_rate":
        return verbalize_mortality(value)
    return str(value)


def load_instances(path: Path, n: int) -> list[dict]:
    """Load the first n rows of the instances CSV, with scale fields cast to int."""
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))[:n]
    for row in rows:
        for field in INT_FIELDS:
            row[field] = int(row[field])
    return rows


def build_persona_question_prompt(row: dict) -> str:
    """Build the "you are this person, answer this question" prompt for one instance."""
    if not SURVEY_QUESTION:
        raise ValueError("SURVEY_QUESTION이 비어 있습니다 — 논문 문항을 채운 뒤 실행하세요.")

    persona_desc = _build_block1(row, sensor_data=None, condition="A")
    return (
        f"당신은 다음과 같은 사람입니다.\n\n{persona_desc}\n\n"
        f"[질문]\n아래 10개 문항 각각에 대해 1(전혀 그렇지 않다)~5(매우 그렇다) 중 "
        f"이 사람이라면 답할 법한 점수를 매기세요.\n\n{SURVEY_QUESTION}\n\n"
        "[답변 형식]\n다른 설명 없이 아래와 같은 JSON 배열만 출력하세요. 문항마다 객체 하나, "
        '"item" 필드에는 문항 번호(1~10)를 넣고:\n'
        '1. "reasoning" 필드: 주어진 페르소나의 성격과 상황을 바탕으로, 왜 그런 선택을 했는지 '
        "2~3문장의 서술형으로 논리적으로 설명하십시오.\n"
        '2. "score" 필드: 당신의 서술과 일치하는 최종 척도 점수를 1에서 5 사이의 정수(Integer)로만 '
        "입력하십시오.\n\n"
        '[\n  {"item": 1, "reasoning": "...", "score": 4},\n  ...\n'
        '  {"item": 10, "reasoning": "...", "score": 2}\n]'
    )


def build_persona_summary_prompt(row: dict) -> str:
    """Build a prompt that asks the LLM to condense ALL 22 columns of one
    instance into a single sentence: '{instance_id}은 ~~~한 사람이다.'"""
    lines = [f"- {COLUMN_LABELS[field]}: {_describe(field, value)}" for field, value in row.items()]
    return (
        "다음은 스마트화분 사용자 한 명의 전체 데이터입니다.\n\n"
        + "\n".join(lines)
        + "\n\n위 데이터에 없는 내용은 지어내지 말고, 모든 항목을 종합하여 "
        f"다음 형식의 한 문장으로만 답하세요:\n\"{row['instance_id']}은 ~~~한 사람이다.\""
    )


def call_llm(prompt: str) -> str:
    """TODO(사용자): 실제 API 호출 구현. 모델은 config.MODEL_NAME 고정 (절대 규칙 6)."""
    raise NotImplementedError("call_llm()이 아직 구현되지 않았습니다 — API 부분을 채운 뒤 실행하세요.")


def run(rows: list[dict]) -> list[list]:
    """Call the LLM once per row; API failures are logged, not swallowed
    (CLAUDE.md 코드 스타일 — API 호출 실패 시 조용히 넘어가지 않음)."""
    out_rows = []
    for row in rows:
        prompt = build_persona_question_prompt(row)
        try:
            answer = call_llm(prompt)
        except Exception as e:
            print(f"[ERROR] {row['instance_id']}: {e}")
            answer = f"ERROR: {e}"
        out_rows.append(list(row.values()) + [SURVEY_QUESTION, answer])
    return out_rows


def main():
    """CLI entry point: build persona-question prompts and (unless --dry-run) call the LLM."""
    parser = argparse.ArgumentParser(description="페르소나별 식물 태도 질문 답변 생성 (LLM)")
    parser.add_argument("--in", dest="in_path",
                         default="data/outputs/instances/archetype_instances.csv")
    parser.add_argument("--out", dest="out_path",
                         default="data/outputs/instances/archetype_instances_survey.xlsx")
    parser.add_argument("--n", type=int, default=1000, help="처리할 인스턴스 수 (기본 1000)")
    parser.add_argument("--mode", choices=["question", "summary"], default="question",
                         help="question: 질문 답변 프롬프트(기본) / summary: 전체 열 요약 프롬프트")
    parser.add_argument("--dry-run", action="store_true",
                         help="API 호출 없이 처음 2건의 프롬프트만 콘솔에 출력")
    args = parser.parse_args()

    n = 2 if args.dry_run else args.n
    rows = load_instances(Path(args.in_path), n)
    build_prompt = build_persona_summary_prompt if args.mode == "summary" else build_persona_question_prompt

    if args.dry_run:
        for row in rows:
            print(f"=== {row['instance_id']} ===")
            print(build_prompt(row))
            print()
        return

    header = list(rows[0].keys()) + ["survey_question", "llm_answer"]
    out_rows = run(rows)

    wb = Workbook()
    ws = wb.active
    ws.append(header)
    for out_row in out_rows:
        ws.append(out_row)

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    print(f"Wrote {len(out_rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
