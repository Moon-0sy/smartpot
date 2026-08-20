"""
Ask the LLM to role-play each of the 1000 sampled persona instances
(data/outputs/instances/archetype_instances.csv) and answer, in character,
the PAQ (Fančovičová & Prokop 2010) Interest subscale (10 items, phrased as
questions) — a first-person reasoning + 1-5 score per item — then write the
results to new columns (W: survey_question, X: llm_answer — right after the
existing 22 data columns A-V) in an output .xlsx.

persona_prompt_template.py는 동결 대상(CLAUDE.md 절대 규칙 2)이라 건드리지 않고,
"당신은 이런 사람입니다" 서술은 이 파일 안의 build_persona_narrative()가 같은
verbalize.py 문구로 별도로 만든다.

API key: read only from the OPENAI_API_KEY environment variable (via a
local .env file, python-dotenv). Never hardcode a key in this file or pass
one on the command line — .env is gitignored so it never gets committed.

Before a real 1000-call run, use --dry-run to inspect the first 2 built
prompts (no API calls made).
"""

import argparse
import csv
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from openpyxl import Workbook, load_workbook

import config
from prompts.verbalize import verbalize_scale, verbalize_mortality

load_dotenv()
_client = None

# Fančovičová & Prokop (2010) Plant Attitude Questionnaire (PAQ) — Interest 하위척도
# 10문항, 원 논문의 진술문 그대로 사용 (질문형으로 바꾸지 않음, 사용자 확정 2026-08-17).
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

# SURVEY_QUESTION의 "N. " 번호를 뗀 문항 텍스트 10개.
QUESTIONS = [line.split(". ", 1)[1] for line in SURVEY_QUESTION.splitlines()]

# 출력 xlsx의 W열 헤더 — 10문항 답변 전체를 한 열에 리스트 하나로 저장한다
# (열마다 문항 쪼개던 방식에서 되돌림, 사용자 확정 2026-08-17).
ANSWER_HEADER = ["answers"]

# verbalize_scale()이 int로 비교하는 1-5 척도 필드. CSV에서 읽으면 전부 문자열이라
# 캐스팅하지 않으면 `value not in [1,2,3,4,5]` 체크에서 깨진다.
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


def load_instances(path: Path, n: int, start: int = 0) -> list[dict]:
    """Load n rows of the instances CSV starting at `start` (0-indexed),
    with scale fields cast to int."""
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))[start:start + n]
    for row in rows:
        for field in INT_FIELDS:
            row[field] = int(row[field])
    return rows


def build_persona_narrative(row: dict) -> str:
    """Render one instance's self-report + demographics as connected prose
    instead of bullet points. persona_prompt_template._build_block1()가
    동결 대상이라 그 파일은 그대로 두고, 같은 verbalize.py 문구를 여기서
    서사형으로 이어붙인다 (사용자 확정, 2026-08-17)."""
    gender = "여성" if row["gender"] == "f" else "남성"
    return (
        f"이 사람은 {row['age']}세 {gender}으로 {row['housing_type']}에 거주하며 "
        f"주당 {row['management_hours']}시간 정도 원예에 시간을 쓴다. "
        f"원예 경험은 {verbalize_scale('garden_level', row['garden_level'])}, "
        f"식물 지식은 {verbalize_scale('plant_knowledge', row['plant_knowledge'])}. "
        f"계획성 면에서는 {verbalize_scale('conscientiousness', row['conscientiousness'])}, "
        f"자기효능감 면에서는 {verbalize_scale('self_efficacy', row['self_efficacy'])}. "
        f"정서 안정성은 {verbalize_scale('neuroticism_R', row['neuroticism_R'])}, "
        f"자연친화도는 {verbalize_scale('nature_relatedness', row['nature_relatedness'])}. "
        f"식물에 대한 태도는 {verbalize_scale('plant_attitudes', row['plant_attitudes'])}, "
        f"고사 경험은 {verbalize_mortality(row['mortality_rate'])}."
    )


def build_persona_question_prompt(row: dict) -> str:
    """Build the "you are this person, answer these questions" prompt for one instance."""
    if not SURVEY_QUESTION:
        raise ValueError("SURVEY_QUESTION이 비어 있습니다 — 문항을 채운 뒤 실행하세요.")

    persona_desc = build_persona_narrative(row)
    return (
        f"당신은 다음과 같은 사람입니다.\n\n{persona_desc}\n\n"
        f"[문항]\n아래 10개 문항 각각에 대해, 이 사람이라면 1인칭으로 어떻게 답할지와 "
        f"1(전혀 그렇지 않다)~5(매우 그렇다) 점수를 매기세요.\n\n{SURVEY_QUESTION}\n\n"
        "[답변 형식]\n다른 설명 없이 아래와 같은 JSON 배열만 출력하세요. 문항마다 객체 하나, "
        '"item" 필드에는 문항 번호(1~10)를 넣고:\n'
        '1. "reasoning" 필드: 이 진술문에 대해 왜 그런 점수를 주었는지, 페르소나의 '
        "구체적인 성격(예: 계획성, 자기효능감 등)이나 주거 환경을 명시적으로 연결하여 "
        "1인칭으로 자연스럽게 1~2문장으로 서술하십시오.\n"
        '2. "score" 필드: reasoning과 일치하며 이 사람의 상황과 성격을 반영한 최종 점수, '
        "1~5 사이의 정수(Integer)로만 입력하십시오.\n\n"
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


def _get_client() -> OpenAI:
    """Build the OpenAI client from OPENAI_API_KEY (.env only, never hardcoded)."""
    global _client
    if _client is None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY가 설정되지 않았습니다 — .env 파일에 "
                "OPENAI_API_KEY=sk-... 형식으로 추가하세요 (.env는 git에 커밋되지 않음)."
            )
        _client = OpenAI(api_key=api_key)
    return _client


def _strip_code_fence(text: str) -> str:
    """gpt-4o-mini often wraps JSON in ```json ... ``` despite instructions
    not to; strip that fence so json.loads() on the result works downstream."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[: -3]
    return text.strip()


def call_llm(prompt: str) -> str:
    """Call the OpenAI API and return the text response. 모델은 config.MODEL_NAME
    고정 (CLAUDE.md 절대 규칙 6) — 다른 모델로 바꾸지 말 것.

    timeout=60: 타임아웃 없이 1000건을 돌리다 특정 한 건에서 네트워크 응답이
    안 와서 전체가 7시간+ 멈춰버린 사고가 있었음 (2026-08-17). 60초 안에 응답이
    없으면 openai.APITimeoutError를 던져 run()의 try/except가 그 행을 ERROR로
    기록하고 다음 행으로 넘어가게 한다."""
    response = _get_client().chat.completions.create(
        model=config.MODEL_NAME,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
        timeout=60,
    )
    return _strip_code_fence(response.choices[0].message.content)


def _split_answer_by_item(answer_json: str) -> list:
    """Parse the [{"item", "reasoning", "score"}, ...] JSON, reorder it to
    match QUESTIONS (item 1-10), and return it as ONE cell: a single Python
    list literal string, e.g. "[{'item': 1, ...}, ...]" (사용자 확정,
    2026-08-17 — 문항별로 열을 쪼개던 방식에서 되돌림). On any parse problem,
    the single cell gets an error marker instead of failing silently."""
    try:
        items = {int(o["item"]): o for o in json.loads(answer_json)}
        ordered = [items.get(i, {"item": i, "reasoning": "MISSING", "score": None})
                   for i in range(1, len(QUESTIONS) + 1)]
        return [str(ordered)]
    except Exception as e:
        return [f"BAD_RESPONSE: {e}"]


CHECKPOINT_EVERY = 20  # 이만큼마다 xlsx에 중간 저장 — 중간에 죽어도 그때까지 결과는 남는다


def run(rows: list[dict], header: list[str], out_path: Path) -> list[list]:
    """Call the LLM once per row; API failures are logged, not swallowed
    (CLAUDE.md 코드 스타일 — API 호출 실패 시 조용히 넘어가지 않음). 진행 상황을
    한 줄씩 출력하고, CHECKPOINT_EVERY행마다 xlsx에 중간 저장한다 — 이전에
    타임아웃 없이 1000건을 돌리다 한 건에서 멈춰 7시간+ 결과물 없이 날아간
    사고가 있었음 (2026-08-17). out_path가 이미 있으면(이전 실행의 중간 저장분)
    새로 만들지 않고 그 파일 뒤에 이어서 붙인다 — --start로 이어서 실행할 때 씀."""
    if out_path.exists():
        wb = load_workbook(out_path)
        ws = wb.active
    else:
        wb = Workbook()
        ws = wb.active
        ws.append(header)

    out_rows = []
    for i, row in enumerate(rows, start=1):
        prompt = build_persona_question_prompt(row)
        try:
            answer_cells = _split_answer_by_item(call_llm(prompt))
        except Exception as e:
            print(f"[ERROR] {row['instance_id']}: {e}", flush=True)
            answer_cells = [f"ERROR: {e}"]
        out_row = list(row.values()) + answer_cells
        out_rows.append(out_row)
        ws.append(out_row)
        print(f"[{i}/{len(rows)}] {row['instance_id']} done", flush=True)

        if i % CHECKPOINT_EVERY == 0 or i == len(rows):
            wb.save(out_path)

    return out_rows


def main():
    """CLI entry point: build persona-question prompts and (unless --dry-run) call the LLM."""
    parser = argparse.ArgumentParser(description="페르소나별 식물 태도 질문 답변 생성 (LLM)")
    parser.add_argument("--in", dest="in_path",
                         default="data/outputs/instances/archetype_instances.csv")
    parser.add_argument("--out", dest="out_path",
                         default="data/outputs/instances/archetype_instances_survey.xlsx")
    parser.add_argument("--n", type=int, default=1000, help="처리할 인스턴스 수 (기본 1000)")
    parser.add_argument("--start", type=int, default=0,
                         help="이 개수만큼 건너뛰고 시작 (0-indexed) — 중단된 실행 이어서 할 때 사용")
    parser.add_argument("--mode", choices=["question", "summary"], default="question",
                         help="question: 질문 답변 프롬프트(기본) / summary: 전체 열 요약 프롬프트")
    parser.add_argument("--dry-run", action="store_true",
                         help="API 호출 없이 처음 2건의 프롬프트만 콘솔에 출력")
    args = parser.parse_args()

    n = 2 if args.dry_run else args.n
    rows = load_instances(Path(args.in_path), n, start=args.start)
    build_prompt = build_persona_summary_prompt if args.mode == "summary" else build_persona_question_prompt

    if args.dry_run:
        for row in rows:
            print(f"=== {row['instance_id']} ===")
            print(build_prompt(row))
            print()
        return

    header = list(rows[0].keys()) + ANSWER_HEADER
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    out_rows = run(rows, header, out_path)
    print(f"Wrote {len(out_rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
