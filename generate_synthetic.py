"""
Generate synthetic personas: for each selected instance x condition (A/B/C),
build a prompt via prompts.persona_prompt_template.build_prompt() (Step 3,
동결) and call the LLM once to produce one persona narrative.

Condition C's sensor source: data/mock_sensor_profiles.xlsx의
condition_C_sensor_source 컬럼 (CLAUDE.md 확정, 2026-08-21) — 인스턴스 자신의
아키타입이 아니라 그 컬럼이 가리키는 다른 아키타입의 센서 프로필을 재사용한다.

archetype_instances_selected.csv의 gender는 'f'/'m'로 저장되어 있으나
(build_archetype_config.py의 GENDER_CODE, 사용자 확정 2026-08-07)
persona_prompt_template.py(동결 대상)는 이 값을 변환 없이 그대로 문장에
꽂아 넣으므로, 그 파일은 건드리지 않고 여기서 입력값만 한글로 맞춰 넘긴다.

API key: OPENAI_API_KEY 환경변수만 사용 (.env, python-dotenv) — 이 파일 안에
하드코딩하거나 커맨드라인으로 넘기지 않는다. .env는 git에 커밋되지 않음.

본 실행 전에는 반드시 --dry-run으로 프롬프트만 먼저 확인할 것
(CLAUDE.md 절대 규칙 4).
"""

import argparse
import csv
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from openpyxl import Workbook, load_workbook

import config
from prompts.persona_prompt_template import build_prompt

load_dotenv()
_client = None

# build_archetype_config.py의 GENDER_CODE({"여성": "f", "남성": "m"})의 역매핑.
GENDER_LABEL = {"f": "여성", "m": "남성"}

# verbalize_scale()이 int로 비교하는 1-5 척도 필드. CSV에서 읽으면 전부 문자열이라
# 캐스팅하지 않으면 build_prompt() 내부의 verbalize_scale()이 깨진다.
INT_FIELDS = [
    "garden_level", "plant_knowledge", "conscientiousness",
    "self_efficacy", "neuroticism_R", "nature_relatedness", "plant_attitudes",
]

# persona_prompt_template.build_prompt()가 sensor_data에서 읽는 5개 필드.
SENSOR_FIELDS = [
    "nighttime_lightoff_sd", "soil_moisture_avg",
    "illuminance_avg", "temperature_avg", "humidity_avg",
]


def load_instances(path: Path) -> list[dict]:
    """Load selected persona instances, casting scale fields to int."""
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for field in INT_FIELDS:
            row[field] = int(row[field])
    return rows


def load_sensor_profiles(path: Path) -> dict:
    """Load mock_sensor_profiles.xlsx into {archetype_id: {sensor 필드들..., condition_C_sensor_source}}."""
    ws = load_workbook(path).active
    rows = list(ws.iter_rows(values_only=True))
    header = rows[0]
    return {r[0]: dict(zip(header, r)) for r in rows[1:]}


def build_archetype_data(row: dict) -> dict:
    """row(CSV 원본, gender='f'/'m')를 persona_prompt_template.build_prompt()에
    넘길 archetype_data로 변환 — gender만 한글 라벨로 바꾸고 나머지는 그대로 전달."""
    return {**row, "gender": GENDER_LABEL[row["gender"]]}


def sensor_data_for(row: dict, condition: str, profiles: dict):
    """조건별 (sensor_data, sensor_source_archetype_id)를 반환.

    - A: 센서 데이터 없음 (None, None).
    - B: 인스턴스 자신의 아키타입 센서 프로필.
    - C: condition_C_sensor_source가 가리키는 *다른* 아키타입의 센서 프로필
      (CLAUDE.md 확정, 2026-08-21 — 위약 조건).
    """
    if condition == "A":
        return None, None

    archetype_id = row["archetype_id"]
    source_id = archetype_id if condition == "B" else profiles[archetype_id]["condition_C_sensor_source"]
    profile = profiles[source_id]
    sensor_data = {field: profile[field] for field in SENSOR_FIELDS}
    return sensor_data, source_id


def build_jobs(rows: list[dict], profiles: dict, conditions: list[str]) -> list[dict]:
    """인스턴스 x 조건 조합마다 프롬프트 하나를 만들어 job 리스트로 반환."""
    jobs = []
    for row in rows:
        archetype_data = build_archetype_data(row)
        for condition in conditions:
            sensor_data, source_id = sensor_data_for(row, condition, profiles)
            prompt = build_prompt(archetype_data, sensor_data, condition)
            jobs.append({
                "row": row,
                "condition": condition,
                "sensor_source_archetype": source_id,
                "prompt": prompt,
            })
    return jobs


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


def call_llm(prompt: str) -> str:
    """Call the OpenAI API and return the text response. 모델은 config.MODEL_NAME
    고정 (CLAUDE.md 절대 규칙 6) — 다른 모델로 바꾸지 말 것.

    timeout=60: 타임아웃 없이 1000건을 돌리다 한 건에서 응답이 안 와 전체가
    7시간+ 멈춘 사고가 있었음 (2026-08-17, generate_attitude_answers.py와 동일
    사유). 60초 안에 응답이 없으면 예외를 던져 run()이 그 행을 ERROR로 기록하고
    다음 행으로 넘어가게 한다."""
    response = _get_client().chat.completions.create(
        model=config.MODEL_NAME,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
        timeout=60,
    )
    return response.choices[0].message.content.strip()


CHECKPOINT_EVERY = 20  # 이만큼마다 xlsx에 중간 저장 — 중간에 죽어도 그때까지 결과는 남는다


def run(jobs: list[dict], out_path: Path) -> list[list]:
    """job마다 LLM을 한 번씩 호출. API 실패는 조용히 넘어가지 않고 로그로 남긴다
    (CLAUDE.md 코드 스타일). out_path가 이미 있으면 이어서 append한다."""
    if out_path.exists():
        wb = load_workbook(out_path)
        ws = wb.active
    else:
        wb = Workbook()
        ws = wb.active
        header = list(jobs[0]["row"].keys()) + ["condition", "sensor_source_archetype", "persona_text"]
        ws.append(header)

    out_rows = []
    for i, job in enumerate(jobs, start=1):
        row, condition = job["row"], job["condition"]
        try:
            persona_text = call_llm(job["prompt"])
        except Exception as e:
            print(f"[ERROR] {row['instance_id']} condition {condition}: {e}", flush=True)
            persona_text = f"ERROR: {e}"

        out_row = list(row.values()) + [condition, job["sensor_source_archetype"] or "", persona_text]
        out_rows.append(out_row)
        ws.append(out_row)
        print(f"[{i}/{len(jobs)}] {row['instance_id']} condition {condition} done", flush=True)

        if i % CHECKPOINT_EVERY == 0 or i == len(jobs):
            wb.save(out_path)

    return out_rows


def main():
    """CLI entry point: 선택된 인스턴스 x 조건마다 프롬프트를 만들고,
    --dry-run이 아니면 LLM을 호출한다."""
    parser = argparse.ArgumentParser(description="합성 페르소나 생성 (조건 A/B/C x 선택된 인스턴스)")
    parser.add_argument("--in", dest="in_path",
                         default="data/outputs/instances/archetype_instances_selected.csv")
    parser.add_argument("--sensor", dest="sensor_path",
                         default="data/mock_sensor_profiles.xlsx")
    parser.add_argument("--out", dest="out_path",
                         default="data/outputs/personas_raw/synthetic_personas.xlsx")
    parser.add_argument("--archetype", type=str, default=None,
                         help="이 아키타입 ID만 처리 (예: A2) — 파일럿 실행용")
    parser.add_argument("--conditions", type=str, default="A,B,C",
                         help="쉼표로 구분된 조건 목록 (기본 A,B,C)")
    parser.add_argument("--repeats", type=int, default=None,
                         help="아키타입당 CSV에 나온 순서로 처음 N개 인스턴스만 사용 (파일럿용, 예: 3)")
    parser.add_argument("--dry-run", action="store_true",
                         help="API 호출 없이 처음 2개 job의 프롬프트만 콘솔에 출력")
    args = parser.parse_args()

    rows = load_instances(Path(args.in_path))
    if args.archetype:
        rows = [r for r in rows if r["archetype_id"] == args.archetype]
    if args.repeats is not None:
        by_archetype: dict[str, list[dict]] = {}
        for r in rows:
            by_archetype.setdefault(r["archetype_id"], []).append(r)
        rows = [r for group in by_archetype.values() for r in group[:args.repeats]]

    profiles = load_sensor_profiles(Path(args.sensor_path))
    conditions = args.conditions.split(",")
    jobs = build_jobs(rows, profiles, conditions)

    if args.dry_run:
        # --archetype/--repeats/--conditions로 이미 좁혀서 실행하는 것을 전제로
        # 선택된 job 전체를 출력한다 (generate_attitude_answers.py의 "처음 2건"
        # 방식과 달리, 이 스크립트는 좁히는 옵션이 이미 있으므로 그대로 다 보여줌).
        for job in jobs:
            print(f"=== {job['row']['instance_id']} condition {job['condition']} "
                  f"(sensor from: {job['sensor_source_archetype'] or 'N/A'}) ===")
            print(job["prompt"])
            print()
        return

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_rows = run(jobs, out_path)
    print(f"Wrote {len(out_rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
