"""Build the final persona -> plant preference dataset for supervised learning.

Parses the raw [SCORES] block (persona_plant_preferences_v4.csv's scores_raw
column — "식물명: 점수 | 식물명: 점수 | ...") into one score_<식물> column per
candidate, alongside the existing rank_1..5 / top1 fields. This gives a full
10-way score vector per persona-environment instead of a single top1 label
(사용자 확정, 2026-08-25: top1 단일 라벨은 소수 식물에 심하게 쏠려 라벨로
못 쓸 정도였고, top5 이진 멀티라벨도 "고정된 좋은 팀 5개/나쁜 팀 5개"로
쏠려 마찬가지였음 — 실제 변별 신호는 10개 전체에 대한 점수/순위 자체에
있었음, "식물 10개 점수 매기고 순위 표기" 원래 지시로 복귀)."""
import csv
import re
from pathlib import Path

from generate_plant_preferences import CANDIDATE_PLANTS, _clean_name

_SCORE_RE = re.compile(r"\d+")

IN_PATH = Path("data/outputs/plant_preferences/persona_plant_preferences_v4.csv")
OUT_PATH = Path("data/outputs/plant_preferences/persona_plant_preferences_final.csv")

CANDIDATE_NAMES = [kor for kor, *_ in CANDIDATE_PLANTS]


def parse_scores(scores_raw: str) -> dict:
    """Parse '식물명: 점수 | 식물명: 점수 | ...' into {식물명: 점수(str)}."""
    scores = {}
    for part in scores_raw.split("|"):
        part = part.strip()
        if not part or ":" not in part:
            continue
        name, score = part.rsplit(":", 1)
        match = _SCORE_RE.search(score)  # "8", "8점", "8/10" 등에서 앞의 숫자만 추출
        if match:
            scores[_clean_name(name.strip())] = match.group()
    return scores


def main():
    """Build the final wide-format dataset and report parse completeness."""
    with open(IN_PATH, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    fieldnames = (
        ["env_id", "persona_text"]
        + [f"score_{name}" for name in CANDIDATE_NAMES]
        + ["rank_1", "rank_2", "rank_3", "rank_4", "rank_5", "top1"]
    )

    complete, partial, unusable = 0, 0, 0
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            if row["error"] or not row["top1"] or not row["persona_text"].strip():
                # persona_text 빈 값 체크: 2026-08-25에 발견된 오염 사례 — 원본
                # 생성에서 끝까지 실패해 persona_text가 빈 채로 남은 10건이,
                # v4 재시도 과정에서 error가 있는 행을 통째로 재시도하면서
                # 빈 페르소나로도 LLM이 순위를 지어내 error 없이 통과해버렸음.
                # top1/error만 보면 정상으로 보이므로 반드시 별도 체크 필요.
                unusable += 1
                continue
            scores = parse_scores(row["scores_raw"])
            n_found = sum(1 for name in CANDIDATE_NAMES if name in scores)
            if n_found == len(CANDIDATE_NAMES):
                complete += 1
            elif n_found > 0:
                partial += 1
            else:
                unusable += 1
                continue

            out_row = {"env_id": row["env_id"], "persona_text": row["persona_text"]}
            for name in CANDIDATE_NAMES:
                out_row[f"score_{name}"] = scores.get(name, "")
            for i in range(1, 6):
                out_row[f"rank_{i}"] = row[f"rank_{i}"]
            out_row["top1"] = row["top1"]
            writer.writerow(out_row)

    print(f"complete (10/10 scores): {complete}")
    print(f"partial (some scores missing): {partial}")
    print(f"unusable (no scores / error): {unusable}")
    print(f"Wrote {complete + partial} rows -> {OUT_PATH}")


if __name__ == "__main__":
    main()
