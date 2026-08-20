"""
Parse archetype_instances_survey.xlsx's "answers" column (a Python-repr
string of 10 {"item", "reasoning", "score"} dicts, one row per persona
instance) into flat columns usable for ML: item{n}_score (int),
item{n}_reasoning (text) for each PAQ Interest item, plus a summed
interest_total_score — alongside the original 22 instance columns.
"""

import argparse
import ast
from pathlib import Path

import pandas as pd

from generate_attitude_answers import QUESTIONS  # PAQ Interest 하위척도 10문항 원문


def parse_answers(cell: str) -> list[dict]:
    """Parse one row's 'answers' cell (Python list-repr string) into a list of dicts."""
    return ast.literal_eval(cell)


def flatten(df: pd.DataFrame) -> pd.DataFrame:
    """Expand the 'answers' column into <문항 원문>_score / <문항 원문>_reasoning
    columns (one pair per QUESTIONS entry) plus a summed interest_total_score,
    dropping the original 'answers' column."""
    parsed = df["answers"].apply(parse_answers)

    score_cols = []
    for i, question in enumerate(QUESTIONS, start=1):
        score_col = f"{question}_score"
        df[score_col] = parsed.apply(
            lambda items, i=i: next(o["score"] for o in items if o["item"] == i)
        )
        df[f"{question}_reasoning"] = parsed.apply(
            lambda items, i=i: next(o["reasoning"] for o in items if o["item"] == i)
        )
        score_cols.append(score_col)

    df["interest_total_score"] = df[score_cols].sum(axis=1)

    return df.drop(columns=["answers"])


def main():
    """CLI entry point: flatten the survey xlsx into an ML-ready CSV."""
    parser = argparse.ArgumentParser(description="Flatten survey answers into ML-ready columns")
    parser.add_argument("--in", dest="in_path",
                         default="data/outputs/instances/archetype_instances_survey.xlsx")
    parser.add_argument("--out", dest="out_path",
                         default="data/outputs/instances/archetype_instances_survey_parsed.csv")
    args = parser.parse_args()

    df = pd.read_excel(args.in_path)
    df = flatten(df)

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(df)} rows x {len(df.columns)} cols -> {out_path}")


if __name__ == "__main__":
    main()
