"""
Load and parse smartpot persona schema from Excel file.
"""

from openpyxl import load_workbook
from pathlib import Path
from typing import Dict, List, Any


def load_variable_schema(schema_path: str = "data/smartpot_persona_schema.xlsx") -> Dict[str, List[Dict[str, Any]]]:
    """
    Load variable schema from the first sheet and organize by 구분 (category).

    Reads columns:
    - Column 0: 구분 (Category: 행동/심리/인구통계/환경)
    - Column 1: 변수명 (Variable name)
    - Column 2: 데이터유형 (Data type)
    - Column 3: 값범위 (Value range)

    Args:
        schema_path: Path to the Excel schema file.

    Returns:
        Dictionary where keys are categories (e.g., '행동', '심리', etc.)
        and values are lists of variable dictionaries with keys:
        - 변수명: variable name
        - 데이터유형: data type
        - 값범위: value range
    """
    schema_file = Path(schema_path)

    if not schema_file.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_file}")

    # Load workbook with openpyxl to handle encoding
    wb = load_workbook(str(schema_file))
    ws = wb.active

    # Dictionary to store variables by category
    schema_by_category: Dict[str, List[Dict[str, Any]]] = {}

    # Read rows starting from row 2 (row 1 is header)
    for row_idx in range(2, ws.max_row + 1):
        category = ws.cell(row_idx, 1).value  # Column A (구분)
        var_name = ws.cell(row_idx, 2).value  # Column B (변수명)
        data_type = ws.cell(row_idx, 3).value  # Column C (데이터유형)
        value_range = ws.cell(row_idx, 4).value  # Column D (값범위)

        # Skip empty rows
        if not category or not var_name:
            continue

        # Convert category to string
        category_str = str(category).strip()

        # Initialize category list if not exists
        if category_str not in schema_by_category:
            schema_by_category[category_str] = []

        # Add variable to category
        var_info = {
            '변수명': var_name,
            '데이터유형': data_type,
            '값범위': value_range
        }
        schema_by_category[category_str].append(var_info)

    return schema_by_category


def get_schema_summary(schema: Dict[str, List[Dict[str, Any]]]) -> Dict[str, int]:
    """
    Get summary of categories and their variable counts.

    Args:
        schema: Dictionary returned from load_variable_schema.

    Returns:
        Dictionary with category names as keys and variable counts as values.
    """
    return {category: len(variables) for category, variables in schema.items()}


if __name__ == "__main__":
    # Test loading schema
    schema = load_variable_schema()
    summary = get_schema_summary(schema)

    print("Variable schema loaded successfully!")
    print(f"Categories found: {len(schema)}")
    print(f"Total variables: {sum(len(v) for v in schema.values())}")
    print(f"\nVariables per category:")
    for category, count in sorted(summary.items()):
        print(f"  {category}: {count}")
