"""
Load and process archetypes with conditions (A/B/C).

- Condition A: Self-report only (exclude environmental sensor data) — control
- Condition B: Self-report + environmental sensor data — treatment
- Condition C: Self-report + environmental data from another person — placebo

(A/B convention confirmed 2026-08-06 to match prompts/persona_prompt_template.py,
which was the pre-existing/frozen definition. This module's A/B previously had
the opposite meaning and has been corrected to match.)
"""

from pathlib import Path
from typing import Dict, List, Any, Optional
from openpyxl import load_workbook
from load_schema import load_variable_schema


def load_archetype_template(template_path: str = "data/archetypes_v1.0.xlsx") -> tuple:
    """
    Load archetype template and extract headers and data.

    Args:
        template_path: Path to the archetypes Excel file.

    Returns:
        Tuple of (headers_dict, archetype_rows_dict) where:
        - headers_dict: {'all': [...], 'behavior': [...], 'psychology': [...], 'demographic': [...]}
        - archetype_rows_dict: {archetype_id: row_data_dict}
    """
    template_file = Path(template_path)
    if not template_file.exists():
        raise FileNotFoundError(f"Archetype template not found: {template_file}")

    wb = load_workbook(str(template_file))
    ws = wb.active

    # Load variable schema to identify categories
    schema = load_variable_schema()
    behavior_var_names = [v['변수명'] for v in schema.get('행동', [])]
    psychology_var_names = [v['변수명'] for v in schema.get('심리', [])]
    demographic_var_names = [v['변수명'] for v in schema.get('인구통계', [])]

    # Read headers from row 1
    headers = []
    for col_idx in range(1, ws.max_column + 1):
        headers.append(ws.cell(1, col_idx).value)

    # Categorize headers
    headers_dict = {
        'all': headers,
        'behavior': [],
        'psychology': [],
        'demographic': [],
        'metadata': []
    }

    # Identify which columns belong to each category
    for i, header in enumerate(headers):
        if header in ['archetype_id', 'archetype_name', 'conflict_type', 'notes']:
            headers_dict['metadata'].append((i, header))
        elif header in behavior_var_names:
            headers_dict['behavior'].append((i, header))
        elif header in psychology_var_names:
            headers_dict['psychology'].append((i, header))
        elif header in demographic_var_names:
            headers_dict['demographic'].append((i, header))

    # Read archetype data (rows 2 onwards)
    archetype_rows_dict = {}
    for row_idx in range(2, ws.max_row + 1):
        archetype_id = ws.cell(row_idx, 1).value
        if not archetype_id:
            continue

        row_data = {}
        for col_idx in range(1, ws.max_column + 1):
            col_header = headers[col_idx - 1]
            col_value = ws.cell(row_idx, col_idx).value
            row_data[col_header] = col_value

        archetype_rows_dict[str(archetype_id)] = row_data

    return headers_dict, archetype_rows_dict


def get_archetype(
    archetype_id: str,
    template_path: str = "data/archetypes_v1.0.xlsx"
) -> Dict[str, Dict[str, Any]]:
    """
    Get archetype data organized by category (behavior/psychology/demographic).

    Args:
        archetype_id: ID of the archetype (e.g., 'A1')
        template_path: Path to the archetypes Excel file.

    Returns:
        Dictionary with structure:
        {
            'id': '...',
            'name': '...',
            'behavior': {var_name: value, ...},
            'psychology': {var_name: value, ...},
            'demographic': {var_name: value, ...},
            'conflict_type': '...'
        }
    """
    headers_dict, archetype_rows = load_archetype_template(template_path)

    if archetype_id not in archetype_rows:
        raise ValueError(f"Archetype not found: {archetype_id}")

    row_data = archetype_rows[archetype_id]

    # Extract data by category
    result = {
        'id': archetype_id,
        'name': row_data.get('archetype_name'),
        'behavior': {},
        'psychology': {},
        'demographic': {},
        'conflict_type': row_data.get('conflict_type')
    }

    # Populate behavior variables
    for col_idx, var_name in headers_dict['behavior']:
        result['behavior'][var_name] = row_data.get(var_name)

    # Populate psychology variables
    for col_idx, var_name in headers_dict['psychology']:
        result['psychology'][var_name] = row_data.get(var_name)

    # Populate demographic variables
    for col_idx, var_name in headers_dict['demographic']:
        result['demographic'][var_name] = row_data.get(var_name)

    return result


def _find_alternative_archetype(
    archetype_data: Dict[str, Dict[str, Any]],
    template_path: str = "data/archetypes_v1.0.xlsx"
) -> str:
    """
    Find alternative archetype with same gender but different lifestyle pattern.

    Selects archetype with same gender but maximum difference in behavior pattern
    (management_time, plant_knowledge, consistency, involvement).

    Args:
        archetype_data: Archetype data from get_archetype()
        template_path: Path to the archetypes Excel file.

    Returns:
        Alternative archetype ID (same gender, different lifestyle pattern)
    """
    # Hardcoded mapping: each archetype's best alternative with same gender but different pattern
    # Pattern difference = difference in management time + knowledge + consistency
    gender_alternatives = {
        'A1': 'A2',  # 50대 여성(high pattern) → 20대 여성(low pattern)
        'A2': 'A1',  # 20대 여성(low pattern) → 50대 여성(high pattern)
        'A3': 'A6',  # 20대 남성(low pattern) → 50대 남성(high pattern)
        'A4': 'A5',  # 30대 여성(mid pattern) → 40대 여성(high pattern)
        'A5': 'A2',  # 40대 여성(high pattern) → 20대 여성(low pattern)
        'A6': 'A3'   # 50대 남성(high pattern) → 20대 남성(low pattern)
    }

    current_id = archetype_data['id']
    return gender_alternatives.get(current_id, 'A1')


def apply_condition(
    archetype_data: Dict[str, Dict[str, Any]],
    condition: str,
    alternative_archetype_id: Optional[str] = None,
    template_path: str = "data/archetypes_v1.0.xlsx"
) -> Dict[str, Dict[str, Any]]:
    """
    Apply condition (A/B/C) to archetype data regarding environmental sensor data.

    Conditions:
    - A: Self-report only (exclude environmental sensor data) — control
    - B: Self-report + environmental sensor data — treatment
    - C: Replace with same-gender, different-lifestyle archetype's sensor data — placebo

    Args:
        archetype_data: Archetype data from get_archetype()
        condition: Condition type ('A', 'B', or 'C')
        alternative_archetype_id: ID of alternative archetype for condition C (optional)
        template_path: Path to the archetypes Excel file.

    Returns:
        Modified archetype data dictionary
    """
    result = {
        'id': archetype_data['id'],
        'name': archetype_data['name'],
        'behavior': archetype_data['behavior'].copy(),
        'psychology': archetype_data['psychology'].copy(),
        'demographic': archetype_data['demographic'].copy(),
        'conflict_type': archetype_data['conflict_type'],
        'condition': condition
    }

    if condition == 'A':
        # Condition A: Self-report only, no environmental sensor data
        result['include_sensor_data'] = False

    elif condition == 'B':
        # Condition B: Self-report + real environmental sensor data
        result['include_sensor_data'] = True

    elif condition == 'C':
        # Condition C: Replace with same-gender, different-lifestyle data
        if not alternative_archetype_id:
            alternative_archetype_id = _find_alternative_archetype(archetype_data, template_path)

        result['include_sensor_data'] = True
        result['sensor_source_archetype'] = alternative_archetype_id

    else:
        raise ValueError(f"Invalid condition: {condition}. Must be 'A', 'B', or 'C'")

    return result


if __name__ == "__main__":
    # Test: Load and display archetype with conditions
    print("=== Archetype Loading Test ===\n")

    # Test A1 with all conditions
    for condition in ['A', 'B', 'C']:
        print(f"A1 - Condition {condition}:")
        archetype = get_archetype('A1')
        conditioned = apply_condition(archetype, condition)

        print(f"  ID: {conditioned['id']}")
        print(f"  Name: {conditioned['name']}")
        print(f"  Conflict: {conditioned['conflict_type']}")

        if condition == 'A':
            print(f"  Sensor data: EXCLUDED (control)")
        elif condition == 'B':
            print(f"  Sensor data: INCLUDED (treatment)")
        elif condition == 'C':
            print(f"  Sensor data: FROM {conditioned.get('sensor_source_archetype')}")

        print(f"  Behavior variables: {len(conditioned['behavior'])}")
        print(f"  Psychology variables: {len(conditioned['psychology'])}")
        print(f"  Demographic variables: {len(conditioned['demographic'])}")
        print()
