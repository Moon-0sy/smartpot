"""Build persona synthesis prompts from archetype and sensor data."""

from prompts.verbalize import (
    verbalize_scale,
    verbalize_mortality,
    verbalize_sensor_regularity,
)


def build_prompt(archetype_data: dict, sensor_data: dict, condition: str) -> str:
    """
    Build a persona synthesis prompt from archetype and sensor data.

    Args:
        archetype_data: Dictionary with archetype attributes (garden_level, age, gender, etc.)
        sensor_data: Dictionary with sensor measurements (optional, used in condition B/C)
        condition: One of 'A', 'B', or 'C'
                  - A: self-report only (no sensor data)
                  - B: self-report + sensor data
                  - C: self-report + sensor data from a different archetype

    Returns:
        Complete persona synthesis prompt (3 blocks)
    """
    if condition not in ["A", "B", "C"]:
        raise ValueError(f"condition must be 'A', 'B', or 'C', got {condition}")

    # Block 1: Self-report + demographics
    block1 = _build_block1(archetype_data, sensor_data, condition)

    # Block 2: Task instruction
    block2 = _build_block2()

    # Block 3: Common rules (A differs from B/C — no sensor-conflict rule)
    block3 = _build_block3(condition)

    return f"{block1}\n\n{block2}\n\n{block3}"


def _build_block1(
    archetype_data: dict, sensor_data: dict, condition: str
) -> str:
    """
    Build Block 1: Self-report + demographics (+ sensor for B/C).

    Block structure:
    [자기보고]
    - garden_level 설명
    - plant_knowledge 설명
    - conscientiousness 설명
    - self_efficacy 설명
    - neuroticism_R 설명
    - nature_relatedness 설명
    - plant_attitudes 설명
    - mortality_rate 설명

    [인구통계]
    - age, gender, housing_type, management_hours

    [센서 데이터] (조건 B/C만)
    - nighttime_lightoff_sd
    - soil_moisture_avg, illuminance_avg, temperature_avg, humidity_avg
    """

    # Self-report section
    block1_lines = ["[자기보고]"]

    block1_lines.append(
        f"- 원예 경험: {verbalize_scale('garden_level', archetype_data['garden_level'])}"
    )
    block1_lines.append(
        f"- 식물 지식: {verbalize_scale('plant_knowledge', archetype_data['plant_knowledge'])}"
    )
    block1_lines.append(
        f"- 계획성: {verbalize_scale('conscientiousness', archetype_data['conscientiousness'])}"
    )
    block1_lines.append(
        f"- 자기효능감: {verbalize_scale('self_efficacy', archetype_data['self_efficacy'])}"
    )
    block1_lines.append(
        f"- 정서안정성: {verbalize_scale('neuroticism_R', archetype_data['neuroticism_R'])}"
    )
    block1_lines.append(
        f"- 자연친화도: {verbalize_scale('nature_relatedness', archetype_data['nature_relatedness'])}"
    )
    block1_lines.append(
        f"- 식물에 대한 태도: {verbalize_scale('plant_attitudes', archetype_data['plant_attitudes'])}"
    )
    block1_lines.append(
        f"- 식물 고사 경험: {verbalize_mortality(archetype_data['mortality_rate'])}"
    )

    # Demographics section
    block1_lines.append("")
    block1_lines.append("[인구통계]")
    block1_lines.append(f"- 연령: {archetype_data['age']}세")
    block1_lines.append(f"- 성별: {archetype_data['gender']}")
    block1_lines.append(f"- 주거 형태: {archetype_data['housing_type']}")
    block1_lines.append(f"- 주간 원예 관리 시간: {archetype_data['management_hours']}시간")

    # Sensor data section (B/C only)
    if condition in ["B", "C"]:
        block1_lines.append("")
        block1_lines.append("[센서 데이터]")
        block1_lines.append(
            f"- 소등 시각 규칙성: {verbalize_sensor_regularity(sensor_data['nighttime_lightoff_sd'])}"
        )
        block1_lines.append(f"- 평균 토양 수분도: {sensor_data['soil_moisture_avg']}%")
        block1_lines.append(f"- 평균 조도: {sensor_data['illuminance_avg']} lux")
        block1_lines.append(f"- 평균 온도: {sensor_data['temperature_avg']}°C")
        block1_lines.append(f"- 평균 습도: {sensor_data['humidity_avg']}%")

    return "\n".join(block1_lines)


def _build_block2() -> str:
    """Build Block 2: Task instruction (identical for all conditions)."""
    return "위 데이터를 바탕으로 이 사용자의 반려식물 양육 페르소나를 1개 생성하라."


def _build_block3(condition: str) -> str:
    """
    Build Block 3: Common rules.

    Rules 1-4 and the trailing rules are identical across conditions; the
    self-report/sensor conflict rule is included only for B/C, since
    condition A has no sensor data to conflict with (STOP.md item 1,
    resolved 2026-08-23: block3 is allowed to differ from condition A,
    prioritizing "no sensor wording in condition A" over strict
    block3-identical-across-conditions).

    Rules:
    1. 데이터에 없는 정보 추가 금지
    2. 여러 변수를 종합·재구성 서술 허용
    3. 필수 항목: 이름, 생활배경, 원예성향, 관리습관, (센서 있을 때만) 실제 관찰된 패턴, 감당 가능한 난이도
    4. 1인칭 시점
    5. (B/C만) 자기보고와 센서가 상충하면 센서 우선, 불일치는 배경 설명에 포함
    5/6. 감정·선호 표현 포함
    6/7. 가장 두드러지는 특성 1~2개 중심 서술, 모든 변수 나열 금지
    7/8. 생성 후 규칙 재검토, 최종 결과만 출력
    """
    rules = [
        "[규칙]",
        "1. 위 데이터에 없는 정보는 추가하지 마라.",
        "2. 여러 변수를 종합하고 재구성하여 서술하는 것은 허용한다.",
        "3. 페르소나에는 다음 필수 항목을 포함하라:",
        "   - 이름",
        "   - 생활배경",
        "   - 원예성향",
        "   - 관리습관",
    ]

    if condition in ["B", "C"]:
        rules.append("   - 실제 관찰된 센서 패턴 (자신의 행동이 센서에서 어떻게 드러나는가)")

    rules.append("   - 감당 가능한 식물 난이도")
    rules.append("4. 페르소나는 1인칭 시점으로 작성하라.")

    n = 5
    if condition in ["B", "C"]:
        rules.append(
            f"{n}. 자기보고와 센서 데이터가 상충할 때는 센서 데이터를 우선시하되, 그 불일치를 배경 설명에 포함하라."
        )
        n += 1

    rules.append(f"{n}. 감정과 선호도를 자연스럽게 표현하라.")
    n += 1
    rules.append(f"{n}. 가장 두드러지는 특성 1~2개를 중심으로 서술하고, 모든 변수를 나열하지 마라.")
    n += 1
    rules.append(f"{n}. 페르소나 생성 후 이 규칙들을 재검토하고, 최종 결과만 출력하라.")

    return "\n".join(rules)
