"""Convert numeric scales to natural language descriptions."""


SCALE_DEFINITIONS = {
    "garden_level": {
        1: "식물을 처음 키워봄",
        3: "몇 종류 키워본 경험 있음",
        5: "다양한 식물을 오래 키워옴",
    },
    "conscientiousness": {
        1: "계획적으로 하는 편이 아님",
        3: "보통",
        5: "계획을 세워 꾸준히 실천함",
    },
    "self_efficacy": {
        1: "식물 관리에 자신이 없음",
        3: "보통",
        5: "어떤 식물도 잘 키울 자신이 있음",
    },
    "plant_knowledge": {
        1: "관련 지식이 거의 없음",
        3: "기본적인 것은 앎",
        5: "필요한 정보를 잘 찾고 알고 있음",
    },
    "neuroticism_R": {
        1: "정서적으로 예민한 편",
        3: "보통",
        5: "정서적으로 안정적임",
    },
    "nature_relatedness": {
        1: "자연과 특별한 유대감은 없음",
        3: "보통",
        5: "자연과 깊이 연결되어 있다고 느낌",
    },
    "plant_attitudes": {
        1: "식물에 큰 관심 없음",
        3: "보통",
        5: "식물을 매우 소중히 여김",
    },
}

MORTALITY_DESCRIPTIONS = {
    "none": "고사한 식물이 거의 없음",
    "low": "가끔 고사 경험 있음",
    "mid": "중간 정도의 고사 이력",
    "high": "자주 식물이 고사됨",
    "nah": "고사 이력을 파악하지 못함",
}


def verbalize_scale(variable_name: str, value: int) -> str:
    """
    Convert a scale value (1-5) to natural language description.
    Even values (2, 4) are interpolated between adjacent values.

    Args:
        variable_name: Variable name (e.g., 'garden_level', 'conscientiousness')
        value: Scale value 1-5

    Returns:
        Natural language description

    Raises:
        KeyError: If variable_name is not defined in SCALE_DEFINITIONS
        ValueError: If value is not 1-5
    """
    if variable_name not in SCALE_DEFINITIONS:
        raise KeyError(f"Variable '{variable_name}' not defined in SCALE_DEFINITIONS")

    if value not in [1, 2, 3, 4, 5]:
        raise ValueError(f"Value must be 1-5, got {value}")

    definitions = SCALE_DEFINITIONS[variable_name]

    if value in definitions:
        return definitions[value]

    # Interpolate for even values (2, 4)
    if value == 2:
        return f"{definitions[1]}과 {definitions[3]}의 중간"
    elif value == 4:
        return f"{definitions[3]}과 {definitions[5]}의 중간"


def verbalize_mortality(value: str) -> str:
    """
    Convert mortality rate category to natural language description.

    Args:
        value: Mortality category ('none', 'low', 'mid', 'high', 'nah')

    Returns:
        Natural language description
    """
    return MORTALITY_DESCRIPTIONS.get(value, value)


def verbalize_sensor_regularity(sd_minutes: float) -> str:
    """
    Convert sensor SD (standard deviation in minutes) to regularity description.

    Args:
        sd_minutes: Standard deviation of sensor readings in minutes

    Returns:
        Regularity description for reporting to user
    """
    if sd_minutes <= 20:
        return "매일 비슷한 시각에 소등"
    elif sd_minutes <= 40:
        return "다소 변동 있음"
    else:
        return "일정하지 않음"
