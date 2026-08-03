"""Test prompt building and validation."""

import pytest
import pandas as pd
from pathlib import Path
from prompts.persona_prompt_template import build_prompt


class TestPromptBuilder:
    """Test suite for persona_prompt_template.build_prompt()."""

    @pytest.fixture
    def archetype_data(self):
        """Load archetype data from archetypes_v2.xlsx."""
        df = pd.read_excel("data/archetypes_v2.xlsx")
        return df.iloc[0].to_dict()  # A1

    @pytest.fixture
    def sensor_data(self):
        """Load sensor data from mock_sensor_profiles.xlsx."""
        df = pd.read_excel("data/mock_sensor_profiles.xlsx")
        return df.iloc[0].to_dict()  # A1

    def test_condition_a_no_sensor_keywords(self):
        """Condition A should not contain sensor keywords."""
        df_arch = pd.read_excel("data/archetypes_v2.xlsx")
        df_sensor = pd.read_excel("data/mock_sensor_profiles.xlsx")

        archetype_data = df_arch.iloc[0].to_dict()
        sensor_data = df_sensor.iloc[0].to_dict()

        prompt = build_prompt(archetype_data, sensor_data, "A")

        # These keywords should NOT appear in condition A
        forbidden_keywords = ["센서 데이터", "lux", "토양 수분", "소등"]

        for keyword in forbidden_keywords:
            assert keyword not in prompt, (
                f"Condition A should not contain '{keyword}'\n"
                f"Found in prompt:\n{prompt}"
            )

    def test_condition_b_c_identical_rules(self):
        """Condition B and C should have identical Block 3 (rules)."""
        df_arch = pd.read_excel("data/archetypes_v2.xlsx")
        df_sensor = pd.read_excel("data/mock_sensor_profiles.xlsx")

        archetype_data = df_arch.iloc[0].to_dict()
        sensor_data = df_sensor.iloc[0].to_dict()

        prompt_b = build_prompt(archetype_data, sensor_data, "B")
        prompt_c = build_prompt(archetype_data, sensor_data, "C")

        # Extract Block 3 (everything after second "\n\n")
        block3_b = prompt_b.split("\n\n")[2]
        block3_c = prompt_c.split("\n\n")[2]

        assert block3_b == block3_c, (
            f"Block 3 (rules) should be identical for B and C\n"
            f"B:\n{block3_b}\n\nC:\n{block3_c}"
        )

    def test_a2_condition_b_contains_regularity_keyword(self):
        """A2 condition B should contain '일정하지 않' keyword."""
        df_arch = pd.read_excel("data/archetypes_v2.xlsx")
        df_sensor = pd.read_excel("data/mock_sensor_profiles.xlsx")

        # A2 has nighttime_lightoff_sd = 45 (SD > 40)
        a2_arch = df_arch[df_arch["archetype_id"] == "A2"].iloc[0].to_dict()
        a2_sensor = df_sensor[df_sensor["archetype_id"] == "A2"].iloc[0].to_dict()

        prompt = build_prompt(a2_arch, a2_sensor, "B")

        # A2's SD is 45, which should produce "일정하지 않음"
        assert "일정하지 않" in prompt, (
            f"A2 condition B should contain '일정하지 않' "
            f"(SD={a2_sensor['nighttime_lightoff_sd']} > 40)\n"
            f"Prompt:\n{prompt}"
        )

    def test_all_18_prompts_generate_without_error(self):
        """All 18 combinations (6 archetypes × 3 conditions) should generate without error."""
        df_arch = pd.read_excel("data/archetypes_v2.xlsx")
        df_sensor = pd.read_excel("data/mock_sensor_profiles.xlsx")

        archetype_ids = df_arch["archetype_id"].tolist()
        conditions = ["A", "B", "C"]

        generated_count = 0

        for archetype_id in archetype_ids:
            arch_data = df_arch[df_arch["archetype_id"] == archetype_id].iloc[0].to_dict()
            sensor_data = df_sensor[df_sensor["archetype_id"] == archetype_id].iloc[0].to_dict()

            for condition in conditions:
                # Should not raise any exception
                prompt = build_prompt(arch_data, sensor_data, condition)
                assert isinstance(prompt, str), (
                    f"Prompt for {archetype_id} condition {condition} should be a string"
                )
                assert len(prompt) > 0, (
                    f"Prompt for {archetype_id} condition {condition} should not be empty"
                )
                generated_count += 1

        assert generated_count == 18, f"Expected 18 prompts, got {generated_count}"
