import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


def load_graph_module():
    script = ROOT / "paper2skills-skills" / "paper-skills-graph" / "scripts" / "skills_graph_analyzer.py"
    spec = importlib.util.spec_from_file_location("skills_graph_analyzer_decode_test", script)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_parse_skill_file_reports_path_and_byte_offset_for_invalid_utf8(tmp_path):
    module = load_graph_module()
    bad_skill = tmp_path / "Skill-Invalid-Encoding.md"
    bad_skill.write_bytes(b"\x88not-utf8")
    graph = object.__new__(module.SkillsGraph)

    with pytest.raises(module.SkillFileDecodeError) as captured:
        graph.parse_skill_file(bad_skill)

    error = captured.value
    assert error.file_path == bad_skill.resolve()
    assert error.byte_offset == 0
    assert str(bad_skill.resolve()) in str(error)
    assert "byte 0" in str(error)
