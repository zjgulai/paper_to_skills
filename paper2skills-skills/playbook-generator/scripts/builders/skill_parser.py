#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import html
import json
import os
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
BASE_DIR = SCRIPTS_DIR.parents[2]
for _p in (str(BASE_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from paper2skills_common.assets import detect_code_path, iter_skill_files
from paper2skills_common.domains import load_domain_registry
from skills_graph_analyzer import SkillsGraph
from builders.site_config import (
    ALGO_TAG_RULES,
    DOMAIN_BUSINESS_CONTEXT,
    PlaybookSkill,
    SECTION_KEYS,
    SKILL_BIZ_CONTEXT_OVERRIDE,
    SKILL_HANDBOOK_MAP,
    SKILL_PS_OVERRIDE,
    TOPIC_RULES,
    WORKFLOW_RULES,
    _norm_title,
)

def slugify(value: str) -> str:
    value = re.sub(r"^Skill-", "", value)
    value = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff_-]+", "-", value)
    return value.strip("-").lower() or "item"


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---", 4)
    if end == -1:
        return {}, text
    raw = text[4:end]
    body = text[end + 4:]
    data: dict[str, str] = {}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        data[key.strip()] = value.strip().strip('"')
    return data, body


def section_map(body: str) -> dict[str, str]:
    """Build section_key → content dict using normalised title matching."""
    matches = list(re.finditer(r"^##\s+(.+?)\s*$", body, re.MULTILINE))
    sections: dict[str, str] = {}
    for idx, match in enumerate(matches):
        raw_title = match.group(1).strip()
        norm = _norm_title(raw_title)
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        content = body[start:end].strip()
        for key, names in SECTION_KEYS.items():
            if any(name in norm for name in names):
                # Keep first match per key (highest in document)
                if key not in sections:
                    sections[key] = content
    return sections


def first_nonempty_line(text: str, fallback: str = "") -> str:
    for line in text.splitlines():
        clean = re.sub(r"[#>*`\-]+", "", line).strip()
        if clean and not clean.startswith("|") and len(clean) > 8:
            return clean[:220]
    return fallback


def _clean_problem_solved(text: str, skill_id: str = "") -> str:
    text = re.sub(r"^[：:。\s]+", "", text).strip()
    text = re.sub(r"^\*\*\s*[：:]?\s*", "", text).strip()
    text = re.sub(r"^是\s*[：:]\s*", "", text).strip()
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text).strip()
    text = re.sub(r"\*\*\.?$", "", text).strip()
    text = re.sub(r"\*\*", "", text).strip()
    text = re.sub(r"\$\$.*?\$\$", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"[：:]\s*$", "", text).strip()
    return text[:280]


def first_bold_sentence(text: str, fallback: str = "") -> str:
    """Extract problem statement: prefer labelled 核心问题/业务问题 paragraph, then first clean sentence."""
    for marker in ("核心问题", "业务问题", "核心挑战", "解决的核心问题", "核心痛点"):
        m = re.search(r"(?:" + marker + r")[：:\s]*([^\n。！？]{20,300}[。！？\n]?)", text)
        if m:
            clean = re.sub(r"\*\*(.+?)\*\*", r"\1", m.group(1)).strip()
            if len(clean) > 20:
                return clean[:250]
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("```") or stripped.startswith("|"):
            continue
        clean = re.sub(r"\*\*(.+?)\*\*", r"\1", stripped)
        clean = re.sub(r"\*(.+?)\*", r"\1", clean)
        clean = re.sub(r"\[\[([^\]]+)\]\]", r"\1", clean)
        clean = re.sub(r"^\$\$.*", "", clean).strip()
        clean = re.sub(r"^[-*>]+\s*", "", clean).strip()
        if len(clean) > 30:
            return clean[:250]
    return fallback


def extract_title(frontmatter: dict[str, str], body: str, skill_id: str) -> str:
    if frontmatter.get("title"):
        return frontmatter["title"]
    for line in body.splitlines()[:30]:
        if line.startswith("# Skill Card:"):
            return line.split(":", 1)[1].strip()
        if line.startswith("# "):
            return line[2:].strip()
    return skill_id


def display_title(title: str, skill_id: str) -> str:
    if title == skill_id and skill_id.startswith("Skill-"):
        return skill_id[len("Skill-"):].replace("-", " ").strip()
    return title


def extract_list_snippets(text: str, limit: int = 6) -> list[str]:
    snippets: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("- ", "* ")):
            clean = re.sub(r"\[\[([^\]]+)\]\]", r"\1", stripped[2:]).strip()
            # skip relation / paper reference lines
            if len(clean) > 8 and not clean.startswith("**前置") and not clean.startswith("**组合"):
                snippets.append(clean[:180])
        if len(snippets) >= limit:
            break
    return snippets


IO_INPUT_LABELS: tuple[str, ...] = ("数据要求", "数据需求", "输入数据", "输入", "需要")
IO_OUTPUT_LABELS: tuple[str, ...] = ("预期产出", "预期输出", "输出数据", "输出", "交付物")
_IO_FIELD_BY_LABEL: dict[str, str] = {
    **{label: "input" for label in IO_INPUT_LABELS},
    **{label: "output" for label in IO_OUTPUT_LABELS},
}
_IO_LABEL_ALT = "|".join(
    sorted((re.escape(label) for label in _IO_FIELD_BY_LABEL), key=len, reverse=True)
)
_IO_PAREN = r"(?:\s*[（(][^）)\n]{0,20}[）)])?"
_IO_LABEL_PATTERNS = tuple(
    re.compile(pattern)
    for pattern in (
        rf"^\*\*(?P<label>{_IO_LABEL_ALT}){_IO_PAREN}(?P<colon>[：:])\*\*\s*(?P<value>.*)$",
        rf"^\*\*(?P<label>{_IO_LABEL_ALT}){_IO_PAREN}\*\*\s*(?P<colon>[：:])\s*(?P<value>.*)$",
        rf"^\*\*(?P<label>{_IO_LABEL_ALT}){_IO_PAREN}\*\*\s*$",
        rf"^(?P<label>{_IO_LABEL_ALT}){_IO_PAREN}(?P<colon>[：:])\s*(?P<value>.*)$",
    )
)
_IO_HEADING_RE = re.compile(
    rf"^(?:\*\*)?(?P<label>{_IO_LABEL_ALT}){_IO_PAREN}(?:\*\*)?\s*[：:]?\s*$"
)
_IO_FENCE_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<fence>`{3,}|~{3,})(?P<info>.*)$")
_IO_HEADING_LINE_RE = re.compile(r"^(?P<level>#{1,6})\s+(?P<title>.+?)\s*$")
_IO_BULLET_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<bullet>[-*+])\s+(?P<body>.+)$")


def _clean_io_item(raw: str, limit: int) -> str:
    text = raw.strip()
    text = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"\1", text)
    text = text.replace("`", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit].strip()


def _match_io_label(text: str) -> tuple[str, str] | None:
    for pattern in _IO_LABEL_PATTERNS:
        match = pattern.match(text)
        if match:
            return _IO_FIELD_BY_LABEL[match.group("label")], (match.groupdict().get("value") or "")
    return None


def _heading_io_field(raw_title: str) -> str | None:
    match = _IO_HEADING_RE.match(raw_title.strip())
    if not match:
        return None
    return _IO_FIELD_BY_LABEL[match.group("label")]


def extract_labeled_io(
    text: str,
    limit: int = 5,
    item_limit: int = 180,
) -> tuple[list[str], list[str]]:
    """Extract explicit input/output labels from a Markdown body.

    Only line-anchored labels (bullet, bold/plain label, or exact heading)
    count; unlabeled lists never become I/O. Fenced code is ignored so Python
    comments and install snippets are not mistaken for data contracts.
    """
    collected: dict[str, list[str]] = {"input": [], "output": []}
    active: tuple[str, str, int] | None = None  # field, anchor kind, indent or heading level

    def add(field: str, raw: str) -> None:
        item = _clean_io_item(raw, item_limit)
        if item and len(collected[field]) < limit:
            collected[field].append(item)

    fence: tuple[str, int] | None = None
    for line in text.splitlines():
        fence_match = _IO_FENCE_RE.match(line)
        if fence_match:
            char = fence_match.group("fence")[0]
            run = len(fence_match.group("fence"))
            if fence is None:
                fence = (char, run)
            elif char == fence[0] and run >= fence[1] and not fence_match.group("info").strip():
                fence = None
            continue
        if fence is not None or not line.strip():
            continue

        heading_match = _IO_HEADING_LINE_RE.match(line)
        if heading_match:
            field = _heading_io_field(heading_match.group("title"))
            level = len(heading_match.group("level"))
            if field:
                active = (field, "heading", level)
            elif active is None or active[1] != "heading" or level <= active[2]:
                active = None
            continue

        bullet_match = _IO_BULLET_RE.match(line)
        if bullet_match:
            indent = len(bullet_match.group("indent").expandtabs(4))
            body = bullet_match.group("body").strip()
            parsed = _match_io_label(body)
            if parsed:
                field, value = parsed
                active = (field, "bullet", indent)
                add(field, value)
                continue
            if active is None:
                continue
            field, anchor, anchor_indent = active
            if (anchor == "bullet" and indent <= anchor_indent) or (
                anchor == "bold" and indent <= anchor_indent
                and re.match(r"^\*\*[^*\n]+(?:\*\*\s*[：:]|[：:]\*\*)", body)
            ):
                active = None
                continue
            add(field, body)
            continue

        parsed = _match_io_label(line.strip())
        if parsed:
            field, value = parsed
            active = (field, "bold", len(line) - len(line.lstrip()))
            add(field, value)
            continue
        if active is not None:
            _, anchor, anchor_indent = active
            if re.match(r"^\*\*[^*\n]+(?:\*\*\s*[：:]|[：:]\*\*)", line.strip()) or (
                anchor in ("bold", "bullet")
                and len(line) - len(line.lstrip()) <= anchor_indent
            ):
                active = None

    return collected["input"], collected["output"]


def extract_scenario_paragraphs(text: str, limit: int = 3) -> list[str]:
    """Extract meaningful prose paragraphs from the scenario section."""
    paras: list[str] = []
    # Split on double newline, skip headers and code blocks
    in_code = False
    buf: list[str] = []
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if line.startswith("#"):
            continue
        if line.strip() == "":
            chunk = " ".join(buf).strip()
            if len(chunk) > 20:
                # clean markdown formatting
                chunk = re.sub(r"\[\[([^\]]+)\]\]", r"\1", chunk)
                chunk = re.sub(r"\*\*(.+?)\*\*", r"\1", chunk)
                chunk = re.sub(r"\*(.+?)\*", r"\1", chunk)
                chunk = re.sub(r"\[(.+?)\]\(.+?\)", r"\1", chunk)
                paras.append(chunk[:300])
            buf = []
        else:
            buf.append(line.strip())
    if buf:
        chunk = " ".join(buf).strip()
        if len(chunk) > 20:
            paras.append(chunk[:300])
    return [p for p in paras if len(p) > 20][:limit]


def extract_roi(value_text: str) -> tuple[str, str, str]:
    """
    Parse the ⑤ 商业价值 section.
    Returns (roi_figure, difficulty_stars, priority_stars).
    """
    roi_figure = ""
    difficulty = ""
    priority = ""

    # Format A: "- **ROI**：10-20 万元 | **难度**：⭐⭐⭐☆☆ | **优先级**：⭐⭐⭐⭐☆"
    inline = re.search(
        r"(?:ROI|年化)[：:]\s*([^\|*\n]{3,30})"
        r"(?:[^|]*\|[^|]*难度[：:]\s*([⭐☆]{3,6}))?",
        value_text,
    )
    if inline:
        roi_figure = inline.group(1).strip().rstrip("|").strip()
        if inline.group(2):
            difficulty = inline.group(2).strip()

    # Format B: "年化：**XX万元**"
    if not roi_figure:
        m = re.search(r"(?:年化|增收)[：:]\s*\*?\*?([^\n*]{3,30})", value_text)
        if m:
            roi_figure = m.group(1).strip()

    # Format C: bullet "- 避免损失：xxx，节省 30 万元"
    if not roi_figure:
        m = re.search(r"-\s[^\n]{0,40}(?:节省|节约|增收|创造)[^\n]{0,20}(\d[\d,\.\-]*\s*万元)", value_text)
        if m:
            roi_figure = m.group(1).strip()

    # Format D: bare "¥XX万" anywhere
    if not roi_figure:
        m = re.search(r"(\d[\d,\.\-]+\s*万(?:元|\/月|\/年)?)", value_text)
        if m:
            roi_figure = m.group(1).strip()

    # Format E: table row "| ROI预估 | xxx |" or "| 核心收益 | xxx |"
    if not roi_figure:
        m = re.search(r"\|\s*(?:ROI预估|年化收益|核心收益|节省成本)[^\|]*\|\s*([^\|\n]{3,60})\|", value_text)
        if m:
            roi_figure = re.sub(r"\*\*(.+?)\*\*", r"\1", m.group(1)).strip()[:40]

    # Difficulty: table "| 实现难度 | ⭐⭐⭐ |"
    if not difficulty:
        m = re.search(r"(?:实现)?难度[^|]*\|\s*([⭐☆]{3,6})", value_text)
        if m:
            difficulty = m.group(1).strip()
    # Difficulty: bold "**实施难度**：⭐⭐⭐☆☆"
    if not difficulty:
        m = re.search(r"\*\*(?:实施|实现)?难度\*\*[：:]\s*([⭐☆]{3,6})", value_text)
        if m:
            difficulty = m.group(1).strip()
    # Difficulty: unbolded "实施难度：⭐⭐☆☆☆（1/5星）"
    if not difficulty:
        m = re.search(r"(?:实施|实现)?难度[：:]\s*([⭐☆]{2,6})", value_text)
        if m:
            difficulty = m.group(1).strip()
    # Difficulty: "评分：⭐☆☆☆☆" pattern
    if not difficulty:
        m = re.search(r"评分[：:]\s*([⭐☆]{3,6})", value_text)
        if m:
            difficulty = m.group(1).strip()

    # Priority — four formats:
    # A: "优先级：⭐⭐⭐⭐☆"
    # B: "**评分：⭐⭐⭐⭐⭐（5/5星）**" or "**评分:⭐⭐⭐⭐☆(4/5 星)**"
    # C: "⭐⭐⭐⭐⭐ (5/5)" bare stars with fraction
    # D: table "** | ⭐⭐⭐☆☆ |" (bold in table cell)
    if not priority:
        m = re.search(r"(?:商业)?优先级[：:*|\s]*([⭐☆]{3,6})", value_text)
        if m:
            priority = m.group(1).strip()
    if not priority:
        m = re.search(r"\*\*评分[：:]\s*([⭐☆]{3,6})", value_text)
        if m:
            priority = m.group(1).strip()
    if not priority:
        m = re.search(r"([⭐☆]{3,6})\s*\([1-5]/5", value_text)
        if m:
            priority = m.group(1).strip()
    if not priority:
        m = re.search(r"\*\*\s*\|\s*([⭐☆]{3,6})\s*\|", value_text)
        if m:
            priority = m.group(1).strip()

    def _norm_stars(raw: str) -> str:
        if not raw:
            return ""
        stars = raw.count("⭐")
        if stars > 0:
            labels = {1: "L1 入门", 2: "L2 基础", 3: "L3 进阶", 4: "L4 高阶", 5: "L5 专家"}
            return labels.get(min(max(stars, 1), 5), f"L{stars}")
        return re.sub(r"[\U0001F300-\U0001FAFF☀-➿⭐☆]", "", raw).strip()

    return re.sub(r"[\U0001F300-\U0001FAFF☀-➿⭐☆]", "", roi_figure).strip(), _norm_stars(difficulty), _norm_stars(priority)


def extract_roi_from_scenario(scenario_text: str) -> str:
    """Pull ROI figure from the scenario/case section when value section has none."""
    def _clean(s: str) -> str:
        return re.sub(r"[\U0001F300-\U0001FAFF☀-➿⭐☆]", "", s).strip()
    # Pattern 1: 年化/增收/节省：¥XX 万元
    m = re.search(r"(?:年化|增收|节省|节约)[：:]\s*\*?\*?([^\n*]{3,40})", scenario_text)
    if m:
        return _clean(m.group(1))
    # Pattern 2: bare XX万元 following a benefit phrase
    m = re.search(
        r"(?:减少|节省|节约|增加|提升)[^\n，。]{0,20}(\d[\d,\.\-]*\s*万元)",
        scenario_text,
    )
    if m:
        return _clean(m.group(1))
    # Pattern 3: ¥XX万 or XX万元 anywhere prominent
    m = re.search(r"\*\*([¥￥]?\d[\d,\.\-]*\s*万元)\*\*", scenario_text)
    if m:
        return _clean(m.group(1))
    # Pattern 4: +XX% 提升 as last-resort summary
    m = re.search(r"(\+\d[\d\.]*%[^，。\n]{0,20}(?:提升|增长|增加))", scenario_text)
    if m:
        return _clean(m.group(1))
    return ""


_FENCE_RE = re.compile(r"^(`{3,})(.*)$")


def _extract_first_code_block(code_section: str) -> str:
    r"""按 CommonMark 取第一个代码块：闭栏必须裸写、且反引号数 >= 开栏。

    旧写法是正则 `\`\`\`(python|bash|sql)?\n(.*?)\`\`\``，两个毛病：
      1. 不认 ```` （4 个反引号）外层围栏——卡片里要演示「生成带 ``` 的 Markdown」时
         只能用 4 反引号包外层，旧正则会把**内层示例**当成 ③ 抓上页面；
      2. 不认更长闭栏，遇到嵌套就把内容截断。
    不在这里截断行数：渲染层要同时知道「显示多少行」和「总共多少行」，
    否则徽章只能拿显示行数冒充总行数（60 行截断的失真就是这么来的）。
    """
    lines = code_section.splitlines()
    open_idx = None
    open_run = 0
    for i, ln in enumerate(lines):
        m = _FENCE_RE.match(ln)
        if not m:
            continue
        run, info = len(m.group(1)), m.group(2).strip()
        if open_idx is None:
            if info.lower() in ("python", "bash", "sql", "py", ""):
                open_idx, open_run = i, run
            continue
        if info == "" and run >= open_run:
            return "\n".join(lines[open_idx + 1:i])
    if open_idx is not None:
        # 没有闭栏：照旧返回到结尾，但这种卡本身就是缺陷（页面会把后文当代码）
        return "\n".join(lines[open_idx + 1:])
    return ""


# 公开别名：`card_structure.py`（门禁）要拿「站点真正渲染的那一块」做判定，
# 必须与本模块共用同一个实现，不能再写第二套抽取规则。
extract_first_code_block = _extract_first_code_block


def is_arxiv_id(value: str) -> bool:
    """新式 arXiv 编号是 `YYMM.NNNNN`（2007-04 起），月份非法的就不是编号。

    卡片正文里混着伪造占位号：`Skill-Sequential-AB-Testing` 的 `source: arxiv:1969.0001`
    指的是 Wald 1945 / O'Brien & Fleming 1979，比 arXiv 早二十多年，编号是编的
    （全库 1,366 个号里只有这 1 个形态不成立）。渲染成 arxiv.org 链接会指向不存在的页面，
    比不给链接更糟，所以闸门放在抽取处，让解析与渲染共用同一条规则。
    """
    yymm, _, seq = value.partition(".")
    if len(yymm) != 4 or not yymm.isdigit():
        return False
    if not 4 <= len(seq) <= 5 or not seq.isdigit():
        return False
    return 1 <= int(yymm[2:]) <= 12


def extract_papers(text: str) -> list[str]:
    ids = sorted({i for i in re.findall(r"\b\d{4}\.\d{4,5}\b", text) if is_arxiv_id(i)})
    return ids[:12]


def classify(text: str, rules: dict[str, list[str]]) -> list[str]:
    lower = text.lower()
    labels = []
    for label, needles in rules.items():
        if any(needle.lower() in lower for needle in needles):
            labels.append(label)
    return labels


def build_graph(vault: Path) -> SkillsGraph:
    graph = SkillsGraph(str(vault))
    graph.build_graph()
    return graph


def build_skills(
    root: Path,
    vault: Path,
    graph: SkillsGraph,
    *,
    load_domain_registry_fn: Any = None,
    iter_skill_files_fn: Any = None,
    detect_code_fn: Any = None,
) -> list[PlaybookSkill]:
    registry = (load_domain_registry_fn or load_domain_registry)(root)
    domain_by_dir = {entry.vault_dir: entry.key for entry in registry.entries}
    skills: list[PlaybookSkill] = []

    node_by_id = graph.nodes
    for file_path in (iter_skill_files_fn or iter_skill_files)(root):
        if not file_path.name.startswith("Skill-"):
            continue
        rel_path = file_path.relative_to(root).as_posix()
        skill_id = file_path.stem
        text = read_text(file_path)
        fm, body = parse_frontmatter(text)
        sections = section_map(body)
        domain_dir = file_path.parent.name
        domain_key = domain_by_dir.get(domain_dir, slugify(domain_dir))
        node = node_by_id.get(skill_id)
        relations = {
            "prerequisite": sorted(node.prerequisites) if node else [],
            "extends": sorted(node.extensions) if node else [],
            "combinable": sorted(node.combinable) if node else [],
            "contrast": sorted(node.contrast) if node else [],
        }
        full_text_for_classify = "\n".join([skill_id, domain_dir, text[:5000]])
        _detect = detect_code_fn or detect_code_path
        code_path = _detect(root, skill_id, domain_key)
        code_path_str = None
        if code_path:
            normalized_code_path = code_path if code_path.is_absolute() else root / code_path
            try:
                code_path_str = normalized_code_path.relative_to(root).as_posix()
            except ValueError:
                code_path_str = code_path.as_posix()

        algo_text = sections.get("algorithm", "")
        scenario_text = sections.get("scenario", "")
        value_text = sections.get("value", "")

        roi_figure, difficulty, priority = extract_roi(value_text)
        if not roi_figure:
            roi_figure = extract_roi_from_scenario(scenario_text)
        inputs, outputs = extract_labeled_io(body)

        skill = PlaybookSkill(
            skill_id=skill_id,
            title=extract_title(fm, body, skill_id),
            domain_key=domain_key,
            domain_dir=domain_dir,
            path=rel_path,
            algorithm_summary=first_nonempty_line(algo_text, first_nonempty_line(body, skill_id)),
            algorithm_body=algo_text,
            problem_solved=_clean_problem_solved(
                first_bold_sentence(algo_text, first_nonempty_line(scenario_text, "")),
                skill_id,
            ),
            business_scenarios=extract_list_snippets(scenario_text, 8),
            scenario_paragraphs=extract_scenario_paragraphs(scenario_text, 3),
            inputs=inputs,
            outputs=outputs,
            roi=extract_list_snippets(value_text, 6),
            roi_figure=roi_figure,
            difficulty=difficulty,
            priority=priority,
            papers=extract_papers(text),
            code_path=code_path_str,
            code_blocks=len(re.findall(r"```(?:python)?", text)) // 2,
            code_preview=_extract_first_code_block(sections.get("code", "")),
            relations=relations,
            tags=classify(full_text_for_classify, ALGO_TAG_RULES),
            topics=classify(full_text_for_classify, TOPIC_RULES),
            workflows=classify(full_text_for_classify, WORKFLOW_RULES),
        )
        if skill_id in SKILL_PS_OVERRIDE:
            skill.problem_solved = _clean_problem_solved(SKILL_PS_OVERRIDE[skill_id], skill_id)
        if skill.problem_solved and skill.algorithm_summary and \
                skill.problem_solved[:60] == skill.algorithm_summary[:60]:
            import sys
            print(f"WARN dup_ps: {skill_id} — problem_solved==algorithm_summary", file=sys.stderr)
        biz = SKILL_BIZ_CONTEXT_OVERRIDE.get(skill_id) or DOMAIN_BUSINESS_CONTEXT.get(domain_dir, {})
        skill.biz_role     = biz.get("role", "")
        skill.biz_role2    = biz.get("role2", "")
        skill.biz_trigger  = biz.get("trigger", "")
        skill.biz_outcome  = biz.get("outcome", "")
        skill.biz_pain     = biz.get("pain", "")
        skill.biz_platform = biz.get("platform", "")
        if not skill.tags:
            skill.tags = [domain_key]
        if not skill.topics:
            skill.topics = ["其他"]
        skills.append(skill)
    return sorted(skills, key=lambda item: (item.domain_dir, item.skill_id))
