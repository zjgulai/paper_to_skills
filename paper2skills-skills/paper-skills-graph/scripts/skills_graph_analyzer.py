#!/usr/bin/env python3
"""
Skills Graph Analyzer
基于已有 Skill 卡片构建知识图谱，分析知识缺口并推荐新选题。

Usage:
    python skills_graph_analyzer.py --analyze          # 完整图谱分析
    python skills_graph_analyzer.py --skill Skill-Name # 分析特定技能
    python skills_graph_analyzer.py --gaps             # 仅显示知识缺口
    python skills_graph_analyzer.py --visualize        # 生成可视化图谱
"""

import os
import re
import json
import argparse
import sys
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Set, Tuple, Optional
from dataclasses import dataclass, field


BASE_DIR = Path(os.environ.get("PAPER2SKILLS_ROOT") or Path(__file__).resolve().parents[3])
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from paper2skills_common.domains import load_domain_registry


PRIORITY_SORT = {"P0": 0, "P1": 1, "P2": 2}

BRIDGE_FOCUS_PAIRS = {
    tuple(sorted(pair))
    for pair in [
        ("causal_inference", "recommendation"),
        ("knowledge_graph", "data_agent_llm"),
        ("llm_agent_engineering", "marketing"),
        ("time_series", "supply_chain"),
        ("causal_inference", "advertising"),
        ("mas", "llm_agent_engineering"),
        ("advertising", "compliance"),
        ("data_agent_llm", "compliance"),
        ("mas", "compliance"),
        ("growth_model", "compliance"),
    ]
}


@dataclass
class SkillNode:
    """技能图谱节点"""
    id: str
    domain: str
    difficulty: int = 0  # 1-5
    business_value: int = 0  # 1-5
    prerequisites: List[str] = field(default_factory=list)
    extensions: List[str] = field(default_factory=list)
    combinable: List[str] = field(default_factory=list)
    contrast: List[str] = field(default_factory=list)


@dataclass
class SkillEdge:
    """技能图谱边"""
    source: str
    target: str
    edge_type: str  # 'prerequisite', 'extension', 'combinable', 'contrast'
    weight: float = 1.0
    domain_relevance: float = 1.0  # 跨域关联度：跨 domain 的边若命中核心博弈或非共识映射，权重上升
    biz_confidence: float = 1.0    # 商业置信度：来源于业务落地数据的反向赋权（例如被高频 Solution 引用或在实盘有极高 ROI）
    declared_by: str = ""          # 原始声明该关联的 Skill；合成反向边沿用声明方


class SkillFileDecodeError(UnicodeError):
    """Raised when a Skill source cannot be decoded as strict UTF-8."""

    def __init__(self, file_path: Path, error: UnicodeDecodeError):
        self.file_path = file_path.resolve()
        self.byte_offset = error.start
        self.reason = error.reason
        super().__init__(
            f"Skill file is not valid UTF-8: {self.file_path} "
            f"(byte {self.byte_offset}: {self.reason})"
        )


class DuplicateSkillIdError(ValueError):
    """Raised when canonical domain roots declare the same Skill ID."""

    def __init__(self, duplicate_sources: Dict[str, List[str]]):
        details = "; ".join(
            f"{skill_id}: {', '.join(paths)}"
            for skill_id, paths in sorted(duplicate_sources.items())
        )
        super().__init__(f"duplicate canonical Skill IDs: {details}")


class SkillsGraph:
    """技能图谱类"""

    def __init__(self, vault_path: str):
        self.vault_path = Path(vault_path)
        self.nodes: Dict[str, SkillNode] = {}
        self.edges: List[SkillEdge] = []
        self.source_diagnostics: Dict[str, object] = {}
        self.aliases: Dict[str, str] = self._load_aliases()
        self.suppressed_gaps: Set[str] = self._load_suppressed_gaps()
        self.suppressed_gap_count: int = 0
        root = self.vault_path.parent
        registry = load_domain_registry(root)
        self.domain_mapping = {
            entry.vault_dir: entry.key
            for entry in registry.entries
            if (self.vault_path / entry.vault_dir).exists()
        }

    def parse_skill_file(self, file_path: Path) -> Optional[SkillNode]:
        """解析单个 Skill 文件"""
        try:
            content = file_path.read_text(encoding='utf-8')
        except UnicodeDecodeError as error:
            raise SkillFileDecodeError(file_path, error) from error

        # 提取 skill 名称
        skill_name = file_path.stem

        # 提取领域
        domain = 'unknown'
        for cn_name, en_name in self.domain_mapping.items():
            if cn_name in str(file_path):
                domain = en_name
                break

        # 提取难度和业务价值（从星级评分）
        difficulty = self._extract_star_rating(content, '(?:实施难度|难度)')
        business_value = self._extract_star_rating(content, '(?:业务价值|商业价值|优先级)')

        # 提取技能关系
        prerequisites = self._extract_section_items(content, '前置技能')
        extensions = self._extract_section_items(content, '延伸技能')
        combinable = self._extract_section_items(content, '可组合技能')
        contrast = self._extract_section_items(content, '对照技能')

        return SkillNode(
            id=skill_name,
            domain=domain,
            difficulty=difficulty,
            business_value=business_value,
            prerequisites=prerequisites,
            extensions=extensions,
            combinable=combinable,
            contrast=contrast,
        )

    def _extract_star_rating(self, content: str, pattern: str) -> int:
        """提取星级评分 (⭐)，兼容多种格式"""
        # 支持: 实施难度 / 难度 / 业务价值 / 商业价值 / 优先级
        # 格式: - **难度**：⭐⭐⭐ | 难度：⭐⭐⭐ | | 实施难度 | ⭐⭐⭐ |
        matches = re.findall(rf'{pattern}[^⭐\n]*([⭐]{{1,5}})', content, re.DOTALL)
        if matches:
            return matches[0].count('⭐')
        return 0

    @staticmethod
    def _relation_category_from_label(label: str) -> Optional[str]:
        """Map an explicit Markdown relation label to one canonical bucket."""

        normalized = re.sub(r'[`*_#]', '', label).strip().casefold()
        normalized = re.sub(r'\s+', ' ', normalized)
        if re.match(r'^(?:前置|prerequisites?)', normalized) or re.search(
            r'上游|依赖|输入|锚源', normalized
        ):
            return 'prerequisite'
        if re.match(r'^(?:延伸|扩展|拓展|extensions?|extends?)', normalized) or re.search(
            r'下游|后续|输出', normalized
        ):
            return 'extension'
        if re.match(r'^(?:可?组合|combinable)', normalized) or re.search(
            r'联动|互补|协同|同链|同族|配套|联用|闭环|治理', normalized
        ):
            return 'combinable'
        # 对照/替代描述的是「同一问题的另一种解法」，既不是前置也不是延伸。
        # 之前把它们当成非规范标签直接丢弃（替代）或落到上一个桶（对照），
        # 导致这类关系在图上消失或被误标成延伸。
        if re.match(r'^(?:对照|替代|对比|contrast|alternatives?)', normalized):
            return 'contrast'
        return None

    @staticmethod
    def _is_noncanonical_relation_label(label: str) -> bool:
        normalized = re.sub(r'[`*_#]', '', label).strip().casefold()
        return bool(re.match(r'^(?:相关|参考)', normalized))

    def _partition_relation_section(self, section_content: str) -> Dict[str, List[str]]:
        """Partition one relation section without leaking later categories.

        Skill cards use headings, bold/plain list labels and tables.  Parsing is
        deliberately line-oriented: a category changes only on an explicit
        marker, and unrelated/fenced content is never used as a relation source.
        """

        buckets: Dict[str, List[str]] = {
            'prerequisite': [],
            'extension': [],
            'combinable': [],
            'contrast': [],
        }
        active: Optional[str] = None
        in_fence = False
        marker_pattern = re.compile(
            r'^\s*(?:[-*+]\s+)?(?P<label>[^：:]{1,120})[：:]\s*(?P<body>.*)$'
        )

        for raw_line in section_content.splitlines():
            stripped = raw_line.strip()
            if stripped.startswith('```') or stripped.startswith('~~~'):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            if not stripped:
                continue
            if re.fullmatch(r'-{3,}|\*{3,}|_{3,}', stripped):
                active = None
                continue

            heading_match = re.match(r'^#{3,6}\s*(.+?)\s*$', stripped)
            if heading_match:
                label = heading_match.group(1)
                active = self._relation_category_from_label(label)
                continue

            # 只把「短、且不含冒号/链接」的整行粗体当作分类标签。否则
            # `- **对照技能**：[[X]]——正文里有**粗体**。` 这种行会整行匹配，
            # 标签被读成一大段正文，链接随之丢失。
            standalone_bold_match = re.fullmatch(
                r'(?:[-*+]\s+)?\*\*([^*：:\[]{1,60})\*\*',
                stripped,
            )
            if standalone_bold_match:
                label = standalone_bold_match.group(1)
                category = self._relation_category_from_label(label)
                if category:
                    active = category
                    continue
                if self._is_noncanonical_relation_label(label):
                    active = None
                    continue

            if stripped.startswith('|') and stripped.endswith('|'):
                cells = [cell.strip() for cell in stripped.strip('|').split('|')]
                category = self._relation_category_from_label(cells[0]) if cells else None
                if category:
                    buckets[category].append(' | '.join(cells[1:]))
                active = None
                continue

            marker_match = marker_pattern.match(raw_line)
            if marker_match:
                label = marker_match.group('label').strip()
                category = self._relation_category_from_label(label)
                if category:
                    active = category
                    body = marker_match.group('body').strip()
                    if body:
                        buckets[category].append(body)
                    continue
                if self._is_noncanonical_relation_label(label):
                    active = None
                    continue

            if active:
                buckets[active].append(raw_line)
            elif re.search(r'\bSkill-[A-Za-z0-9]', raw_line):
                # 作者已经把 Skill 链接放进 ④，但没有写规范分类标签时，按最弱的
                # combinable 收录；显式「相关/参考」仍在上面的分支中排除。
                buckets['combinable'].append(raw_line)

        return buckets

    def _extract_subsection_content(self, section_content: str, section_name: str) -> Optional[str]:
        category = self._relation_category_from_label(section_name)
        if not category:
            return None
        lines = self._partition_relation_section(section_content)[category]
        return '\n'.join(lines) if lines else None

    def _extract_section_items(self, content: str, section_name: str) -> List[str]:
        """提取特定部分的列表项，兼容 ### 和 **bold** 两种格式"""
        # 找到技能关联部分 - 匹配直到下一个 ## 开头的标题或文件结束
        section_pattern = r'## (?:(?:[④4]\.?\s*技能关联)|(?:⑥\s*Skill Relations)|(?:Skill\s+Relations)).*?(?=\n## |\Z)'
        section_match = re.search(section_pattern, content, re.DOTALL)

        if not section_match:
            return []

        section_content = section_match.group(0)

        # 提取子部分内容（支持两种格式）
        subsection_content = self._extract_subsection_content(section_content, section_name)

        if not subsection_content:
            return []

        items = []

        # Obsidian WikiLink: [[Skill-xxx]] 或 [[Skill-xxx|展示名]]
        pattern_wikilink = r'\[\[([^\]|\r\n]+?)(?:\|[^\]\r\n]*)?\]\]'
        for match in re.finditer(pattern_wikilink, subsection_content):
            candidate = match.group(1).strip()
            if candidate.startswith('Skill-') and len(candidate) < 100 and candidate not in items:
                items.append(candidate)

        # 标准 Markdown 链接: [display](href.md)，兼容列表和表格单元格。
        pattern_link = r'\[([^\]\r\n]+?)\]\(([^)\r\n]*?)\)'
        for match in re.finditer(pattern_link, subsection_content):
            display = match.group(1).strip()
            href = match.group(2).strip()
            candidate = ""
            if href:
                fname = href.rsplit('/', 1)[-1]
                if fname.startswith('Skill-') and fname.endswith('.md'):
                    candidate = fname[:-3]
            if not candidate and display.startswith('Skill-'):
                candidate = display
            if candidate.startswith('Skill-') and len(candidate) < 100 and candidate not in items:
                items.append(candidate)

        # 章节标题噪声词过滤（避免把 '前置技能' '延伸技能' '可组合' 等当作 skill 引用）
        _SECTION_HEADER_NOISE = frozenset([
            '前置技能', '延伸技能', '可组合技能', '可组合', '技能关联',
            'prerequisites', 'extensions', 'combinable',
            '前置（prerequisite）', '前置 (prerequisite)',
            '延伸（extends）', '延伸 (extends)',
            '可组合（combinable）', '可组合 (combinable)',
            '对照技能', '替代技能', '对比技能', '对照／替代技能', '替代／对照技能',
        ])

        pattern1 = r'[-*]\s*\*\*([^*]+?)\*\*\s*[:：]'
        for match in re.finditer(pattern1, subsection_content):
            item = match.group(1).strip()
            if item and item.startswith('Skill-') and len(item) < 100 and item not in items:
                items.append(item)

        pattern2 = r'[-*]\s*\*\*([^*]+?)\*\*\s*$'
        for match in re.finditer(pattern2, subsection_content, re.MULTILINE):
            item = match.group(1).strip()
            if item and item.startswith('Skill-') and len(item) < 100 and item not in items:
                items.append(item)

        pattern3 = r'[-*]\s*([^\n*\[]+?)\s*[:：]\s*'
        for match in re.finditer(pattern3, subsection_content):
            item = match.group(1).strip()
            if item and item.startswith('Skill-') and len(item) < 100 and item not in items:
                items.append(item)

        return items

    def build_graph(self):
        """构建完整图谱"""
        # 与 Playbook 生成器保持同一 canonical 入口：仅领域根目录下的
        # Skill 卡片参与运行时图谱，嵌套知识库副本只进入审计记录。
        skill_files: List[Path] = []
        ignored_nested: List[Path] = []
        for domain_dir in sorted(self.domain_mapping):
            domain_path = self.vault_path / domain_dir
            if not domain_path.is_dir():
                continue
            skill_files.extend(sorted(domain_path.glob('Skill-*.md')))
            ignored_nested.extend(
                sorted(
                    path
                    for path in domain_path.rglob('Skill-*.md')
                    if path.parent != domain_path
                )
            )

        sources_by_id: Dict[str, List[str]] = defaultdict(list)
        for path in skill_files:
            sources_by_id[path.stem].append(
                path.relative_to(self.vault_path).as_posix()
            )
        duplicate_sources = {
            skill_id: paths
            for skill_id, paths in sources_by_id.items()
            if len(paths) > 1
        }
        if duplicate_sources:
            raise DuplicateSkillIdError(duplicate_sources)

        self.nodes.clear()
        self.edges.clear()
        self.source_diagnostics = {
            'canonical_skill_files': len(skill_files),
            'ignored_nested_skill_files': len(ignored_nested),
            'ignored_nested_paths': [
                path.relative_to(self.vault_path).as_posix()
                for path in ignored_nested
            ],
        }

        print(f"发现 {len(skill_files)} 个 Skill 文件")

        # 解析所有节点
        for file_path in skill_files:
            node = self.parse_skill_file(file_path)
            if node:
                self.nodes[node.id] = node

        print(f"成功解析 {len(self.nodes)} 个技能节点")

        # 构建边
        self._build_edges()

    def _build_edges(self):
        """根据节点关系构建边"""
        for node in self.nodes.values():
            # 前置技能边 (技能 -> 前置技能)
            for prereq in node.prerequisites:
                self.edges.append(SkillEdge(
                    source=node.id,
                    target=prereq,
                    edge_type='prerequisite',
                    weight=1.0,
                    declared_by=node.id,
                ))

            # 延伸技能边 (技能 -> 延伸技能)
            for ext in node.extensions:
                self.edges.append(SkillEdge(
                    source=node.id,
                    target=ext,
                    edge_type='extension',
                    weight=0.8,
                    declared_by=node.id,
                ))

            # 对照/替代技能边 (技能 -> 对照技能)：同一问题的另一种解法
            for other in node.contrast:
                self.edges.append(SkillEdge(
                    source=node.id,
                    target=other,
                    edge_type='contrast',
                    weight=0.6,
                    declared_by=node.id,
                ))

            # 可组合技能边 (双向)
            for combo in node.combinable:
                self.edges.append(SkillEdge(
                    source=node.id,
                    target=combo,
                    edge_type='combinable',
                    weight=0.6,
                    declared_by=node.id,
                ))
                self.edges.append(SkillEdge(
                    source=combo,
                    target=node.id,
                    edge_type='combinable',
                    weight=0.6,
                    declared_by=node.id,
                ))

    def analyze_centrality(self) -> Dict:
        """分析节点中心性"""
        # 计算入度 (被依赖次数)
        in_degree = defaultdict(int)
        for edge in self.edges:
            in_degree[edge.target] += 1

        # 计算出度 (延伸数量)
        out_degree = defaultdict(int)
        for edge in self.edges:
            if edge.edge_type in ['extension', 'prerequisite']:
                out_degree[edge.source] += 1

        # 找出核心技能 (高入度)
        core_skills = sorted(
            [(node_id, count) for node_id, count in in_degree.items()],
            key=lambda x: x[1],
            reverse=True
        )[:10]

        # 找出潜力技能 (高出度且高价值)
        potential_skills = []
        for node_id, node in self.nodes.items():
            if node.business_value >= 4 and out_degree[node_id] == 0:
                potential_skills.append((node_id, node.business_value))

        potential_skills.sort(key=lambda x: x[1], reverse=True)

        return {
            'core_skills': core_skills,
            'potential_skills': potential_skills,
            'in_degree': dict(in_degree),
            'out_degree': dict(out_degree)
        }

    def _is_likely_skill_reference(self, text: str) -> bool:
        """判断文本是否像是一个 skill 引用（而非描述性文字）"""
        # 如果包含 Skill- 前缀，肯定是 skill 引用
        if 'Skill-' in text:
            return True

        # 过滤掉组合建议（包含 + 号）
        if ' + ' in text or '+' in text:
            return False

        # 如果文本很长或包含明显描述性词汇，可能不是 skill 引用
        descriptive_words = ['基础', '熟练', '理解', '掌握', '了解', '熟悉', 'python', 'pandas', 'sql']
        text_lower = text.lower()
        for word in descriptive_words:
            if word in text_lower:
                return False

        # 较短的、包含专业术语的文本更可能是 skill 引用
        technical_terms = ['Model', 'Forest', 'Estimation', 'Prediction', 'Forecasting',
                          'Uplift', 'Causal', 'Bandit', 'Matrix', 'Churn', 'LTV',
                          'Recommendation', 'Inventory', 'Optimization']
        for term in technical_terms:
            if term in text or term.lower() in text_lower:
                return True

        # 默认：不确定时视为非 skill 引用
        return False

    def _normalize_skill_name(self, text: str) -> str:
        """规范化 skill 名称用于匹配"""
        text = re.sub(r'^Skill-', '', text, flags=re.IGNORECASE)
        text = text.lower()
        text = text.replace('-', ' ')
        text = ' '.join(text.split())
        return text

    def _load_suppressed_gaps(self) -> Set[str]:
        """被判定为「不是真实缺口」的依赖名（概念、教科书知识、源卡过度声明）。

        与 aliases 分开：alias 表示「这是同一张卡」，suppressed 表示「这条依赖不该
        被当成待建卡」。两者混在一起会让缺口统计失真。
        """
        alias_file = self.vault_path / "07-资源库" / "skill-aliases.json"
        if not alias_file.exists():
            return set()
        try:
            with open(alias_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return set()
        suppressed = data.get("suppressed_gaps", {}) if isinstance(data, dict) else {}
        return set(suppressed) if isinstance(suppressed, dict) else set()

    def _load_aliases(self) -> Dict[str, str]:
        alias_file = self.vault_path / "07-资源库" / "skill-aliases.json"
        if not alias_file.exists():
            return {}
        try:
            with open(alias_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data.get("aliases", {}) if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _resolve_alias(self, name: str) -> str:
        if not self.aliases:
            return name
        if name in self.aliases:
            target = self.aliases[name]
            if target in ("__MIGRATED_TO_AI_NLP_VOC__", "__GENUINE_GAP__"):
                return target
            return target
        norm_in = self._normalize_skill_name(name)
        for alias_key, alias_target in self.aliases.items():
            if self._normalize_skill_name(alias_key) == norm_in:
                if alias_target in ("__MIGRATED_TO_AI_NLP_VOC__", "__GENUINE_GAP__"):
                    return alias_target
                return alias_target
        return name

    def _skill_exists(self, skill_name: str, all_skill_ids: Set[str]) -> bool:
        """检查 skill 是否存在（支持别名映射 + 模糊匹配）"""
        resolved = self._resolve_alias(skill_name)
        if resolved == "__MIGRATED_TO_AI_NLP_VOC__":
            return True
        if resolved == "__GENUINE_GAP__":
            return False

        normalized_input = self._normalize_skill_name(resolved)

        for skill_id in all_skill_ids:
            normalized_id = self._normalize_skill_name(skill_id)
            if normalized_input == normalized_id:
                return True
            if normalized_input in normalized_id or normalized_id in normalized_input:
                return True

        return False

    def _gap_score(self, gap: Dict) -> int:
        priority_score = {"P0": 100, "P1": 72, "P2": 44}.get(gap.get("priority"), 20)
        if gap["type"] in {"missing_prerequisite", "isolated_skill"}:
            return priority_score + 20
        if gap["type"] == "missing_bridge":
            return priority_score + (10 if gap.get("focus_pair") else 0)
        if gap["type"] == "thin_domain":
            return priority_score + 6
        if gap["type"] == "domain_review":
            return priority_score + 2
        if gap["type"] == "missing_extension":
            node = self.nodes.get(gap.get("skill", ""))
            return priority_score + ((node.business_value if node else 0) * 4)
        return priority_score

    def _finalize_gaps(self, gaps: List[Dict]) -> List[Dict]:
        finalized = []
        sorted_gaps = sorted(
            gaps,
            key=lambda gap: (PRIORITY_SORT.get(gap.get("priority"), 9), -self._gap_score(gap), gap.get("description", "")),
        )
        counters = defaultdict(int)
        for gap in sorted_gaps:
            priority = gap.get("priority", "P2")
            counters[priority] += 1
            gap["score"] = self._gap_score(gap)
            gap["topic_id"] = f"GAP-{priority}-{counters[priority]:03d}-{gap['type']}"
            finalized.append(gap)
        return finalized

    def _missing_bridge_gaps(self, bridge_limit: int = 30) -> List[Dict]:
        domain_counts = defaultdict(int)
        for node in self.nodes.values():
            domain_counts[node.domain] += 1

        domain_connections = self._analyze_domain_connections()
        bridge_gaps = []
        for domain_a, domain_b in self._get_domain_pairs():
            pair_key = tuple(sorted([domain_a, domain_b]))
            if domain_connections.get(pair_key, []):
                continue
            focus_pair = pair_key in BRIDGE_FOCUS_PAIRS
            priority = "P1" if focus_pair else "P2"
            bridge_gaps.append({
                "type": "missing_bridge",
                "domain_a": domain_a,
                "domain_b": domain_b,
                "priority": priority,
                "focus_pair": focus_pair,
                "domain_a_nodes": domain_counts[domain_a],
                "domain_b_nodes": domain_counts[domain_b],
                "description": f"{domain_a} 与 {domain_b} 之间缺少桥梁连接",
            })

        bridge_gaps.sort(
            key=lambda gap: (
                PRIORITY_SORT[gap["priority"]],
                -int(gap["focus_pair"]),
                -(gap["domain_a_nodes"] + gap["domain_b_nodes"]),
                gap["domain_a"],
                gap["domain_b"],
            )
        )
        return bridge_gaps[:bridge_limit]

    def find_knowledge_gaps(self, bridge_limit: int = 30) -> List[Dict]:
        """发现知识缺口"""
        gaps = []

        # 1. 前置缺口：只有 prerequisite 边指向不存在的节点才算缺口。
        # extension / combinable 边指向不存在的卡片是「承诺了但没写」的链路问题，
        # 不是缺方法；把它们算成 P0 前置缺口会把 158 条噪声混进需求池。
        all_skill_ids = set(self.nodes.keys())
        suppressed = self.suppressed_gaps
        suppressed_hits = 0
        for edge in self.edges:
            if self._skill_exists(edge.target, all_skill_ids):
                continue
            if edge.target in suppressed:
                suppressed_hits += 1
                continue
            if not self._is_likely_skill_reference(edge.target):
                continue
            if edge.edge_type == 'prerequisite':
                gaps.append({
                    'type': 'missing_prerequisite',
                    'source_skill': edge.source,
                    'missing_skill': edge.target,
                    'priority': 'P0',
                    'description': f"{edge.source} 依赖的 {edge.target} 尚未建立"
                })
            else:
                # 延伸/可组合引用指向不存在的卡片：是真实的方法储备线索，但不是
                # 「缺了就跑不起来」的前置。降为 P2 单独跟踪，避免混进 P0 需求池。
                gaps.append({
                    'type': 'missing_relation_target',
                    'source_skill': edge.source,
                    'missing_skill': edge.target,
                    'relation': edge.edge_type,
                    'priority': 'P2',
                    'description': f"{edge.source} 的{edge.edge_type}引用 {edge.target} 尚未建立"
                })
        self.suppressed_gap_count = suppressed_hits

        # 2. 延伸缺口：高价值技能无延伸
        centrality = self.analyze_centrality()
        out_degree = centrality['out_degree']

        for node_id, node in self.nodes.items():
            if node.business_value >= 4 and out_degree.get(node_id, 0) == 0:
                gaps.append({
                    'type': 'missing_extension',
                    'skill': node_id,
                    'domain': node.domain,
                    'priority': 'P2',
                    'business_value': node.business_value,
                    'description': f"高价值技能 {node_id} 缺少延伸方向"
                })

        # 3. 孤岛技能：无任何关联
        connected_skills = set()
        for edge in self.edges:
            connected_skills.add(edge.source)
            connected_skills.add(edge.target)

        for node_id in self.nodes:
            if node_id not in connected_skills:
                gaps.append({
                    'type': 'isolated_skill',
                    'skill': node_id,
                    'domain': self.nodes[node_id].domain,
                    'priority': 'P0',
                    'description': f"{node_id} 是孤立技能，无关联"
                })

        # 4. 薄弱领域：新增领域即使已有连接，也应进入候选队列做覆盖补强
        domain_counts = defaultdict(int)
        for node in self.nodes.values():
            domain_counts[node.domain] += 1
        for domain in self.domain_mapping.values():
            if 0 < domain_counts[domain] <= 2:
                gaps.append({
                    'type': 'thin_domain',
                    'domain': domain,
                    'priority': 'P2',
                    'skill_count': domain_counts[domain],
                    'description': f"{domain} 当前只有 {domain_counts[domain]} 个 Skill，建议补强基础覆盖"
                })

        # 5. 新增治理领域健康检查：即使当前无断链，也要确保进入增量选题链路
        if "compliance" in self.domain_mapping.values() and not any(
            gap.get("domain") == "compliance" or "compliance" in {gap.get("domain_a"), gap.get("domain_b")}
            for gap in gaps
        ):
            gaps.append({
                'type': 'domain_review',
                'domain': 'compliance',
                'priority': 'P2',
                'skill_count': domain_counts['compliance'],
                'description': f"compliance 已纳入图谱健康检查，当前 {domain_counts['compliance']} 个 Skill，无 P0/P1 断链"
            })

        # 6. 领域间桥梁缺口：只输出排序后的可行动缺口，避免全领域笛卡尔积噪声
        gaps.extend(self._missing_bridge_gaps(bridge_limit=bridge_limit))

        return self._finalize_gaps(gaps)

    def _analyze_domain_connections(self) -> Dict[Tuple[str, str], List[str]]:
        """分析领域间的连接"""
        connections = defaultdict(list)

        for edge in self.edges:
            source_node = self.nodes.get(edge.source)
            target_node = self.nodes.get(edge.target)

            if source_node and target_node:
                if source_node.domain != target_node.domain:
                    key = tuple(sorted([source_node.domain, target_node.domain]))
                    connections[key].append(f"{edge.source} -> {edge.target}")

        return connections

    def _get_domain_pairs(self) -> List[Tuple[str, str]]:
        """获取所有领域对"""
        domains = list(self.domain_mapping.values())
        pairs = []
        for i, a in enumerate(domains):
            for b in domains[i+1:]:
                pairs.append((a, b))
        return pairs

    def recommend_topics(self) -> List[Dict]:
        """基于缺口推荐选题"""
        gaps = self.find_knowledge_gaps()
        recommendations = []

        for gap in gaps:
            if gap['type'] == 'missing_prerequisite':
                recommendations.append({
                    'priority': gap['priority'],
                    'topic_id': gap.get('topic_id'),
                    'topic': f"基础: {gap['missing_skill']}",
                    'type': '前置技能填补',
                    'gap_match': gap['source_skill'],
                    'search_keywords': self._generate_search_keywords(gap['missing_skill']),
                    'rationale': f"{gap['source_skill']} 的前置基础，必须先掌握"
                })

            elif gap['type'] == 'missing_extension':
                skill = gap['skill']
                domain = gap['domain']
                recommendations.append({
                    'priority': gap['priority'],
                    'topic_id': gap.get('topic_id'),
                    'topic': f"延伸: {skill} 的高级应用",
                    'type': '技能延伸拓展',
                    'gap_match': skill,
                    'search_keywords': self._generate_extension_keywords(skill, domain),
                    'rationale': f"高价值技能 {skill} 需要更多延伸应用"
                })

            elif gap['type'] == 'missing_bridge':
                recommendations.append({
                    'priority': gap['priority'],
                    'topic_id': gap.get('topic_id'),
                    'topic': f"跨领域: {gap['domain_a']} + {gap['domain_b']}",
                    'type': '跨领域融合',
                    'gap_match': f"{gap['domain_a']}-{gap['domain_b']}",
                    'search_keywords': f"{gap['domain_a']} {gap['domain_b']} cross-domain",
                    'rationale': f"连接两个领域，创造新的应用场景"
                })

            elif gap['type'] == 'thin_domain':
                domain = gap['domain']
                recommendations.append({
                    'priority': gap['priority'],
                    'topic_id': gap.get('topic_id'),
                    'topic': f"领域补强: {domain}",
                    'type': '薄弱领域补强',
                    'gap_match': domain,
                    'search_keywords': f"{domain} ecommerce applied machine learning",
                    'rationale': f"{domain} 当前 Skill 数量偏少，需要补基础覆盖"
                })

            elif gap['type'] == 'domain_review':
                domain = gap['domain']
                recommendations.append({
                    'priority': gap['priority'],
                    'topic_id': gap.get('topic_id'),
                    'topic': f"领域健康复核: {domain}",
                    'type': '新增领域健康检查',
                    'gap_match': domain,
                    'search_keywords': f"{domain} ecommerce compliance guardrail evaluation",
                    'rationale': f"{domain} 已参与图谱质量门，继续监控后续论文机会"
                })

        return recommendations

    def _generate_search_keywords(self, skill_name: str) -> str:
        """生成搜索关键词"""
        # 移除 Skill- 前缀
        clean_name = skill_name.replace('Skill-', '').replace('-', ' ')
        return f"{clean_name} tutorial survey"

    def _generate_extension_keywords(self, skill_name: str, domain: str) -> str:
        """生成延伸方向关键词"""
        clean_name = skill_name.replace('Skill-', '').replace('-', ' ')

        # 根据领域生成相关关键词
        domain_keywords = {
            'causal_inference': 'dynamic pricing personalization',
            'ab_testing': 'sequential testing bandit',
            'time_series': 'uncertainty quantification transformer',
            'supply_chain': 'multi-echelon reinforcement learning',
            'recommendation': 'causal debiased LLM',
            'growth_model': 'churn LTV segmentation'
        }

        related = domain_keywords.get(domain, 'advanced applications')
        return f"{clean_name} {related}"

    def generate_report(self) -> str:
        """生成完整的分析报告"""
        centrality = self.analyze_centrality()
        gaps = self.find_knowledge_gaps()
        recommendations = self.recommend_topics()

        report = f"""# Skills Graph 分析报告

## 1. 图谱概览

- **节点总数**: {len(self.nodes)} 个技能
- **边总数**: {len(self.edges)} 条关系
- **领域分布**:
"""

        # 领域分布
        domain_counts = defaultdict(int)
        for node in self.nodes.values():
            domain_counts[node.domain] += 1

        for domain, count in sorted(domain_counts.items()):
            report += f"  - {domain}: {count} 个\n"

        # 中心性分析
        report += f"""
## 2. 中心性分析

### 核心基础技能 (高被依赖数)
| 排名 | 技能 | 被依赖数 |
|-----|------|---------|
"""
        for i, (skill, count) in enumerate(centrality['core_skills'][:5], 1):
            report += f"| {i} | {skill} | {count} |\n"

        report += f"""
### 潜力延伸技能 (高价值无延伸)
| 排名 | 技能 | 业务价值 | 推荐延伸方向 |
|-----|------|---------|------------|
"""
        for i, (skill, value) in enumerate(centrality['potential_skills'][:5], 1):
            stars = '⭐' * value
            node = self.nodes.get(skill)
            keywords = self._generate_extension_keywords(skill, node.domain) if node else ''
            report += f"| {i} | {skill} | {stars} | {keywords} |\n"

        # 知识缺口
        report += f"""
## 3. 知识缺口

### 🔴 高优先级缺口

"""
        p0_gaps = [g for g in gaps if g['priority'] == 'P0']
        p1_gaps = [g for g in gaps if g['priority'] == 'P1']
        p2_gaps = [g for g in gaps if g['priority'] == 'P2']
        for i, gap in enumerate(p0_gaps[:5], 1):
            report += f"""#### 缺口 {i}: {gap['type']}
- **描述**: {gap['description']}
"""
            if 'missing_skill' in gap:
                report += f"- **缺失技能**: {gap['missing_skill']}\n"
            if 'skill' in gap:
                report += f"- **相关技能**: {gap['skill']}\n"
            report += "\n"

        # 推荐选题
        report += f"""
## 4. 推荐选题列表

| Topic ID | 优先级 | 选题 | 类型 | 搜索关键词 |
|---|-------|------|------|-----------|
"""
        for rec in recommendations[:10]:
            report += f"| {rec.get('topic_id', '')} | {rec['priority']} | {rec['topic']} | {rec['type']} | `{rec['search_keywords']}` |\n"

        report += f"""
## 5. 行动建议

1. **立即行动**: 优先填补 {len(p0_gaps)} 个 P0 断链/孤立缺口
2. **本周计划**: 基于 {len(p1_gaps)} 个 P1 桥梁缺口搜索 3-5 篇候选论文
3. **本月目标**: 从 {len(p2_gaps)} 个 P2 可选增强中选择少量高 ROI 延伸
"""

        return report

    def export_graph_json(self, output_path: str):
        """导出图谱为 JSON 格式"""
        graph_data = {
            'nodes': [
                {
                    'id': node.id,
                    'domain': node.domain,
                    'difficulty': node.difficulty,
                    'business_value': node.business_value
                }
                for node in self.nodes.values()
            ],
            'edges': [
                {
                    'source': edge.source,
                    'target': edge.target,
                    'type': edge.edge_type,
                    'weight': edge.weight
                }
                for edge in self.edges
            ]
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(graph_data, f, ensure_ascii=False, indent=2)

        print(f"图谱已导出到: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Skills Graph Analyzer')
    parser.add_argument('--analyze', action='store_true', help='运行完整分析')
    parser.add_argument('--skill', type=str, help='分析特定技能')
    parser.add_argument('--gaps', action='store_true', help='仅显示知识缺口')
    parser.add_argument('--export', type=str, help='导出图谱 JSON 文件路径')
    _default_vault = os.environ.get("PAPER2SKILLS_ROOT") or str(BASE_DIR)
    parser.add_argument('--vault', type=str,
                        default=str(Path(_default_vault) / 'paper2skills-vault'),
                        help='Vault 路径')

    args = parser.parse_args()

    # 初始化图谱
    graph = SkillsGraph(args.vault)
    graph.build_graph()

    if args.analyze or not any([args.skill, args.gaps, args.export]):
        # 完整分析
        report = graph.generate_report()
        print(report)

        # 保存报告
        report_path = Path('skills_graph_report.md')
        report_path.write_text(report, encoding='utf-8')
        print(f"\n报告已保存到: {report_path}")

    if args.skill:
        # 分析特定技能
        if args.skill in graph.nodes:
            node = graph.nodes[args.skill]
            print(f"\n=== Skill: {args.skill} ===")
            print(f"领域: {node.domain}")
            print(f"难度: {'⭐' * node.difficulty}")
            print(f"业务价值: {'⭐' * node.business_value}")
            print(f"前置技能: {node.prerequisites}")
            print(f"延伸技能: {node.extensions}")
            print(f"可组合: {node.combinable}")
            print(f"对照技能: {node.contrast}")
        else:
            print(f"未找到技能: {args.skill}")

    if args.gaps:
        # 仅显示缺口
        gaps = graph.find_knowledge_gaps()
        print(f"\n=== 发现 {len(gaps)} 个知识缺口 ===\n")
        for gap in gaps:
            print(f"[{gap['priority'].upper()}] {gap['topic_id']} {gap['type']} score={gap['score']}")
            print(f"  {gap['description']}\n")

    if args.export:
        graph.export_graph_json(args.export)


if __name__ == '__main__':
    main()
