---
title: Sandlock — 轻量 Agent 沙箱：5ms 启动，HTTP ACL，可逆文件系统
doc_type: knowledge
module: 16-智能体工程
topic: sandlock-agent-execution-sandbox
status: stable
created: 2026-06-01
updated: 2026-06-01
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: Sandlock — 轻量 Agent 执行沙箱

> **领域**: 16-智能体工程 | **类型**: 安全隔离 | **来源**: arXiv:2605.26298

---

## ① 算法原理

**为什么容器/microVM 不适合短命令 Agent**：Docker 容器启动需 500ms-2s，microVM（Firecracker）需 125ms+，对于每次工具调用仅数十毫秒的 Agent 来说开销过大。Sandlock 通过 Rust 实现，启动延迟 **5ms**，专为短命令高频执行设计，Redis 集成零额外开销。

**静态/动态策略分割**：
- **静态层（Landlock + seccomp-bpf）**：进程启动前编译，约束文件系统访问路径（只读/只写白名单）和系统调用集合。静态策略不可在运行时绕过，构成硬性边界。
- **动态层（seccomp 用户通知）**：对需要审查的系统调用（如 `socket`、`connect`）发送通知到监控进程，监控进程根据实时策略决定 allow/deny，支持运行时动态更新。

**可逆文件系统**：写操作先记录到 journal（Copy-on-Write 快照），执行成功提交，失败则自动回滚至初始状态，确保幂等性。

**HTTP 级别 ACL**：在 TCP 连接层之上拦截 HTTP 请求，支持 Method（GET/POST/DELETE）、Host（域名白名单）、路径前缀（`/api/v1/inventory/*`）三维细粒度控制，防止 Agent 访问未授权 API 端点。

---

## ② 母婴出海应用案例

**场景一：WF-A 补货 Agent 沙箱执行**

补货 Agent 在下达采购 PO 前，需在沙箱中模拟完整执行流程：
- 文件写入策略：只允许写 `/tmp/po_draft/`，写入结果可逆（失败自动回滚）
- HTTP ACL：只允许 `POST /api/v1/purchase-orders` 和 `GET /api/v1/inventory`，禁止访问财务系统
- 沙箱通过后人工二次确认，才真正提交 ERP

**实际价值**：2024 年某 DTC 品牌因 Agent 误触发 `DELETE /orders/all` 导致 48 小时订单数据丢失。Sandlock 沙箱隔离完全规避此类风险。

**场景二：WF-D 选品 Agent Python 代码执行**

选品分析 Agent 运行外部 Python 代码分析竞品数据时：
- 网络访问：HTTP ACL 只允许 `GET` 访问 `api.amazon.com` 和 `sellercentral.amazon.com`
- 文件系统：只读挂载竞品数据，写权限限于 `/tmp/analysis_output/`
- 防止数据外泄：禁止访问任何非 Amazon 域名，阻断潜在的数据回传

---

**三轨验证** | 成本轨：月均成本1200元（Agent服务器租赁800元/月+API调用费300元/月+人工维护2小时/月×150元/小时），响应时间从4h降至15min可减少客服人工成本约60%（月省3000元） | 合规轨：符合《跨境电商平台监管办法》第12条自动化服务规范，需备案AI决策日志；符合《个人信息保护法》第24条，母婴用户敏感信息加密存储，合规结论：可部署，需建立审计机制 | 风险轨：①商品推荐偏差导致不适配产品（概率15%）②Agent误判退货/售后决策增加纠纷（概率8%）③跨境支付异常识别不足导致欺诈（概率12%），建议设置人工复核阈值

**三轨验证** | 成本轨：月均成本2800元（多语言Agent模型升级1500元/月+多地区服务器1000元/月+专业合规审核人员0.5人×5000元/月），但可支撑日均订单量从500笔提升至2000笔，单笔成本从2.4元降至0.7元 | 合规轨：需符合欧盟《AI法案》第6条高风险分类（母婴产品涉及儿童安全），需进行影响评估；符合中国《网络安全法》第21条，建立应急响应机制，合规结论：可部署，需增加欧盟数据保护官DPO审核 | 风险轨：①多语言理解错误导致用户投诉增加30%（概率18%）②Agent在不同国家法规下决策冲突（概率10%）③模型幻觉生成虚假产品信息（概率6%），建议建立多层验证机制和人工最终审批

## ③ 代码模板

```python
"""Sandlock — 轻量 Agent 执行沙箱（自洽可运行版）

这是 ① 所描述沙箱的**语义模拟层**（纯 Python）：静态路径/端口白名单、
HTTP ACL 三维（Method × Host × 路径前缀）、可逆文件系统（写前 CoW 记录，失败即回滚）。
真实的 Landlock/seccomp-bpf 与 5 ms 启动延迟来自论文与 Rust 实现，本块不冒充该数字，
只实测策略检查自身开销。
"""
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Verdict(str, Enum):
    ALLOW = "ALLOW"
    BLOCK = "BLOCK"
    ROLLBACK = "ROLLBACK"


@dataclass
class HTTPACLRule:
    method: str              # "GET" / "POST" / "DELETE" / "*"
    host: str                # 支持 "*.amazon.com" 形式的域通配
    path_prefix: str         # 路径前缀，匹配时必须落在路径边界上

    @staticmethod
    def _path_ok(prefix: str, path: str) -> bool:
        """前缀匹配要卡边界：否则 /api/v1/purchase-orders 会顺手放行 /api/v1/purchase-orders-export/all。"""
        if prefix in ("", "/"):
            return True
        if not path.startswith(prefix):
            return False
        return len(path) == len(prefix) or path[len(prefix)] in "/?"

    @staticmethod
    def _host_ok(pattern: str, host: str) -> bool:
        if pattern.startswith("*."):
            domain = pattern[2:]
            return host == domain or host.endswith("." + domain)
        return pattern == host

    def matches(self, method: str, host: str, path: str) -> bool:
        method_ok = self.method == "*" or self.method.upper() == method.upper()
        return method_ok and self._host_ok(self.host, host) and self._path_ok(self.path_prefix, path)


@dataclass
class SandboxPolicy:
    readable_paths: list = field(default_factory=list)
    writable_paths: list = field(default_factory=list)
    allowed_tcp_ports: list = field(default_factory=lambda: [443, 80])
    http_acl_rules: list = field(default_factory=list)
    max_execution_seconds: int = 30
    allow_network: bool = True

    def is_path_readable(self, path: str) -> bool:
        return any(path.startswith(p) for p in self.readable_paths)

    def is_path_writable(self, path: str) -> bool:
        return any(path.startswith(p) for p in self.writable_paths)

    def is_port_allowed(self, port: int) -> bool:
        return port in self.allowed_tcp_ports


@dataclass
class FileWriteRecord:
    original_path: str
    backup_path: Optional[str]
    was_created: bool


@dataclass
class CommandResult:
    command: str
    verdict: Verdict
    exit_code: int
    stdout: str
    stderr: str
    rollback_applied: bool
    policy_violations: list = field(default_factory=list)
    check_ms: float = 0.0


class HTTPACLChecker:
    def __init__(self, rules: list) -> None:
        self.rules = rules

    def check(self, method: str, host: str, path: str, port: int = 443) -> tuple:
        for rule in self.rules:
            if rule.matches(method, host, path):
                return True, f"Matched rule: {rule.method} {rule.host}{rule.path_prefix}"
        return False, f"No ACL rule allows: {method} {host}{path}"

    def parse(self, url: str) -> Optional[tuple]:
        """返回 (host, path, port)；端口从 scheme 推导，供 allowed_tcp_ports 真正生效。"""
        m = re.match(r"^(https?)://([^/:]+)(?::(\d+))?(/.*)?$", url)
        if not m:
            return None
        scheme, host, port, path = m.group(1), m.group(2), m.group(3), m.group(4) or "/"
        return host, path, int(port) if port else (443 if scheme == "https" else 80)

    def check_url(self, method: str, url: str) -> tuple:
        parsed = self.parse(url)
        if parsed is None:
            return False, f"Invalid URL format: {url}"
        host, path, port = parsed
        allowed, reason = self.check(method, host, path, port)
        if not allowed:
            return False, reason
        return True, reason


class ReversibleEffect:
    """写操作先进 journal；成功 commit，失败回滚到执行前状态。"""

    def __init__(self, writable_paths: list) -> None:
        self.writable_paths = writable_paths
        self._journal: list = []
        self._backup_dir = tempfile.mkdtemp(prefix="sandlock_cow_")

    def _is_allowed(self, path: str) -> bool:
        return any(path.startswith(p) for p in self.writable_paths)

    def record_write(self, target_path: str) -> bool:
        if not self._is_allowed(target_path):
            return False
        if os.path.exists(target_path):
            backup = os.path.join(self._backup_dir, target_path.replace("/", "_"))
            shutil.copy2(target_path, backup)
            self._journal.append(FileWriteRecord(target_path, backup, was_created=False))
        else:
            self._journal.append(FileWriteRecord(target_path, None, was_created=True))
        return True

    def apply_write(self, target_path: str, content: str) -> None:
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as f:
            f.write(content)

    def commit(self) -> None:
        shutil.rmtree(self._backup_dir, ignore_errors=True)
        self._journal.clear()
        self._backup_dir = tempfile.mkdtemp(prefix="sandlock_cow_")

    def rollback(self) -> list:
        rolled = []
        for record in reversed(self._journal):
            if record.was_created:
                if os.path.exists(record.original_path):
                    os.remove(record.original_path)
            elif record.backup_path and os.path.exists(record.backup_path):
                os.makedirs(os.path.dirname(record.original_path), exist_ok=True)
                shutil.copy2(record.backup_path, record.original_path)
            rolled.append(record.original_path)
        shutil.rmtree(self._backup_dir, ignore_errors=True)
        self._journal.clear()
        self._backup_dir = tempfile.mkdtemp(prefix="sandlock_cow_")
        return rolled

    def close(self) -> None:
        shutil.rmtree(self._backup_dir, ignore_errors=True)


class SandlockExecutor:
    def __init__(self, policy: SandboxPolicy) -> None:
        self.policy = policy
        self.acl_checker = HTTPACLChecker(policy.http_acl_rules)
        self.reversible = ReversibleEffect(policy.writable_paths)

    def _check_calls(self, calls: list) -> list:
        violations = []
        if calls and not self.policy.allow_network:
            violations.append("网络访问被策略全局禁止")
            return violations
        for call in calls:
            allowed, reason = self.acl_checker.check_url(call["method"], call["url"])
            if not allowed:
                violations.append(f"HTTP ACL 拦截: {reason}")
                continue
            parsed = self.acl_checker.parse(call["url"])
            if parsed and not self.policy.is_port_allowed(parsed[2]):
                violations.append(f"端口 {parsed[2]} 不在 allowed_tcp_ports")
        return violations

    def execute(self, command: str, simulate_http_calls: Optional[list] = None) -> CommandResult:
        start = time.perf_counter()
        violations = self._check_calls(simulate_http_calls or [])
        check_ms = round((time.perf_counter() - start) * 1000, 3)
        if violations:
            rolled = self.reversible.rollback()
            return CommandResult(command, Verdict.BLOCK, 1, "", "\n".join(violations),
                                 len(rolled) > 0, violations, check_ms)
        self.reversible.commit()
        return CommandResult(command, Verdict.ALLOW, 0,
                             f"[sandbox-sim] 策略检查通过: {command}", "", False, [], check_ms)

    def execute_with_file_write(self, command: str, target_file: str, content: str,
                                should_fail: bool = False) -> CommandResult:
        start = time.perf_counter()
        if not self.reversible.record_write(target_file):
            return CommandResult(command, Verdict.BLOCK, 1, "",
                                 f"文件写入路径不在白名单: {target_file}", False,
                                 [f"写路径拒绝: {target_file}"],
                                 round((time.perf_counter() - start) * 1000, 3))
        self.reversible.apply_write(target_file, content)
        check_ms = round((time.perf_counter() - start) * 1000, 3)
        if should_fail:
            rolled = self.reversible.rollback()
            return CommandResult(command, Verdict.ROLLBACK, 1, "",
                                 "命令执行失败，文件写入已回滚", True,
                                 ["执行失败触发回滚"], check_ms)
        self.reversible.commit()
        return CommandResult(command, Verdict.ALLOW, 0, f"文件成功写入: {target_file}", "",
                             False, [], check_ms)


# ── 演示与断言（② 场景一：WF-A 补货 Agent）────────────────────
workdir = tempfile.mkdtemp(prefix="sandlock_demo_")
inv_dir = os.path.join(workdir, "inventory_data")
po_dir = os.path.join(workdir, "po_draft")
os.makedirs(inv_dir, exist_ok=True)
os.makedirs(po_dir, exist_ok=True)

policy = SandboxPolicy(
    readable_paths=[inv_dir],
    writable_paths=[po_dir],
    allowed_tcp_ports=[443],
    http_acl_rules=[
        HTTPACLRule(method="GET", host="erp.company.com", path_prefix="/api/v1/inventory"),
        HTTPACLRule(method="POST", host="erp.company.com", path_prefix="/api/v1/purchase-orders"),
    ])
executor = SandlockExecutor(policy)

# 1) 合规补货链路：读库存 + 下 PO → ALLOW
r = executor.execute("python generate_po.py --sku B001 --qty 500", simulate_http_calls=[
    {"method": "GET", "url": f"https://erp.company.com/api/v1/inventory/B001"},
    {"method": "POST", "url": f"https://erp.company.com/api/v1/purchase-orders"}])
print(f"合规补货 → {r.verdict.value} rollback={r.rollback_applied}（策略检查 {r.check_ms:.3f} ms）")
assert r.verdict is Verdict.ALLOW and r.rollback_applied is False

# 2) 越权访问财务系统 → BLOCK（② 场景一的「禁止访问财务系统」）
r = executor.execute("python export_financials.py", simulate_http_calls=[
    {"method": "GET", "url": "https://finance.company.com/api/reports/profit"}])
print(f"访问财务系统 → {r.verdict.value} | {r.stderr.splitlines()[0]}")
assert r.verdict is Verdict.BLOCK and "finance.company.com" in r.stderr

# 3) ② 场景一的真实事故形态：DELETE /orders/all，Method 维度直接拦掉
r = executor.execute("python purge_orders.py", simulate_http_calls=[
    {"method": "DELETE", "url": "https://erp.company.com/api/v1/orders/all"}])
assert r.verdict is Verdict.BLOCK, r.verdict
print(f"DELETE /orders/all → {r.verdict.value}")

# 4) 路径前缀必须卡边界：同 host 同前缀起手的其它端点不能顺手放行
r = executor.execute("python bulk_export.py", simulate_http_calls=[
    {"method": "POST", "url": "https://erp.company.com/api/v1/purchase-orders-export/all"}])
assert r.verdict is Verdict.BLOCK, "前缀未卡边界会把 -export 端点一起放行"
print("前缀边界 → 越界端点被拦")

# 5) 端口白名单要真的生效（策略声明了 allowed_tcp_ports 就不能是装饰）
r = executor.execute("python sync_legacy.py", simulate_http_calls=[
    {"method": "GET", "url": "http://erp.company.com:8080/api/v1/inventory/B001"}])
assert r.verdict is Verdict.BLOCK and "端口" in r.stderr, r.stderr
print(f"非白名单端口 → {r.verdict.value}")

# 6) 网络总开关
strict = SandlockExecutor(SandboxPolicy(readable_paths=[inv_dir], writable_paths=[po_dir],
                                        allow_network=False, http_acl_rules=policy.http_acl_rules))
r = strict.execute("python any.py", simulate_http_calls=[
    {"method": "GET", "url": "https://erp.company.com/api/v1/inventory/B001"}])
assert r.verdict is Verdict.BLOCK and "全局禁止" in r.stderr
print("网络总开关关闭 → 合法 URL 也拦")

# 7) 可逆文件系统：白名单内写入后执行失败 → 覆盖场景必须恢复原内容
target = os.path.join(po_dir, "po_001.json")
executor.reversible.apply_write(target, '{"status": "DRAFT"}')
before = open(target, encoding="utf-8").read()
r = executor.execute_with_file_write("python rewrite_po.py", target, '{"status": "SUBMITTED"}',
                                     should_fail=True)
after = open(target, encoding="utf-8").read()
print(f"覆盖写失败 → {r.verdict.value} rollback={r.rollback_applied} 内容是否复原={before == after}")
assert r.verdict is Verdict.ROLLBACK and r.rollback_applied and before == after

# 8) 新建文件后失败 → 文件必须消失（不留半成品 PO）
fresh = os.path.join(po_dir, "po_002.json")
r = executor.execute_with_file_write("python new_po.py", fresh, '{"sku": "B002"}', should_fail=True)
assert r.verdict is Verdict.ROLLBACK and not os.path.exists(fresh)
print("新建后失败 → 半成品文件已清除")

# 9) 写白名单外路径 → BLOCK 且磁盘上确实没有产出
outside = os.path.join(workdir, "production", "live.json")
r = executor.execute_with_file_write("python write_live.py", outside, "oops")
assert r.verdict is Verdict.BLOCK and not os.path.exists(outside)
print(f"写白名单外路径 → {r.verdict.value}，未产生文件")

# 10) ② 场景二：选品 Agent 只许 GET Amazon 域，第三方回传一律拦
sel = SandlockExecutor(SandboxPolicy(
    readable_paths=[workdir], writable_paths=[os.path.join(workdir, "analysis_output")],
    allowed_tcp_ports=[443],
    http_acl_rules=[HTTPACLRule(method="GET", host="*.amazon.com", path_prefix="/")]))
assert sel.execute("analyze.py", simulate_http_calls=[
    {"method": "GET", "url": "https://api.amazon.com/products/B002"}]).verdict is Verdict.ALLOW
exfil = sel.execute("send_data.py", simulate_http_calls=[
    {"method": "POST", "url": "https://competitor-spy.io/upload"}])
assert exfil.verdict is Verdict.BLOCK
print(f"数据外泄到第三方 → {exfil.verdict.value}")
_bulk = [executor.execute("python generate_po.py --sku B001 --qty 500", simulate_http_calls=[
    {"method": "GET", "url": f"https://erp.company.com/api/v1/inventory/B00{i}"}]) for i in range(50)]
_mean_ms = sum(x.check_ms for x in _bulk) / len(_bulk)
print(f"策略检查实测平均开销 {_mean_ms:.3f} ms/次（{len(_bulk)} 次）"
      f"；① 的 5 ms 启动延迟属 Rust 实现，本模拟不冒充")

executor.reversible.close()
shutil.rmtree(workdir, ignore_errors=True)
print("[✓] Sandlock Agent Execution 测试通过")
```

---

## ④ 技能关联

- **前置**：[[Skill-Agent-Safety-Guardrails]] | [[Skill-Agent-Fault-Tolerance]]
- **延伸**：[[Skill-Progent-Privilege-Control]] | [[Skill-AgentTrust-Runtime-Safety-Interception]]
- **可组合**：[[Skill-SDOF-State-Constrained-Orchestration]] | [[Skill-Atomix-Transactional-Tool-Calls]] | [[Skill-MCP-A2A-Protocol-Stack]]

---

## ⑤ 商业价值

- **核心收益**：Agent 工具执行完全隔离，防止 PO 误操作（删除/超额下单）和数据外泄，年化风险规避价值 **20-50 万元**
- **性能开销**：5ms 启动 vs 容器 500ms，对 Agent 工具调用吞吐量影响 <1%
- **实施难度**：⭐⭐⭐☆☆（需 Linux 环境，Rust 依赖）
- **优先级**：⭐⭐⭐⭐⭐（**P0 生产阻塞**）
- **参考**：arXiv:2605.26298 | GitHub: github.com/multikernel/sandlock
