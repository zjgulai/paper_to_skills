# P0 Markdown health recovery receipt

- Executed at: `2026-08-15 22:16:22 +0800`
- Scope: local repository health recovery only
- Gate outcome: **PASS**
- Production/deployment/external-write authority: **not granted and not used**
- VCS note: this workspace has no `.git`; this receipt therefore records file
  hashes and fresh test results instead of a commit SHA.

## RED evidence

Focused command:

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=venv/lib/python3.14/site-packages:/opt/homebrew/lib/python3.12/site-packages \
/Users/pray/.local/bin/python3.14 -m pytest \
  mas/tests/test_governance_regressions.py::test_markdown_utf8_health_check_is_clean_after_workflow_skill_repair \
  -q -o addopts=''
```

Initial result: `1 failed in 0.69s`, covering six findings:

1. Three Markdown Skill cards each contained one `0x01` control byte.
2. Three files in the legacy `2606.01513` paper bundle were not valid UTF-8.

## Root cause and bounded repair

### Three Skill cards

Context around each control byte showed a prior malformed metadata insertion.
The fixes were deliberately local:

- `Skill-New-Product-Opportunity-Mining.md`: restored the truncated
  `funding_status` field.
- `Skill-UCB-LDP-Dynamic-Pricing.md`: removed the stray duplicate insertion;
  the valid frontmatter `roadmap_phase` remains authoritative.
- `Skill-Model-Performance-Monitor.md`: restored `health_status`, matching the
  canonical local code template.

### Legacy paper bundle `2606.01513`

The unreadable byte streams were preserved verbatim under `originals/` and
renamed with `.corrupt.bin`; nothing was deleted. A valid local source PDF was
then used to reconstruct new UTF-8 `extract.md`, `notes.md`, and
`verification_report.md` files. These files explicitly identify themselves as
reconstructions and do not claim byte recovery.

Source-PDF checks:

- SHA-256: `454ad16283ab75e5684433b0a3ad29839ef227b96b817cadbcf9c7220d739458`
- PDF 1.7, 8 pages, unencrypted, no JavaScript
- all eight rendered pages visually inspected
- text extracted locally from the same PDF

## Preservation ledger

| Preserved original | SHA-256 |
|---|---|
| `originals/2606.01513-extract.corrupt.bin` | `2424a8ceb01fbbe0219eee80fc781876d23485b0850e0942eed7605e2fe6f408` |
| `originals/2606.01513-notes.corrupt.bin` | `adabda28209343ceb91b618377f97a57c0b2ea9e25f846967202aa9e7fab4672` |
| `originals/2606.01513-verification_report.corrupt.bin` | `bac103cfa2354e3ca2aeb4f37cb9c1b04ccca0c28fa1f746b0382c1b641895ca` |
| `originals/Skill-Model-Performance-Monitor.before.md` | `d3999b8b972ef603aa4d505091db3f6c32313d0ca5e06ae77274de2619861acf` |
| `originals/Skill-New-Product-Opportunity-Mining.before.md` | `793b7fa5644d3eed4248ee1c1da3b67d1a6094365a57231942060fc755a6fef7` |
| `originals/Skill-UCB-LDP-Dynamic-Pricing.before.md` | `9400c95f52190ebb7e08fcce9254a1311d0d942c671a866f17ec147165b01b87` |

## Resulting-file hashes

| Repaired/reconstructed file | SHA-256 |
|---|---|
| `paper2skills-vault/12-ML基础/Skill-Model-Performance-Monitor.md` | `2a04e32569a642b91eef80af1a04e859d7d9d5dc9553c5ba45748b2a44c65955` |
| `paper2skills-vault/06-增长模型/Skill-New-Product-Opportunity-Mining.md` | `faa5a150a4a12f374a0a2750a302ef6dd55c1447bb5cc87294eed209bb30e299` |
| `paper2skills-vault/06-增长模型/Skill-UCB-LDP-Dynamic-Pricing.md` | `5a9b748307f57a5bf7a588baebe94bcd2887512744fae05f8b1c7445b818ca43` |
| `paper2skills-vault/papers/21-合规决策/2606.01513/extract.md` | `7d2ccb4b5ad6e8bdc7e162a5ef9af48c4d3f7317f65b37d40208109ca9887334` |
| `paper2skills-vault/papers/21-合规决策/2606.01513/notes.md` | `6d23477abb89dcc789d0877669f0c32381d3252d56d9e62baca92c7fc6dea791` |
| `paper2skills-vault/papers/21-合规决策/2606.01513/verification_report.md` | `e7ecdba922dfa787fa19a01b488ac963533be963f6a3683e5ed87ff6d4eecc1c` |

## GREEN evidence

1. Focused Markdown health gate: `1 passed in 0.66s`.
2. Direct scanner result: `issue_count=0`, `[]`.
3. Compliance code-template regression: `3 passed in 0.03s`.
4. Full MAS suite:

```text
109 passed, 73 subtests passed in 104.89s (0:01:44)
```

## Evidence grading

### Facts

- The six repository health findings are absent from the fresh scanner result.
- Exact pre-repair bytes remain available with recorded hashes.
- The full local MAS suite is green.

### Inferences

- The three control-byte defects are consistent with one malformed bulk
  metadata insertion because each byte appeared at a truncated field boundary.
- The new legacy-paper Markdown record is usable for local navigation and
  audit, subject to its explicit reconstruction label.

### Unknowns / not claimed

- The original non-UTF-8 text cannot be decoded from the preserved byte streams.
- The paper's aggregate operational metrics were not independently reproduced.
- No v1 candidate gate, deployment, external synchronization, production read,
  production write, or provider call is claimed by this receipt.
