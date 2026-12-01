# P2S Temp Provenance Review Summary

## 结论

- Evidence grade: L2 local read-only metadata.
- Result: PASS_L2_LOCAL_P2S_TEMP_PROVENANCE_REVIEW_ASSESSED.
- Overall: NO_GO_PENDING_OWNER_CLEANUP_AND_LOCATION_DECISIONS.
- Review ID: p2s-temp-provenance-e62b452cf5c6faa8.
- Content SHA-256: c8baa127009bfefa92bde584a223641b54bfb2788d3f7f70157af966aab52bbb.
- 本工件没有删除、移动、修改、build、创建 Git target、访问生产或扫描 Docker。

## 事实

| Disposition | Roots | Allocated bytes | 本批动作 |
|---|---:|---:|---|
| rebuildable_cleanup_candidate | 13 | 1592164352 | owner review only |
| preserve_evidence | 9 | 742760448 | preserve |
| preserve_active_runtime | 0 | 0 | preserve |
| defer_insufficient_evidence | 5 | 390836224 | defer |

- 27 roots / 2725761024 bytes 已完整对账；path-set SHA-256 为 36d77152b766a18930f18d5478094fca2da0c3bae5d7c8f612f006eaab0113b3。
- 与上一门禁相比 allocated bytes 漂移 0。
- 另有 12 个同前缀普通文件被排除，不属于本批候选。
- 13 个候选仅证明为纯 generator-owned Playbook 输出形态；owner_decision 仍为空，cleanup_authorized=false。
- 其余 roots 因 evidence/reference、venv/symlink 或非纯生成结构保持 preserve/defer。

## 容量判定

- Reference free bytes: 4072374272.
- Previous clean cache candidates: 6130708480.
- P2S generated-output candidates: 1592164352.
- Combined conditional pool: 7722872832.
- Theoretical margin over guard: 2474492108 bytes.

以上仅为理论相加，不是实际 reclaim 或 guard pass。free space 有既知波动，只有另行批准清理后的稳定 df postcheck 才能改变 NO-GO。

## 位置建议

推荐 CANONICAL_PARENT/paper_to_skills-p0-8e-b1-forward-port-91ac6c77：位于功能目录和 canonical checkout 之外，无需修改 canonical ignore；但仍在同一卷，容量 guard 不得跳过。

location_owner_decision=null，target_creation_authorized=false。

## 下一独立门禁

1. Owner 对 13 个 hash-bound candidates 逐项或整组选择 preserve / approve exact cleanup / defer。
2. Owner 明确是否采用推荐 sibling location。
3. 如批准 cleanup，执行前对 exact paths 重跑 owner/device/symlink/process/lsof/source-binding guards，并按最小批次清理后立即稳定复测 df。
4. 只有 guard 稳定通过后，另行授权 target creation；本工件不授权任何删除或 Git mutation。
