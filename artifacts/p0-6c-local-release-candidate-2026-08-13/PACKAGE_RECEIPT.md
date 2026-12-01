# P0-6C offline package receipt

Package directory: `artifacts/p0-6c-local-release-candidate-2026-08-13/packages/`

| Package | Members | Bytes | SHA-256 |
|---|---:|---:|---|
| `p2s-static-p0-6c-20260813.tar.gz` | 1561 | 12,385,349 | `10896fb3b410fea833fabe188e00805865105c9c0c8c89770f685c3b0f7ea183` |
| `p2s-service-p0-6c-20260813.tar.gz` | 5 | 24,265 | `3805ad4a7ec95e00d20a6a5ade2046124622e721d5050f6743561305df5650b6` |
| `p2s-operator-tooling-p0-6c-20260813.tar.gz` | 6 | 4,123 | `b5e21aaa8a372139548c60a99f181180886c0d9ce66c7045c210b77a5be5ad62` |

Verification:

- `SHA256SUMS`: PASS for all packages and the manifest.
- Repeated offline build produced byte-identical `SHA256SUMS`.
- Tar members are relative, contain no parent traversal, symlinks, AppleDouble or credential-file extensions.
- Extracted service package compiled successfully.
- Rollback scripts passed `bash -n` and require an explicit future rollback authorization literal plus exact timestamped backup paths.

P0-6D 使用新鲜生产 baseline 时发现：旧转换器会继承现网 `proxy_pass` 的 `/api/feishu-callback` 路由后缀。该缺陷在任何上传前被阻断，转换器已改为只继承 upstream origin，并补充生产形态回归测试；上表 operator-tooling 哈希是修复后的最终候选。三个包随后仅上传到隔离 staging，仍未安装到活动路径。
