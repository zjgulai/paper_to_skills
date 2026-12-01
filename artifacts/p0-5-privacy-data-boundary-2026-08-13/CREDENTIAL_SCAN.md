# Generated-page credential scan

Date: 2026-08-13

Scope:

- `playbook/index.html`
- `playbook/agents.html`
- `playbook/settings.html`
- `playbook/privacy.html`
- `playbook/pricing.html`

Patterns checked:

- Feishu bot webhook URL with a non-placeholder hook identifier
- DeepSeek-style `sk-` secret
- paper2skills Bearer key with a non-placeholder alphanumeric suffix

Result: zero real-secret findings. One documented `p2s_x...` placeholder occurrence was classified as a placeholder, not a credential.

This scoped scan does not read or make any claim about repository-external credentials or the authorized SSH key file.
