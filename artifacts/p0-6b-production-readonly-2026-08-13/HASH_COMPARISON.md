# P0-6B selected hash comparison

| Artifact | Local P0-6A | Production | Result |
|---|---|---|---|
| static build report | `fdaf9a13e4e73e6cc9e8e6b7ff6795adf396f69239e77c03bc1efc29c38ecfc6` | `0724df27cd0bc7c29790394f6d4d375befced09d966a500fbaae5bc9e22e56a1` | drift |
| `agents.html` | `42a932ebb61ae106d8ed6828e3a3402dd4895f34f2f51557f402e01ae25c3f42` | `c6f669bdbb0e1a6f3ee4e7f260f6ccdc369f3dfc159e62ac9d777d99809762f0` | drift |
| `chat.html` | `e8b59ede9da5c6ce517b277bf082794fa1762afd74c085de15fe9328eafbe208` | `b4e6ce7560574ca21256100d1f37d243615790e750ecef6adc6db2585e951d11` | drift |
| `settings.html` | `f131b16ccf4267abbc91a499cc1c95f663293017e8431fa5f0c8dcb9a1d42a02` | `365cdecde2bb424047319a5741e78c367e4b0028ff730c990d59d483b5c72e7d` | drift |
| `pricing.html` | `a8c8e5ee082bef33495b5cae3a68159ca1ffcb322a0b194dce03a43519a1711f` | `36ca29bb820cf8da0387967b82fd9ad33242451be1f6882797e1488308da84f1` | drift |
| service `app.py` | `2b56c4ba1fd2074db6fa146614287980647fd3d2a601d4c452322182f8d7dc88` | `5ceda964f1a368ec1fe43d3f3d85ae49f2d16fd9a3295bac82b4ad0940e32900` | drift |
| service `feishu_oauth.py` | `ea55127e3af755579854201fbf8887c7e8141a98d91af061f87ef3a7fe962947` | `4a091650a92d197c715d011ef48dc0fe7a8338b3a18a2ce11520409941688b3d` | drift |
| service/static capability truth | present | missing | not deployed |
| service requirements | `d6b2e51a...55cef` | same full SHA-256 | compatible file |

Production runtime is Python 3.10.12, FastAPI 0.138.0, Uvicorn 0.49.0, Pydantic 2.13.4 and Requests 2.34.2. This supports only an environment-compatibility claim; it is not deployment success evidence.
