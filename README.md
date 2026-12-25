# Lyber provider for Hermes Agent

Use [Lyber](https://www.lyber.ai/)'s uncensored and abliterated models in
[Hermes Agent](https://github.com/NousResearch/hermes-agent) through Lyber's
OpenAI-compatible Chat Completions API. Requires Hermes 1.0.0 or newer.

## Setup

Create a verified [Lyber account](https://www.lyber.ai/start/), purchase a paid
subscription or prepaid inference credit, and create an API key in the dashboard.
Signup alone provides no inference credit.

Install from this repository:

```sh
hermes plugins install https://github.com/Tektonic-Company/hermes-lyber
hermes model
```

Choose **Lyber** and enter your Lyber API key when prompted, then choose a model.
Alternatively, provide `LYBER_API_KEY` through your shell environment or Hermes's
profile-managed secret settings and select Lyber with `hermes model`.
Install separately in each Hermes profile that should use Lyber.

Once the catalog submission is merged and published, installation by name will
also be available:

```sh
hermes plugins install lyber
```

Example after configuring the key:

```sh
hermes chat --provider lyber --model qwen4-35b-a3b-abliterated -q "Explain this function."
```

The provider ID is `lyber`; `lyber-ai` is an alias. The API base URL is
`https://api.lyber.ai/v1`. The plugin uses Hermes's existing authentication,
streaming, tool calling, model picker and auxiliary-client paths.

## Models and limits

Hermes requests the authenticated `/models` catalog. These public model IDs
are available as fallback choices if catalog discovery fails:

- `qwen4-35b-a3b-abliterated`
- `kimi-k31-pro-abliterated`
- `deepseek-v4.1-flash-1214-abliterated`
- `cyberseek-1214`
- `hy4.1-flash-abliterated`

A fallback choice does not guarantee readiness or permission for your key.
The authenticated catalog controls current readiness, supported parameters,
limits and billing. Kimi's context limits depend on the active route; configure
Hermes's `model_overrides.lyber.kimi-k31-pro-abliterated.context_window` from
that route's advertised `context_length` before using large contexts.
Qwen4, DeepSeek 1214 and HY4.1 Flash declare their published 1,048,576-token shared context;
CyberSeek 1214 declares 1,040,000 tokens.
This is a configured capacity, not a full-context quality qualification.

When your authenticated catalog includes DeepSeek 1214 Fast, select
`deepseek-v4.1-flash-1214-fast-abliterated`. Fast accepts text and images,
supports tool calling, and has a 1,040,000-token context window and a
262,144-token maximum output. Explicit reasoning efforts are `none`, `low`,
`high`, `xhigh` and `max`.

Model defaults are preserved when reasoning controls are omitted. Explicit
reasoning controls use Lyber's `reasoning_effort`; the API validates the chosen
model's supported values. HY4.1 Flash always reasons at `high`; disabling
reasoning for it produces a local error. The plugin imposes no output-token
cap. Hermes's own configured token budget and timeout still apply. Long requests
can be charged after a client disconnects; choose suitable client limits.

Auxiliary tasks use Qwen4 35B A3B by default and consume paid Lyber credit.
Hermes's configured auxiliary providers can override this default.

See [model details](https://www.lyber.ai/docs/models/),
[pricing](https://www.lyber.ai/pricing/),
[API limits](https://www.lyber.ai/docs/api/limits/) and
[privacy](https://www.lyber.ai/privacy/). Retention coverage varies by model.

## Withdrawn models

Lyber withdrew Ling 3.1 Flash, Ling 3.2 Flash, HY4 and Ergo; requests for them
return `model_not_found`. Version 1.0.1 and earlier used Ling 3.2 Flash for
auxiliary tasks. Update the plugin, or set another auxiliary model in Hermes. If
a saved profile still selects one of these models, choose a current one with
`hermes model`.

## Network and credential disclosure

Hermes sends your Lyber API key to `api.lyber.ai` for model discovery and
inference. Inference sends conversation messages, images when used, tool
definitions and tool results to Lyber and consumes your paid balance. The
plugin registers a provider profile and lets Hermes manage credentials and
requests. It does not read credential files, run shell commands, start
background services, add telemetry or update its own code. As with other
providers, explicitly changing Hermes's endpoint can change where requests go.

## Development and validation

Use a Hermes checkout with its independent test environment prepared as
described in Hermes's `CONTRIBUTING.md`. From that checkout:

```sh
HERMES_PYTHON="$PWD/.venv/bin/python" scripts/run_tests.sh /absolute/path/to/hermes-lyber/tests/test_provider.py --import-mode=importlib -q
HERMES_HOME=/absolute/path/to/disposable-hermes-home .venv/bin/python hermes plugins validate /absolute/path/to/hermes-lyber --install-deps
```

Tests install the actual plugin in temporary profile homes, exercise Hermes's
real discovery, credentials, catalog request and transport, and use synthetic
keys with mocked HTTP. They make no paid inference requests.
