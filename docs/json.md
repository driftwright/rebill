# JSON output

`rebill bill`, `whatif`, `compare`, `gate` and `check` print JSON with `--json`.
This page is the contract for that output.

## Stability

Every document starts with the same three fields:

| field | type | meaning |
| --- | --- | --- |
| `format` | int | Version of this contract. Currently `1`. |
| `command` | string | The command that wrote it: `bill`, `whatif`, `compare`, `gate` or `check`. |
| `rebill_version` | string | The rebill version that wrote it. |

Within one `format`:

- fields listed here are not removed or renamed, and keep their type and meaning;
- new fields may be added, so ignore keys you don't know;
- a breaking change bumps `format`, and the change log says what changed.

Money is in US dollars as a float, token counts are ints, percentages are floats
(`12.5` means 12.5%), and dates are ISO 8601 strings. `null` means "not known"
or "doesn't apply", never zero.

## The line object

`bill`, `whatif` and `compare` report totals as *lines*: one group of requests
(a session, model, day, agent, mode, or the total).

| field | type | meaning |
| --- | --- | --- |
| `key` | string | The group: session id, model, day, agent, mode, or `total`. |
| `requests` | int | Requests in the group. |
| `tokens` | object | `input`, `output`, `cache_read`, `reasoning` (ints) and `cache_writes` (object: lifetime such as `5m`, `1h`, `30m`, `12h` to int). Buckets are disjoint except `reasoning`, which is part of `output`. |
| `cost` | object | `input`, `output`, `cache_read`, `cache_write`, `total` (floats). Requests on unpriced models are left out. |
| `unpriced_requests` | int | Requests on models with no price. |
| `unpriced_models` | list of strings | Those models. |
| `recorded_cost` | float or null | Cost the agent wrote in its transcript, when it wrote any. |
| `recorded_requests` | int | Requests that carried a recorded cost. |
| `compared` | object | The requests both recorded and priced here: `requests` (int), `recorded` and `computed` (floats). |
| `notes` | list of strings | Pricing notes, such as a mode priced at standard because it has no listed price. |

## `bill`

| field | type | meaning |
| --- | --- | --- |
| `group` | string | What lines are grouped by. |
| `prices_as_of` | string | Date of the price table. |
| `sessions` | int | Sessions billed. |
| `lines` | list of lines | One per group, most expensive first (by day: in date order). |
| `total` | line | All requests. |
| `import` | object | `files` (int), `duplicate_records` (int), `malformed_lines` (int), `warnings` (list of strings). |

## `whatif`

| field | type | meaning |
| --- | --- | --- |
| `group` | string | What rows are grouped by. |
| `policy` | object | The settings: `swap_model`, `match`, `scope`, `token_scale`, `cache_ttl`, `cap_tool_output`, `compact_at`, `summary_tokens`, `mode`, `geo` (`null` when not set). |
| `compactions` | int | Compactions the replay added. |
| `changed_requests` | int | Requests billed differently. |
| `prices_as_of` | string | Date of the price table. |
| `rows` | list | Each `{"key", "recorded": line, "whatif": line}`. |
| `total` | object | `{"recorded": line, "whatif": line}`. |
| `range` | object or null | When the what-if rests on estimates: `low`, `high` (floats, total cost) and `from` (list of strings naming the estimates). |

## `compare`

| field | type | meaning |
| --- | --- | --- |
| `prices_as_of` | string | Date of the price table. |
| `recorded` | line | What happened. |
| `scenarios` | list | Each `{"name", "settings", "compactions", "total": line, "range"}`; `settings` has every setting by name, `range` is as in `whatif`. |

## `gate`

| field | type | meaning |
| --- | --- | --- |
| `metric` | string | `mean` or `median`. |
| `unit` | string | `session` or `request`. |
| `limit_pct` | float | The allowed increase. |
| `change_pct` | float or null | Change in the metric; `null` when the before side cost nothing. |
| `interval_pct` | list of two floats, or null | 90% bootstrap interval for the change. |
| `confident` | bool | Whether the verdict uses the interval's low end. |
| `failed` | bool | Whether the increase passed the limit. |
| `too_few_sessions` | bool | Whether a side had fewer sessions than required. |
| `prices_as_of` | string | Date of the price table. |
| `sides` | object | `before` and `after`, each `sessions`, `requests`, `unpriced_requests` (ints), `cost` and `value` (floats; `value` is the metric). |
| `breakdown` | object or null | With `--by`: `by` (string) and `rows`, each `key` (string), `before`, `after`, `change` (floats, cost per unit). |

The exit status carries the verdict too: 0 pass, 1 fail, 2 can't judge.

## `check`

| field | type | meaning |
| --- | --- | --- |
| `prices_as_of` | string | Date of the price table. |
| `models` | list | Per model: `model` (string), `requests` (int), `recorded` (float), `computed` (float, or null with no price), `gap_pct` (float or null), `inferred_rates` (object or null), `fit_error_pct` (float or null), `worst` (list of `session`, `turn`, `recorded`, `computed`). |
