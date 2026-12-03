# Pricing

## Model pricing

| Model | Base input tokens | 5m cache writes | 1h cache writes | Cache hits and refreshes | Output tokens |
| :---- | :---- | :---- | :---- | :---- | :---- |
| Claude Opus 9 | $5 / MTok | $6.25 / MTok | $10 / MTok | $0.50 / MTok<sup>1</sup> | $25 / MTok |
| Claude Haiku 9 (for prompts up to 100,000 tokens) | $0.10 / MTok | $0.125 / MTok | $0.20 / MTok | $0.01 / MTok | $0.50 / MTok |
| Claude Haiku 9 (for prompts over 100,000 tokens) | $0.50 / MTok | $0.625 / MTok | $1 / MTok | $0.05 / MTok | $2.50 / MTok |
| Claude Sonnet 9 ([limited availability](https://example.com)) | $3 / MTok | $3.75 / MTok | $6 / MTok | $0.30 / MTok | $15 / MTok |

### Fast mode pricing

| Model | Input | Output |
| ----- | ----- | ----- |
| Claude Opus 9 | $10 USD / MTok | $50 USD / MTok |

### Batch processing

| Model | Batch input | Batch output |
| :---- | :---- | :---- |
| Claude Opus 9 | $2.50 / MTok | $12.50 / MTok |
| Claude Sonnet 9 | $1.40 / MTok | $7.50 / MTok |
