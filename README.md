# dataset-entropy

**Measure training data diversity before you ship.** Zero dependencies. One file. Instant report.

Most fine-tuning teams measure loss curves and pass rates but never check if their dataset is actually diverse. A dataset with 88% pass rate but 58% structural concentration will train a model that parrots templates instead of learning the task.

This tool catches that in one command.

```bash
python3 dataset_entropy.py train.jsonl
```

```
============================================================
  DATASET ENTROPY REPORT
============================================================
  health score: 42/100  WEAK
  file:  train.jsonl
  pairs: 30,000

  DIVERSITY METRICS
  --------------------------------------------
  vocabulary entropy:        0.5787   CRITICAL
  bigram entropy:            0.6443
  structure entropy:          0.7152   WARNING
  bigram diversity ratio:     0.0144

  unique vocab:               44,574
  unique bigrams:             1,010,744
  unique sentence structures: 150
  unique input openings:      258,569
  unique output openings:     339,014

  top-10 structure concentration: 58.4%   CRITICAL
  avg input length:          95 words
  avg output length:         81 words
```

## The Most Important Metric

**Top-10 structure concentration** — what percentage of your outputs share one of the 10 most common structural patterns.

| Concentration | Health | What It Means |
|---------------|--------|---------------|
| < 15% | Healthy | Diverse output patterns |
| 15-30% | Warning | Template patterns emerging |
| > 30% | Critical | Model will learn to parrot |

## Health Score

Combined score from 0-100 based on four weighted metrics:

| Score | Grade | Interpretation |
|-------|-------|----------------|
| 80-100 | EXCELLENT | Ship it |
| 60-80 | HEALTHY | Good diversity, minor patterns |
| 40-60 | WEAK | Blend with higher-entropy data |
| 0-40 | CRITICAL | Model will overfit to templates |

Weights: vocabulary entropy (25%) + structure entropy (25%) + concentration (30%, inverted) + bigram entropy (20%).

## What It Measures

| Metric | What It Catches |
|--------|-----------------|
| **Vocabulary entropy** | Limited word diversity — same terms repeated across pairs |
| **Structure entropy** | Identical sentence structures with different fill-in values |
| **Bigram diversity** | Repetitive word-pair patterns (low = template language) |
| **Opening diversity** | Every output starts the same way (e.g., "Step 1: Calculate...") |
| **Concentration** | Top structures dominate the dataset (high = monoculture) |

## Install

No install. Copy the file. It's one Python script with zero dependencies.

```bash
curl -O https://raw.githubusercontent.com/SudoSuOps/dataset-entropy/main/dataset_entropy.py
python3 dataset_entropy.py your_data.jsonl
```

Or clone:
```bash
git clone https://github.com/SudoSuOps/dataset-entropy.git
cd dataset-entropy
python3 dataset_entropy.py your_data.jsonl
```

## Supported Formats

Works with any JSONL training file:

| Format | Structure |
|--------|-----------|
| **OpenAI chat** | `{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}` |
| **Alpaca** | `{"instruction": "...", "input": "...", "output": "..."}` |
| **Q/A** | `{"question": "...", "answer": "..."}` |
| **Prompt/Completion** | `{"prompt": "...", "completion": "..."}` |
| **Raw text** | `{"text": "..."}` |

## Usage

### Basic report
```bash
python3 dataset_entropy.py train.jsonl
```

### Compare datasets
```bash
python3 dataset_entropy.py train.jsonl --compare val.jsonl synthetic.jsonl
```

```
================================================================================
  DATASET ENTROPY COMPARISON
================================================================================

  Metric                          train.jsonl      val.jsonl   synthetic.jsonl
  -------------------------------------------------------------------------------
  HEALTH SCORE                         91/100         87/100            42/100
  pairs                                   253         11,452           881,088
  vocab entropy                        0.7733         0.6436            0.5787
  structure entropy                    1.0000         0.6673            0.7152
  unique structures                       253          2,386               150
  top-10 concentration                  4.0%          47.2%             58.4%

  overall health                      HEALTHY        WARNING          CRITICAL
================================================================================
```

### JSON output (for piping)
```bash
python3 dataset_entropy.py train.jsonl --json | jq '.health_score'
```

### Show more repeated patterns
```bash
python3 dataset_entropy.py train.jsonl --top-repeats 20
```

### Disable colors (CI/CD)
```bash
python3 dataset_entropy.py train.jsonl --no-color
```

## Real-World Example: Three Training Roles

We built this tool while fine-tuning commercial real estate models at [Swarm & Bee](https://swarmandbee.ai). Our pipeline produces three types of training data, each serving a distinct role:

| Dataset | Pairs | Score | Role |
|---------|-------|-------|------|
| Template-generated (deterministic) | 881K | 42 | Precision math — calculations are always correct |
| LLM-generated (temp 0.7) | 11K | 56 | Narrative structure — diverse explanations |
| Signal-driven (live data + temp 0.7) | 253 | 91 | Reasoning diversity — every pair is unique |

**The key insight:** Templates score low on entropy but high on correctness. LLM outputs score higher but develop structural patterns from system prompts. Live signal data scores highest because every input is different.

**The rule:** Template data must be blended with high-entropy data. A model trained on 881K template pairs alone will parrot `Step 1: Calculate PGI...` for every question. Blended correctly, the three datasets give you: **precision + explanation + variation**.

## How It Works

### Structural Fingerprinting

Each output is converted to a lightweight POS-like pattern:

```
"The cap rate of 5.5% implies a value of $4.2M"
 → STOP-WORD-WORD-STOP-NUM-WORD-STOP-WORD-STOP-NUM

"The vacancy rate of 12% suggests a markdown of $800K"
 → STOP-WORD-WORD-STOP-NUM-WORD-STOP-WORD-STOP-NUM
```

Same structure, different words. If thousands of outputs share the same fingerprint, the dataset has structural monoculture — the model learns the template, not the reasoning.

### Shannon Entropy (Normalized)

All entropy values are normalized to [0, 1]:
- **1.0** = perfectly uniform distribution (every word/bigram/structure appears equally)
- **0.0** = single value repeated (zero diversity)

Normalization means you can compare across datasets of different sizes.

## Python API

```python
from dataset_entropy import entropy_report

report = entropy_report("train.jsonl")
print(report["health_score"])        # 42
print(report["health_grade"])        # "WEAK"
print(report["vocab_entropy"])       # 0.5787
print(report["structure_concentration_top10"])  # 0.584
```

## Requirements

- Python 3.8+
- Zero external dependencies (stdlib only: `json`, `math`, `re`, `collections`)

## Links

- **Swarm & Bee**: [swarmandbee.ai](https://swarmandbee.ai)
- **HuggingFace**: [SwarmandBee](https://huggingface.co/SwarmandBee)
- **GitHub**: [SudoSuOps](https://github.com/SudoSuOps)
- **Discord**: [Swarm & Bee](https://discord.gg/sHXNzNhscc)

## License

MIT License. Use it, fork it, ship better models.
