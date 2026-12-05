# Quipu, Mem0 and Hindsight on the same reader

Measured 2026-12-05. Every system built its memory from the same
conversations and its retrieved context was answered by the same reader
model and graded by the same judges. Nothing here is a published figure
from another team.

## What ran

- **Quipu**: the graph memory prototype (hierarchical memory on LatticeDB).
  It is research code and is not yet in the installable core.
- **Mem0**: open-source library 2.2.1, default pipeline, local Qdrant store.
- **Hindsight**: 1.3.1, embedded Postgres, its own embedder and reranker,
  recall at its "mid" budget.

All three used Claude Haiku 5.5 for their own model calls while building
memory. The reader was Claude Haiku 5.5 with one prompt for all systems.
Each system's context was cut to the same budget before the reader saw it:
8,000 tokens, and again at 1,000 tokens.

## Data

Four generated personas that no system had seen, 546 sessions and about
1.2 million tokens of conversation in total, with 470 questions:

- **253 questions of the LongMemEval types**: multi-session, temporal
  reasoning, knowledge update, single-session user, assistant and
  preference.
- **217 harder questions**: habits and when they stopped, plans that were
  dropped or collide, what a schedule or restriction rules out, how a fact
  stood at an earlier time, what else happened on a day.

The questions of the LongMemEval types were graded by the benchmark's
GPT-4o judge prompt. The harder questions were graded by Claude Sonnet
against the required elements of each answer.

## Results

Correct answers out of 470.

| | Quipu | Mem0 | Hindsight |
|---|---:|---:|---:|
| 8,000 tokens, all questions | 420 (89.4%) | 341 (72.6%) | 315 (67.0%) |
| 8,000 tokens, LongMemEval types (253) | 240 (94.9%) | 225 (88.9%) | 218 (86.2%) |
| 8,000 tokens, harder questions (217) | 180 (82.9%) | 116 (53.5%) | 97 (44.7%) |
| 1,000 tokens, all questions | 323 (68.7%) | 246 (52.3%) | 233 (49.6%) |
| 1,000 tokens, LongMemEval types (253) | 180 (71.1%) | 175 (69.2%) | 159 (62.8%) |
| 1,000 tokens, harder questions (217) | 143 (65.9%) | 71 (32.7%) | 74 (34.1%) |

Cost and time to build memory for one persona (about 137 sessions,
300,000 tokens), measured:

| | Quipu | Mem0 | Hindsight |
|---|---:|---:|---:|
| Model cost | $0.48 | $1.51 | $2.75 |
| Wall time | not measured | 1.7 hours | 2.1 hours |
| Model calls per question | 2 small | none | none |

## Limits of this comparison

- **The harder questions come from Quipu's own generator** and test
  structures Quipu builds. The questions of the LongMemEval types are the
  more neutral figure.
- **At 1,000 tokens the lead on LongMemEval types is within noise.** Two
  builds of Quipu on the same data differ by about 3 points.
- **Mem0 and Hindsight ran on their defaults** with Haiku in place of their
  usual model. Hindsight returns more than 8,000 tokens at its "mid"
  budget, and the cut dropped about 40% of it. Mem0 was given each
  session's date through its metadata and prompt, which its authors' own
  harness does differently.
- **Four personas, one build per system.**
- **Quipu makes two small model calls per question** before the reader;
  the other two make none, which the scores do not show.
- Two of Quipu's notes (how a fact stood at a time, what shares a day) were
  developed on four other personas after the first run of this comparison;
  the figures above are from these four, which were not read while
  developing them. Before those notes Quipu scored 414 at 8,000 tokens and
  308 at 1,000.
