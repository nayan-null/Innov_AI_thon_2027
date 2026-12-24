# Small-model puzzle reasoning: approach, ablations, error analysis, compute

Qwen3-1.7B (1,720,574,976 parameters), LoRA fine-tuned on worked solutions, run
offline through vLLM with self-consistency voting.

## 1. Approach

The difficulty is not that a 1.7B model cannot reason at all, but that it has
little practice at the particular kinds of reasoning these puzzles need. The
starter kit supplies 50,000 worked solutions at difficulty 1-3 over eight
families, which is exactly the material for that. It supplies nothing above
difficulty 3 and nothing outside those eight families, and the score is
`seen^0.3 x harder^0.3 x unseen^0.4` -- so 70% of it rests on puzzles the kit
does not contain. We wrote generators to fill that gap.

**Every generated puzzle is solved twice, independently.** A family generates a
puzzle and a worked solution; a separate solver then recovers the answer from
the stored facts alone, without seeing the generator's answer or its trace. A
puzzle is kept only if that solver finds exactly one answer and the trace ends
in it. For the constraint families the solver is a brute-force search
(`puzzles/csp.py: all_solutions`); elsewhere it replays the walk, the date
arithmetic, the family tree, or the rule. Seventeen families are built this
way, at six difficulty levels each.

**The write-up is a deduction, not a search.** `puzzles/csp.py: explain` never
calls the solver: it filters one clue at a time and writes down each step, so
the trace shows reasoning a reader can follow. Every family writes each puzzle
in at least two styles, so the model does not learn one phrasing of one method.

**Ambiguity is designed out rather than hoped away.** A puzzle is rejected if a
second rule in an explicit rule list predicts a different answer (`series`,
`coding`), if a relation word is not unique under some allowed gender
assignment (`blood_relations`), if any single clue already answers the question
(checked exactly, by solving with that clue alone, wherever the search is small
enough), or -- in `odd_one_out` -- if some *other* item is the only one to have
a property, which reads as oddly as breaking a shared one.

**Inference** samples in rounds of 1, 4 and 8, stopping as soon as three
samples agree, writes valid output files before the model is loaded at all, and
starts no new work after 95 minutes. If vLLM will not start it falls back to
transformers at one sample per puzzle.

## 2. What was measured

All figures are family-averaged accuracy, as the official metric is, scored by
code checked against the organisers' `evaluate.py` (agreement on all 1,000 dev
solutions and on eighteen malformed-output cases).

### Fine-tuning, on our own held-out proxies

Run 1 trained on 24,000 generated rows over nine families at levels 1-5, before
the starter kit was available.

| Split | Base Qwen3-1.7B | Fine-tuned | Fine-tuned, vote(4) |
|---|---|---|---|
| `seen` (our levels 1-3) | 0.411 | **0.729** | **0.764** |
| `harder` (our level 6, never trained on) | 0.136 | **0.387** | -- |

Level 6 is never in the training data, so `harder` measures transfer to a
difficulty the model has not seen. It nearly tripled, which is the evidence
that the fine-tune taught more than the shape of a trace: a model that had only
learned the template would have gained on `seen` and stalled on `harder`.

Voting adds 3.5 points on `seen` for four times the generation. The first
tie-breaker is mean generated tokens per puzzle, so that trade is not free.

### On the organisers' own dev set

Our proxies turned out to flatter the model badly. Scored by the organisers'
`evaluate.py` on the kit's 1,000 labelled dev puzzles, run 1 -- which was
trained only on our own generated rows, before the kit was available -- reaches
**0.269** family-averaged accuracy, against **0.729** on our own `seen` proxy.

| Family (kit's naming) | Accuracy |
|---|---|
| series | 0.464 |
| arith | 0.432 |
| scheduling | 0.304 |
| calendar | 0.248 |
| seating | 0.232 |
| blood | 0.184 |
| coding | 0.152 |
| direction | 0.136 |

The gap is the finding. Our generators teach the reasoning but not the
distribution: `direction` is one of our strongest families on our own puzzles
(0.78) and the weakest on theirs (0.136), because their direction items are
near enough a different task. Any number measured only on one's own generated
data should be read as an upper bound, not an estimate.

Splitting the 1,000 answers by what went wrong:

| Outcome | Share |
|---|---|
| Parsed but wrong | 69.5% |
| Correct | 26.9% |
| Unparseable for its answer type | 3.6% |
| No answer produced | 0% |

So this is a reasoning failure, not a formatting one: there is no cheap
recovery to be had, and the 3.6% unparseable are mostly wrong anyway (`4.05`
where the answer was `45`).

### Per family, fine-tuned, on our own proxies

| Family | `seen` | `harder` |
|---|---|---|
| arithmetic | 1.00 | 0.92 |
| blood_relations | 0.90 | 0.56 |
| series | 0.90 | 0.46 |
| direction | 0.78 | 0.30 |
| ranking | 0.76 | 0.30 |
| clock_calendar | 0.62 | 0.56 |
| scheduling | 0.62 | 0.22 |
| coding | 0.54 | 0.00 |
| seating | 0.44 | 0.16 |

## 3. Error analysis

**Where it fails is structured, not random.** The two weakest families,
`coding` and `seating`, fail for different reasons.

`coding` collapses completely at level 6 (0.00). Those items need a
position-dependent shift composed with a transform, and the model appears to
apply one of the two and stop. The trace it was trained on states both, so this
is a capacity limit rather than a gap in the data.

`seating` is the weakest on `seen` (0.44) despite having the most training rows
of any family in run 1. Its answers depend on a chirality convention -- facing
north your right is a higher seat, facing south a lower one, facing the centre
of a circle your left is clockwise -- and a model that mixes those up produces a
confidently wrong neighbour. This is the family where a small model is most
likely to be right about the reasoning and wrong about the direction.

`clock_calendar` barely improved (0.46 to 0.62 on `seen`, 0.42 to 0.56 on
`harder`), the smallest gain of any family. Its traces teach odd-day counting,
which is a multi-step arithmetic procedure; the model reproduces the procedure's
shape and makes arithmetic slips inside it.

**What the training loss did not tell us.** Final training loss was 0.044,
which on formulaic traces mostly measures how quickly the template was learned.
It is not a useful signal of reasoning: `seen` and `harder` differ by 34 points
at the same loss.

**Limits of this analysis.** It is drawn from our own generators' distribution.
The kit's wording differs from ours -- its arithmetic is cricket-themed and its
`scheduling` carries three attributes where ours carries two -- so these numbers
bound what the model does on puzzles like ours, not necessarily on theirs.

## 4. Compute

| Job | Hardware | Wall-clock | Card-hours |
|---|---|---|---|
| Speed test | 2 x Tesla T4 | 0.69 h | 1.4 |
| Training run 1 | 2 x Tesla T4 | 1.85 h | 3.7 |
| Evaluation (5 arms, 2,250 generations) | 1 x Tesla T4 | 0.44 h | 0.4 |

Two T4s are billed once as session wall-clock, not twice, which the budget
assumed and the quota confirmed.

Measured on the same hardware: LoRA trains 600-token rows at 1,672 tokens/s at
batch 8 per card, but batch 8 runs out of memory on 2,048-token rows (13.8 GB of
14.9 GB), so every run uses batch 4 with accumulation 8 for an effective batch
of 32. vLLM starts in 124 s and generates 868 output tokens/s at `max_tokens`
400; the transformers fallback manages 83, which is why it drops to one sample
per puzzle.

All data generation, scoring and testing runs on a laptop CPU: the 24,000-row
training set builds in 2 m 27 s, and the test suite is 450+ tests.

## 5. Submission mechanics

Checked against the organisers' own tools rather than our reading of them:

- `validate.py` on a real run over all 1,000 dev puzzles: **VALID**, 1,000 ids,
  no empty answers. Two defects were found this way and fixed -- our
  `generations.jsonl` lacked the `sample` field the validator requires, and
  answers were not capped at 64 characters. Every submission before that fix
  would have been rejected outright.
- `evaluate.py` against our own scoring: identical extraction and identical
  verdicts on all 1,000 dev solutions, and on eighteen malformed-output cases.
  Our extraction had been stricter than theirs -- they accept `Answer: 42` and
  `**Answer**: 42` in any case -- so output they would have marked correct was
  becoming an empty submission from us.
- Mean generated tokens per puzzle, the first tie-breaker: **1,264**, which is
  high because voting runs up to eight samples per unsettled puzzle.
- A 1,000-puzzle run takes about 55 minutes of the 120 allowed, start-up
  included.

## 6. What we would do with more time

- Measure on the kit's own dev set rather than only our proxies, and retrain on
  a mix of the kit's real wording and our harder levels.
- `coding` and `seating` are where the points are: both are below 0.55 on
  `seen` and near zero at level 6.
- The `unseen` term carries 40% of the score and the strongest lever on it is
  the number of distinct mechanisms in training, not the number of rows.
