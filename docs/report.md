# Small brain, big reasoning: technical report

We fine-tuned Qwen3-1.7B (1,720,574,976 parameters) with LoRA on worked puzzle
solutions. On the organisers' 1,000 dev puzzles, accuracy rises from **0.350** to
**0.598**. The gain is not free: on puzzle types it never saw in training, our
model does worse than the untrained one, and we measured how much.

## 1. Approach

The starter kit has 50,000 worked solutions, but only for eight families at
difficulty 1-3. The score is `seen^0.3 x harder^0.3 x unseen^0.4`, so 70% of the
weight is on puzzles the kit does not contain. The organisers' own baseline shows
the risk: fine-tuning on the kit alone lowers the objective from 0.245 to 0.213.
So we wrote generators for harder and different puzzles, and mixed the sources:

| Rows | Source | Aimed at |
|---|---|---|
| 16,000 | kit `train.jsonl`, 2,000 per family, difficulty 1-3 | seen |
| 8,000 | our generators for the same eight families, levels 4-5 | harder |
| 12,000 | seven families the kit does not have, levels 1-5 | unseen |

**Every generated puzzle is solved twice.** The generator writes a puzzle and its
worked solution. A separate solver then recovers the answer from the stored facts,
without seeing the generator's answer. For seating-type puzzles this is a
brute-force search; for others it replays the walk, the dates or the rule. We keep
a puzzle only if exactly one answer exists and the worked solution ends in it.

**The solution text is a deduction, not a search.** It applies one clue at a time
and writes each step down, which is the behaviour we want the model to learn.
Puzzles with a second valid reading are rejected: for example, a series is dropped
if another rule in our list also fits it but predicts a different next term.

**Training.** LoRA rank 64 on all attention and MLP projections, learning rate
1e-4 with cosine decay, effective batch 32, one epoch (1,125 steps), then merged
to fp16.

**Inference.** vLLM, temperature 0.6, thinking mode off. Each puzzle gets four
samples, and four more if fewer than three agree. The most common answer wins.

## 2. Ablations

### What the model is trained on

All three models ran the real `solve.py` on the same dev puzzles, scored with the
organisers' `evaluate.py`.

| Family | Untrained | Run 1: only our puzzles | Run 2: the mix (submitted) |
|---|---|---|---|
| arith | 0.680 | 0.432 | **0.808** |
| blood | 0.288 | 0.184 | **0.808** |
| direction | 0.232 | 0.136 | **0.712** |
| series | 0.504 | 0.464 | **0.736** |
| scheduling | 0.312 | 0.304 | **0.472** |
| calendar | 0.400 | 0.248 | **0.424** |
| seating | 0.216 | 0.232 | **0.424** |
| coding | 0.168 | 0.152 | **0.400** |
| **Mean** | 0.350 | 0.269 | **0.598** |

**Run 1 was worse than no training.** It used 24,000 correct puzzles from our own
generators, covering all eight kit families plus one more. On fresh puzzles from
those same generators it scored 0.729, up from 0.411. On the organisers' puzzles
it lost 8 points. Our reading is that it learned our wording more than
the reasoning. Had we tested only on our own data, we would have submitted it.

**Training loss did not warn us.** Both runs finish with almost the same loss
(0.0441 and 0.0446, averaged over the last 10% of steps), yet they are 33 points
apart on dev.

### What fine-tuning costs on unseen types

Dev has only the eight kit families, so it says nothing about the other two
splits. We estimate those with our own puzzles: level 6, which is never trained
on, for `harder`, and two families kept out of training, `syllogism` and
`truth_tellers`, for `unseen`.

A LoRA merge can also be partial: `base + s x (fine-tuned - base)`. We tried
several values of `s`, to see if a weaker merge keeps the gains and loses less on
`unseen`. This needs no extra training. One sample per puzzle:

| Scale `s` | seen | harder | unseen | Objective | `syllogism` | `truth_tellers` |
|---|---|---|---|---|---|---|
| 0 (untrained) | 0.531 | 0.275 | **0.820** | 0.518 | 0.94 | 0.70 |
| 0.5 | 0.559 | 0.272 | 0.560 | 0.451 | 0.90 | 0.22 |
| 0.75 | 0.657 | 0.345 | 0.580 | 0.515 | 0.90 | 0.26 |
| 1 (submitted) | **0.660** | **0.417** | 0.570 | **0.542** | 0.76 | 0.38 |

- **The full merge is best**, so that is what we submit. Half strength is worse
  than not training at all.
- **`unseen` falls 25 points**, and a weaker merge does not win it back. The two
  families behave differently: `syllogism` falls only at full strength, while
  `truth_tellers` collapses even at half strength.
- **A likely reason is shorter reasoning.** On `truth_tellers` the untrained model
  writes about 2,360 characters, testing one assumption after another. At half
  strength it writes 1,180. Our training solutions are short, direct deductions,
  and that habit does not suit a puzzle that needs cases tried.
- **The overall lead is small.** 2.4 points is about the size of the error from
  only 100 `unseen` puzzles. Counting only the eight official families in `seen`
  and `harder`, the lead is 6.3 points (0.519 against 0.456).

### Voting

On dev, voting scores 0.598 against 0.559 for the first sample alone. The families
with long chains of steps gain most: seating +0.128 and scheduling +0.112.
Arithmetic gains nothing. Stopping early keeps the cost to 996 tokens per puzzle.

## 3. Error analysis

These are the submitted model's 1,000 dev puzzles.

**It usually knows when it is right.** Agreement between samples predicts accuracy:

| Vote | Puzzles | Accuracy |
|---|---|---|
| All four agree | 457 | 0.919 |
| Three of four agree | 162 | 0.463 |
| Fewer, so eight samples taken | 381 | 0.270 |

The extra samples go to the right puzzles but seldom rescue them.

**It often finds the right answer and then outvotes it.** At least one sample is
correct for 80% of seating puzzles, but the vote is right on 42%. For scheduling it
is 78% against 47%, and for calendar 74% against 42%. Choosing between samples is
a bigger opportunity there than generating more. Coding is different: no
sample is right on half the puzzles, so the method itself is missing.

**The method is usually right and one step is wrong.** We read nine failures, three
each from calendar, seating and coding. The model follows the kit's method closely and then
slips once:

- *calendar*: adds 17 + 30 + 10 and gets 47, or moves 18:50 forward by 1 h 15 min
  to 19:05. Every later step is consistent with the slip.
- *seating*: places someone in a seat that breaks a clue it has just cited, and
  never goes back to check.
- *coding*: says a code word is "the only one common" to two phrases when two are.
  When its first guess at a number rule fails, it invents a formula to fit instead
  of trying the next rule.

**Difficulty matters steadily.** Accuracy is 0.703, 0.609 and 0.508 at difficulty 1,
2 and 3. On our level 6 puzzles, coding scores zero, trained or not.

**Some skills got worse.** On our own easy `series` puzzles accuracy fell from 0.84
to 0.38, although the kit's series rose from 0.504 to 0.736. The model now leans
towards the kit's kinds of series.

## 4. Compute

Everything ran on Kaggle's free Tesla T4s. Data generation and tests ran on a
laptop.

| Job | GPUs | Session hours |
|---|---|---|
| Hardware and speed test | 2 | 0.69 |
| Training run 1 (24,000 rows) | 2 | 1.85 |
| **Training run 2, submitted (36,000 rows)** | 2 | **3.3** (6.58 GPU-hours) |
| Dev set: run 1, untrained, run 2 | 1 | 0.92 + 0.85 + 0.52 |
| Proxies and scale sweep, including one failed session | 1 | about 3.2 |

The run 2 dev session took 31 minutes for 1,000 puzzles, including installation, so
about 2,000 hidden puzzles should fit well within 120 minutes. `solve.py` also
stops starting new work at 95 minutes. The kit's `validate.py` accepts its output.

## 5. Limits and next steps

- Our `unseen` estimate uses two families, so it is rough. More held-out families
  would make every decision here safer.
- We would mix in longer, case-by-case solutions, to test whether that protects
  `unseen`.
- We would train the model to check a placement against the clues before moving on,
  since most errors we read are single unchecked steps.

## 6. Data, models and tools used

**Model:** Qwen/Qwen3-1.7B (Apache-2.0). **Data:** the starter kit's `train.jsonl`
(16,000 rows) and our own generators (20,000 rows); `dev.jsonl` for evaluation only.
No external dataset, and no language model was sampled for training text. **AI
tools:** Claude Code (Anthropic) wrote most of the code, including the generators,
and helped with experiments and documentation. **Libraries:** vLLM, PyTorch,
transformers, peft, TRL, datasets, accelerate.
