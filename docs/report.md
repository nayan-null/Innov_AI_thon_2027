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

Every figure is family-averaged accuracy, as the official metric is, produced by
running the real `solve.py` on a GPU and scoring the result with the
organisers' own `evaluate.py`. Our scoring code agrees with theirs on all 1,000
dev solutions and on eighteen malformed-output cases.

### The ablation that matters

Three models, the same 1,000 dev puzzles, the same pipeline:

| Model | Trained on | dev accuracy |
|---|---|---|
| Qwen3-1.7B, untrained | -- | 0.350 |
| Run 1 | 24,000 of our generated rows, 9 families | **0.269** |
| Run 2 | 16,000 kit rows + 8,000 ours at levels 4-5 + 12,000 breadth, 15 families | **0.598** |

**Run 1 made the model worse than not training it at all**, by 8 points, in
seven of the eight families. This is the central result of the whole exercise.
Our generators produce correct puzzles with correct solutions -- every one is
solved twice independently -- and training on them still destroyed real-world
accuracy, because the model learned our trace template and our distribution and
then applied that template to puzzles it does not fit. On our own held-out
proxies the same model looked excellent: 0.729. The gap between 0.729 and 0.269
is the entire lesson.

Adding the organisers' own 16,000 rows -- 44% of the mix -- turned an 8-point
regression into a 25-point gain:

| Family | Untrained | Run 1 | Run 2 | Run 2 vs untrained |
|---|---|---|---|---|
| arith | 0.680 | 0.432 | 0.808 | +0.128 |
| blood | 0.288 | 0.184 | 0.808 | **+0.520** |
| direction | 0.232 | 0.136 | 0.712 | **+0.480** |
| series | 0.504 | 0.464 | 0.736 | +0.232 |
| coding | 0.168 | 0.152 | 0.400 | +0.232 |
| seating | 0.216 | 0.232 | 0.424 | +0.208 |
| scheduling | 0.312 | 0.304 | 0.472 | +0.160 |
| calendar | 0.400 | 0.248 | 0.424 | +0.024 |

Every family improved over the untrained model. The two largest gains,
`blood` and `direction`, are the families where our own wording differed most
from theirs, which is consistent with the diagnosis: what the model lacked was
their distribution, not reasoning practice.

### Why the mix is a mix

The kit's `train.jsonl` covers difficulty 1-3 over eight families and nothing
else. The score is `seen^0.3 x harder^0.3 x unseen^0.4`, so 70% of it concerns
puzzles the kit does not contain, and the organisers' own baselines show what
training on it alone costs: 0.245 zero-shot falling to 0.213 after kit-only
SFT, with the note that it "hurts unseen puzzle types". Our generators are the
only source of difficulty 4+ material, and of any family outside the eight. So
run 2 draws 44% from the kit for the distribution, 22% from our levels 4-5 for
difficulty, and 33% from seven families the kit has never seen.

### The unseen term, and what the fine-tune paid for its gains

Dev accuracy is not the score. `dev.jsonl` holds exactly the eight families
`train.jsonl` holds -- we checked; the set difference is empty -- so every
number above speaks only to `seen`, which carries 0.3 of the three exponents.
The other 0.7 has to be estimated on our own material: fifteen families at the
trained levels for `seen`, the same fifteen above them for `harder`, and two
families held out of training entirely (`truth_tellers`, `syllogism`) for
`unseen`.

| Model | seen | harder | unseen | objective |
|---|---|---|---|---|
| Qwen3-1.7B, untrained | 0.531 | 0.275 | **0.820** | 0.5184 |
| Run 2 | 0.660 | 0.417 | **0.570** | **0.5424** |

Run 2 is ahead by 2.4 points, but it bought `seen` and `harder` by giving up 25
points of `unseen` -- the term with the largest exponent. The untrained model
is markedly better at puzzle types it was never shown. Had `unseen` merely held
flat, run 2 would score 0.629.

So we asked whether the trade was adjustable. A merged model is
`base + s * (fine-tune - base)`, and `train.merge --scale` produces any `s` on
that line by dividing `lora_alpha`, which is exact to float round-off and needs
no training at all. If the regression were a matter of degree, some `s` below 1
would keep most of the gains and return some of the loss. All four points were
scored in one session, on all three proxies:

| scale | seen | harder | unseen | objective |
|---|---|---|---|---|
| 0.00 (base) | 0.531 | 0.275 | **0.820** | 0.5184 |
| 0.50 | 0.559 | 0.272 | **0.560** | 0.4506 |
| 0.75 | 0.657 | 0.345 | **0.580** | 0.5154 |
| 1.00 (run 2) | 0.660 | 0.417 | **0.570** | **0.5424** |

**`unseen` is a cliff at zero, not a slope.** Half the adapter costs the whole
25 points -- 0.560, as bad as the full fine-tune -- while returning only part
of `seen` and none of `harder`. Three independently merged models land within
two points of each other (0.560, 0.580, 0.570) while the base sits 25 points
above all of them; that agreement across three different weight settings is
why we read the drop as real and not as noise on 100 items.

The practical consequence is that scale 1.0 dominates. Any amount of the
adapter pays the full `unseen` price, so the only rational choice is to collect
the full `seen` and `harder` benefit: 0.5 and 0.75 are the worst of both worlds,
and 0.5 scores below doing nothing at all. **Run 2, merged whole, is the
submission.**

The shape also says something about the cause. A loss that scaled smoothly with
`s` would suggest the fine-tune simply overwrote capability. A cliff suggests a
discrete behavioural change -- the model commits to the trained trace format and
applies it to puzzles that format does not fit -- which is the same mechanism
that made run 1 worse than no training, and which the organisers' own note
about kit-only SFT hurting unseen types describes. It is a property of having
been fine-tuned at all, not of how hard.

### Voting

On our own proxies, four-sample voting added 3.5 points to `seen` (0.729 to
0.764) for four times the generation. It also interacts with the tie-breaker:
the mean generated tokens per puzzle fell from 1,264 for run 1 to 996 for run
2, because a more accurate model reaches three-way agreement sooner and skips
the later rounds.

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

**The training loss carried no signal at all.** The two runs end at
practically the same place -- the mean loss over the last 10% of steps is 0.0441
for run 1 and 0.0446 for run 2, from near-identical curves starting at 2.43 --
and they are 33 points apart on the organisers' data, one of them below the
untrained model. Anyone selecting a checkpoint by validation loss on this kind
of data would have chosen wrongly with complete confidence. Only an end-to-end
score on the real distribution distinguished them.

**Limits of this analysis.** It is drawn from our own generators' distribution.
The kit's wording differs from ours -- its arithmetic is cricket-themed and its
`scheduling` carries three attributes where ours carries two -- so these numbers
bound what the model does on puzzles like ours, not necessarily on theirs.

## 4. Compute

| Job | Hardware | Wall-clock | Card-hours |
|---|---|---|---|
| Speed test | 2 x Tesla T4 | 0.69 h | 1.4 |
| Training run 1 (24,000 rows, 750 steps) | 2 x Tesla T4 | 1.85 h | 3.7 |
| Training run 2 (36,000 rows, 1,125 steps) | 2 x Tesla T4 | 3.27 h | 6.5 |
| Evaluation on our proxies (5 arms) | 1 x Tesla T4 | 0.44 h | 0.4 |
| Dev run, run 1 | 1 x Tesla T4 | 0.92 h | 0.9 |
| Dev run, untrained base | 1 x Tesla T4 | 0.85 h | 0.9 |
| Dev run, run 2 | 1 x Tesla T4 | 0.52 h | 0.5 |
| Scale sweep, failed on a missing package | 1 x Tesla T4 | 0.42 h | 0.4 |
| Scale sweep, 4 scales x 3 proxies | 1 x Tesla T4 | 1.40 h | 1.4 |

Two T4s are billed once as session wall-clock, not twice, which the budget
assumed and the quota confirmed.

The failed sweep is listed because it was avoidable: `train.merge` reached a
four-line helper through `train.sft`, which imports the trainer, and the
evaluation environment installs no `trl`. It had been tested locally in a
virtualenv that happened to have `trl`, so the test proved nothing about the
environment it would actually run in. The helper now lives in `train.runlog`,
and a test asserts `trl` stays out of `sys.modules` after importing
`train.merge`. Cost: 25 minutes of a 30-hour weekly quota.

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

- **Widen the `unseen` estimate.** It rests on two held-out families and 100
  items, and it decides 40% of the score. Item noise is not the limit --
  family-to-family variance is, because the split is macro-averaged over
  families, so two families means averaging two numbers. The fix is more
  held-out families, which means either writing them or holding more back from
  training; both cost more than a rescaled merge does.
- **Attack the cliff rather than its height.** The scale sweep shows the
  `unseen` loss is not proportional to how much fine-tune is applied, so
  recovering it needs a different adapter, not less of this one. The things
  worth trying are mixed-format training (so no single trace template is the
  only thing rewarded), holding out a family from the loss to measure
  generalisation during training rather than after, and far fewer steps -- run 2
  trained a full epoch and its loss was flat long before the end.
- `coding` and `seating` are where the `seen` points are: both are below 0.55
  and near zero at level 6.
- The strongest lever on `unseen` is likely the number of distinct mechanisms in
  training, not the number of rows; run 2 has fifteen families and the mix was
  not designed to maximise that count.
