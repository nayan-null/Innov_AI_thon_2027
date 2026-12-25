# Small-model puzzle reasoning: approach, ablations, error analysis, compute

Qwen3-1.7B (1,720,574,976 parameters), LoRA fine-tuned on worked solutions, run
offline through vLLM with self-consistency voting.

## 1. Approach

A 1.7B model can reason; what it lacks is practice at these particular kinds of
reasoning. The starter kit supplies 50,000 worked solutions at difficulty 1-3
over eight families -- exactly that practice -- and nothing above difficulty 3
or outside those eight families. The score is
`seen^0.3 x harder^0.3 x unseen^0.4`, so 70% of it rests on puzzles the kit does
not contain. We wrote generators to fill that gap.

**Every generated puzzle is solved twice, independently.** A family generates a
puzzle and a worked solution; a separate solver then recovers the answer from
the stored facts alone, without seeing the generator's answer or its trace. A
puzzle is kept only if that solver finds exactly one answer and the trace ends
in it. For the constraint families the solver is a brute-force search
(`puzzles/csp.py: all_solutions`); elsewhere it replays the walk, the date
arithmetic, the family tree, or the rule. Seventeen families are built this
way, at six difficulty levels each.

**The write-up is a deduction, not a search.** `explain` never calls the solver:
it filters one clue at a time and writes each step down, so the trace shows
reasoning a reader can follow. Every family writes each puzzle in at least two
styles, so the model does not learn one phrasing of one method.

**Ambiguity is designed out rather than hoped away.** A puzzle is rejected if a
second rule in an explicit rule list predicts a different answer (`series`,
`coding`), if a relation word is not unique under some allowed gender assignment
(`blood_relations`), if any single clue already answers the question, or -- in
`odd_one_out` -- if some *other* item is the only one with a property, which
reads as oddly as breaking a shared one.

**Inference** samples in rounds of 1, 4 and 8, stopping as soon as three
samples agree, writes valid output files before the model is loaded at all, and
starts no new work after 95 minutes. If vLLM will not start it falls back to
transformers at one sample per puzzle.

## 2. What was measured

Every figure is family-averaged accuracy, as the official metric is, produced by
running the real `solve.py` on a GPU and scoring with the organisers' own
`evaluate.py`.

### The ablation that matters

Three models, the same 1,000 dev puzzles, the same pipeline:

| Model | Trained on | dev accuracy |
|---|---|---|
| Qwen3-1.7B, untrained | -- | 0.350 |
| Run 1 | 24,000 of our generated rows, 9 families | **0.269** |
| Run 2 | 16,000 kit rows + 8,000 ours at levels 4-5 + 12,000 breadth, 15 families | **0.598** |

**Run 1 made the model worse than not training it at all**, by 8 points, in
seven of the eight families. This is the central result. Our generators produce
correct puzzles with correct solutions -- every one solved twice independently
-- and training on them still destroyed real accuracy, because the model learned
our trace template and our distribution and applied them where they do not fit.
On our own held-out proxies that same model looked excellent: 0.729. The gap
between 0.729 and 0.269 is the entire lesson.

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

The organisers' own baselines show what training on the kit alone costs: 0.245
zero-shot falling to 0.213 after kit-only SFT, with the note that it "hurts
unseen puzzle types". Our generators are the only source of difficulty 4+
material, or of any family outside the eight. So run 2 draws 44% from the kit
for the distribution, 22% from our levels 4-5 for difficulty, and 33% from
seven families the kit has never seen.

### The unseen term, and what the fine-tune paid for its gains

Dev accuracy is not the score. `dev.jsonl` holds exactly the eight families
`train.jsonl` holds -- we checked; the set difference is empty -- so every
number above speaks only to `seen`, which carries 0.3 of the three exponents.
The other 0.7 has to be estimated on our own material: fifteen families at the
trained levels for `seen`, the same fifteen above them for `harder`, and two
families held out of training entirely (`truth_tellers`, `syllogism`) for
`unseen`.

Run 2 scores 0.5424 against the untrained model's 0.5184 -- ahead by 2.4 points,
but only because gains on `seen` and `harder` outweigh giving up 25 points of
`unseen`, the term with the largest exponent. Had `unseen` merely held flat, run
2 would score 0.629. So we asked whether that trade was adjustable: a merged
model is `base + s * (fine-tune - base)`, and `train.merge --scale` produces any
`s` on that line by dividing `lora_alpha`, exactly and with no training at all.
All four points were scored in one session:

| scale | seen | harder | unseen | objective |
|---|---|---|---|---|
| 0.00 (untrained) | 0.531 | 0.275 | **0.820** | 0.5184 |
| 0.50 | 0.559 | 0.272 | **0.560** | 0.4506 |
| 0.75 | 0.657 | 0.345 | **0.580** | 0.5154 |
| 1.00 (run 2) | 0.660 | 0.417 | **0.570** | **0.5424** |

**`unseen` is a cliff at zero, not a slope.** Half the adapter costs the whole
25 points -- 0.560, as bad as the full fine-tune -- while returning only part of
`seen` and none of `harder`. Three independently merged models land within two
points of each other while the base sits 25 above all of them; that agreement
across three weight settings is why we read the drop as real rather than as
noise on 100 items.

So scale 1.0 dominates: any amount of the adapter pays the full `unseen` price,
and only the whole adapter collects the full benefit. Scale 0.5 scores below
doing nothing at all. **Run 2, merged whole, is the submission.** The shape
also argues about the cause -- a smooth loss would suggest the fine-tune
overwrote capability, while a cliff suggests a discrete behavioural change, the
model committing to the trained trace format and applying it where that format
does not fit. That is the mechanism that made run 1 worse than no training, and
it is a property of having been fine-tuned at all, not of how hard.

### Voting

Four-sample voting added 3.5 points to `seen` (0.729 to 0.764) for four times
the generation. It also drives the tie-breaker: mean tokens per puzzle fell from
1,264 for run 1 to 996 for run 2, a more accurate model reaching three-way
agreement sooner and skipping the later rounds.

## 3. Error analysis

**Where it fails is structured, not random.** The two weakest families,
`coding` and `seating`, fail for different reasons.

`coding` collapses at level 6 (0.00). Those items need a position-dependent
shift composed with a transform, and the model applies one of the two and stops.
Its training traces state both, so this is a capacity limit, not a data gap.

`seating` is weakest on `seen` (0.44) despite having the most training rows of
any family in run 1. Its answers turn on a chirality convention -- facing north
your right is a higher seat, facing south a lower one, facing a circle's centre
your left is clockwise -- and mixing those up yields a confidently wrong
neighbour: right about the reasoning, wrong about the direction.

`clock_calendar` improved least (0.46 to 0.62 on `seen`). Its traces teach
odd-day counting, a multi-step arithmetic procedure; the model reproduces the
procedure's shape and makes arithmetic slips inside it.

**The training loss carried no signal at all.** The two runs end at
practically the same place -- the mean loss over the last 10% of steps is 0.0441
for run 1 and 0.0446 for run 2, from near-identical curves starting at 2.43 --
and they are 33 points apart on the organisers' data, one of them below the
untrained model. Anyone selecting a checkpoint by validation loss on this kind
of data would have chosen wrongly with complete confidence. Only an end-to-end
score on the real distribution distinguished them.

**Limits of this analysis.** It is drawn from our own generators' distribution.
The kit's wording differs -- its arithmetic is cricket-themed, its `scheduling`
carries three attributes where ours carries two -- so these numbers bound what
the model does on puzzles like ours, not necessarily on theirs.

## 4. Compute

| Job | Hardware | Wall-clock | Card-hours |
|---|---|---|---|
| Speed test | 2 x Tesla T4 | 0.69 h | 1.4 |
| Training run 1 (24,000 rows, 750 steps) | 2 x Tesla T4 | 1.85 h | 3.7 |
| Training run 2 (36,000 rows, 1,125 steps) | 2 x Tesla T4 | 3.27 h | 6.5 |
| Evaluation on our proxies (5 arms) | 1 x Tesla T4 | 0.44 h | 0.4 |
| Dev runs: run 1, untrained base, run 2 | 1 x Tesla T4 | 0.92 / 0.85 / 0.52 h | 2.3 |
| Scale sweep, failed: `trl` absent in the eval environment, tested only where it was present | 1 x Tesla T4 | 0.42 h | 0.4 |
| Scale sweep, 4 scales x 3 proxies | 1 x Tesla T4 | 1.40 h | 1.4 |

Two T4s are billed once as session wall-clock, not twice, which the budget
assumed and the quota confirmed.

Measured on the same hardware: batch 8 runs out of memory on 2,048-token rows
(13.8 GB of 14.9), so every run uses batch 4 with accumulation 8 for an
effective batch of 32. vLLM starts in 124 s and generates 868 output tokens/s at
`max_tokens` 400; the transformers fallback manages 83, which is why it drops to
one sample per puzzle. All data generation, scoring and testing runs on a laptop
CPU, with 450+ tests.

## 5. Submission mechanics

Checked against the organisers' own tools, not our reading of them. `validate.py`
on a real 1,000-puzzle run: **VALID**, no empty answers. It caught two defects,
both fixed -- `generations.jsonl` lacked the `sample` field, and answers were
not capped at 64 characters; every submission before that fix would have been
rejected. `evaluate.py` agrees with our scoring on all 1,000 dev solutions and
eighteen malformed cases; ours had been the stricter, so output they would have
marked correct was becoming an empty submission from us. The run takes **31
minutes** of the 120 allowed and averages **996** tokens per puzzle, the first
tie-breaker.

## 6. What we would do with more time

- **Widen the `unseen` estimate.** It decides 40% of the score and rests on two
  held-out families. The limit is not item noise but family-to-family variance,
  since the split is macro-averaged over families: two families means averaging
  two numbers. The fix is more held-out families.
- **Attack the cliff, not its height.** The loss is not proportional to how much
  fine-tune is applied, so recovering it needs a different adapter rather than
  less of this one: mixed-format training so no single trace template is the
  only thing rewarded, a family held out of the loss to measure generalisation
  during training, and far fewer steps -- run 2 trained a full epoch and its
  loss was flat long before the end.
- `coding` and `seating` hold the `seen` points: both below 0.55, near zero at
  level 6.
