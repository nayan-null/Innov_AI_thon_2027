# Win by training breadth, protecting generalisation

The best-supported plan is to fine-tune **Qwen3-1.7B** on about 50,000 short, solver-verified solutions that span as many puzzle families as you can build well, stop training on the evidence of held-out families, and answer by majority vote over 4 to 8 samples. Add a short reinforcement-learning run (GRPO) only if a pilot beats the supervised model. The reason is the scoring formula: at plausible scores, ten extra points on unseen puzzle types are worth about three times ten extra points on harder ones. The main caveat is that **no study found shows that adding puzzle families through supervised fine-tuning (SFT) alone raises single-answer accuracy on truly unseen families**. The good evidence for breadth comes from reinforcement learning on far larger budgets. So treat breadth as a strong bet and test it yourself by Day 3; that test also earns "Insight" marks. The whole plan needs an estimated 26 GPU-hours, inside one 30-hour Kaggle week. Nothing here has been run: the recipe, data mix and local test sets are untested proposals, and the hidden puzzle types are unknown.

**How to read the numbers.** *Measured* means reported by the cited source. *Vendor* means a model maker's own figure. *Estimate* means arithmetic in this report or the notes. *Judgement* means a threshold I chose. "Brief" is the local `problem_statement.txt`.

## Unseen puzzle types decide the score

The objective is seen^0.3 × harder^0.3 × unseen^0.4, and the untrained Qwen3-1.7B scores about 0.25 (Brief §8). The scores below are invented to show the trade-offs.

| Seen | Harder | Unseen | Objective | Change from row 1 |
|---:|---:|---:|---:|---:|
| 0.90 | 0.60 | 0.25 | 0.477 | – |
| 0.95 | 0.60 | 0.25 | 0.485 | +0.008 |
| 0.90 | 0.70 | 0.25 | 0.500 | +0.023 |
| 0.90 | 0.60 | 0.35 | 0.546 | **+0.069** |
| 0.95 | 0.70 | 0.05 | 0.267 | −0.210 |

The last row is the trap: a specialist that forgets how to handle new puzzles falls back almost to the baseline. The provided 50,000 rows cover only 8 families, so training on all of them pushes in that direction.

### What the breadth evidence actually shows

The research notes disagreed on this point, so I opened the key papers. Two terms matter. *pass@1* is ordinary single-answer accuracy. *pass@64* counts a puzzle as solved if any of 64 attempts is right, which the competition does not reward.

| Study | Training | Were test families unseen? | Metric | Result |
|---|---|---|---|---|
| [RLVE](https://arxiv.org/abs/2511.07317) | RL; 1.5B and 7B models; 1, 4, 16, 256 environments | **Yes**, 50 excluded environments | One sample per problem | 256 beat 16 for all four models. For one 1.5B model I read about 25, 32, 35 and 42% off the plot |
| [Diverse SFT Traces](https://arxiv.org/abs/2609.33780), Fig. 10 | **SFT only**, Qwen3-1.7B, 2 to 92 tasks | Different benchmark; I found no family-overlap audit | pass@64 | About 16.7% to 23%, on only 93 problems. **pass@1 stays below 10% at every size** (read from shading) |
| Same paper, Fig. 3a | SFT then RL | **No**, 125 in-domain problems | pass@64 | 35.2% (12 teachers), 28.0% (1 teacher), 12.8% (no SFT) |
| [Abstract grid study](https://arxiv.org/abs/2610.08680) | SFT, Qwen3-1.7B, 60 to 193 generators | **No**, the 50 test generators were shared across all training sizes | Exact match | 39.3% to 51.6%; the paper reports no unseen-generator result |
| [ReSyn](https://arxiv.org/abs/2602.20117) | RL, 7B, equal total rows | Partly; benchmark subtasks helped seed the topic keywords | Mean over 4 | 25 / 100 / 400 environments: 71.2 / 69.9 / 75.2 |
| [Reasoning Gym RL card](https://huggingface.co/MauroPello/Qwen3-1.7B-RL-final) | GRPO, Qwen3-1.7B | Yes, per its author | Accuracy (self-reported) | Held-out tasks 37.9% to 40.3%; validation split 35.3% to 50.5% |

This changes three claims in the notes. The 35.2 / 28.0 / 12.8 comparison was presented as general puzzle evidence, but it covers families used in the RL stage. The grid study shows better learning of *seen* families, not transfer. The "most relevant" SFT scaling result is real, but it is about coverage. A model that is right once in 64 tries gains nothing from voting, because voting returns the most common answer.

There is also counter-evidence. [OpenThoughts](https://arxiv.org/abs/2506.04178) found that the best one or two question sources beat mixing 8 or 16. It varied sources within a domain rather than task types, so it argues against poor generators more than against new families.

**My conclusion:** breadth is still the best lever, because the cleanest unseen-family test supports it and no alternative has better evidence. Confidence is moderate for RL and low for SFT alone. Expect gains of a few points rather than a transformation, and build no generator you would not trust.

## Qwen3-1.7B is the right base model

| Model | Counted size | Case for | Case against |
|---|---:|---|---|
| **Qwen3-1.7B** | 1.72B | ZebraLogic 63.2 with thinking (vendor); Apache-2.0; native on the server stack | Everyone has it; 12.8 without thinking |
| LFM3-1.7B | 1.73B | AIME 2025 73.7, IFEval 96.7 (vendor) | Not in the server's software versions |
| Qwen3.5-2B, text only | 1.88B | Better on several proxies | Over 2.0B unless the vision part is removed; loops; half-precision risk |
| MiniCPM5-1B | 1.08B | Fast; BBH 71.9 (vendor) | Less capacity |

The logic scores come from the [Qwen3 report](https://arxiv.org/pdf/2505.09388), the LFM3 scores from [Liquid AI's report](https://arxiv.org/pdf/2612.00514), and the MiniCPM5 score from [OpenBMB's results](https://raw.githubusercontent.com/OpenBMB/MiniCPM/main/assets/minicpm5/public_leaderboard_en.png).

The notes call LFM3 "probably the highest ceiling". I would not act on that. The server lists transformers 5.19 and vLLM 0.32 (Brief, Appendix B), while Liquid says LFM3 [needs vLLM 0.34](https://docs.liquid.ai/lfm/inference/vllm). Its scores are vendor-only, and its own card says it is [not recommended for complex multi-step reasoning](https://huggingface.co/LiquidAI/LFM3-1.7B). Consider it only if the organisers confirm the upgrade in writing and a second person has spare GPU quota.

The drop from 63.2 to 12.8 suggests that Qwen3's logic skill depends on writing its reasoning out. Untrained thinking is too long for this contest, though. On knights-and-knaves puzzles, untrained Qwen3-1.7B scored [0.85 with 8K tokens but 0.44 with 2K](https://arxiv.org/abs/2602.22495) (measured). Your cap is 1,024. The training job is therefore to **keep the reasoning and make it short**. Choose one chat mode on Day 1, thinking or non-thinking, and use it for every training row and every inference call.

## Data: many families, one consistent trace length

### Proposed mix (untested)

| Bucket | Rows | Notes |
|---|---:|---|
| Given 8 families, levels 1–3 | 12,500 | Balanced; shorten long solutions |
| Same 8 families, harder (levels 4–5) | 12,500 | Own generators; keep level 6 for testing only |
| New exam-style families | 17,500 | About 25 families × 700; solo teams build 12 with more rows each |
| Borrowed generators | 5,000 | About 12 tasks from [Reasoning Gym](https://github.com/open-thought/reasoning-gym) (Apache-2.0) and [SynLogic](https://github.com/MiniMax-AI/SynLogic) (MIT) |
| Licensed human-written problems | 2,500 | [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (MIT), [AQuA-RAT](https://huggingface.co/datasets/deepmind/aqua_rat) (Apache-2.0) |
| **Total** | **50,000** | About 600 tokens each, prompt included (estimate) |

Build these families first: ranking and ordering, truth-tellers, syllogisms, inequalities, floor and grid puzzles, Venn counting, input-output machines, data sufficiency, odd-one-out and analogy, object tracking, cubes and dice, and age or coin puzzles. They recur in [coaching-site exam syllabi](https://byjus.com/bank-exam/ibps-po-prelims-reasoning-ability-syllabus) and in [BBH](https://github.com/suzgunmirac/BIG-Bench-Hard). That makes them plausible guesses, not predictions of the hidden test.

Every generator needs an independent solver that proves there is exactly one answer. When LLM agents wrote puzzle families in [SSLogic](https://arxiv.org/abs/2602.13218), half the failures were implementation bugs and 43% were unsolvable tasks (measured). Hand-read about 20 items per family.

**Licences.** Avoid the released [Enigmata data](https://huggingface.co/datasets/BytedTsinghua-SIA/Enigmata-Data), the [knights-and-knaves data](https://huggingface.co/datasets/K-and-K/knights-and-knaves) and [CLUTRR](https://github.com/facebookresearch/clutrr/blob/main/LICENSE), which are all non-commercial. Write your own versions.

### Trace length

The notes gave three different targets: a median of 150–400, a median of 300–500, and "finish within about 700". This report uses one everywhere: **median about 300 tokens, 90% under 600, hard maximum 800**. That fits the training estimate below and leaves room under the cap. For inference I budget 400 tokens per sample, because harder puzzles run longer.

Generate traces from the solver as ordered deductions, not search logs. They cost nothing and each step is correct by construction. Writing them short from the start matters: students trained on natively short reasoning [learned to be concise](https://arxiv.org/abs/2606.21704), while those trained on compressed long reasoning still rambled. Write two to four solution styles per family, such as elimination, case split and working backwards. Choosing varied over similar solution routes raised Qwen3-1.7B's pass@1 after RL [from 2.7 to 10.5 at 50,000 rows](https://arxiv.org/abs/2609.33780). That is one run, with a 16,384-token cap and test environments that were in the RL pool, so it is encouraging rather than conclusive.

If you use a teacher model, use it mainly to reword prompts. Open-weight Qwen teachers are [Apache-2.0](https://huggingface.co/Qwen/Qwen3-32B), and the DeepSeek API [expressly permits distillation](https://cdn.deepseek.com/policies/en-US/deepseek-terms-of-use.html). OpenAI, Anthropic and Gemini terms restrict training competing models, so avoid them for training text.

### Local test sets

| Proxy | Contents | Used for |
|---|---|---|
| Seen | `dev.jsonl`, plus 400 reworded items | Every checkpoint |
| Harder | 8 families × 50 items at untouched level 6 | Every checkpoint |
| Unseen, rotating | 8 new families × 50, held out by whole mechanism | Pilots only; folded into the final data |
| Unseen, permanent | 4 lower-priority families × 50, never trained on | Final go/no-go |
| External | 300 items from BBH logic and [RiddleBench](https://huggingface.co/datasets/ai4bharat/RiddleBench) | Sanity check only |

Group families by mechanism before splitting: zebra, floor and scheduling puzzles are near-duplicates in logic. The permanent four (for example Josephus, weighing, boolean circuits, custom operators) resolve a conflict in the notes, which wanted both a clean unseen test and every family in the final run. With 400 items near 50% accuracy the 95% margin is about ±5 points, and with 200 it is about ±7. Compare models on the same items and ignore smaller gaps. BBH may already be in Qwen's pretraining data, so do not tune on it.

## Training: finish SFT first, let GRPO earn its place

### SFT (the submission you can rely on)

- **Setup (starting values):** TRL with LoRA rank 64 on attention and MLP layers, learning rate 1e-4, at most one epoch, all families mixed. These follow [a small-model study](https://arxiv.org/abs/2606.05988) that used the same rank and rate.
- **Precision:** the T4 has no bf16 support. Use fp16 autocast with trainable weights in fp32.
- **Mix families, never train them in sequence.** On a 1.5B model, sequential SFT cut logic [from 31 to 9, while mixed SFT gave 34](https://arxiv.org/abs/2608.03573) (measured).
- **Stop on unseen-proxy score, not loss.** Out-of-distribution accuracy often [peaks early and then falls](https://arxiv.org/abs/2509.12235) while ordinary loss keeps improving (measured, 7B and 11B models). Evaluate about every 200 steps.
- **Vary the rules in the prompt.** With varied instructions plus written reasoning, SFT [handled changed rules well](https://arxiv.org/abs/2510.00237), while answer-only SFT collapsed. The study covers two tasks.

### GRPO (optional)

GRPO samples several answers per puzzle and reinforces the correct ones. It has the better evidence for generalisation, but the impressive results used budgets you do not have. RLVE runs took [roughly 350 to 1,500 H100-hours](https://arxiv.org/abs/2511.07317). The closest affordable match is a Qwen3-1.7B LoRA study with 4 prompts × 16 rollouts for 250 steps, or 16,000 generations. It raised held-out maths accuracy [from 37.5 to 41.6](https://arxiv.org/abs/2611.39369) with a 4,096-token cap. On a single Kaggle T4, a small GRPO run reached [15.5% with one seed and 25.5% with another](https://huggingface.co/ManyaKh-10/qwen2.5-1.5b-countdown-grpo-lora), so a single run proves little.

Use 4 prompts × 16 rollouts, 150–250 steps, a learning rate of 5e-6 to 1e-5, and the 1,024-token cap. Reward 1 for a correct answer by the official scorer, tapering from 800 to 1,024 tokens. Add no separate format reward: in that same T4 project it shortened the reasoning and cut accuracy to 9.5%. Train only on puzzles the SFT model solves sometimes, since a group that is all right or all wrong teaches nothing.

One correction to the notes: their "closest published recipe" merges two experiments. The 300-step, 2,048-token recipe was for [maths problems](https://arxiv.org/abs/2609.33780). The puzzle experiment used a full SFT epoch, a 16,384-token cap and 1,024 rollouts per step. Do not cite it as proof that a small puzzle recipe works.

### Compute budget (estimates)

| Item | Arithmetic | GPU-hours |
|---|---|---:|
| Setup, speed test, untrained baselines | – | 3.0 |
| Pilot SFT and evaluation | 10,000 rows × 600 tokens | 2.5 |
| Breadth ablation, three arms | 3 × 12,000 rows, 1.2 h each, plus evaluation | 4.5 |
| Trace-style ablation | One extra 12,000-row arm | 1.5 |
| Main SFT and evaluation | 30M tokens ÷ 1,620 tok/s = 5.1 h, plus 0.9 h | 6.0 |
| GRPO pilot and time-boxed run | 1.5 h + 4.5 h | 6.0 |
| Voting tests, timing, dry run | – | 2.5 |
| **Total** | | **26.0 of about 30** |

Kaggle offers two T4s, [about 30 hours a week](https://fastero.com/blog/kaggle-gpu) and [12-hour sessions](https://gpuperhour.com/blog/free-cloud-gpus-and-credits). Both figures come from secondary sources, so check your own account.

The SFT speed is the weakest number. It scales from [one QLoRA run](https://huggingface.co/maaz-319/motifforge-qwen3-1.7b) at about 900 tokens/s per T4 and assumes 1.8× from two cards. Another two-T4 run took [13,948 seconds for 9,600 examples](https://huggingface.co/pmrccs/qwen3-1.7b-tool-calling-v4) of unknown length; at that pace 50,000 rows would take about 20 hours. **Measure speed on Day 1, then set rows = tokens/s × 21,600 ÷ 600, capped at 50,000.** At 1,000 tokens/s that is 36,000 rows.

A full 250-step GRPO run is estimated at 3.5 to 7 hours, so the 4.5-hour box may end near 170 steps. SFT plus GRPO is about 10 hours of GPU time and can be re-run within one weekly quota, which matters because organisers re-run top teams' training. Teammates with their own accounts should spend extra hours on repeat seeds before new ideas.

### Software

| Component | Status |
|---|---|
| Server: Python 3.14, PyTorch 2.13, transformers 5.19, vLLM 0.32 | [Mutually compatible](https://pypi.org/project/vllm/0.32.0/); Qwen3 is native |
| TRL 1.20 with peft 0.22 | [Works with these versions](https://pypi.org/project/trl/); recommended |
| Unsloth (latest) | [Caps transformers at 5.18](https://pypi.org/project/unsloth/); separate environment only |
| verl 0.10 | [Needs Python below 3.13](https://pypi.org/project/verl/); skip |

Kaggle's base image differs from the server, so create a separate environment pinned to the server's versions. Submit merged, unquantised weights: an unmerged adapter counts towards the 2.0B limit.

## Inference: four votes, then eight where they disagree

Majority voting is the safest gain available. On maths, a 1.5B model rose [from 70.1% to 80.9% on GSM8K with 16 samples](https://arxiv.org/abs/2607.28576), and 8 samples already gave 79.3% (measured, under the same 1,024-token cap). The same model did *worse* when it picked its own best answer. No voting study on logic puzzles at this size was found.

| Average tokens per sample | Time for 8 samples, RTX 4000 Ada (central / cautious) | Time for 8 samples, one T4 (central / cautious) |
|---:|---:|---:|
| 300 | 34 / 49 min | 49 / 70 min |
| **400** | **47 / 68 min** | **67 / 96 min** |
| 500 | 61 / 88 min | 86 / 123 min |
| 700 | 92 / 131 min | 127 / 182 min |

These are estimates of generation time for 2,000 puzzles, scaled from [other cards' benchmarks](https://www.databasemart.com/blog/vllm-gpu-benchmark-a5000); add about 5 minutes for startup. No direct RTX 4000 Ada measurement was found. Eight samples are safe at 400 tokens and unsafe at 700, so trace length and vote count are one decision.

**Recommended flow for `solve.py`:**

1. Load merged weights in vLLM with `dtype="float16"`, temperature 0.6–0.7 and top-p 0.95. Draw one sample per puzzle and write all output files.
2. Complete four samples per puzzle. Stop where at least three agree.
3. Take the rest to eight. Go to 16 only if measured timing leaves ample room.
4. Group answers by normalised form, then output the winning sample's own text unedited.
5. Start no new round after 95 minutes. If vLLM fails, fall back to Transformers with one sample, about 37 minutes at [359 tokens/s](https://github.com/Ishan-5/LLM-inference-and-quantization-benchmark).

Code must never read the puzzle text, not even to choose a prompt by type (Brief §4). Until the organisers rule on them, also avoid continuing past 1,024 tokens, appending "ANSWER:" by code, and constrained decoding.

## Seven days, with a safe submission by Day 5

The organisers' dry run comes about 24 hours before the deadline (Brief §7), so working weights must exist before then. All thresholds are my judgement.

| Day | Work | GPU-h | Go/no-go checkpoint | Fallback |
|---|---|---:|---|---|
| 1 | Send questions. Pin environment. Score untrained model in both modes at 1,024 tokens. Measure training and inference speed. Measure provided trace lengths | 3.0 | Official scorer reproduces a baseline near 0.25; vLLM runs offline | Transformers inference; fewer rows |
| 2 | Build harder versions of the 8 families and first new families. Pilot SFT | 2.5 | ≥95% of outputs end in a valid ANSWER line; cap hits <5%; seen score clearly up | Shorten traces; fix template; no scaling yet |
| 3 | Reach 24 new or borrowed families: 16 to train on, 8 held out. Ablate 8, 16 and 24 training families (the given 8 plus 0, 8 or 16) at 12,000 rows | 4.5 | 24 families beat 8 on the rotating unseen set, and unseen is not below untrained | If flat, stop adding families and improve trace quality; if below untrained, cut steps and learning rate |
| 4 | Trace-style ablation. **Freeze and hash data.** Main SFT overnight | 6.6 | All generators pass uniqueness and duplicate checks | Drop any suspect family |
| 5 | Evaluate checkpoints. **Package the SFT submission.** GRPO pilot, then run | 6.9 | After 50 steps: at least 30% of groups have mixed outcomes and the unseen proxy is not falling | Skip GRPO; spend hours on a second SFT seed |
| 6 | Pick SFT or GRPO. Fix vote count. Organisers' dry run. Error labels | 2.5 | GRPO wins only if the objective rises and the permanent unseen set does not drop; full run <95 min on a T4 | Submit SFT; drop to 4 samples |
| 7 | Report, video, README, hashes. No new training | 0 | Fresh clone reproduces outputs; hashes match the form | Submit the Day 5 package |

**Division of work.** With three people, one owns generators and solvers, one owns training, and one owns evaluation, `solve.py` and the report. A solo entrant should build 12 new families, borrow about 10 tasks, use template traces only, compare 8 against about 20 families on Day 3, and skip GRPO unless Day 5 starts on schedule.

## Novelty, ablations and error analysis earn 30 points

Novelty and Insight are worth 15 points each (Brief §8). Pick two ideas that also help the score. I ran no novelty search, so describe them as adapted from the cited work.

1. **Invented-rule families (main idea).** Generate puzzles whose rules are made up and stated in the prompt, so the model must read rather than recall. This targets a measured weakness: fine-tuned models [scored near zero when knights and liars swapped roles](https://arxiv.org/abs/2410.23123).
2. **Solver-made route diversity.** Produce several solution styles in code, without the twelve teacher models used in the original study.
3. **Minimal-edit twins (cheap diagnostic).** Pair puzzles that differ in one clue and have different answers. Report how often both are solved.

Run the ablations in this order, and report null results too:

| Priority | Comparison | Question |
|---:|---|---|
| 1 | Untrained, SFT, SFT + GRPO | What does each stage add per split? |
| 2 | 8, 16, 24 families at equal rows | Does breadth help unseen pass@1? **I found no published answer** |
| 3 | Checkpoints over time | Does unseen accuracy peak early? |
| 4 | One against several solution styles | Does route diversity help? |
| 5 | 1, 4 and 8 votes | What does voting add per split? |

Label about 150 failures as: ran out of tokens, bad answer line, misread clue, wrong deduction, missed case, arithmetic slip, or rule not understood. Break them down by family and difficulty before and after training. For unseen families, the useful split is between misunderstanding the rule and failing to execute it.

## Risks and questions for the organisers

| Risk | Mitigation |
|---|---|
| The local unseen proxy misleads | Hold out whole mechanisms; keep the permanent set untouched; trust only large gaps |
| SFT damages general reasoning | Early stopping; compare with the untrained model at every checkpoint; test blending base and tuned weights |
| Generator bugs teach wrong logic | Independent solver, hand-reading, drop suspect families |
| Training cannot be reproduced | Pin versions and seeds, ship the generated data, keep SFT as the fallback; RL adds more run-to-run variation |
| Runtime exceeds 120 min (score 0) | T4 timing test, 95-minute rule, files written after every round |
| Disqualification over disclosure | Log every dataset, model and AI tool, including coding assistants |

**Ask on Day 1, in writing:**

1. When training is re-run, must weights match by hash, or is a similar score enough? What tolerance applies?
2. May weights change between the dry run and the deadline?
3. May `requirements.txt` upgrade vLLM, transformers or PyTorch?
4. How should a voted answer be recorded in `generations.jsonl`, and is `predictions.csv` what gets scored?
5. Does the token tie-breaker count all samples or only the chosen one?
6. May a second call continue an unfinished answer? May code append "ANSWER:"? Is a fixed output grammar allowed?
7. May the model name the puzzle type and code then choose a prompt from that output?
8. May `dev_unlabeled.jsonl` be used for pseudo-labels?
9. Are non-commercially licensed datasets or models acceptable if prizes are awarded?
10. Is the server card the standard RTX 4000 Ada or the slower SFF version?
11. Does "higher difficulty" mean more entities, more steps or trickier clues?

## Conclusion

Most teams will probably fine-tune the same model on the same 50,000 rows, so the edge is unlikely to come from the model or the RL algorithm. It is more likely to come from trustworthy generators and an honest unseen test that tells you when to stop.

The Day 3 breadth ablation matters most. If 24 families beat 8 on unseen pass@1, you have both your strategy and a result I could not find published. If they do not, you will know with half the week left, and the better use of time is trace quality, early stopping and preserving what the base model already does.
