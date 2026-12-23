# Puzzle SFT Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build everything needed for a safe, reproducible submission: verified puzzle generators, LoRA fine-tuning of Qwen3-1.7B on Kaggle, local seen/harder/unseen tests, and a voting `solve.py`.

**Architecture:** `puzzles/` generates and checks data, `train/` fine-tunes and merges, `solve.py` runs inference, and `evalkit/` scores. Scoring, voting and prompt formatting are pure modules shared by all of them. Everything except training and vLLM runs and is tested on the Mac; GPU steps run in private Kaggle notebooks.

**Tech Stack:** Python 3.14, PyTorch 2.13, transformers 5.19, peft 0.22, TRL 1.20, vLLM 0.32, reasoning-gym 0.1.25, pytest, kaggle CLI 2.2.

**Spec:** `reports/Small model puzzle reasoning strategy.md` (strategy) and `research_notes/Small model puzzle reasoning strategy/problem_statement.txt` (rules; the rules win any conflict).

**Out of scope, needs a second plan after Task 11:** GRPO, minimal-edit twins, error labelling, the 4-page report and the video. Their design depends on numbers this plan measures.

## Global Constraints

- At most 2.0B parameters in total at inference. Base model: `Qwen/Qwen3-1.7B` (1,720,574,976). Submit merged, unquantised weights.
- At most 1,024 new tokens per generation call. Full run within 120 minutes, offline; start no new work after 95 minutes.
- Inference code must not read the puzzle text except to pass it to the model. No solvers, retrieval, lookup tables or tools at inference.
- The answer is the text after the last `ANSWER:` in the output, up to the end of that line.
- Traces: median about 300 tokens, 90% under 600, hard maximum 800 (Qwen3 tokenizer).
- Do not call code-appended `ANSWER:`, continuation calls or constrained decoding until the organisers approve them.
- Do not train on `dev.jsonl`, `dev_unlabeled.jsonl`, BBH or RiddleBench.
- Never use Enigmata-Data, the K-and-K dataset or CLUTRR, nor OpenAI, Anthropic or Gemini output, as training text. Log every dataset, model and AI tool in `DISCLOSURES.md`.
- All Kaggle notebooks, datasets and models stay **private**. **Ask the user before every GPU session**, stating the expected hours. Weekly quota is 30 GPU-hours, resetting Saturday 00:00 UTC.
- Never print, commit or upload `KAGGLE_API_TOKEN` or `~/.kaggle/access_token`.
- Generation is seeded: the same seed gives byte-identical output in every process, whatever `PYTHONHASHSEED` is. Never iterate over or choose from an unsorted set.
- Every two-GPU training run launches with `<env python> -m torch.distributed.run --standalone --nproc_per_node 2 -m train.sft ...`. TRL refuses plain `python -m train.sft` when it sees two GPUs.

## Review Focus

1. Every sample for a puzzle is cut off before `ANSWER:` → the puzzle still gets a valid output row, and unanswered samples never outvote answered ones (Task 2).
2. The clock runs out in the middle of a voting round → files on disk are complete and valid, using every sample finished so far (Task 2).
3. `ANSWER:` appears more than once, or the last one is empty or wrapped in markdown → the last one counts, exactly as the official scorer would (Task 1).
4. One prompt is too long for the context window → that puzzle gets an empty answer and the other puzzles are unaffected (Task 2).
5. The real kit's field names differ from the assumed ones → loading fails at once and names the missing field, rather than training on blanks (Task 9).

## File Structure

| Path | Responsibility |
|---|---|
| `evalkit/answers.py` | Extract and normalise answers (Appendix A) |
| `evalkit/score.py` | Family-averaged accuracy, competition objective |
| `voting.py` | Stop rule and winner selection |
| `prompting.py` | The one chat format used by training and inference |
| `solve.py` | Inference entry point |
| `puzzles/core.py` | `Puzzle`, `Family`, registry |
| `puzzles/csp.py` | Brute-force solver and separate deduction tracer |
| `puzzles/families/<name>.py` | One family per file |
| `puzzles/borrowed.py`, `puzzles/human.py` | Reasoning Gym adapters; GSM8K and AQuA-RAT |
| `puzzles/kit.py`, `puzzles/build.py` | Load competition data; assemble, dedupe, split |
| `train/sft.py`, `train/merge.py`, `train/runlog.py` | Fine-tune, merge and hash, required `logs/` |
| `kaggle_jobs/` | Notebook scripts and metadata |

## Fixed split of families

Held-out groups are whole mechanisms, so near-duplicates never sit on both sides.

| Role | Families |
|---|---|
| Given (8) | seating, blood_relations, scheduling, direction, coding, series, clock_calendar, arithmetic |
| Train A (8) | ranking, inequality, io_machine, odd_one_out, age_coin_legs, aiw\*, word_sorting\*, course_schedule\* |
| Train B (8) | floor_grid, data_sufficiency, invented_rules, leg_counting\*, letter_counting\*, shortest_path\*, time_intervals\*, isomorphic_strings\* |
| Rotating unseen (8) | truth_tellers, knights_knaves\*, syllogism, venn, cubes_dice, color_cube_rotation\*, object_tracking, needle_haystack\* |
| Permanent unseen (4) | josephus, weighing, boolean_circuit, cryptarithm\* |

\* borrowed from Reasoning Gym 0.1.25. The arms of the breadth ablation are Given, Given + A, and Given + A + B. For the main run, the five own-built rotating families join training; the three borrowed ones have no traces and stay evaluation-only. The permanent four are never trained on. `io_machine` and `object_tracking` both update a state step by step, so the breadth result is also reported without `object_tracking`. `zebra_puzzles` is excluded because it ships no worked solution and `floor_grid` covers it.

---

### Task 1: Repository and answer scoring

**Files:**
- Create: `.gitignore`, `requirements.txt`, `requirements-dev.txt`, `pyproject.toml`, `DISCLOSURES.md`, `evalkit/__init__.py`, `evalkit/answers.py`, `evalkit/score.py`
- Test: `tests/test_answers.py`, `tests/test_score.py`

**Interfaces:**
- Produces: `extract_answer(text: str) -> str | None`; `normalise(ans: str) -> str`; `is_correct(output: str, gold: str) -> bool`; `family_accuracy(rows: list[tuple[str, bool]]) -> float` (mean of per-family means); `objective(seen: float, harder: float, unseen: float) -> float`

- [ ] **Step 0: Organiser questions.** Give the user the spec's 11 questions, plus how organisers should access private weights before the deadline. Record replies in `docs/organiser_answers.md`.

- [ ] **Step 1: Create the repo.** `git init -b main`, then `git switch -c pipeline`. `.gitignore`: `.venv/ .idea/ .claude/ .mcp.json weights/ research_notes/ __pycache__/ *.safetensors out/`. `requirements.txt` pins `vllm==0.32.0 transformers==5.19.0 peft==0.22.0 torch==2.13.0`; `requirements-dev.txt` pins `torch==2.13.0 transformers==5.19.0 peft==0.22.0 trl==1.20.0 reasoning-gym==0.1.25 datasets accelerate pytest kaggle`. Create `.venv` with `/opt/homebrew/bin/python3.14 -m venv .venv` and install the dev file. Configure pytest in `pyproject.toml` with `pythonpath = ["."]` and a `slow` marker.

- [ ] **Step 2: Write the failing tests**

```python
@pytest.mark.parametrize("text,want", [
    ("so ANSWER: Leela", "Leela"),
    ("ANSWER: Ravi\nwait\nANSWER: Leela\n", "Leela"),
    ("ANSWER: Ravi\nANSWER:   \n", ""),
    ("no final line", None),
])
def test_extract(text, want): assert extract_answer(text) == want

@pytest.mark.parametrize("a,b", [
    ("**Leela**.", "leela"), ('"Leela"', "Leela"), ("The Leela", "leela"),
    ("1,200", "1200"), ("42 km", "42"), ("Tue", "Tuesday"), ("NE", "North-East"),
    ("north east", "North-East"), ("9:05", "09:05"), ("3.1", "3.10"), ("2.005", "2.01"),
    ("50%", "50"), ("75°", "75"), ("Rs. 500", "500"), ("42 km/h", "42"),
])
def test_equivalent(a, b): assert normalise(a) == normalise(b)

@pytest.mark.parametrize("a,b", [
    ("Leela or Ravi", "Leela"), ("42", "43"), ("12:30", "12:03"), ("-5", "5"), ("NE", "NW"),
    ("3 boys, 2 girls", "3"), ("15 August", "15 March"), ("3 am", "3 pm"),
])
def test_different(a, b): assert normalise(a) != normalise(b)

def test_missing_answer_is_wrong(): assert not is_correct("no final line", "")

def test_family_average_is_macro():
    assert family_accuracy([("a", True)] * 9 + [("b", False)]) == 0.5

def test_objective():
    assert objective(0.9, 0.6, 0.25) == pytest.approx(0.477, abs=1e-3)
    assert objective(0.9, 0.6, 0.0) == 0.0
```

- [ ] **Step 3: Run** `.venv/bin/pytest tests -q`. Expected: import errors.
- [ ] **Step 4: Implement both modules.** Round decimals half-up with `decimal.Decimal`. Strip a unit only when the whole answer is one number followed by one word, never a month name or am/pm. Also strip a leading currency sign, `Rs` or `INR`, and a trailing `%`, `°`, `km/h` or `m/s`.
- [ ] **Step 5: Run the tests.** Expected: all pass.
- [ ] **Step 6: Commit** `feat: answer extraction, normalisation and objective`

---

### Task 2: Voting and `solve.py`

**Files:**
- Create: `voting.py`, `prompting.py`, `solve.py`
- Test: `tests/test_voting.py`, `tests/test_solve.py`

**Interfaces:**
- Consumes: Task 1's `extract_answer`, `normalise`
- Produces:
  - A sample is *unanswered* if `extract_answer` returns `None` or its normalised answer is empty
  - `settled(outputs: list[str]) -> bool`: at least 3 share one normalised answer
  - `pick(outputs: list[str]) -> int`: index of the first sample carrying the plurality answer; ties go to the answer seen first; 0 if none answered
  - `build_messages(puzzle: str) -> list[dict]`, `CHAT_KWARGS = {"enable_thinking": False}`
  - `Sample(text: str, n_tokens: int)` dataclass
  - `run(puzzles: list[dict], generate, out_dir: Path, info: dict, started: float, clock=time.monotonic, chunk=500, targets: tuple[int, ...] = (1, 4, 8)) -> None`, where `generate(prompts: list[str], seed: int) -> list[Sample]`. `puzzles` rows are `{"id", "prompt"}`; `run` passes raw prompts and `generate` applies `build_messages` and `CHAT_KWARGS`
  - Three output files: `predictions.csv`; `generations.jsonl`, one line per sample with `id`, `text`, `n_tokens`; `run_info.json`, which is `info`: the parameter count (tied embeddings once) and a SHA-256 per weight file, computed in `main()`. Key names are provisional until Task 9
  - CLI: `python solve.py --input X --output-dir out/ --weights-dir weights/`

- [ ] **Step 1: Write the failing voting tests**

```python
A, B, NONE, EMPTY = "x\nANSWER: Tue", "y\nANSWER: Monday", "ran out", "x\nANSWER:  "
def test_settled_uses_normalised(): assert settled([A, "z\nANSWER: tuesday", B, A])
def test_two_votes_not_settled(): assert not settled([A, A, B, B])
def test_blanks_never_settle(): assert not settled([NONE] * 4) and not settled([EMPTY] * 4)
def test_pick_ignores_blanks(): assert pick([NONE, NONE, NONE, A]) == 3 and pick([EMPTY, EMPTY, A]) == 2
def test_pick_tie_goes_to_first(): assert pick([B, A, A, B]) == 0
def test_pick_all_blank(): assert pick([NONE, NONE]) == 0
```

- [ ] **Step 2: Write the failing `run` tests** using a fake `generate` and a fake clock with `started=1_000_000`. Every test asserts that all three files exist:
  - `test_one_row_per_id_in_input_order`: 3 puzzles, ids as strings and non-ASCII names → `predictions.csv` has the same 3 ids in the same order.
  - `test_unsettled_get_eight`: a puzzle that always agrees gets 4 samples; one that alternates gets 8.
  - `test_deadline_mid_round_keeps_files_valid`: the clock passes 95 minutes after the first chunk of round 2 → `run` returns normally, every id has a row, the finished round 2 samples are in `generations.jsonl`, and no further `generate` call happens.
  - `test_deadline_in_first_round`: with `chunk=1`, the clock passes the limit after one puzzle → the others get rows with an empty answer.
  - `test_single_target`: `targets=(1,)` gives exactly one sample per puzzle.
  - `test_all_truncated_still_valid`: every sample lacks `ANSWER:` → one row per id, with an empty answer.
  - `test_overlong_prompt_is_isolated`: `generate` returns `Sample("", 0)` for one puzzle → its answer is `""` and the others' answers are exact.
  - `test_generations_record_every_sample`: `generations.jsonl` has one line per sample with its token count.

- [ ] **Step 3: Run** `.venv/bin/pytest tests/test_voting.py tests/test_solve.py -q`. Expected: import errors.
- [ ] **Step 4: Implement.** Rounds follow the cumulative `targets`; any target above 4 covers unsettled puzzles only. `solve.py` sets `T0 = time.monotonic()` before heavy imports and passes `started=T0`; before every chunk, stop if `clock() - started >= 5700`. After every round, and before returning at the deadline, rewrite all three files through a temporary file and `os.replace`. The seed is `1000 * round + sample index`. Until the kit shows otherwise, the `answer` column is `extract_answer(picked text) or ""`, not normalised.
- [ ] **Step 5: Implement the vLLM `generate`** inside `main()`, importing vLLM lazily so tests run on a Mac: `dtype="float16"`, `gpu_memory_utilization=0.88`, `max_model_len=3072`, `max_num_seqs=128`, prefix caching on, `temperature=0.6`, `top_p=0.95`, `max_tokens=1024`, attention backend left unset. A prompt whose token count exceeds 2,048 is not sent and yields `Sample("", 0)`. If vLLM fails to start, fall back to batched transformers with `targets=(1,)` and `chunk=64`.
- [ ] **Step 6: Run the tests.** Expected: all pass.
- [ ] **Step 7: Commit** `feat: adaptive voting and solve.py`

The output columns are assumed to be `id,answer` until the starter kit arrives; Task 9 replaces them.

---

### Task 3: Training, merging and run logs

**Files:**
- Create: `train/sft.py`, `train/merge.py`, `train/runlog.py`
- Test: `tests/test_train.py`

**Interfaces:**
- Consumes: `build_messages`, `CHAT_KWARGS`
- Produces:
  - Training row format: `{"family": str, "level": int, "prompt": str, "trace": str, "answer": str}`; the assistant turn is `trace` and ends in `ANSWER: <answer>`
  - `python -m train.sft --data F.jsonl.gz --model M --out DIR [--max-rows N] [--lr 1e-4] [--seed 0]`, saving `DIR/checkpoint-<step>`; plain `python -m` is for CPU or one GPU, two GPUs use the launcher in Global Constraints, and only rank 0 writes logs
  - `python -m train.merge --adapter CKPT --model M --out weights/`
  - `write_logs(dir, config: dict, history: list[dict], gpu_hours: float, weight_sha256: dict[str, str])`; `sha256_file(path) -> str`

- [ ] **Step 1: Write the failing tests**
  - `test_only_assistant_tokens_have_loss`: in a tokenised row, every prompt token's label is -100 and the decoded trained part equals `trace` plus the end-of-turn token.
  - `test_train_and_infer_prompts_match`: the training prompt prefix equals `apply_chat_template(build_messages(p), add_generation_prompt=True, **CHAT_KWARGS)` token for token.
  - `test_long_row_not_truncated`: after `SFTTrainer` prepares the data, a row with a 400-token prompt and an 800-token trace still ends in `ANSWER: <answer><|im_end|>`, with those tokens trained.
  - `test_logs_complete`: `write_logs` produces `config.json`, `loss_lr.csv`, `hardware.json` and `weights.sha256`.
  - `test_smoke_train_merge` (marked `slow`): on `trl-internal-testing/tiny-Qwen3ForCausalLM`, 4 steps on CPU save a checkpoint; the merged model loads without peft, and its logits match the adapter model within 1e-3 in fp32.

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_train.py -q`. Expected: import errors.
- [ ] **Step 3: Implement.** LoRA `r=64, lora_alpha=64, lora_dropout=0`, targets `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj`; one epoch; per-device batch 8 with accumulation 2 (effective 32 on two cards); cosine schedule with 3% warm-up; gradient checkpointing; save every 200 steps and keep all. On CUDA, load the frozen base in fp16 (`model_init_kwargs={"dtype": "float16"}`), keep LoRA weights in fp32 and use fp16 autocast; on CPU use fp32 with both `fp16` and `bf16` off. Shuffle all families together. Merge in fp32 on CPU, then save as fp16 safetensors.
- [ ] **Step 3b: Tokenise rows ourselves,** because TRL's built-in formats also train a trailing newline or the empty think block: `p = tokenizer.apply_chat_template(build_messages(prompt), add_generation_prompt=True, return_dict=False, **CHAT_KWARGS)`; `c = tokenizer(trace, add_special_tokens=False).input_ids + [tokenizer.eos_token_id]`; pass only `input_ids = p + c` and `labels = [-100] * len(p) + c`. Set `max_length=None`, since TRL's default of 1,024 silently cuts off the answer. Drop and count rows over 2,048 tokens; never truncate.
- [ ] **Step 4: Run** `.venv/bin/pytest tests/test_train.py -q -m "slow or not slow"`. Expected: all pass.
- [ ] **Step 5: Commit** `feat: LoRA SFT, merge and run logs`

---

### Task 4: Kaggle job runner and speed test (about 2 GPU-hours)

**Files:**
- Create: `kaggle_jobs/pack.py`, `kaggle_jobs/speed/speed.py`, `kaggle_jobs/speed/kernel-metadata.json`, `docs/measurements.md`
- Test: `tests/test_pack.py`

**Interfaces:**
- Produces: `pack(out_dir: Path) -> Path`, a tarball of tracked source files; `main_run_rows(tokens_per_s: float) -> int`; `docs/measurements.md`, which Tasks 10 and 11 read

- [ ] **Step 1: Write the failing tests**

```python
def test_pack_excludes_secrets(tmp_path):
    names = tarfile.open(pack(tmp_path)).getnames()
    assert not any(n.startswith((".venv", ".git/", "weights", "research_notes")) or n.endswith(".mcp.json") for n in names)

def test_rows_from_speed():
    assert main_run_rows(1000) == 36000
    assert main_run_rows(1620) == 50000
    assert main_run_rows(250) == 9000
```

- [ ] **Step 2: Implement** `pack` from `git ls-files`, always skipping `.mcp.json`, and `main_run_rows` as `min(50000, int(tokens_per_s * 21600 / 600))`. Run the tests. Expected: pass.
- [ ] **Step 3: Write `speed.py`.** It creates a separate environment pinned to `requirements.txt` plus TRL, using Python 3.14 if it can be installed and otherwise 3.13, and records which. It then writes `results.json` with: GPU names and count; SFT tokens/s over 60 steps on two cards with 600-token synthetic rows; peak memory for those rows and for 5 steps with every row at 2,048 tokens; proof that the resulting LoRA checkpoint loads and generates through vLLM (`enable_lora=True, max_lora_rank=64, max_loras=1`); vLLM output tokens/s for 256 prompts at `max_tokens` 400 and 1,024 on one card; and vLLM start-up seconds.
- [ ] **Step 4: Prepare the private upload.** Set `is_private: true`, GPU on, internet on. Confirm the option for two T4s with `.venv/bin/kaggle kernels push --help`.
- [ ] **Step 5: Ask the user** for approval to upload the code privately and spend about 2 GPU-hours. Stop until they agree.
- [ ] **Step 6: Run it** and copy the numbers into `docs/measurements.md`, along with `main_run_rows(...)`.
- [ ] **Step 7: Budget.** Compute hours = rows × 600 ÷ tokens/s ÷ 3600 for the pilot, each arm, `one_style` and main. Add evaluation and timing, save the table in `docs/measurements.md`, and use it in every later approval request. If the total exceeds 28 hours, scale the pilot and all four 12,000-row arms by one factor, keeping at least 6,000 rows per arm; if it still does not fit, drop `breadth_16`, then `one_style`. Keep each session under 11 hours.
- [ ] **Step 8: Decide.** If the 2,048-token steps run out of memory, use batch 4 with accumulation 4 in all later runs. If SFT is under 500 tokens/s, the main run gets under 18,000 rows: cut the per-family rows in Task 9 in proportion, not the number of families. If vLLM will not start, make the transformers fallback the default and tell the user.
- [ ] **Step 9: Commit** `feat: Kaggle runner and measured speeds`

---

### Task 5: Family contract, CSP engine, ranking and seating

**Files:**
- Create: `puzzles/core.py`, `puzzles/csp.py`, `puzzles/families/__init__.py`, `puzzles/families/ranking.py`, `puzzles/families/seating.py`
- Test: `tests/test_csp.py`, `tests/test_families.py`

**Interfaces:**
- Produces:

```python
@dataclass(frozen=True)
class Puzzle:
    family: str; level: int; prompt: str; answer: str; trace: str; style: str; facts: dict

class Family(Protocol):
    name: str; levels: range; styles: tuple[str, ...]
    def generate(self, rng: random.Random, level: int, style: str) -> Puzzle: ...
    def solve(self, facts: dict) -> set[str]: ...   # every answer consistent with facts

FAMILIES: dict[str, Family]            # filled by @register
@dataclass(frozen=True)
class Clue: text: str; vars: tuple[str, ...]; check: Callable[..., bool]
# distinct: groups of variables whose values must all differ, one group per attribute
def all_solutions(domains: dict[str, list], clues: list[Clue], distinct: list[tuple[str, ...]]) -> list[dict]
def explain(domains, clues, distinct: list[tuple[str, ...]], style: str) -> list[str]   # deduction sentences
```

`solve` must work from `facts` without using `generate`'s stored answer or the tracer. `explain` must not call `all_solutions`. For the same seed and level, `prompt`, `answer` and `facts` are identical in every style; only `trace` and `style` differ.

- [ ] **Step 1: Write the failing CSP tests**: a 3-person order with two clues has exactly one solution; two attributes of three values each, with one `distinct` group per attribute and no clues, have 36; contradictory clues have none; `explain` in styles `"elimination"` and `"cases"` ends in the same assignment as `all_solutions` on 200 random unique puzzles, and the two styles give different text.

- [ ] **Step 2: Write the contract test**, parametrised over every registered family, level and style, with 40 seeds each:

```python
assert fam.solve(p.facts) == {p.answer}
assert is_correct(p.trace, p.answer)
assert p.trace.count("ANSWER:") == 1 and p.trace.splitlines()[-1].startswith("ANSWER:")
assert "Answer with" in p.prompt
assert fam.generate(random.Random(seed), level, style) == p
assert n_tokens(p.trace) <= 800
assert same_except_trace_and_style(p, fam.generate(random.Random(seed), level, other_style))
```

Per family, also assert at least 38 distinct prompts in 40 seeds at the top level, and no single answer above 60% of 200 samples.

- [ ] **Step 3: Run** `.venv/bin/pytest tests/test_csp.py tests/test_families.py -q`. Expected: import errors.
- [ ] **Step 4: Implement `explain`** as repeated single-clue domain filtering. Each filtering that removes a value emits one sentence naming the clue and what it rules out. The styles word every filtering differently: `elimination` says what is ruled out ("Meera cannot be 1st or 2nd"), `cases` says what remains ("Meera must be 3rd or 4th"). When nothing filters, split on the variable with the fewest values: `elimination` states each failed branch in one sentence naming the placement and the clue it breaks; `cases` writes "Case 1 / Case 2" and the contradiction in each. Regenerate the puzzle if a failed branch needs a nested split. Do not open with a split: a prototype showed it pushes many traces past 800 tokens.
- [ ] **Step 5: Implement the two families.** Level *n* uses *n* + 2 people, so level 6 has 8. Add random true clues until the solution is unique, then drop redundant ones. Regenerate if any style's trace exceeds 800 tokens. For circles, fix the first-named person at seat 1 in both the solver and the tracer, say so at the start of the trace, and ask only questions that do not depend on rotation; otherwise no set of clues is ever unique. `seating` covers rows facing north or south and circles facing the centre; `ranking` covers "taller than", "k-th from the top" and "between". Use at least 3 phrasings per clue type and a pool of at least 60 names.
- [ ] **Step 6: Run the tests.** Expected: all pass.
- [ ] **Step 7: Hand-read** 10 puzzles per family with `python -m puzzles.show --family ranking --level 5 --n 10` (create this small CLI). Fix any clue whose English differs from its `check`.
- [ ] **Step 8: Commit** `feat: puzzle contract, CSP engine, ranking and seating`

---

### Task 6: The other seven given families, levels 1–6

**Files:** Create `puzzles/families/{blood_relations,scheduling,direction,coding,series,clock_calendar,arithmetic}.py`

**Interfaces:** Consumes Task 5's contract. Produces seven registered families; the contract test covers each automatically.

Levels 1–3 imitate the given data, 4–5 are training material, and level 6 is reserved for the harder test. Once the kit is available, compare against its wording.

| Family | Harder means | Independent solver | Answer |
|---|---|---|---|
| blood_relations | 2 to 7 links, gender revealed indirectly | Graph search over a family tree | relation word |
| scheduling | 3 to 8 events, two attributes from level 5 | `all_solutions` | name or day |
| direction | 2 to 10 moves, diagonal turns from level 4 | Replay with exact coordinates `a + b·√2/2`; a diagonal move of *d* changes each axis by `d·√2/2` | direction or distance (2 decimals) |
| coding | Shift, then position-dependent shift, then two-step codes | Apply the rule to the target; check that every rule in the family's rule list that fits the examples agrees | code word |
| series | Single rule, interleaved, second-order | Every rule in the rule list that fits the shown terms must predict the same next term | integer |
| clock_calendar | Clock angles, gaining clocks, leap-year spans | `datetime`; the trace uses odd-day counting | day, HH:MM or degrees |
| arithmetic | 2 to 7 chained steps: ratio, work, speed, percentage | `fractions.Fraction` evaluation | number |

- [ ] **Step 1: For each family, add one hand-computed golden test** with a literal `facts` value and literal answer, for example that 15 August 1947 is a Friday, that the angle at 3:30 is 75, and that walking 3 km north then 4 km east ends 5 km away to the NE. Also test that 5 km north then 5 km north-east ends 9.24 km away.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_families.py -q`. Expected: the new golden tests fail.
- [ ] **Step 3: Implement one family at a time**, with at least two trace styles each, running the tests after each.
- [ ] **Step 4: Hand-read** 10 puzzles per family at levels 3 and 6.
- [ ] **Step 5: Commit** after each family: `feat: <family> generator`

---

### Task 7: New training families

**Files:** Create `puzzles/families/{inequality,io_machine,odd_one_out,age_coin_legs,floor_grid,data_sufficiency,invented_rules}.py`

**Interfaces:** Consumes Task 5's contract. Produces seven registered families. With `ranking`, these are the eight own-built training families.

| Family | Content | Independent solver |
|---|---|---|
| inequality | Chains such as `A > B = C ≥ D`; "which conclusion follows?" with lettered options | Enumerate all orderings of small integers |
| io_machine | A word or number list rearranged step by step; ask for step *k* or position | Simulate the rule |
| odd_one_out | Numbers or words sharing one stated-type property except one | Exactly one item breaks a property, over the whole property list |
| age_coin_legs | Two or three linear equations in words | Integer brute force |
| floor_grid | People × floors × one more attribute | `all_solutions` |
| data_sufficiency | A question plus two statements; answer A–E with option meanings stated in the prompt | Enumerate models under each statement and both |
| invented_rules | A made-up seating, ordering or coding rule defined in the prompt, such as "a *zorp* sits two seats left of its *mib*" | `all_solutions` or simulation |

`invented_rules` must not define new arithmetic operators, liars or logic gates: those belong to held-out families. Randomise the invented words and the rule's meaning per puzzle, so that memorising a word never helps.

- [ ] **Step 1: Add a hand-computed golden test per family**, plus `test_invented_word_meaning_varies`: across 100 seeds, one invented word appears with at least 3 meanings.
- [ ] **Step 2: Run the tests.** Expected: the new ones fail.
- [ ] **Step 3: Implement one family at a time**, with at least two trace styles each.
- [ ] **Step 4: Hand-read** 20 puzzles per family. Drop any family that still has a wrong or ambiguous item after two fixes, and record it in `DISCLOSURES.md`.
- [ ] **Step 5: Commit** after each family.

---

### Task 8: Held-out, borrowed and human-written sources

**Files:**
- Create: `puzzles/families/{truth_tellers,syllogism,venn,cubes_dice,object_tracking,josephus,weighing,boolean_circuit}.py`, `puzzles/borrowed.py`, `puzzles/human.py`
- Test: `tests/test_borrowed.py`, `tests/test_human.py`

**Interfaces:**
- Produces: eight registered families; `borrowed(task: str, n: int, seed: int) -> list[Puzzle]` for the 12 starred tasks; `human(n: int, seed: int) -> list[dict]` in the training-row format, with `family` `"gsm8k"` or `"aqua"`

- [ ] **Step 1: Own families**, by the same contract and golden-test steps as Task 7. Keep to this content so that mechanisms do not leak between groups:

| Family | Content | Independent solver |
|---|---|---|
| truth_tellers | Each person names one person's type, or says two are the same or different; reworded roles; no and/or/iff statements | Enumerate types |
| syllogism | 2–3 premises, which conclusion follows; the prompt says "All A are B" does not mean any A exists; balanced answers | Enumerate small set models |
| venn | Counts over 2–3 sets | Enumerate region sizes |
| cubes_dice | Opposite faces, or painted-cube counts | Enumerate |
| object_tracking | Items swapped between people | Simulate |
| josephus | Every *k*-th person leaves a circle | Simulate |
| weighing | Fewest balance weighings that guarantee finding one odd coin among *n*; no equations or heavier/lighter ordering clues; pick the answer first, then *n*, to keep answers balanced | Game search |
| boolean_circuit | Named AND/OR/XOR/NOT gates | Evaluate directly |

- [ ] **Step 2: Write the failing borrowed tests**
  - For the 8 trained tasks: `trace` is non-empty, ends in the right answer and is at most 800 tokens.
  - For the 4 evaluation-only tasks: `trace == ""`, and the builder refuses to put them in training data.
  - `test_shortest_path_asks_for_length`: the prompt asks for the number of steps and the answer is an integer or `infeasible`, because several shortest paths can be correct.
  - `test_multi_part_answers_are_reduced`: `knights_knaves` asks about one named person and `cryptarithm` asks for one letter's digit.
  - `test_time_interval_weekday`: 2924-07-22 (Saturday) 02:14:05 -0500 to 2924-07-30 (Sunday) 15:35:38 +0500 gives `8 days, 03:21:33`.
  - No duplicate prompts in 500 items.
- [ ] **Step 3: Implement `borrowed`.** Compute traces from Reasoning Gym's `metadata` where it holds the structure, otherwise by parsing its fixed question template (`aiw`, `time_intervals`). Append an "Answer with…" instruction to each prompt. A prototype found these faults in Reasoning Gym 0.1.25, so handle each one:
  - `aiw`: many stored answers are wrong. Drop `colleagues` items, and `siblings` items whose question names someone other than the woman introduced. Recompute the rest from the parsed numbers and assert agreement. Request about 3,000 items.
  - `time_intervals`: about 12% of stored answers are wrong, and so is the metadata. Parse both times from the question with `strptime` and `metadata["format"]`, compute in integer milliseconds, ignore the stored answer, and drop negative durations.
  - `isomorphic_strings`: output changes with `PYTHONHASHSEED`. Generate the letter pairs ourselves from a sorted alphabet and reuse only the question template.
  - `color_cube_rotation`: keep only items whose `metadata["rotations"]` lacks `bottom`; the turn direction is otherwise ambiguous.
  - `letter_counting`: add "Count capital and small letters alike."

  Request extra items and dedupe to reach *n*. For `cryptarithm`, keep only items whose chosen letter has one possible digit across all solutions.
- [ ] **Step 4: Implement `human`.** GSM8K train split: remove `<<...>>` annotations and turn `#### x` into `ANSWER: x`. AQuA-RAT train split: list the options in the prompt and answer with the letter; drop rationales under 30 tokens. Test that no `<<` or `####` remains and that every row passes `is_correct`.
- [ ] **Step 5: Run all tests.** Expected: pass.
- [ ] **Step 6: Commit** `feat: held-out, borrowed and human-written sources`

---

### Task 9: Kit adapter and dataset builder

**Files:**
- Create: `puzzles/kit.py`, `puzzles/build.py`, `configs/{breadth_8,breadth_16,breadth_24,one_style,main}.json`
- Modify: `solve.py` (output columns, once the kit arrives)
- Test: `tests/test_kit.py`, `tests/test_build.py`

**Interfaces:**
- Produces: `load_kit(path, fields: dict[str, str]) -> list[dict]` in the training-row format; `python -m puzzles.build --config C --out data/<name>.jsonl.gz`; `python -m puzzles.build --proxies --out data/proxies/`

- [ ] **Step 1: Write the failing tests**
  - `test_kit_missing_field_names_it`: raises `KeyError` naming the missing field and listing those present.
  - `test_main_mix`: 50,000 rows split 12,500 given / 12,500 harder at levels 4–5 / 17,500 new / 5,000 borrowed / 2,500 human; smaller totals keep the proportions within one row per family.
  - `test_no_leakage`: training data contains no level 6 row, no permanent family, no evaluation-only task, and no prompt that also appears in a proxy after lower-casing, removing sentence punctuation (not operators such as `>`), and replacing names with placeholders numbered by first appearance. Keep numbers: masking them makes every row of a numeric family look like a duplicate.
  - `test_breadth_arms`: all arms have the same row count (`rows` in the config, default 12,000) and only their own families, split evenly by family; given families use levels 1–3 and own-built new families levels 1–5 in every arm; the rotating eight appear in none.
  - `test_build_is_deterministic`: two builds in separate subprocesses, with `PYTHONHASHSEED` 1 and 2, have equal SHA-256 (write gzip with `mtime=0`).
  - `test_trace_budget`: median at most 350, 90th percentile at most 600, maximum 800.
- [ ] **Step 2: Implement.** Proxies: `seen` is `dev.jsonl` plus 400 items from our own level 1–3 generators; `harder` is 8 × 50 at level 6; `unseen_rotating` is 8 × 50; the permanent families give `unseen_select` (4 × 50) and `unseen_final` (4 × 50), with separate seed ranges and no shared prompts; `external` is 300 items from BBH logic tasks and RiddleBench. Give each source its own seed range. Draw replacements for dropped duplicates so the quotas hold. Drop kit rows whose solution exceeds 800 tokens, report how many by family and level, and fill any short cell from our own generator at that level.
- [ ] **Step 3: Run the tests** on a 20-row fixture imitating the kit. Expected: pass.
- [ ] **Step 4: When the starter kit is released**, set the real field names. Run the official scorer and `is_correct` on the same 1,000 outputs, including the Task 1 cases; any disagreement is a bug in our code. Match `solve.py`'s output to the kit template and pass its submission validator. For each given family, compare size (people, links, moves, events, steps) by level with our generators, then adjust our parameters so that levels 1–3 match the kit and level 4 is larger than its level 3. Rerun the contract tests and rebuild the harder proxy before any Task 10 run. Until then, `seen` uses generated items only and the given-family rows come from our levels 1–3.
- [ ] **Step 5: Build** all configs and proxies. Each `.gz` must be under 100 MB. Run the mix, leakage and trace-budget checks on these real files; do not start Task 10 if any fails. Update `DISCLOSURES.md`.
- [ ] **Step 6: Commit** `feat: kit adapter, dataset builder and local tests`

---

### Task 10: Baseline, pilot and breadth ablation (about 8–10 GPU-hours)

**Files:**
- Create: `train/evaluate.py`, `kaggle_jobs/ablate/{ablate.py,kernel-metadata.json}`, `docs/ablations.md`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Produces: `python -m train.evaluate --weights W [--adapter CKPT] --proxies data/proxies --votes 1 [--thinking {on,off}] --out E.json`, where `E.json` holds per-split and per-family accuracy, the objective, the truncation rate and mean tokens; `paired_margin(a: list[bool], b: list[bool]) -> tuple[float, float]`, a 95% bootstrap interval for the accuracy difference on the same items

- [ ] **Step 1: Test** `paired_margin` (identical lists give (0, 0); 400 items with 60 one-sided wins exclude zero) and the `E.json` fields using a fake generator. Implement `evaluate` with the same vLLM arguments as `solve.py`; with `--adapter`, add `enable_lora=True, max_lora_rank=64, max_loras=1` (the default limit is 16) and pass a `LoRARequest`.
- [ ] **Step 2: Ask the user** to approve the hours computed in Task 4 Step 7, then run in order, stopping on any failed gate:

| Run | Gate | If it fails |
|---|---|---|
| Untrained model, thinking on and off, 1,024 tokens | Official scorer and `is_correct` agree on kit dev outputs, and the objective over `seen`, `harder` and `unseen_rotating` is roughly 0.10–0.45 in one mode. **Fix the chat mode here:** if thinking is clearly better (paired interval above zero), change `CHAT_KWARGS` and put traces inside the think block, for every later run | Check the prompt format and scorer; if both are right, record the value and continue |
| Pilot SFT, 10,000 rows from `main` | ≥95% of outputs have a valid answer line, <5% hit the cap, seen score up | Shorten traces or fix the template |
| Arms `breadth_8`, `breadth_16`, `breadth_24` | `breadth_24` beats `breadth_8` on rotating unseen, with the interval above zero, and is not below untrained. If the gain vanishes without `object_tracking`, record it as inconclusive | See Step 3 |

- [ ] **Step 3: Decide and record in `docs/ablations.md`,** null results included. No clear gain: stop adding families and spend the time on trace quality. Below untrained: use an earlier checkpoint and halve the learning rate.
- [ ] **Step 4: Commit** `feat: evaluation and breadth ablation results`

---

### Task 11: Main run and safe submission package (about 8–9 GPU-hours)

**Files:**
- Create: `kaggle_jobs/main/{main.py,kernel-metadata.json}`, `logs/`, `README.md`, `package_check.py`
- Test: `tests/test_package.py`

**Interfaces:**
- Produces: `check(repo: Path, weights: Path) -> list[str]`, a list of problems that is empty when ready

- [ ] **Step 1: Test `check`**: it reports a missing `logs/` file, a hash that differs from `logs/weights.sha256`, more than 2.0B parameters (tied embeddings counted once), adapter files left in `weights/`, and an unpinned line in `requirements.txt`. Implement it.
- [ ] **Step 2: Trace-style ablation.** Ask for about 1.5 GPU-hours. Train `one_style` (`elimination`, or the family's first style) on the same puzzles as `breadth_24` and compare; use the better setting in `main`.
- [ ] **Step 3: Freeze the data.** Add the five own rotating families to `main`, set the row count from `docs/measurements.md`, build, and record the SHA-256. From here only the permanent families are a clean unseen test.
- [ ] **Step 4: Main run.** Ask for about 6 GPU-hours. Every checkpoint must be downloaded or saved as a private dataset before the session ends.
- [ ] **Step 5: Choose the checkpoint** with the highest objective, using `unseen_select` as the unseen term. If two are within the margin, take the earlier one. Then score `unseen_final` **once**, for that checkpoint and the untrained model. If the checkpoint is clearly worse, do not submit it: take the earliest checkpoint that beats untrained on `seen` and `harder`, and report the result plainly to the user.
- [ ] **Step 6: Merge, hash and time.** Run `solve.py` offline on **one** T4 in the pinned environment, using the labelled proxies as the 2,000 puzzles (`seen` 1,400, `harder` 400, `unseen_select` 200). Expected: three valid files in under 95 minutes. From `generations.jsonl`, score the first sample, the first four and the adaptive result per split, and record them in `docs/ablations.md`. Set `targets` to the smallest vote count within the paired margin of the best that also meets the time limit.
- [ ] **Step 7: Write the README** with exact reproduction commands, run them from a fresh clone, and get an empty list from `check`.
- [ ] **Step 8: Commit and tag** `sft-safe-v1`. With the user's approval, push the tag to a private GitHub repository shared with the organisers, and upload the weights as a private, versioned Kaggle model. Record the commit hash, version link, parameter count and hashes. Have this ready before the organisers' dry run, about 24 hours before the deadline. The user submits the form.

---

## Order and people

Tasks 1–3 come first, then Task 4 as early as possible, since its speed figure sets the data size. Tasks 6, 7 and 8 depend only on Task 5 and can run in parallel with one another. Task 9 Step 4 waits for the starter kit; nothing before Task 10 is blocked by it.

GPU total: an estimated 19–24 of 30 weekly hours at 1,620 to 1,000 tokens/s, leaving 6–11 for GRPO and repeat seeds. At 500 tokens/s the unscaled plan needs about 33 hours, which is why Task 4 Step 7 can shrink it.
