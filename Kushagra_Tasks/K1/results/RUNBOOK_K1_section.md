## K1 results (Google Colab Pro, NVIDIA L4)

| Item | Status |
|---|---|
| vLLM version | 0.33.0 (torch 2.14.0+cu130, transformers 5.20.2, peft 0.21.2, Python 3.13.16) |
| GPU | NVIDIA L4, 23034 MiB, compute capability 8.9, bf16 yes; driver 580.82.07, CUDA Version: 13.0 |
| vLLM works next to the training model (Qwen2.5-1.5B-Instruct, 45% GPU share, float16) | yes |
| LoRA hot-loading works (Qwen2.5-1.5B-Instruct) | yes: untrained adapter 8/8 unchanged; updated adapter changed 2/8, matches training model 8/8 exactly, 8/8 on the first words |
| vLLM works next to the training model (Qwen2.5-3B-Instruct, 45% GPU share, float16) | yes |
| LoRA hot-loading works (Qwen2.5-3B-Instruct) | yes: untrained adapter 8/8 unchanged; updated adapter changed 1/8, matches training model 8/8 exactly, 8/8 on the first words |
| vLLM works next to the training model (Qwen3-4B, 45% GPU share, float16) | yes |
| LoRA hot-loading works (Qwen3-4B) | yes: untrained adapter 8/8 unchanged; updated adapter changed 4/8, matches training model 8/8 exactly, 8/8 on the first words |
| Partition / GRES string | Not applicable: Colab Pro runtime (no Slurm) |
| W&B | not set up (no WANDB_API_KEY secret) |

Generation time for one training step (1,280 answers; the optimizer part is measured in K4):

| Model | vLLM (s/step) | HF fallback (s/step) | vLLM speed-up | GPU left for training (GB) |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 7.8 | 212.7 | 27.3x | 9.13 |
| Qwen2.5-3B-Instruct | 7.2 | 215.4 | 30.0x | 6.13 |
| Qwen3-4B | 11.0 | 231.0 | 21.0x | 4.47 |

**Decision (vLLM vs HF):** Use vLLM (`generation.backend: vllm`, as in `configs/base.yaml`). No deviation needed.

Unit tests on Colab: i_low': 0.013999999999999999, 'estimate': 0.018}, ...}, ...}}
E         Use -v to get more diff

tests/test_figures.py:30: AssertionError
=========================== short test summary info ============================
FAILED tests/test_figures.py::test_fixture_matches_generator - AssertionError...
 (known failure: `test_figures.py::test_fixture_matches_generator`, package-version difference).
Note: `tf.data.splits.load_questions` returns duplicate rows (dev: 1,796 rows for 1,000 questions); the K1 test de-duplicates by `question_id`.