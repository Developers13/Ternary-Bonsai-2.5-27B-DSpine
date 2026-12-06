# Ternary-Bonsai-2.5-27B DSpine (Training, Export & Evaluation Backup)

Training pipeline, ternary LSQ-QAT / MUSA adaptation, `.ninfer` conversion scripts, deployment wrappers, and reproducible evaluation suites & results for **`Developers13/Ternary-Bonsai-2.5-27B-DSpine-NInfer-v3`**.

- **Hugging Face Weights & Model Card**: https://huggingface.co/Developers13/Ternary-Bonsai-2.5-27B-DSpine-NInfer-v3
- **Target Model**: [WaveCut/Ternary-Bonsai-2.5-27B-PTQ1_0-NInfer-v3](https://huggingface.co/WaveCut/Ternary-Bonsai-2.5-27B-PTQ1_0-NInfer-v3) (`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`)
- **Base DSpine Drafter**: [tencent/Qwen3.8-27B-DSpine-b16](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16)

## Repository Layout

- `train/` — DSpine distillation (`00~08`, `prep_round3_data.sh`, `run_round3.sh`), 5L ternary LSQ-QAT & MUSA training/packing (`dspine_bonsai25_train/ternary_teacher/`), and `models/qwen38_base/` tokenizer/config.
- `eval/` — `SPEED_BENCH_EVAL_GUIDE.md`, AIPerf / `.ninfer` export wrappers, Round 4 frozen suites & results (`r4_pipeline/`), Round 5 controlled `4K–96K` length diagnostics (`r5_longctx_diag/`), Round 3 `gdn32` / `bt64` / `--draft-tokens 11` eval results (`5l_lsq_2026-12-04/`), and `swe-traces/`.
- `deploy/` — Production NInfer-all Docker / `llama-swap` launch scripts and `.ini` configs.
- `hf_release/` — Published Hugging Face model card (`README.md`) and `SHA256SUMS`.

> **Note:** Credentials (`BONSAI_API_KEY` in `eval/swe-traces/run_draft_sweep.sh`), private host references, and binary weights (`.ninfer`, `.safetensors`) are sanitized/excluded. Full `SPEED-Bench` datasets can be fetched via `nvidia/SPEED-Bench`.
