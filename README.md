# DSW | Dual Signal Watermarking

Anonymous research code for generating watermarked text and detecting both signals in short edited fragments. The release includes the frozen detector, input manifests, baseline adapters and evaluation scripts. It contains no historical model outputs or paper result tables. A successful environment check does not establish numerical agreement with the paper.

## Quick start

Run from the extracted project root. Use Linux x86-64, Bash, Git, Python 3.12 and an NVIDIA GPU with a driver compatible with CUDA 12.8. The Llama configuration uses 4-bit bitsandbytes. The scripts expect symlinks and a writable checkout. Start with the lightweight input check, which does not download assets, load a model or run an experiment.

```bash
python3.12 dsw_preflight.py --inputs-only
```

Set up a clean environment. Install the CUDA wheels first. The remaining runtime requirements are pinned in `requirements.txt`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0+cu128 torchvision==0.23.0+cu128
python -m pip install -r requirements.txt
python -m pip check
```

### External assets

Review `prepare_assets.py` before running. It lists repository URLs or model IDs, revisions, local destinations and the corpus checksum. Downloads require internet access and substantial disk space. Review and comply with each upstream license. If access is restricted, obtain the required permissions and authenticate locally. Do not put credentials in source files.

```bash
python prepare_assets.py code
python prepare_assets.py data
python prepare_assets.py models
bash run_dsw.sh check
```

The first three commands can also be run as `python prepare_assets.py all`. Asset preparation uses the revisions pinned for this release. The Qwen, Llama and NLI download revisions have not been compared byte-for-byte with the original model cache. The experiment launcher uses offline mode. Its GPU check loads OPT, Qwen and Llama one at a time for a forward pass. It does not test every baseline or score any samples.

- The two prompt manifests contain article identifiers, split labels and token IDs from [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext) (raw v1, first training shard, CC BY-SA 3.0, derived from Wikipedia). The data preparation step verifies the SHA-256 digest of the external Parquet file. Preserve the original row order.
- Generators and editor use [OPT](https://huggingface.co/facebook/opt-1.3b), [Llama 3.1 Instruct, 4-bit](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit) and [Qwen 2.5 Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct). Other checkpoints support DualGuard and semantic screening.
- External implementations are [TextSeal](https://github.com/facebookresearch/textseal), [DualGA](https://github.com/ZhongzeCai/DualGA) and [DualGuard](https://github.com/hlee-top/DualGuard). The launcher imports code from these checkouts. Keep their directory names unchanged.

## Experiment stages

To run the full sequence, use `bash run_dsw.sh all`. Alternatively, execute individual commands in the following order. Finish each prerequisite before starting a dependent stage. The final column gives paths **relative to `experiments/`**.

| Command | Prerequisite | Main output |
| --- | --- | --- |
| `bash run_dsw.sh opt` | check | `fresh-evaluation/confirmation/{quality,detection}.json` and `fresh-evaluation/item-scores.json` |
| `bash run_dsw.sh llama` | check | `supplement/llama-full-dsw/{report,summary}.json` |
| `bash run_dsw.sh ablation` | opt | `ablation/quality.json`, `ablation/gen_*.json`, `ablation/branch_*.json` |
| `bash run_dsw.sh stats` | opt, llama | `supplement/opt-confidence.json` and `supplement/common-*.json` |
| `bash run_dsw.sh branches` | opt, llama | `ablation/opt_*.json`, `ablation/llama_*.json`, `ablation/ci-*.json` |
| `bash run_dsw.sh semantics` | opt | `supplement/semantics-qwen-summary.json` and `supplement/fact-review-qwen/` |
| `bash run_dsw.sh null` | opt | `supplement/large-null-results.json` |

Some generation stages reuse files when they exist. Use a fresh checkout for a new configuration or seed. Do not run two stages concurrently in the same checkout. Configuration files and generated data share directories. Preserve the distributed files when retrying an interrupted job. Keep the administrator key separate from blinded review material.

## Configuration map

- **OPT.** `run_dsw_opt.sh` sets generation parameters. `experiments/fresh-evaluation/benchmark/test/` holds the OPT settings and manifest. Seed 9632741. `experiments/guarded_generation.py` implements candidate constraints.
- **Llama.** The source manifest in `iteration8h/new-key/test/` uses seed 4780319. `experiments/supplement/llama_generate.py` converts prompts and prepares calibration data with seed 7293182. `llama_full_generate.py` in the same directory defines generation parameters. The launcher uses 100 of 220 test articles for strong rewriting. The shared index sampler in `generate_watermark_edited_text.py` uses seed 471040. Eligible counts after tokenization are computed at runtime.
- **Detector.** Both input manifests contain 500 calibration and 220 test prompts. `joint-feedback/settings.json` and `multi-fresh/settings.json` contain experimental keys and generation settings. `iteration8h-spans/development.json` contains the selected detector coefficients. `joint-dualga/metrics.json` holds the DualGA target parameter. These are evaluation inputs. Do not use the published experimental keys for deployment.
- **Analysis.** See `iterate_fragment_detector.py`, `experiments/score_sweep.py`, `experiments/supplement/llama_paper_evaluate.py` and `experiments/ablation/paper_core.py`. Use the documented launcher for the release protocol. Some imported modules also expose standalone development commands requiring additional data.

## Troubleshooting

If a model cannot load offline, check the paths in `prepare_assets.py` and the local disk space. If a score file is missing, verify that the preceding stage completed and inspect the ablation logs under `experiments/ablation/`. For CUDA memory errors, check for competing jobs before changing the batch size. Changing batch size can affect sampling. Record any deviations along with package versions and hardware when reporting results.
