# Stage 11 reproducibility record

The reproduction used a separate Stage 11 checkout on macOS arm64 with CPython 3.12.2. The existing project and its environments were read as reference inputs. Frozen files were kept in place. The README installation and audit commands specify `PYTHONHASHSEED=0`. Streamlit 1.51.0 and Matplotlib 3.11.2 are pinned as direct dependencies. The models, downloader, and evaluation use the Python standard library. A second clean virtual environment containing the project requirements passed all 64 unit tests (1.66 seconds on this machine) and `pip check`. ReportLab was used separately for the academic PDF.

## Commands

The [README workflow](../README.md#reproduce-the-experiment) lists the complete first-run commands. The following commands are for the current folder layout. Run them from the repository root after activating the environment. Audit, training, and verification logs were captured separately. The Streamlit check used an alternate loopback port to avoid the working project's port.

```sh
python -m pip install --no-cache-dir -r requirements.txt
python -m pip check
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
python -B -m scripts.download_data
mkdir -p .repro/results
python -B -m scripts.audit_dataset > .repro/dataset_audit.json
cmp .repro/dataset_audit.json results/dataset_audit.json
python -B -m ngram_lm.preprocessing --write-candidates .repro/candidates
python -B -m scripts.finalize_vocabulary --previous .repro/candidates/min_freq_2/vocab.json --output vocab.json
for model in unigram bigram trigram; do
  python -B -m "ngram_lm.$model" --train data/ud-english-ewt-v2.15/en_ewt-ud-train.conllu --output "${model}_model.json"
done
python -B -m scripts.validate --results-dir .repro/results
python -B -m scripts.evaluate_test --validation-dir .repro/results --results-dir .repro/results --freeze
python -B -m scripts.evaluate_test --validation-dir .repro/results --results-dir .repro/results
python -B -m unittest discover -s tests -v
python -B -m scripts.generate_demo --output .repro/results/demo_predictions.csv
python -B -m scripts.verify_reproduction
python -B -m streamlit run app.py --server.port 8503
```

From a separate terminal, `curl --fail --silent --show-error http://127.0.0.1:8503/_stcore/health` returned `ok`. The app root returned its Streamlit HTML page. The test suite includes an AppTest that exercises the example picker, explicit-token input and unseen-context warning.

## Actual results

| Check | Observation |
| --- | --- |
| Dataset download | All three official split files and the upstream license passed pinned SHA-256 checks |
| Deduplicated training | 11,712 sentences, 199,156 word tokens, 210,868 targets |
| Canonical vocabulary | 9,642 saved entries, 9,641 prediction targets, byte-identical SHA-256 |
| Count artifacts | All three SHA-256 values matched |
| Validation replay | 26,677 targets, shared alpha 0.01, byte-identical sweep, summary and context groups |
| Primary test replay | 26,450 shared targets, byte-identical metrics and summary |
| Secondary official test replay | 27,171 shared targets, byte-identical metrics |
| Demo prediction export | Five prefixes × three orders, byte-identical CSV |
| Test suite and app | 64/64 passed, local Streamlit health and frontend HTTP response verified |

In the original flat layout, the verifier matched the rebuilt vocabulary, all three models, and eleven regenerated outputs byte for byte. See [repository layout verification](#repository-layout-verification) for how the current verifier checks the replay fingerprint manifest. The primary test replay used the original Stage 7 training counts, shared alpha and target policy. It did not perform additional selection.

| Frozen file | SHA-256 |
| --- | --- |
| `vocab.json` | `0ba48b692417992a94e4a4fbb53590536fb265d9512861f99e5bf77ce9418138` |
| `unigram_model.json` | `d9c555200e33c28e0eeba35772498fccc0bf0a6b9734afd80fb7a4a035f017b4` |
| `bigram_model.json` | `3d68132edde2875647b71386d3bfc0b20d1ae51ff3b90a5a507a7fe9ba372488` |
| `trigram_model.json` | `3f1635691d4b7eb438aacd50ed45115e8095ac090565b40ef802a938d363a279` |
| `results/final_test_config.json` | `caadefca82534ca0aec5cc1628f5cdb5b4e49a0949ab33a3e0e656fa06fbda00` |
| `results/test_primary.csv` | `2f9704df2b561bd0712e55deb7a7ed572e0805f1b7a6313795134f2386e7af74` |
| `results/test_official.csv` | `d1123411db02a33475e3273bee34609808e18815be134e69534b40cae391f030` |
| `results/demo_predictions.csv` | `256ba64118716adbe71bb07cb9a8a15218f17ea4244c7d1247e5139324b1d2b6` |

[Full pre-test manifest](../results/final_test_fingerprints.json) · [Primary scores](../results/test_primary.csv) · [Secondary scores](../results/test_official.csv)

## Stage 11.1 pre-publication replay

The final audit used a fresh extraction of the Stage 11 archive, CPython 3.12.2 on macOS arm64, and a clean environment. The README’s install, `pip check`, and pinned official data download succeeded. The local data audit was also identical. The original Stage 11 run above documents training. Stage 11.1 loaded verified copies of the three frozen models for validation, test, and demo evaluation.

### Vocabulary-only check

After the documented environment setup and `python -B -m scripts.download_data`, run the following commands from the repository root. Only the training split supplies vocabulary counts. Validation is used for diagnostic statistics.

```sh
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
mkdir -p .repro/results
python -B -m ngram_lm.preprocessing --write-candidates .repro/candidates
python -B -m scripts.finalize_vocabulary --previous .repro/candidates/min_freq_2/vocab.json --output vocab.json
python -c 'from hashlib import sha256; from pathlib import Path; p=Path("vocab.json"); expected="0ba48b692417992a94e4a4fbb53590536fb265d9512861f99e5bf77ce9418138"; actual=sha256(p.read_bytes()).hexdigest(); print(actual); raise SystemExit(actual != expected)'
```

In addition to the digest check, a direct byte comparison against the local original succeeded. Shipping this reconstruction procedure in place of the vocabulary file is **pending professor approval**. [Assignment checklist](submission_checklist.md) · [Privacy audit](privacy_audit.md)

### Results and runtime checks

The replay used the two scoring commands and the `--freeze` command above, directed to `.repro/results`, with verified copies of the original model files. `verify_reproduction.py` matched four frozen vocab/model hashes and eleven regenerated outputs. This includes the validation sweep, the test metrics for both tracks, both lock files, the context summaries, and the demo predictions. The `unittest` command passed **64 of 64 tests**, including the Streamlit AppTest. The Streamlit launch command above was also exercised with the temporary port set to `8505`. The health endpoint returned `ok` and the app served its HTML root on loopback.

An additional integrity check matched all 90 non-environment original project files against the Stage 11 baseline. The publication copy’s 23 archived experiment files and figure images were byte-identical to the originals. The separately named public error-case CSV preserved all 30 numerical case/model rows and omitted full source text and identifying fields. Stage 11.1 updated release documentation and the academic PDF.

## Stage 11.3 clean README verification

The two command blocks in the [README](../README.md#vocabulary-reconstruction-and-privacy) ran in order from a fresh checkout using CPython 3.12.2 on macOS arm64. The pinned dependencies installed and `pip check` passed. The three UD English EWT v2.15 splits and upstream license matched their download checksums.

The vocabulary builder produced 9,642 saved entries and 9,641 prediction entries. A direct byte comparison with the local original and the README SHA-256 check both passed. The deterministic rebuilds of Unigram, Bigram, and Trigram also matched the original model JSON bytes. The verifier matched those four artifacts and eleven regenerated evaluation/configuration/demo files. Primary and official test results, validation selection, and the archived outcome figures retained their original bytes. All 64 unit tests passed. The Streamlit command was verified on temporary loopback port 8506.

The release ZIP and the tree of a local one-commit Git audit were compared path-for-path and byte-for-byte. The ignore rules excluded the reconstructed vocabulary, model tables, downloaded data, and local verification artifacts. The final scan is recorded in the [privacy audit](privacy_audit.md#stage-113-final-release-verification). Professor acceptance of local vocabulary regeneration for submission remains pending.

## Repository layout verification

Run the workflow above from a fresh checkout when starting with the reorganized source tree. A previous `.repro/results/` manifest records a different source layout and is rejected. Every archived result, including the Stage 7 fingerprint manifest, is preserved byte for byte. The replay manifest locks the current source paths and source bytes. The verifier requires its configuration, model, train/development data, and validation-result hashes to match the historical manifest and checks its evaluation-code hashes against the current tree. The ten other generated configuration, evaluation, and demo files must match the archive byte for byte.

The reorganized checkout reused the SHA-256-verified official split files and ran the full reconstruction with Python 3.12. All 64 unit tests passed, including the local Streamlit AppTest. A separate AppTest exercised all five examples in the public demo. The public app reads the screened archived CSVs and does not need downloaded data, a vocabulary, or model JSONs.

The reproduced error summary and pairwise comparison matched the archive byte for byte. To reproduce those tables and generate plots into the replay directory, run these commands after scoring. The error-analysis export can include original source excerpts and should stay local.

```sh
python -B -m scripts.analyze_errors --archive-dir .repro/results --results-dir .repro/results
python -B -m scripts.plot_validation --results-dir .repro/results
python -B -m scripts.plot_test --results-dir .repro/results
python -B -m scripts.plot_error_analysis --results-dir .repro/results
```

## Initial GitHub publication record

The initial release procedure used the screened ZIP. These commands document that procedure and apply to a new repository setup.

```sh
unzip -q ngram-language-model-from-scratch.zip -d ngram-release
cd ngram-release/ngram-language-model-from-scratch
git init -b main
git status --short --ignored
git add -- .
git diff --cached --name-only
git commit -m "Initial reproducible NLP project release"
git ls-tree -r --name-only HEAD
```

After explicit publication approval, use the authenticated GitHub CLI account that will own the new public repository. Confirm the active account and use the available repository name.

```sh
gh auth status
gh repo create ngram-language-model-from-scratch --public --source=. --remote=origin --push
```

[GitHub CLI publication command](https://cli.github.com/manual/gh_repo_create)
