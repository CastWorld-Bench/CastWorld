# A/B Data Access

CastWorld-A contains 300 forecasting episodes and CastWorld-B contains 100, both spanning 25 datasets. Each board supports system-level predictive evaluation and model-level evaluation in the common harness. The numerical data are stored in one directory per dataset using the Hugging Face `datasets` library's `save_to_disk` format. The `Dataset` loader provides training, validation, and fixed evaluation inputs, alongside access to CastWorld's contextual task bundles.

## Files

```text
benchmark_data/
  datasets/<dataset>/
    data-00000-of-00001.arrow
    dataset_info.json
    state.json
    metadata.json
    features.json
    splits.json
    train.csv, validation.csv, test.csv
    field_permissions.json
  test_inputs/A/<dataset>/
  test_inputs/B/<dataset>/
  test_labels/A/<dataset>/
  packs/A/<dataset>/
  packs/B/<dataset>/
  cohorts/A.json
  cohorts/B.json
  policies/A/<dataset>.json
  policies/B/<dataset>.json
  efficiency_profiles/<dataset>.json
  runtime/native_cache.jsonl
  runtime/native_models.json
```

Dataset directories contain a regular numerical series with the standard `item_id`, `start`, `freq`, and `target` fields. `past_feat_dynamic_real` contains historical numerical covariates; `feat_dynamic_real` contains declared known-future numerical covariates. `features.json` lists their names in array order. Existing CSV files and field dictionaries are retained. Missing observation slots in the full source series are represented by NaN, without interpolation; no observed value is replaced. The 400 fixed evaluation windows have regular timelines. Month-start observations use the GluonTS monthly Period frequency `M`; their actual timestamps remain unchanged in the task packs.

`test_inputs` contains one record per fixed forecasting episode. Its target contains history only. Future numerical covariates follow the original visibility masks. Non-numerical context, events, knowledge, historical cases, and tool definitions are accessed through the `packs` directories. A labels are public; B labels are held by the organizers and are not included in the public release.

The package includes cached native forecasts, reference resource profiles, and board-specific policy bindings. See [native-tool setup](REPRODUCTION.md#native-tools) for cache coverage and live inference. Native model weights are obtained separately. Changing the input windows requires new candidates for the changed inputs.

## Loading

Run `python tools/reproduce.py prepare` to materialize all 25 dataset directories. Install this repository's optional data dependencies for the numerical adapter:

```bash
python -m pip install -c requirements-reproduce.txt -e ".[data]"
export CASTWORLD_DATA=/path/to/CastWorld/benchmark_data
```

```python
from castbench.ab_data import Dataset

dataset = Dataset("iFLYTEK-Wind", board="A")
train = dataset.training_dataset
validation = dataset.validation_dataset
test = dataset.test_data
for model_input, future_label in test:
    pass
```

`training_dataset` is the training prefix; `validation_dataset` is the prefix through the validation endpoint. The loader preserves the chronological split endpoints, fixed episode IDs, history and horizon lengths, and float64 values. Its implementation is in `src/castbench/ab_data.py`.

Covariate channels use the same named order in the source series and A/B inputs. The loader rejects conflicting channel-order metadata; the public-data verifier checks channel values and masks against the Agent task bundles.

For B inference, use `Dataset(name, board="B").test_inputs`. Agent runs use `dataset.task_bundles()`, which returns the validated CastWorld bundles and registries with the same episode IDs. B scoring uses organizer-held labels.

## Results

The portable scorer writes `scores.json` in the run directory, containing per-episode scores and dataset-macro summaries. Metrics include MASE, RMSSE, the four dimension scores, and TotalScore. Forecast versions, interaction traces, and resource receipts are retained with the run. See [Getting Started](GETTING_STARTED.md#9-find-and-interpret-the-outputs) for the output structure and [Leaderboards](LEADERBOARDS.md) for publication status.
