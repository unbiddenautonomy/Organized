# Model files to copy

Model files (`*.joblib`) are not stored in Git. A fresh clone has the code but cannot run until the files below are copied into the same relative paths.

Generated on 2026-11-23 from the working copy. Every file was hashed and matched its last committed version.

## How to restore

1. Copy the files from a machine that has them, keeping each path relative to the repository root.
2. Run `python setup/voltr.py preflight --pipeline all`. It checks the deployed models against `setup/model_manifest.json`.
3. For VolPred research files, compare with the SHA-256 column below.

To run live IVRV only, the 18 IVRV files are enough.

**Existing clones (one time only):** the pull that stops tracking the models removes them from that working copy. While VolTr is stopped, run `git pull`, then `setup\restore_models.bat`. It puts back every missing model from Git history, never overwrites an existing model, and is safe to run again. Later pulls leave the models alone. Checking out a commit older than the untracking commit and returning to `main` removes them again, and the same script fixes that.

## Summary

| Group | Needed | Files | Size | Folders |
|---|---|---:|---:|---:|
| IVRV | Required: live pipeline | 18 | 10.6 MB | 5 |
| PCR | Required only if PCR is enabled | 20 | 0.0 MB | 4 |
| 43 Weeks | Required only if 43 Weeks is enabled | 77 | 578.3 MB | 14 |
| RV180 weeks | Required only if rv180weeks is enabled | 2 | 0.2 MB | 2 |
| RV120 | Required only if RV120 is enabled | 2 | 0.0 MB | 1 |
| VolPred research | Optional: research only | 82 | 0.6 MB | 15 |
| **Total** | | **199** | **589.6 MB** | **39** |

## Directory structure

The files are grouped by pipeline, so they are not scattered at random. Three things are untidy:

- 43 Weeks uses `atm_reference_models/` and `otm_models/`, while the other pipelines use `models/`.
- 54 files are byte-identical copies of another file, wasting 0.1 MB. Code may load them by their separate names, so they must not be removed without tracing those loads.
- 43 Weeks holds 578.3 MB of the 589.6 MB total, although it is currently disabled.

```text
pipelines/
  ivrv/models/<model>/
  pcr/models/<model>/
  rv120/models/
  weeks43/atm_reference_models/<model>/
  weeks43/otm_models/<model>/
research/
  volpred/model/<model>/
```

## Not in Git and not listed file by file

- Secrets and machine settings must be set up on each machine, never copied into Git: `machine.local.json`, `pipelines/rv120/config.json`, `pipelines/legacy_spot_iv/config.json`, and `VOLTR_DB_PASSWORD`.
- Daily contract masters in `runtime/contracts/` are downloaded automatically.
- Training data (`datasets/`, each pipeline's `data/`, and the sibling `data/` folder) and research outputs (`research/**/artifacts*/`) are needed only for retraining or research.

## RV180 weeks (Required only if rv180weeks is enabled)

Never in Git history, so `restore_models.bat` cannot restore these: copy them by hand, then run `setup\setup_rv180weeks.bat`.

| File | Size | SHA-256 |
|---|---|---|
| `week1_hgb_180m_inference/model.joblib` | 0.1 MB | `94f8a4f8d9e328dba75346d2c9bb296324ac2fe7bb10de688c83fcebeb9923e7` |
| `week2_hgb_180m_inference/model.joblib` | 0.1 MB | `1eb4191d62c7375744c3d036a96744b15baee20a482daae3d12f5e9f01c779e0` |

## IVRV (Required: live pipeline)

| File | Size | SHA-256 |
|---|---:|---|
| `pipelines/ivrv/models/combined_atm_iv_rv_convergence_v2_120m/combined_convergence_classifier.joblib` | 0.6 MB | `3fea22173e632e9484c812cfec715ceb87ea3b84535ff1b5313b173876d86044` |
| `pipelines/ivrv/models/combined_atm_iv_rv_convergence_v2_120m/combined_direct_lightgbm.joblib` | 0.5 MB | `18ec60fa3bb4f85f580693cf16cddaddc9d0fe697f61c61b27c997151965ee77` |
| `pipelines/ivrv/models/combined_atm_iv_rv_convergence_v2_120m/combined_error_correction_ridge.joblib` | 0.0 MB | `4b2b8a9d11ba4da285a9fcc6ec8ab14fd5b2178082157acaefdedcc11b6b539a` |
| `pipelines/ivrv/models/combined_atm_iv_rv_convergence_v2_120m/combined_monotonic_xgboost.joblib` | 0.4 MB | `351c60111dd2793f74c684641ec8bc6e361412da7b51cc766fd60fae633e9c77` |
| `pipelines/ivrv/models/combined_atm_iv_rv_convergence_v2_120m/combined_ngboost.joblib` | 0.5 MB | `da1db0d7dceec0423e9d79a09041dcbd5911bc55987ed9be90b12f461efc4fd7` |
| `pipelines/ivrv/models/combined_atm_iv_rv_convergence_v2_120m/combined_quantile_lightgbm.joblib` | 1.4 MB | `9ea0563e8249a0f300c34610c96c5e56386def8b67c567cf89a61d431b358e5f` |
| `pipelines/ivrv/models/combined_atm_iv_rv_convergence_v2_120m/combined_three_model_ensemble.joblib` | 0.9 MB | `c6ef4043a9719076b4b9679b3f3f4348520fc8d7526ee36c4874ec92ca8a2a31` |
| `pipelines/ivrv/models/fixed_atm_strike_iv_legs_60m/call_hist_gradient_boosting.joblib` | 0.7 MB | `e36e7736b326ee90eb925bbc909128df474cf0db6a5a907a115e1a13aa3bba65` |
| `pipelines/ivrv/models/fixed_atm_strike_iv_legs_60m/call_lightgbm_q10.joblib` | 0.6 MB | `6dea4987323d2f2521e26758ae093d7777416a88301c240b5818278cab49a6e4` |
| `pipelines/ivrv/models/fixed_atm_strike_iv_legs_60m/call_lightgbm_q50.joblib` | 0.6 MB | `a29f45e7f0115449dbb87f732dfda3f40f43569913bde7a637ac734155f23130` |
| `pipelines/ivrv/models/fixed_atm_strike_iv_legs_60m/call_lightgbm_q90.joblib` | 0.6 MB | `f0da770f888882bb9b95f61bb524b228cbb6e5de7b386e86148128e1b4203b97` |
| `pipelines/ivrv/models/fixed_atm_strike_iv_legs_60m/put_hist_gradient_boosting.joblib` | 0.7 MB | `aa132b7a9759ebb58e86accad6d0f75939276316e0965bad53e89e8b1bfe95e9` |
| `pipelines/ivrv/models/fixed_atm_strike_iv_legs_60m/put_lightgbm_q10.joblib` | 0.6 MB | `0ebe493756db615be0f6a0efc20806821a433f3284192d42ef095ea930e01add` |
| `pipelines/ivrv/models/fixed_atm_strike_iv_legs_60m/put_lightgbm_q50.joblib` | 0.6 MB | `e1b810f8be46ccab7c4c55f56a708146e2d3a3ab5b04970e76ed9a41ea946f52` |
| `pipelines/ivrv/models/fixed_atm_strike_iv_legs_60m/put_lightgbm_q90.joblib` | 0.6 MB | `fe7e66b2b4bee7568d667196e2ea0d032fe27e0e7fad3cdd97ff218f46a14831` |
| `pipelines/ivrv/models/fixed_strike_rv_forecast_120m/xgboost.joblib` | 0.8 MB | `7c553ac0c252d52a649295d9d89a702dba5e8ca3f6833f71386c584315694957` |
| `pipelines/ivrv/models/rising_rv_120m/best_model.joblib` | 0.3 MB | `9bde9ca7cb89a426f159351da2ac997fc9005489f7f82e90539b6adfb468a982` |
| `pipelines/ivrv/models/rv_decline_event_no120/winner.joblib` | 0.0 MB | `7d4f0e9a14f529c8ef32d48e5b466b7a88c58cc8be39e4a5bbe5927da23c1f26` |

## PCR (Required only if PCR is enabled)

| File | Size | SHA-256 |
|---|---:|---|
| `pipelines/pcr/models/holding_period_model/imputer_120m.joblib` | 0.0 MB | `ed82ad3f8b0afd0d915a9f7ef054670866fcbc974b49ea64ba3e2c8a7163dd59` |
| `pipelines/pcr/models/holding_period_model/imputer_60m.joblib` | 0.0 MB | `ed82ad3f8b0afd0d915a9f7ef054670866fcbc974b49ea64ba3e2c8a7163dd59` |
| `pipelines/pcr/models/holding_period_model/model_bundle.joblib` | 0.0 MB | `4d3f545e2f2f12a780b780a4568480cbc7c7cc1bc0cdceb4b32021bc33d0240e` |
| `pipelines/pcr/models/holding_period_model/model_pipeline.joblib` | 0.0 MB | `d67f0be5c503aa89c5d9fdcead32e8b30930cb3ae8a7af09168f0de65222f706` |
| `pipelines/pcr/models/holding_period_model/scaler_120m.joblib` | 0.0 MB | `90b1aed9994122eebfbc251f0dcfc501586758fe89ea5c3d01c018a74d253f25` |
| `pipelines/pcr/models/holding_period_model/scaler_60m.joblib` | 0.0 MB | `90b1aed9994122eebfbc251f0dcfc501586758fe89ea5c3d01c018a74d253f25` |
| `pipelines/pcr/models/straddle_decay_model/imputer.joblib` | 0.0 MB | `ca6f7879b75eedf6ce108774aa9f1149330a772bc4912a7fdc395e2ff4968c5f` |
| `pipelines/pcr/models/straddle_decay_model/model_bundle.joblib` | 0.0 MB | `f4115ed441d6175bed909a65e827f949811a958ec612c338d9412ce41e8c4983` |
| `pipelines/pcr/models/straddle_decay_model/model_pipeline.joblib` | 0.0 MB | `f3583c58d4fccd2e34b5490449683c882546946b1ae88108006c8fa3b6e309d2` |
| `pipelines/pcr/models/straddle_decay_model/scaler.joblib` | 0.0 MB | `65fdc33cc3c0fa478002be1c5f7cf4626b3fcac4dc9b2dca179cc6c4e13d7dab` |
| `pipelines/pcr/models/tail_risk_model/imputer.joblib` | 0.0 MB | `8efc077f82bad286dbcce1ff1bba166989f5cd87a9a36eca7e7825198750a18b` |
| `pipelines/pcr/models/tail_risk_model/model_bundle.joblib` | 0.0 MB | `3277675477423a5132ffd70936468f86aa3b2e095d64d9f848fd7e659b1e76c1` |
| `pipelines/pcr/models/tail_risk_model/model_pipeline.joblib` | 0.0 MB | `2417ab9171b4b8b8dcdc73e4aa19f1d2cac902f538eeb65615fa187bf469f5fb` |
| `pipelines/pcr/models/tail_risk_model/probability_calibrator.joblib` | 0.0 MB | `dff142e08f78488ba833c111f48539087633ecf24b8ae5d66e258c41c92d1285` |
| `pipelines/pcr/models/tail_risk_model/scaler.joblib` | 0.0 MB | `fa1e043d0348b272f87e2865535ae869712c140d5e6637f31e86e291cd739234` |
| `pipelines/pcr/models/win_probability_model/imputer.joblib` | 0.0 MB | `8efc077f82bad286dbcce1ff1bba166989f5cd87a9a36eca7e7825198750a18b` |
| `pipelines/pcr/models/win_probability_model/model_bundle.joblib` | 0.0 MB | `f999597fc079f6045760ed2bd0147e64ccc782d65e6a7ef5ab25e6a0b32e973b` |
| `pipelines/pcr/models/win_probability_model/model_pipeline.joblib` | 0.0 MB | `fe7780eabeeb7069da6d81aa8c9c370ceacea471e3118652c26bea164e63d1c2` |
| `pipelines/pcr/models/win_probability_model/probability_calibrator.joblib` | 0.0 MB | `bd5acc73cdc60b6991609b383b18cbc75032d2095b59721531f7600f2122a236` |
| `pipelines/pcr/models/win_probability_model/scaler.joblib` | 0.0 MB | `fa1e043d0348b272f87e2865535ae869712c140d5e6637f31e86e291cd739234` |

## 43 Weeks (Required only if 43 Weeks is enabled)

| File | Size | SHA-256 |
|---|---:|---|
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_120m_lightgbm_classifier/estimator.joblib` | 0.6 MB | `7d9780445c106e02ad6477965e379abeb0d7615bca5927309dc4d90b0d47c03c` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_120m_lightgbm_classifier/model.joblib` | 0.6 MB | `617e2949781829cb8058ed83983820f45841b2c2171be18693e8e30c83adb698` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_120m_lightgbm_classifier/pipeline.joblib` | 0.6 MB | `7f9779077920fab495894ecd42ddc8bca62ac9febe14935a0e5086cd2b9cb158` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_120m_lightgbm_classifier/preprocessor.joblib` | 0.0 MB | `5a20d77200090385fa6d82b32d3790346cc471d99d9d6170cbd382a04585cb59` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_120m_lightgbm_classifier/scaler.joblib` | 0.0 MB | `a299ca325cedabc26be174648623e06a15d7fda32238c3addd30fceaf321ea65` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_180m_logistic_c01/estimator.joblib` | 0.0 MB | `1f601fcebc2ae9cc734ec3996f18157d84d1a7a52e690c6f3eed1922dfd13e31` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_180m_logistic_c01/model.joblib` | 0.0 MB | `2e8d708c188c41f6dda255290d50d2cefc15c29bc12e5e94ac2b7c2a07dd666f` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_180m_logistic_c01/pipeline.joblib` | 0.0 MB | `ccc2a99e9d59364656da3455632268500936efb7d0755bf17e0058114f39810c` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_180m_logistic_c01/preprocessor.joblib` | 0.0 MB | `5e37afe383896fda1c3c4ddbaab1901056eda9333db10a34903e7f42584df5c0` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_180m_logistic_c01/scaler.joblib` | 0.0 MB | `ea2d4a2e538321e6e68b26ca439f2b8cf1bce1765a09eefdf5897a85a277d360` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_30m_extra_trees_classifier/estimator.joblib` | 55.0 MB | `3928bceddbe4db2c423ea02403afaf88f14667f34ab0d87ad78bb8915d567e40` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_30m_extra_trees_classifier/model.joblib` | 55.0 MB | `5c47f648778508f9b56b7acee4723ab7323cbebbc7a81ec66db6542f0843783b` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_30m_extra_trees_classifier/pipeline.joblib` | 55.0 MB | `6c953ab77d886d27b7a81a740001463a04f65ee772429a92a32911ec9b05e994` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_30m_extra_trees_classifier/preprocessor.joblib` | 0.0 MB | `4e9231e9cbba63851bf0cf381a299f24c9c0bb33361cdf8a542098906bc925e9` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_30m_extra_trees_classifier/scaler.joblib` | 0.0 MB | `a299ca325cedabc26be174648623e06a15d7fda32238c3addd30fceaf321ea65` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_30m_tail_veto_overlay_experimental/entry_pipeline.joblib` | 55.0 MB | `fe246a632c26ad87423cb9f7a956fe9d99c7c4ea0481143044c7fd74b3aca794` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_30m_tail_veto_overlay_experimental/estimators.joblib` | 80.8 MB | `6190ddaf56224321f39484934e749888a1f7bbfce21abc9217abd69ace2f7e77` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_30m_tail_veto_overlay_experimental/model.joblib` | 99.6 MB | `a61ee789337152cf2ad3865d9e535205921c09ad1cd8f3519028d8ab6ad2cef4` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_30m_tail_veto_overlay_experimental/preprocessor.joblib` | 0.0 MB | `3f5c5d43548da9f6e0bf89ec0c357251a015a303e24881e4a59f3c0c80a4829b` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_30m_tail_veto_overlay_experimental/scaler.joblib` | 0.0 MB | `b9827dce32aaf5dadf1e46f1e75785c81fd3f0f27eb821b9ac33ed03fca4e8b6` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_30m_tail_veto_overlay_experimental/tail_veto_pipeline.joblib` | 44.6 MB | `e987af1d8e0c97362aef9fbe4888ccad72e1f5b779e7363a663e86c4dbf20b20` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_60m_lightgbm_classifier/estimator.joblib` | 0.6 MB | `0795d996eb1a99492e99570899e8e201690dcb8dde97dcc089048a0553f4aee9` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_60m_lightgbm_classifier/model.joblib` | 0.6 MB | `33d319dd3680a62848e96470be5379eeac4d534311ce5a3bfbb48ebb265e05e9` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_60m_lightgbm_classifier/pipeline.joblib` | 0.6 MB | `fb97afb835fabc6fab63cb9bdd9083d8abba47346e25ad680c1278aecfde8dc3` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_60m_lightgbm_classifier/preprocessor.joblib` | 0.0 MB | `d0290c1bf6398bf7aa93d14c290a85cfd3233799f4efe0a31246064e588ba081` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_60m_lightgbm_classifier/scaler.joblib` | 0.0 MB | `a299ca325cedabc26be174648623e06a15d7fda32238c3addd30fceaf321ea65` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_90m_extra_trees_classifier/estimator.joblib` | 4.7 MB | `1423fa5091c5a4f97cf9c1acd495acee9f33dd9f95f9673d9c935db9231ba51d` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_90m_extra_trees_classifier/model.joblib` | 4.7 MB | `65941727bfad44cf1371150099886b9d8e8a29567683cab67aa5057ded44979c` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_90m_extra_trees_classifier/pipeline.joblib` | 4.7 MB | `79c1017597cfe5bf6ba5bf1c4cd47ef6d7e3264825bb28c047922650ac93fe31` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_90m_extra_trees_classifier/preprocessor.joblib` | 0.0 MB | `543d2693844500c79b5ed6bdc1ed9124871e70b0d007c0fa89005fa7199adfb3` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_90m_extra_trees_classifier/scaler.joblib` | 0.0 MB | `a299ca325cedabc26be174648623e06a15d7fda32238c3addd30fceaf321ea65` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_90m_high_win_rate_hybrid/classifier_estimator.joblib` | 4.7 MB | `7bfd83e121be8ff0748d3bad509886a084fec4e8b02724ac9b0691fedac9a695` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_90m_high_win_rate_hybrid/classifier_pipeline.joblib` | 4.7 MB | `cc3953aa905541cf463e79e7129e58671f786b59a1e634885f8ee56f72e8a44d` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_90m_high_win_rate_hybrid/classifier_preprocessor.joblib` | 0.0 MB | `543d2693844500c79b5ed6bdc1ed9124871e70b0d007c0fa89005fa7199adfb3` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_90m_high_win_rate_hybrid/classifier_scaler.joblib` | 0.0 MB | `a299ca325cedabc26be174648623e06a15d7fda32238c3addd30fceaf321ea65` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_90m_high_win_rate_hybrid/model.joblib` | 5.2 MB | `578e053b680c9b96f73f0c96c690bfed7427580664600b2dfe6b68da0d4f9462` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_90m_high_win_rate_hybrid/regressor_estimator.joblib` | 0.5 MB | `8cf173922690ac59b60b5f25861f9b5fa3cb4eb93d6a0a638d807932c01a3454` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_90m_high_win_rate_hybrid/regressor_pipeline.joblib` | 0.5 MB | `e2c1a5164b7a9b404877e46eca6a7e6cc94798cfad6a6605b1e5566b4aabf911` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_90m_high_win_rate_hybrid/regressor_preprocessor.joblib` | 0.0 MB | `543d2693844500c79b5ed6bdc1ed9124871e70b0d007c0fa89005fa7199adfb3` |
| `pipelines/weeks43/atm_reference_models/banknifty_fixed_atm_90m_high_win_rate_hybrid/regressor_scaler.joblib` | 0.0 MB | `a299ca325cedabc26be174648623e06a15d7fda32238c3addd30fceaf321ea65` |
| `pipelines/weeks43/atm_reference_models/tail_veto/tail_veto_120m.joblib` | 0.3 MB | `fff35b933d95696c49ccd12191b0492984fecf71b51168101afd4d5d69c9bd64` |
| `pipelines/weeks43/atm_reference_models/tail_veto/tail_veto_180m.joblib` | 19.0 MB | `cd4bdc65e2f2501dfcb261ef65caaa1684669739f384cc5cc6f3da2591cdd67f` |
| `pipelines/weeks43/atm_reference_models/tail_veto/tail_veto_30m.joblib` | 44.6 MB | `43de4e92220ab1b2fe856e35c4e0a66861481a56282b97b875f6311b75b95f5d` |
| `pipelines/weeks43/atm_reference_models/tail_veto/tail_veto_60m.joblib` | 35.8 MB | `80dfab60cba5bddf40bcaac3937f5831a963ccf0aa4f70923f5cad71561300bd` |
| `pipelines/weeks43/otm_models/extra_trees/calibrator.joblib` | 0.0 MB | `c8c0d71236fb68d19db13526448f31ae1558de1148c15d31e252642ad2fd0f45` |
| `pipelines/weeks43/otm_models/extra_trees/estimator.joblib` | 0.0 MB | `c36119b4715ea3ba3c48ec00c909783a5db99fe7477ecac7f690aeacef314247` |
| `pipelines/weeks43/otm_models/extra_trees/model.joblib` | 0.0 MB | `d32b911048e87529b134e87c9d8b573d205dea192027c268ba082d13c7807078` |
| `pipelines/weeks43/otm_models/extra_trees/pipeline.joblib` | 0.0 MB | `02d463d4970ec572f0f496c52d1cff7bacbf488ea28bea9a00e59831e1647dd2` |
| `pipelines/weeks43/otm_models/extra_trees/preprocessor.joblib` | 0.0 MB | `afb40c72bcc2de510ce668e37cc9539f90f4d4dd84e639b80add59ae59ffd976` |
| `pipelines/weeks43/otm_models/extra_trees/scaler.joblib` | 0.0 MB | `2a3176cc1fbc10f1071e300e2acf5c77b7959f9a49202f0c2c657f84635f31a2` |
| `pipelines/weeks43/otm_models/lightgbm/calibrator.joblib` | 0.0 MB | `c78206645cdb1e905b2fc0e73c77ff3eacf5a1c659b33bf891082eb2771a54de` |
| `pipelines/weeks43/otm_models/lightgbm/estimator.joblib` | 0.0 MB | `30955144a010cbe0150bd0ee1538c59357a3aa7d7195f95955353857e1c8fbbe` |
| `pipelines/weeks43/otm_models/lightgbm/model.joblib` | 0.0 MB | `1b29ca2dec600c02d99c41803b7015c7ea96694772e6708e77a217b59356c2ae` |
| `pipelines/weeks43/otm_models/lightgbm/pipeline.joblib` | 0.0 MB | `2d181aff67ad753a651ffd504d211d7db35a53d20e6b79d10c280f3549145125` |
| `pipelines/weeks43/otm_models/lightgbm/preprocessor.joblib` | 0.0 MB | `afb40c72bcc2de510ce668e37cc9539f90f4d4dd84e639b80add59ae59ffd976` |
| `pipelines/weeks43/otm_models/lightgbm/scaler.joblib` | 0.0 MB | `2a3176cc1fbc10f1071e300e2acf5c77b7959f9a49202f0c2c657f84635f31a2` |
| `pipelines/weeks43/otm_models/lightgbm_huber/estimator.joblib` | 0.0 MB | `b9aeb109ed584d46b28d404fe6401e860dcadfdec1b545e99dc6691fc3805bd3` |
| `pipelines/weeks43/otm_models/lightgbm_huber/model.joblib` | 0.0 MB | `bba28eb9d0f36709d80f1a7a73a6ffac53027e8c0f81f957adef10185962b71f` |
| `pipelines/weeks43/otm_models/lightgbm_huber/pipeline.joblib` | 0.0 MB | `08b07d1684b9feebfc40e9cc7dfcb75ef05a5d264d5aa43f5a13353f05ca59fd` |
| `pipelines/weeks43/otm_models/lightgbm_huber/preprocessor.joblib` | 0.0 MB | `afb40c72bcc2de510ce668e37cc9539f90f4d4dd84e639b80add59ae59ffd976` |
| `pipelines/weeks43/otm_models/lightgbm_huber/scaler.joblib` | 0.0 MB | `2a3176cc1fbc10f1071e300e2acf5c77b7959f9a49202f0c2c657f84635f31a2` |
| `pipelines/weeks43/otm_models/logistic/calibrator.joblib` | 0.0 MB | `64e407a2f314a22e96bc9c67e19d1293c7d04708e6a5e1cf01449ae99bf8d7d4` |
| `pipelines/weeks43/otm_models/logistic/estimator.joblib` | 0.0 MB | `03cb47359c25c8b65afecada77fac116aae6e32fb3b759eaa0893d03cd3067b5` |
| `pipelines/weeks43/otm_models/logistic/model.joblib` | 0.0 MB | `de25fa7035bad84ef2d89e7b0f8582ec762195d339903689211522adbb4473e8` |
| `pipelines/weeks43/otm_models/logistic/pipeline.joblib` | 0.0 MB | `571491cb72d1c2373a6170df5aa6f92106fc2866e4f022b5d51c6a7403bf03d8` |
| `pipelines/weeks43/otm_models/logistic/preprocessor.joblib` | 0.0 MB | `6301f70c93477fdefebb511c6df1a7c1ddcc778225f08c0206660a8fd1caa760` |
| `pipelines/weeks43/otm_models/logistic/scaler.joblib` | 0.0 MB | `ef972dbc8c8fcddd5c7e1b1062448f3ccf3f6e03832ad8d5ea4a3e902ff088af` |
| `pipelines/weeks43/otm_models/otm_loss_q90/estimator.joblib` | 0.0 MB | `1c34ddde39e84542d2da1faec9b0ad14b114c3187990c12c80818053e0ba4cf9` |
| `pipelines/weeks43/otm_models/otm_loss_q90/model.joblib` | 0.0 MB | `07d211491e6f6608ac823fb176398c36e08f3231a0c915398b44dcfdd8496468` |
| `pipelines/weeks43/otm_models/otm_loss_q90/pipeline.joblib` | 0.0 MB | `aef3fddaa2bef89322ebad507ebecd7195f39426178428f85bd39bc6bfbcda72` |
| `pipelines/weeks43/otm_models/otm_loss_q90/preprocessor.joblib` | 0.0 MB | `afb40c72bcc2de510ce668e37cc9539f90f4d4dd84e639b80add59ae59ffd976` |
| `pipelines/weeks43/otm_models/otm_loss_q90/scaler.joblib` | 0.0 MB | `2a3176cc1fbc10f1071e300e2acf5c77b7959f9a49202f0c2c657f84635f31a2` |
| `pipelines/weeks43/otm_models/ridge/estimator.joblib` | 0.0 MB | `5250f29efdc7687f659819d9cabe97a63af44c308acb658dd372e0ab2f2c647e` |
| `pipelines/weeks43/otm_models/ridge/model.joblib` | 0.0 MB | `e02450bf3aeac4db1e6cec0b5e9c9419e5b43c3e25d65c43ff98d502797d6b55` |
| `pipelines/weeks43/otm_models/ridge/pipeline.joblib` | 0.0 MB | `a5fdc5cfc48b070b8536de483e820e31208754c1bfafefbd9bda5742ad9bcc76` |
| `pipelines/weeks43/otm_models/ridge/preprocessor.joblib` | 0.0 MB | `6301f70c93477fdefebb511c6df1a7c1ddcc778225f08c0206660a8fd1caa760` |
| `pipelines/weeks43/otm_models/ridge/scaler.joblib` | 0.0 MB | `ef972dbc8c8fcddd5c7e1b1062448f3ccf3f6e03832ad8d5ea4a3e902ff088af` |

## RV120 (Required only if RV120 is enabled)

| File | Size | SHA-256 |
|---|---:|---|
| `pipelines/rv120/models/expanded_hybrid_models.joblib` | 0.0 MB | `66e60f9c3540e5c553c066b3649b0cf8eab59f5bd69dd229e036efd81d317a56` |
| `pipelines/rv120/models/rv_intraday_120m_model.joblib` | 0.0 MB | `e0f30f791b7cd3eb388931f9429526937096b370d762e3e45608f7e7a0e28ff2` |

## VolPred research (Optional: research only)

| File | Size | SHA-256 |
|---|---:|---|
| `research/volpred/model/atm_iv_change_simple_5f/scalers/elastic_net_5f_120m.scaler.joblib` | 0.0 MB | `8e798b4f2c3b8acb1bcc6dfcc83770a95f98e3514f9428da5689b9b9b27f0587` |
| `research/volpred/model/atm_iv_change_simple_5f/scalers/elastic_net_5f_15m.scaler.joblib` | 0.0 MB | `45f01d152417b603f99fc85dfef782813ada2f1fe0103bac5011f8df2a625b01` |
| `research/volpred/model/atm_iv_change_simple_5f/scalers/elastic_net_5f_30m.scaler.joblib` | 0.0 MB | `1242d5d177d5d0b0954699433ea90b12746d7c5cc56eac2d3a14a0545129180f` |
| `research/volpred/model/atm_iv_change_simple_5f/scalers/elastic_net_5f_60m.scaler.joblib` | 0.0 MB | `e99224503db1d0884c02dcbad693fa1e818f380a282e26df59e8c674b7bf4ae5` |
| `research/volpred/model/atm_iv_change_simple_5f/scalers/lasso_5f_120m.scaler.joblib` | 0.0 MB | `8e798b4f2c3b8acb1bcc6dfcc83770a95f98e3514f9428da5689b9b9b27f0587` |
| `research/volpred/model/atm_iv_change_simple_5f/scalers/lasso_5f_15m.scaler.joblib` | 0.0 MB | `45f01d152417b603f99fc85dfef782813ada2f1fe0103bac5011f8df2a625b01` |
| `research/volpred/model/atm_iv_change_simple_5f/scalers/lasso_5f_30m.scaler.joblib` | 0.0 MB | `1242d5d177d5d0b0954699433ea90b12746d7c5cc56eac2d3a14a0545129180f` |
| `research/volpred/model/atm_iv_change_simple_5f/scalers/lasso_5f_60m.scaler.joblib` | 0.0 MB | `e99224503db1d0884c02dcbad693fa1e818f380a282e26df59e8c674b7bf4ae5` |
| `research/volpred/model/atm_iv_change_simple_5f/scalers/linear_5f_120m.scaler.joblib` | 0.0 MB | `8e798b4f2c3b8acb1bcc6dfcc83770a95f98e3514f9428da5689b9b9b27f0587` |
| `research/volpred/model/atm_iv_change_simple_5f/scalers/linear_5f_15m.scaler.joblib` | 0.0 MB | `45f01d152417b603f99fc85dfef782813ada2f1fe0103bac5011f8df2a625b01` |
| `research/volpred/model/atm_iv_change_simple_5f/scalers/linear_5f_30m.scaler.joblib` | 0.0 MB | `1242d5d177d5d0b0954699433ea90b12746d7c5cc56eac2d3a14a0545129180f` |
| `research/volpred/model/atm_iv_change_simple_5f/scalers/linear_5f_60m.scaler.joblib` | 0.0 MB | `e99224503db1d0884c02dcbad693fa1e818f380a282e26df59e8c674b7bf4ae5` |
| `research/volpred/model/atm_iv_change_simple_5f/scalers/quantile_median_5f_120m.scaler.joblib` | 0.0 MB | `8e798b4f2c3b8acb1bcc6dfcc83770a95f98e3514f9428da5689b9b9b27f0587` |
| `research/volpred/model/atm_iv_change_simple_5f/scalers/quantile_median_5f_15m.scaler.joblib` | 0.0 MB | `45f01d152417b603f99fc85dfef782813ada2f1fe0103bac5011f8df2a625b01` |
| `research/volpred/model/atm_iv_change_simple_5f/scalers/quantile_median_5f_30m.scaler.joblib` | 0.0 MB | `1242d5d177d5d0b0954699433ea90b12746d7c5cc56eac2d3a14a0545129180f` |
| `research/volpred/model/atm_iv_change_simple_5f/scalers/quantile_median_5f_60m.scaler.joblib` | 0.0 MB | `e99224503db1d0884c02dcbad693fa1e818f380a282e26df59e8c674b7bf4ae5` |
| `research/volpred/model/atm_iv_change_simple_5f/scalers/ridge_5f_120m.scaler.joblib` | 0.0 MB | `8e798b4f2c3b8acb1bcc6dfcc83770a95f98e3514f9428da5689b9b9b27f0587` |
| `research/volpred/model/atm_iv_change_simple_5f/scalers/ridge_5f_15m.scaler.joblib` | 0.0 MB | `45f01d152417b603f99fc85dfef782813ada2f1fe0103bac5011f8df2a625b01` |
| `research/volpred/model/atm_iv_change_simple_5f/scalers/ridge_5f_30m.scaler.joblib` | 0.0 MB | `1242d5d177d5d0b0954699433ea90b12746d7c5cc56eac2d3a14a0545129180f` |
| `research/volpred/model/atm_iv_change_simple_5f/scalers/ridge_5f_60m.scaler.joblib` | 0.0 MB | `e99224503db1d0884c02dcbad693fa1e818f380a282e26df59e8c674b7bf4ae5` |
| `research/volpred/model/candidates/enhanced_rv_120_frozen_20261012.joblib` | 0.0 MB | `5eb68028723c7c53595b79546610da3c855ead1601d382b1a911d4121f63b19a` |
| `research/volpred/model/dte4_20_paper/dte4_7_pnl_gate.joblib` | 0.0 MB | `1ec2a12ed3209758129c939b187793fd534479c061b1e7e8e712df4b73d096b6` |
| `research/volpred/model/dte4_20_paper/dte8_20_huber_gate.joblib` | 0.0 MB | `b65898db8f6cc6bc52affcbab905cba34b9a238c2c61133c199102b4a8ebbc5a` |
| `research/volpred/model/dte4_20_paper/multi_structure_selector.joblib` | 0.0 MB | `87b6762536a4f69db2889e539dd6731474325db017c6e1316eea04a8d9f02614` |
| `research/volpred/model/enhanced_rv/scalers/enhanced_rv_120m_model.scaler.joblib` | 0.0 MB | `658fd012bf0281309cef0660477f0b49459745765a898e9cffdfc8689212d673` |
| `research/volpred/model/enhanced_rv/scalers/enhanced_rv_15m_model.scaler.joblib` | 0.0 MB | `7b50c4eda00ec52a3d7c2ddbc3aef0f0941bfdd7cbe2499da25e271698b44fd4` |
| `research/volpred/model/enhanced_rv/scalers/enhanced_rv_30m_model.scaler.joblib` | 0.0 MB | `e4e6dd949fc5461478097294c7fc98daed49af8563cb790187118a1d4297c0d3` |
| `research/volpred/model/enhanced_rv/scalers/enhanced_rv_60m_model.scaler.joblib` | 0.0 MB | `da2fb26b534213615e3de608fbf56fac059d6a6263104675625c25a9849a07ee` |
| `research/volpred/model/log_iv_change/scalers/log_iv_120m_q10.scaler.joblib` | 0.0 MB | `d2681a995b895b9e2f2815cf7e9720aa143ae2c51d59ba2cb992baddb0e077ff` |
| `research/volpred/model/log_iv_change/scalers/log_iv_120m_q50.scaler.joblib` | 0.0 MB | `d2681a995b895b9e2f2815cf7e9720aa143ae2c51d59ba2cb992baddb0e077ff` |
| `research/volpred/model/log_iv_change/scalers/log_iv_120m_q90.scaler.joblib` | 0.0 MB | `d2681a995b895b9e2f2815cf7e9720aa143ae2c51d59ba2cb992baddb0e077ff` |
| `research/volpred/model/log_iv_change/scalers/log_iv_15m_q10.scaler.joblib` | 0.0 MB | `208473aab20b516a06added0c59251114fdc7f50870c22d2536b0081e646d42c` |
| `research/volpred/model/log_iv_change/scalers/log_iv_15m_q50.scaler.joblib` | 0.0 MB | `208473aab20b516a06added0c59251114fdc7f50870c22d2536b0081e646d42c` |
| `research/volpred/model/log_iv_change/scalers/log_iv_15m_q90.scaler.joblib` | 0.0 MB | `208473aab20b516a06added0c59251114fdc7f50870c22d2536b0081e646d42c` |
| `research/volpred/model/log_iv_change/scalers/log_iv_30m_q10.scaler.joblib` | 0.0 MB | `0c7cd6187bbf2878f81ce42f2eddaa1456cb39dd20e3cba548ae1c974081ebf1` |
| `research/volpred/model/log_iv_change/scalers/log_iv_30m_q50.scaler.joblib` | 0.0 MB | `0c7cd6187bbf2878f81ce42f2eddaa1456cb39dd20e3cba548ae1c974081ebf1` |
| `research/volpred/model/log_iv_change/scalers/log_iv_30m_q90.scaler.joblib` | 0.0 MB | `0c7cd6187bbf2878f81ce42f2eddaa1456cb39dd20e3cba548ae1c974081ebf1` |
| `research/volpred/model/log_iv_change/scalers/log_iv_60m_q10.scaler.joblib` | 0.0 MB | `c24432bde54a4021ba96cf228bf05e2498b5551e4ff72bac6afd8204e8d998ab` |
| `research/volpred/model/log_iv_change/scalers/log_iv_60m_q50.scaler.joblib` | 0.0 MB | `c24432bde54a4021ba96cf228bf05e2498b5551e4ff72bac6afd8204e8d998ab` |
| `research/volpred/model/log_iv_change/scalers/log_iv_60m_q90.scaler.joblib` | 0.0 MB | `c24432bde54a4021ba96cf228bf05e2498b5551e4ff72bac6afd8204e8d998ab` |
| `research/volpred/model/log_iv_change_compact_5f/scalers/compact_log_iv_120m_q50.scaler.joblib` | 0.0 MB | `af0a1d50612f549f29ce4bd4b0cb9b174c1ba62147f086cf5c2295c67cf554d5` |
| `research/volpred/model/log_iv_change_compact_5f/scalers/compact_log_iv_15m_q50.scaler.joblib` | 0.0 MB | `bf656381a19f73a875ec09e878c65d6144b7fc3c8610fa47ef15933ef5a4a4f8` |
| `research/volpred/model/log_iv_change_compact_5f/scalers/compact_log_iv_30m_q50.scaler.joblib` | 0.0 MB | `f08b902c9cb1461e012fd1c822cd814899c43bf37931c9b8e2def3932c37f1bd` |
| `research/volpred/model/log_iv_change_compact_5f/scalers/compact_log_iv_60m_q50.scaler.joblib` | 0.0 MB | `a1d83132061782c39c65fa42d59268029102fef584083c7e4ef9c964266d5ac1` |
| `research/volpred/model/realized_variance/scalers/rv_0915_120m_model.scaler.joblib` | 0.0 MB | `fddecdecbf9baf249fcc006c3cf18f85676449408edd7af38a747bb057e465cb` |
| `research/volpred/model/realized_variance/scalers/rv_0915_15m_model.scaler.joblib` | 0.0 MB | `6cab140110e31d9a0d250441cfcbb8bdef1fc89d8acdcd3ce891c19105c95b77` |
| `research/volpred/model/realized_variance/scalers/rv_0915_30m_model.scaler.joblib` | 0.0 MB | `6cab140110e31d9a0d250441cfcbb8bdef1fc89d8acdcd3ce891c19105c95b77` |
| `research/volpred/model/realized_variance/scalers/rv_0915_60m_model.scaler.joblib` | 0.0 MB | `fddecdecbf9baf249fcc006c3cf18f85676449408edd7af38a747bb057e465cb` |
| `research/volpred/model/realized_variance/scalers/rv_intraday_120m_model.scaler.joblib` | 0.0 MB | `a099d537e9e48e3c10ee5fae8f837844fcfe42a237153309b794ae63cbfcbb9b` |
| `research/volpred/model/realized_variance/scalers/rv_intraday_15m_model.scaler.joblib` | 0.0 MB | `4f8d926e57a0011cb5fc5273201499be594ac66d905e033e633c0fb0227566b4` |
| `research/volpred/model/realized_variance/scalers/rv_intraday_30m_model.scaler.joblib` | 0.0 MB | `d147254b93bf7156bd649e1db7358c712df120a801d502bf5deb365a35ea4451` |
| `research/volpred/model/realized_variance/scalers/rv_intraday_60m_model.scaler.joblib` | 0.0 MB | `89d5dc4f265ccdb0329f8cd58c3a8a82c64474ab62b10a9bddc92bffffb90d7b` |
| `research/volpred/model/regimeUnderstanding/expanded_signal_hybrid/expanded_hybrid_models.joblib` | 0.0 MB | `66e60f9c3540e5c553c066b3649b0cf8eab59f5bd69dd229e036efd81d317a56` |
| `research/volpred/model/regimeUnderstanding/retrained_hybrid/short_vol_fallback_model.joblib` | 0.0 MB | `38d1065dd2b41596b05e94e4b6d7107717c3c32a5f42e13081ec21a8b2a77319` |
| `research/volpred/model/research_v2_p2/p0_ridge_120m.joblib` | 0.0 MB | `6210dbebd4739d39b29c7bc4a6b73e140ee292ec2a96a703c364455533beb5cb` |
| `research/volpred/model/research_v2_p2/p2_hist_gradient_boosting_120m.joblib` | 0.2 MB | `ab863e86bb064cac8624e605ad3ad6f32a4302fb3cd51037ef73e627e9314f61` |
| `research/volpred/model/research_v2_p2/superseded_v1/p2_hist_gradient_boosting_120m.joblib` | 0.2 MB | `16811de9020ea9703e63b5c058bd60ffbc673c68051a79cd6b5a8af7ba27e658` |
| `research/volpred/model/short_straddle_paper_trading/models/dte4_7_pnl_gate.joblib` | 0.0 MB | `1ec2a12ed3209758129c939b187793fd534479c061b1e7e8e712df4b73d096b6` |
| `research/volpred/model/short_straddle_paper_trading/models/dte8_20_huber_gate.joblib` | 0.0 MB | `b65898db8f6cc6bc52affcbab905cba34b9a238c2c61133c199102b4a8ebbc5a` |
| `research/volpred/model/short_straddle_paper_trading/models/enhanced_rv_120m_model.joblib` | 0.0 MB | `b516e331412adf67d5a751a877331a3cd3b80bf18ddadf182f205a9a397f909f` |
| `research/volpred/model/short_straddle_paper_trading/models/enhanced_rv_15m_model.joblib` | 0.0 MB | `09a9262c32e1bff94d123c376dee19b218efe1ff24c74b6c33a7ad529eb456a6` |
| `research/volpred/model/short_straddle_paper_trading/models/enhanced_rv_30m_model.joblib` | 0.0 MB | `1fe9548335a67451e136d236aa14e95c08b91d033a8fdb119df7bf94661105da` |
| `research/volpred/model/short_straddle_paper_trading/models/enhanced_rv_60m_model.joblib` | 0.0 MB | `469f4f1623315df3aa35497069ae9f5e166acbc7ebc153284d414538ea85b154` |
| `research/volpred/model/short_straddle_paper_trading/scalers/dte4_7_pnl_gate.scaler.joblib` | 0.0 MB | `e1407dd2ee2952b10180e2aea55de05480211d5ca52c13c49f368a278189ebae` |
| `research/volpred/model/short_straddle_paper_trading/scalers/dte8_20_huber_gate_15_20.scaler.joblib` | 0.0 MB | `816012b89edb79b62a103aeb3d9c2ea7c74a68d977c4a964d65dcaddb54caf10` |
| `research/volpred/model/short_straddle_paper_trading/scalers/dte8_20_huber_gate_8_14.scaler.joblib` | 0.0 MB | `d175dc0107463e2b85f6cef9ea26a29953daadc38a01ba98343c1e511f4acb85` |
| `research/volpred/model/short_straddle_paper_trading/scalers/enhanced_rv_120m_model.scaler.joblib` | 0.0 MB | `658fd012bf0281309cef0660477f0b49459745765a898e9cffdfc8689212d673` |
| `research/volpred/model/short_straddle_paper_trading/scalers/enhanced_rv_15m_model.scaler.joblib` | 0.0 MB | `7b50c4eda00ec52a3d7c2ddbc3aef0f0941bfdd7cbe2499da25e271698b44fd4` |
| `research/volpred/model/short_straddle_paper_trading/scalers/enhanced_rv_30m_model.scaler.joblib` | 0.0 MB | `e4e6dd949fc5461478097294c7fc98daed49af8563cb790187118a1d4297c0d3` |
| `research/volpred/model/short_straddle_paper_trading/scalers/enhanced_rv_60m_model.scaler.joblib` | 0.0 MB | `da2fb26b534213615e3de608fbf56fac059d6a6263104675625c25a9849a07ee` |
| `research/volpred/model/spot_magnitude/scalers/spot_magnitude_0915_120m_model.scaler.joblib` | 0.0 MB | `fc861b1015c6f441c1b38316b4aa26120cd224af29f19844ad349d6a5875f6eb` |
| `research/volpred/model/spot_magnitude/scalers/spot_magnitude_0915_15m_model.scaler.joblib` | 0.0 MB | `85803cda3bac3e182248bc903c952fb25b0a9d293b6f2ff7d7fcb9ab932e5601` |
| `research/volpred/model/spot_magnitude/scalers/spot_magnitude_0915_30m_model.scaler.joblib` | 0.0 MB | `85803cda3bac3e182248bc903c952fb25b0a9d293b6f2ff7d7fcb9ab932e5601` |
| `research/volpred/model/spot_magnitude/scalers/spot_magnitude_0915_60m_model.scaler.joblib` | 0.0 MB | `fc861b1015c6f441c1b38316b4aa26120cd224af29f19844ad349d6a5875f6eb` |
| `research/volpred/model/spot_magnitude/scalers/spot_magnitude_120m_model.scaler.joblib` | 0.0 MB | `84dc8f727e8844da6c63b87086b0f4f768c5f61484fa3fc0d5792399ba910c0c` |
| `research/volpred/model/spot_magnitude/scalers/spot_magnitude_15m_model.scaler.joblib` | 0.0 MB | `a922ec13122b5f8b974bb65828fee540f46998d8083700b82497af498a74815f` |
| `research/volpred/model/spot_magnitude/scalers/spot_magnitude_30m_model.scaler.joblib` | 0.0 MB | `5a2c87905999ef194151f5281ba353924c5a5ed2750b898993dc6224fb95f704` |
| `research/volpred/model/spot_magnitude/scalers/spot_magnitude_60m_model.scaler.joblib` | 0.0 MB | `cabe47056f8f2032d40a521fbe2551c266861bc3493073c1e82d71f37d845b44` |
| `research/volpred/model/volatility_extension/scalers/volatility_extension_120m_model.scaler.joblib` | 0.0 MB | `c518a7ddbf3ba2d5efa90873c866b41696605e3a09852c867fff8aeda98a3648` |
| `research/volpred/model/volatility_extension/scalers/volatility_extension_15m_model.scaler.joblib` | 0.0 MB | `0614c29e92fa97b8a13d0d78f7ca763c965021aa7c37f683dc060cb154193b1c` |
| `research/volpred/model/volatility_extension/scalers/volatility_extension_30m_model.scaler.joblib` | 0.0 MB | `219df495ee31b8b494c5ecba2cd16edc2acc7053617bb8418e0a00176c9a4345` |
| `research/volpred/model/volatility_extension/scalers/volatility_extension_60m_model.scaler.joblib` | 0.0 MB | `353bed01bc30fc31ee83444cd542115a215973e3296b6679bec0783ab5a68638` |
