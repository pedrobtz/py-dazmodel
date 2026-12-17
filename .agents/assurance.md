# Assurance

How this package meets the shared `assurance.md` rules, adapted for Python
(the template is `templates/assurance.md` in `pedrobtz/packages`; the
headings and table columns are kept so the portfolio's check can read the
file; `py-dazflow`'s file is the worked example).

- **Statuses:** a cell is a fact, `gap #<issue>` or `n/a: <reason>`.
- **Python, not R.** The `compiled` checks (sanitizers, valgrind, rchk,
  gctorture, alloc-failure) have nothing to run on: the package is pure
  Python. `fuzz` is hypothesis, in pytest; `mutation` is mutmut, on a
  schedule (design §12, roadmap Stage 11).
- **Oracle** names what knows the answer; **Carried by** names the test
  that compares against it. A test that only runs the code is not one.
- Written at Stage 0, when the package has no behaviour: every row below
  is a `gap` that Stage 11 (#13) fills as the stage that builds the
  boundary adds its oracle (design §12.1). Stage 1 (#3) filled the
  canonical form and its 2^53 limit; Stage 2 (#4) the reader (`load`),
  `save`, the frozen objects and the reader's limits; Stage 3 (#5) the
  transformations, their text form and Box-Cox's small-lambda threshold;
  Stage 4 (#6) predictions without a time layer, the t quantile, its
  change of method at 2,000 degrees of freedom and the reader's
  refusals without a time layer; Stage 5 (#7) time-series scoring
  (scenario inputs, the corrections of design §8.4, simulated `growth`),
  the reader's correction and covariance refusals, and the symmetry and
  history agreement tolerances.

## Kinds

`untrusted-input` `spec` `emits`

Evidence, one line per kind (no code marks here: the check reads every
one in this section as a kind):

- untrusted-input: load parses JSON files the package did not produce;
  the reader's tests are tests/test_parse.py (every refusal by pointer,
  every limit straddled), tests/test_schema.py (the validator against
  jsonschema) and tests/test_roundtrip.py.
- spec: the file format (design §5), its published JSON Schema and
  canonical form (§7.1), which other implementations reproduce.
- emits: save writes the format and the command line prints and writes
  results (Stage 9).

## Required checks

`Where` names the workflow file under `.github/workflows/` that runs the
check. `(own)`: the workflow is this repository's, not a call to r-actions.

| Check      | Status  | Where |
| ---------- | ------- | ----- |
| fuzz       | gap #13 |       |
| fuzz-reach | gap #13 |       |
| mutation   | gap #13 |       |

## Boundaries

One row per boundary the package crosses, in each direction it crosses it.

<!-- markdownlint-disable MD013 -->
| Boundary | Oracle | Carried by |
| --- | --- | --- |
| `load`: strict parsing of a file (untrusted-input) | `jsonschema` on the published schema, differential with the package's own validator, on the example files, on deterministic mutations of each and on hypothesis-generated files and mutations (design §12.1); refusals and their pointers written out by hand from design §5 and §7 | `tests/test_schema.py`: `test_verdicts_equal_jsonschemas_on_mutated_examples`, `test_verdicts_equal_jsonschemas_on_mutated_generated_files`, `test_verdicts_equal_jsonschemas_on_arbitrary_json`, `test_generated_files_are_valid_for_both`, `test_each_keyword_alone_agrees_with_jsonschema`, `test_the_problems_point_where_jsonschema_does`; `tests/test_parse.py`: `test_duplicate_keys_are_refused_at_their_pointer`, `test_non_finite_literals_are_refused_in_spec_and_annotations`, `test_a_number_that_overflows_binary64_is_refused`, `test_integers_at_or_beyond_2_to_the_53_are_refused_anywhere`, `test_an_unknown_key_in_spec_or_state_is_refused_as_newer`, `test_unknown_annotation_keys_load_and_are_kept`, `test_a_wrong_id_is_refused_naming_the_right_one`, `test_a_newer_major_version_is_unsupported`, `test_every_problem_is_reported_at_once` |
| `spec`: canonical form and ids | `dazflow`'s canonical serialiser (`Dataset.fingerprint()`'s bytes) on generated datasets; Python's `json` reading the bytes back on generated objects; `hashlib` over §7.1's bytes for the ids of design §11, computed apart from the package and stored in the suite | `tests/test_canonical.py`: `test_canonical_bytes_equal_dazflows_canonical_serialiser`, `test_canonical_parses_back_to_the_object_with_sorted_keys`, `test_integers_differ_from_dazflow_on_purpose`; `tests/test_identity.py`: `test_the_ids_of_the_design_example_are_reproduced`, `test_a_changed_digit_in_any_number_of_the_spec_changes_the_id`, `test_editing_anything_outside_spec_keeps_the_id` |
| transformations: forward, inverse with an anchor, term lags, domain errors (design §6) | `dazflow.transforms` (`forward`, `inverse` with the same levels as its history, `consumed`, its `TransformError.period`) on hypothesis-generated series, parameters and chains of up to three operations; the round trip, inverse of forward with the anchor; §6's table worked by hand; each deliberate difference from `dazflow` (design §6) asserted on its own | `tests/test_transforms.py`: `test_forward_of_every_operation_equals_dazflows`, `test_inverse_of_every_operation_equals_dazflows`, `test_forward_of_every_chain_and_lag_equals_dazflows_or_both_refuse`, `test_inverse_of_every_chain_equals_dazflows_or_both_refuse`, `test_an_inverse_dazflow_lets_overflow_is_refused`, `test_the_first_value_outside_a_domain_is_dazflows`, `test_consumed_equals_dazflows`, `test_inverse_of_forward_returns_the_series_with_the_anchor`, `test_forward_follows_the_designs_table`, `test_inverse_rebuilds_the_levels_after_the_anchor`, `test_a_value_outside_the_domain_is_an_input_error_naming_series_and_period`, `test_an_anchor_too_short_is_an_input_error_naming_what_is_needed`, `test_inverse_reads_only_the_anchor_values_it_consumes`, `test_seasonal_diff_of_period_one_is_accepted_where_dazflow_refuses_it` |
| `parse_chain`: the text form of a chain (design §6) | design §6's table of objects and text forms; `dazflow.transforms.parse` reading the printed text as the same key and parameters, and printing what `dazmodel` reads back; `jsonschema` on the schema's `operation` for the objects | `tests/test_transforms.py`: `test_parse_chain_of_each_text_form_gives_the_object_and_printing_it_gives_the_text`, `test_dazflow_reads_the_text_form_as_the_same_operation`, `test_printing_a_chain_then_parsing_it_gives_the_chain`, `test_parse_chain_reads_dazflows_grammar_and_prints_the_resolved_form`, `test_parse_chain_refuses_text_by_the_pointer_of_the_operation`, `test_an_operation_is_accepted_exactly_when_jsonschema_accepts_it` |
| `load`: what a model without `spec.time` may hold (design §5.3, §8.1, 2026-12-17): no term lag, only `log`, `logit` and `boxcox` in a term's chain, no target chain | pointers and reasons written out by hand from design §5.3; `jsonschema` agreeing with the package's validator on the example files, their mutations and generated files, which follow the rule | `tests/test_parse.py`: `test_without_time_a_term_has_no_lag`, `test_without_time_a_term_chain_has_stateless_operations_only`, `test_without_time_the_stateless_operations_and_lag_zero_load`, `test_without_time_the_target_has_no_chain`, `test_without_time_an_empty_target_chain_loads`, `test_with_time_lags_differences_and_a_target_chain_load`, `test_without_time_the_message_gives_the_reason`, `test_lag_zero_and_no_lag_load_alike_but_have_different_ids`; `tests/test_schema.py`: `test_verdicts_equal_jsonschemas_on_mutated_examples`, `test_generated_files_are_valid_for_both` |
| `predict`: means and intervals of a model without a time layer (design §8.2, §8.5) | statsmodels' `get_prediction` on fitted OLS (`nonrobust`, `HC3`, `HAC`) and GLM (Gaussian, Binomial, Poisson; `use_t` both ways) results, `summary_frame`'s `obs_ci_*` and `mean_ci_*`, and `which="linear"`, to 1e-10; NumPy formulas from the stored coefficients for the links, chains and intervals | `tests/test_predict_linear.py`: `test_ols_means_and_intervals_equal_statsmodels`, `test_an_identity_link_without_residual_sd_gives_the_interval_of_the_mean`, `test_glm_means_and_intervals_equal_statsmodels`, `test_what_link_equals_statsmodels_linear_prediction`, `test_a_frame_predicts_as_its_columns_and_keeps_its_index`, `test_the_mean_is_the_inverse_link_of_the_linear_predictor`, `test_term_chains_transform_their_columns`, `test_intervals_are_the_quantile_times_the_standard_error_on_the_link_scale`, `test_the_mean_does_not_depend_on_levels`, `test_a_model_without_uncertainty_refuses_levels`, `test_prediction_from_a_mapping_of_arrays_works_without_pandas` |
| the t quantile (design D13) | `scipy.stats.t.ppf` (from 1.17.0) over levels 0.5 to 0.999 and df 1 to 10^6, listed and hypothesis-generated, to a relative 1e-12; the closed forms for df 1 and 2 | `tests/test_tquantile.py`: `test_the_t_quantile_equals_scipys_over_the_levels`, `test_the_lower_tail_equals_scipys`, `test_the_t_quantile_equals_scipys_on_generated_levels_and_df`, `test_the_normal_quantile_equals_scipys`, `test_one_degree_of_freedom_is_the_cauchy_quantile`, `test_two_degrees_of_freedom_has_its_closed_form` |
| `load`: the correction a target chain takes and the covariance's symmetry (design §5.3, §8.4, 2026-12-17) | §8.4's table: 14 target chains written out by hand with the correction each takes, and 6 that take none; pointers and messages written out from design §5.3; the tolerance straddled with `math.nextafter`; `jsonschema` agreeing on the generated files, which follow the rule | `tests/test_parse.py`: `test_a_target_chain_loads_with_the_correction_section_8_4_assigns`, `test_any_other_correction_is_refused_naming_the_one_the_chain_takes`, `test_a_target_chain_section_8_4_has_no_correction_for_is_refused`, `test_a_log_target_smears_by_a_factor_and_a_boxcox_target_over_residuals`, `test_a_correction_that_integrates_over_the_error_needs_uncertainty`, `test_a_linear_or_smeared_target_needs_no_uncertainty`, `test_the_covariance_matrix_is_symmetric_to_its_tolerance`, `test_every_asymmetric_pair_is_reported_once`, `test_an_indefinite_but_symmetric_covariance_loads`; `tests/test_schema.py`: `test_generated_files_are_valid_for_both` |
| `predict` with a time layer: scenario inputs, `history`, the term matrix and the anchoring (design §8.1–§8.3) | `dazflow`'s `Design.future` (term matrix from the drivers' levels: chains, lags, trend) and `adjustment` (anchoring) on the same model and data; pandas' `period_range` for the period labels; the term matrix, anchoring and refusals worked out by hand | `tests/test_predict_time.py`: `test_linear_chains_and_smearing_equal_dazflows_projection`, `test_the_anchoring_adds_dazflows_adjustment_on_the_models_scale`, `test_terms_read_the_anchor_then_the_path_through_their_chains_and_lags`, `test_horizon_h_adds_the_anchored_gap_to_the_mean_and_both_bounds`, `test_history_that_agrees_with_the_anchor_gives_the_same_prediction`, `test_history_gives_the_levels_the_anchor_lacks`, `test_history_disagreeing_with_the_anchor_is_refused_naming_series_and_period`, `test_history_as_a_frame_ends_at_the_origin_without_gaps`, `test_a_missing_driver_is_refused_naming_scenario_and_series`, `test_a_non_finite_driver_is_refused_naming_series_and_period`, `test_a_driver_outside_its_chains_domain_is_refused_naming_series_and_period`, `test_an_anchor_too_short_for_a_chain_and_lag_is_refused`, `test_a_target_anchor_too_short_for_its_chain_is_refused`, `test_data_that_is_not_scenarios_is_refused`, `test_a_frame_indexed_by_period_scores_as_the_same_mapping`, `test_a_frame_whose_periods_are_not_those_after_the_origin_is_refused`, `test_values_outside_the_fitted_range_are_scored_and_noted`, `test_values_outside_the_fitted_range_are_noted_without_a_time_layer_too`, `test_period_labels_equal_pandas_periods`, `test_a_period_index_before_the_year_1000_reads_alike_on_every_pandas`, `test_scoring_needs_no_pandas` |
| back to the target's levels: linear chains, smearing, closed form and quadrature (design §8.4) | `dazflow`'s `back_transform` on a forecast whose intervals encode exactly the model's σ, to 1e-10, end to end and alone; `scipy.integrate.quad` of scipy's `exp`, `expit` and `inv_boxcox` over the normal density, to 1e-12, and scipy's normal and t quantiles for the bounds; `dazflow`'s simulated means at 100,000 draws within four Monte Carlo standard errors; NumPy's `hermgauss` and scipy's `roots_hermitenorm` for the nodes and weights, and the normal moments they integrate | `tests/test_corrections.py`: `test_linear_chains_and_smearing_equal_dazflows_back_transform`, `test_closed_form_and_quadrature_means_equal_scipys_integral`, `test_closed_form_and_quadrature_bounds_are_the_inverses_of_the_normal_bounds`, `test_a_boxcox_quadrature_past_its_domain_equals_the_integral_over_the_domain`, `test_quadrature_and_closed_form_means_agree_with_dazflows_simulated_means`, `test_the_nodes_and_weights_equal_numpys_hermgauss`, `test_the_nodes_and_weights_equal_scipys_probabilists_rule`, `test_the_rule_integrates_the_normal_moments_up_to_degree_79`, `test_a_boxcox_quadrature_past_its_domain_counts_the_level_as_zero_and_says_so`, `test_a_boxcox_quadrature_past_its_pole_is_refused`, `test_the_mean_depends_on_neither_the_levels_nor_the_global_random_state`; `tests/test_predict_time.py`: `test_linear_chains_and_smearing_equal_dazflows_projection`, `test_a_linear_target_cumulates_the_model_scale_path_from_the_anchor` |
| simulated `growth` paths (design §8.4, the draw order) | `dazflow`'s `_simulate` and `back_transform` with the same draws and seed, to 1e-10; the draw order written out with `numpy.random.default_rng` and `numpy.quantile` | `tests/test_corrections.py`: `test_simulated_growth_equals_dazflows_with_the_same_draws_and_seed`, `test_growth_paths_are_simulated_in_dazflows_draw_order`, `test_the_mean_depends_on_neither_the_levels_nor_the_global_random_state`; `tests/test_predict_time.py`: `test_simulated_growth_paths_equal_dazflows_with_the_same_draws_and_seed` |
| `spec`: the published JSON Schema and conformance cases | every example and conformance file validates; another implementation reproduces the expected outputs to 1e-12 | gap #13 |
| `save`: a `ModelSet` written to a file | Python's `json` reading the bytes back, floats bit for bit; round trip through `load` to equal values and ids; the same values in another layout giving the same bytes; hypothesis-generated files | `tests/test_roundtrip.py`: `test_pythons_json_reads_back_what_was_saved`, `test_save_then_load_gives_equal_values_and_ids`, `test_saving_twice_and_saving_what_was_loaded_give_the_same_bytes`, `test_a_file_loads_by_its_values_not_its_layout`, `test_numbers_are_written_in_shortest_round_trip_form`, `test_generated_files_round_trip_to_equal_values_ids_and_bytes`, `test_generated_files_save_by_value_whatever_their_key_order` |
| the command line: output and exit codes | the library's own results and the files it writes | gap #13 |
<!-- markdownlint-enable MD013 -->

## Objects

One row per object that keeps state between calls. `Model` and
`ModelSet` are immutable values: they hold no file or handle, and have no
lifecycle to get out of order. Python frees memory itself, so **Fork** reads "a second process
or worker using the same object", **Unwind** reads "an exception part-way
through", and **Owner** reads "who writes or frees what it holds".

<!-- markdownlint-disable MD013 -->
| Object | Sequences | Fork | Unwind | Owner |
| --- | --- | --- | --- | --- |
| `Model` | n/a: immutable, no lifecycle; frozen against setting and deleting attributes and nested values: `tests/test_container.py`: `test_a_model_is_frozen`, `test_attributes_cannot_be_deleted`, `test_a_model_does_not_share_the_callers_objects` | pickles to an equal value for a worker: `test_a_model_survives_pickle_and_copy` | n/a: a refused construction raises before an object exists | n/a: holds no file or handle |
| `ModelSet` | n/a: immutable, no lifecycle: `tests/test_container.py`: `test_a_model_set_is_a_read_only_sequence_of_models`, `test_attributes_cannot_be_deleted` | pickles to an equal value for a worker: `test_a_model_set_survives_pickle_and_copy` | n/a: a refused construction raises before an object exists | n/a: holds no file or handle |
| `Prediction` | n/a: immutable, no lifecycle; read-only arrays and attributes: `tests/test_predict_linear.py`: `test_a_prediction_holds_read_only_arrays_and_no_origin` | pickles and copies to an equal, still read-only prediction for a worker: `test_a_prediction_survives_pickle_and_copy`, with its scenario and period labels: `tests/test_predict_time.py`: `test_a_time_series_prediction_survives_pickle_and_copy`; `to_dict()` gives plain JSON: `test_to_dict_is_plain_json` | n/a: a refused construction raises before an object exists: `test_a_prediction_built_by_hand_is_checked` | n/a: holds no file or handle |
| `Operation`, `Chain` | n/a: immutable, no lifecycle: `tests/test_transforms.py`: `test_an_operation_is_a_read_only_mapping_equal_to_its_object_in_the_file`, `test_a_chain_is_a_tuple_of_operations` | pickles and copies to an equal value of the same type: `test_operations_hash_compare_pickle_and_copy`, `test_a_chain_is_a_tuple_of_operations` | n/a: a refused construction raises before an object exists | n/a: holds no file or handle |
<!-- markdownlint-enable MD013 -->

## Limits

One row per limit or threshold. "Straddled by" is the test at, just below
and just above it.

<!-- markdownlint-disable MD013 -->
| Limit | Unit | Straddled by |
| --- | --- | --- |
| file size, 64 MiB (design §7.3) | bytes: 67,108,863 and 67,108,864 load, 67,108,865 refused (`ValidationError` at `""`), by path and by file object | `tests/test_parse.py`: `test_a_file_up_to_the_size_limit_loads`, `test_a_file_past_the_size_limit_is_refused` |
| nesting depth, 64 (design §7.3) | arrays and objects, the root at 1: 63 and 64 load, 65 refused at the first container past it, 10,000 and 1,000,000 refused as `ValidationError`, never `RecursionError`; the same cap in `canonical()` and in `from_dict` on Python objects | `tests/test_parse.py`: `test_nesting_up_to_the_limit_loads`, `test_nesting_past_the_limit_is_refused_at_the_first_container_too_deep`, `test_very_deep_nesting_is_a_validation_error_not_a_recursion_error`, `test_deep_python_objects_are_refused_by_from_dict_and_canonical`, `test_canonical_takes_nesting_up_to_the_limit_and_refuses_one_more` |
| `spec.time.draws`, 1,000,000 (design §7.3) | draws: 999,999 and 1,000,000 load, 1,000,001 refused at `/models/0/spec/time/draws` | `tests/test_parse.py`: `test_draws_up_to_the_limit_load`, `test_draws_past_the_limit_are_refused`; `tests/test_schema.py`: `test_the_schema_states_the_readers_limits` |
| models in a file, 1,000 (design §7.3) | models: 999 and 1,000 load, 1,001 refused at `/models`, by `load` and by the `ModelSet` constructor | `tests/test_parse.py`: `test_models_up_to_the_limit_load`, `test_models_past_the_limit_are_refused`; `tests/test_container.py`: `test_a_model_set_holds_at_most_the_limit` |
| an integer of magnitude 2^53 or more refused by the canonical form, and anywhere in a file | integer value: ±(2^53 - 1) accepted, ±2^53, 2^53 + 1 and a 5,000-digit integer refused (`ValidationError` at the pointer) | `tests/test_canonical.py`: `test_integers_just_below_2_to_the_53_are_accepted`, `test_integers_at_or_beyond_2_to_the_53_are_refused_with_their_path`; `tests/test_parse.py`: `test_an_integer_just_below_2_to_the_53_loads`, `test_integers_at_or_beyond_2_to_the_53_are_refused_anywhere` |
| the t quantile's change of method at 2,000 degrees of freedom: Newton on the tail below, the expansion in 1/df from there | degrees of freedom: 1996, 1999.5, 2000 and 2000.5, each equal to scipy to a relative 1e-12 at every level | `tests/test_tquantile.py`: `test_the_t_quantile_equals_scipys_over_the_levels` |
| Box-Cox's small-lambda series, for lambda of magnitude below 1e-12 (design §6, `dazflow`'s D27) | lambda: 0.99e-12, 1e-12 and 1.01e-12 (and their negatives, 0 and 5e-324), forward and inverse equal to `dazflow` bit for bit, and continuous across the threshold | `tests/test_transforms.py`: `test_box_cox_equals_dazflow_at_and_around_its_small_lambda_threshold`, `test_box_cox_is_continuous_across_its_small_lambda_threshold` |
| the covariance's symmetry, 1e-10 of sqrt(\|Σii Σjj\|) (design §5.3, `_limits.SYMMETRY`) | the asymmetry \|Σij − Σji\|: exactly the tolerance and the float below it load, either sign, the float above it is refused at `.../matrix/0/1` | `tests/test_parse.py`: `test_the_covariance_matrix_is_symmetric_to_its_tolerance` |
| `history` agreeing with `state.anchor`, a relative 1e-12 (design §8.1, `_inputs.AGREEMENT`) | a history level against its anchor level: the largest float within the tolerance and the one before it score, the next float is refused naming the series and period | `tests/test_predict_time.py`: `test_history_agrees_with_the_anchor_to_a_relative_1e_12` |
<!-- markdownlint-enable MD013 -->
