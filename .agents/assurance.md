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
  transformations, their text form and Box-Cox's small-lambda threshold.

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
| transformations: forward, inverse with an anchor, term lags, domain errors (design §6) | `dazflow.transforms` (`forward`, `inverse` with the same levels as its history, `consumed`, its `TransformError.period`) on hypothesis-generated series, parameters and chains of up to three operations; the round trip, inverse of forward with the anchor; §6's table worked by hand; each deliberate difference from `dazflow` (design §6) asserted on its own | `tests/test_transforms.py`: `test_forward_of_every_operation_equals_dazflows`, `test_inverse_of_every_operation_equals_dazflows`, `test_forward_of_every_chain_and_lag_equals_dazflows_or_both_refuse`, `test_inverse_of_every_chain_equals_dazflows_or_both_refuse`, `test_the_first_value_outside_a_domain_is_dazflows`, `test_consumed_equals_dazflows`, `test_inverse_of_forward_returns_the_series_with_the_anchor`, `test_forward_follows_the_designs_table`, `test_inverse_rebuilds_the_levels_after_the_anchor`, `test_a_value_outside_the_domain_is_an_input_error_naming_series_and_period`, `test_an_anchor_too_short_is_an_input_error_naming_what_is_needed`, `test_inverse_reads_only_the_anchor_values_it_consumes`, `test_seasonal_diff_of_period_one_is_accepted_where_dazflow_refuses_it` |
| `parse_chain`: the text form of a chain (design §6) | design §6's table of objects and text forms; `dazflow.transforms.parse` reading the printed text as the same key and parameters, and printing what `dazmodel` reads back; `jsonschema` on the schema's `operation` for the objects | `tests/test_transforms.py`: `test_parse_chain_of_each_text_form_gives_the_object_and_printing_it_gives_the_text`, `test_dazflow_reads_the_text_form_as_the_same_operation`, `test_printing_a_chain_then_parsing_it_gives_the_chain`, `test_parse_chain_reads_dazflows_grammar_and_prints_the_resolved_form`, `test_parse_chain_refuses_text_by_the_pointer_of_the_operation`, `test_an_operation_is_accepted_exactly_when_jsonschema_accepts_it` |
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
| Box-Cox's small-lambda series, for lambda of magnitude below 1e-12 (design §6, `dazflow`'s D27) | lambda: 0.99e-12, 1e-12 and 1.01e-12 (and their negatives, 0 and 5e-324), forward and inverse equal to `dazflow` bit for bit, and continuous across the threshold | `tests/test_transforms.py`: `test_box_cox_equals_dazflow_at_and_around_its_small_lambda_threshold`, `test_box_cox_is_continuous_across_its_small_lambda_threshold` |
<!-- markdownlint-enable MD013 -->
