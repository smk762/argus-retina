# INVARIANTS.md — argus-retina

What must never happen, and the check that catches it: a failing test names its row. Tests are in `tests/`.
[CLAUDE.md](CLAUDE.md) keeps what no check catches. A new rule gets a check and a row here, not more prose.

| Never | Enforced by |
|---|---|
| An image bakes in weights it may not redistribute or fetches at runtime (watermark, faces, SingGuard), or C2PA's image fetches a model | `test_images::test_the_watermark_image_bakes_in_no_weights`, `::test_the_faces_image_bakes_in_no_weights_and_runs_on_the_gpu`, `::test_the_singguard_image_bakes_in_no_weights_and_runs_its_module`, `::test_the_c2pa_image_bakes_in_no_weights_and_pins_the_reader`; the guard itself: `::test_the_weights_guard_sees_every_layout_of_a_download` |
| NudeNet 640m's sha256 pin differs between the Makefile and the Dockerfile | `test_images::test_nudenet_weights_are_pinned_the_same_in_the_dockerfile_and_makefile` |
| A baked-in or fetched weights file isn't pinned by URL at a commit or release and by sha256 (EraX, OCR, Community Forensics, the watermark mount) | `test_images::test_erax_weights_are_pinned_to_a_hub_commit_and_checksum`, `::test_ocr_models_are_pinned_to_a_release_and_checksums`, `::test_synthetic_weights_are_pinned_to_the_same_hub_commit_and_checksum_as_the_module`, `::test_the_watermark_weights_for_a_local_mount_are_pinned_to_a_space_commit_and_checksum` |
| A SingGuard weights file is used without matching its sha256 in `singguard.FILES`, or a file transformers loads is unpinned | `test_singguard::test_weights_that_dont_match_are_removed_and_refused`, `::test_every_file_transformers_loads_is_pinned`, `::test_a_changed_pin_checks_the_files_again` |
| `/health` answers anything but 200 (a 503 while the model loads), or a model that isn't ready reads as `ok` | `test_sidecar::test_health_answers_200_while_the_model_loads_and_says_degraded`, `::test_an_unloaded_gpu_model_is_ok_and_a_failed_one_degraded` |
| `/health` stops validating as cortex's `ResidentHealth` and `ServiceHealth`, drops a field it had, or doesn't name the source commit (AGPL §13) | `test_sidecar::test_health_is_cortex_resident_health_and_names_the_model`, `::test_health_is_also_cortex_service_health_and_keeps_every_field_it_had`; the `ARGUS_RETINA_COMMIT` build arg: `test_images::test_each_dockerfile_runs_its_module_on_the_cpu` and the faces and SingGuard image tests |
| A compose service lacks the `argus.peer`, `argus.service`, `argus.health`, `argus.port` labels, or its `ARGUS_PEER` doesn't match | `test_images::test_every_compose_service_carries_the_discovery_labels` |
| A CPU image claims a GPU (no `CUDA_VISIBLE_DEVICES=`), declares VRAM, or serves the admin routes | `test_images::test_each_dockerfile_runs_its_module_on_the_cpu`, `::test_each_image_has_a_valid_cpu_only_tenant_manifest`, `test_sidecar::test_a_cpu_image_has_no_admin_routes` |
| The admin routes run without the token when `ARGUS_ADMIN_TOKEN` is set, or with it unset unless `ARGUS_ADMIN_INSECURE=1` | `test_sidecar::test_admin_routes_are_closed_without_a_token_unless_opened`, `::test_admin_insecure_does_not_waive_a_token_that_is_set`, `::test_admin_routes_need_the_token_when_one_is_set` |
| Two inferences run at once on one image | `test_sidecar::test_busy_while_detecting_and_one_at_a_time` |
| A waiting call jumps its priority class's arrival order, or an unknown `X-Argus-Priority` class is served (it is a 400) | `test_sidecar::test_an_interactive_call_overtakes_queued_batch_calls_and_each_class_keeps_arrival_order`, `::test_a_resident_refuses_an_unknown_priority_class`, `::test_infer_refuses_an_unknown_priority_with_a_400` |
| SingGuard caller text, a conversation turn or the policy reaches the chat template without `guard.neutralize` | `test_guard::test_control_tokens_and_role_markers_in_text_are_made_plain`, `::test_every_turn_and_the_policy_are_neutralized` |
| A model module imports its detector library at module level (tests run without it) | `test_sidecar::test_the_image_modules_import_without_their_detector` |
| An image is missing from CI's build, the release or the Makefile's `IMAGES` | `test_images::test_every_image_is_built_by_ci_released_and_in_the_makefile` |
| An image doesn't install argus-cortex through the `server` extra (`sidecar` imports `argus_cortex.service` at module level) | `test_images::test_every_image_installs_cortex_for_the_health_route` |
| `pyproject.toml`'s licence goes back to MIT, or an AGPL import loses its `agpl-import` marker | `test_images::test_agpl_imports_are_marked_as_served_over_http_from_an_agpl_repo` |
