# Changelog

## aoleg fork — Forge Neo correctness pass

Forked from `Byt3Sh0ck/sd-webui-agent-scheduler-neo` (itself `cataclisma` +
2 commits), which is a Gradio-4 port of `ArtVentureX/sd-webui-agent-scheduler`.

### Fixed — Enqueue button reliability

- **Bind the Enqueue click before `demo.launch()`.** `Blocks.launch()` snapshots
  `blocks.config`, and that snapshot is what `/config` serves. Registering the
  dependency from `on_app_started` (upstream) put it in `blocks.fns` but not in
  the page the browser had already built — hence "dead until F5", and hence the
  intermittency (it survived only if the browser fetched the config after the
  `app_started` callbacks finished). Binding now happens from `on_ui_tabs`,
  after both Generate handlers exist and before launch.
- **Removed the blind `location.reload()`** the previous fork added to work
  around the above.
- **Stopped routing enqueue arguments through `create_submit_args()`.** That
  helper strips the last 3–5 values assuming Gradio appended the output
  components' values; the Enqueue dependency declares no outputs, so it was
  trimming real script arguments whenever a list-valued control landed at index
  −5/−4/−3. Which extensions were installed decided whether enqueueing worked.
- **Moved task name / "queue with all checkpoints" into a dedicated argument
  slot.** Upstream passed them through the task id and then guessed the argument
  layout from the shape of that string; a task name shorter than nine characters
  without a dash shifted every argument by one.
- `map_ui_task_args_list_to_named_args` now raises a clear error instead of
  silently mis-mapping when the argument list is short.

### Fixed — Forge Neo API mismatches

- **Result tuple.** Forge Neo's `txt2img`/`img2img` return five values (a video
  output at index 1); upstream read `result[1]` as the generation info and
  scanned `result[2]` for OOM. Task history stored a `gr.update` dict and OOM was
  never detected. The payload is now located by content, and OOM detection also
  consults `modules_forge.main_thread.last_exception`.
- **Per-task checkpoint.** `"Model hash: <title>"` in `override_settings_texts`
  resolves through `OptionInfo.infotext`, where Forge Neo tags
  `sd_model_checkpoint` as `"Model"`; there is no `"Model hash"` and no `"VAE"`
  entry, so both overrides were discarded and every task ran on whatever was
  loaded ("queue with all checkpoints" was a no-op). Model selection now goes
  through `main_entry.checkpoint_change()` +
  `refresh_model_loading_parameters()`, the same path the UI dropdown uses.
  Stale `Model hash:` / `VAE:` entries in queues carried over from the older
  forks are stripped on load.
- **Forge's VAE / text-encoder selection** is captured at enqueue time and
  replayed with the checkpoint; if it cannot be resolved it is left alone rather
  than cleared.
- **img2img image arguments** are derived from the signature in use instead of
  being hard-coded for A1111 — Forge Neo's ForgeCanvas passes flat
  background/foreground images under `*_fg` names, so sketch and inpaint masks
  were being lost.
- `id_task` handed to `txt2img`/`img2img` is now the real task id rather than
  whatever the Generate button last left in the placeholder textbox.

### Fixed — memory held between tasks

- **Removed the duplicate live-preview poller.** `showTaskProgress` called
  `submit()` / `submit_img2img()` to mirror previews into the main gallery,
  starting a second `/internal/progress` loop per task; each poll runs a VAE
  decode on an HTTP worker thread, and every distinct thread that touches CUDA
  allocates cuBLAS/cuDNN handles and workspaces that are never returned.
- **One long-lived worker thread** instead of a fresh `threading.Thread` per
  drain cycle (API tasks run their generation inline on that thread).
- **Clear `shared.state.current_latent` / `current_image` after each task.**
  `State.begin()` clears them; `State.end()` does not, so a CUDA tensor stayed
  pinned for as long as the runner was idle.
- **Release `modules_forge.main_thread.loop()`'s retained task** by pushing a
  no-op through the loop; its `task` local holds the previous generation's full
  argument list and every produced image until the next generation replaces it.
- **Drain `modules.progress.pending_tasks`.** Entries were added at enqueue time
  and only removed by `progress.start_task`, so deleted/cleared tasks leaked
  entries that `/internal/progress` then sorted on every poll.
- Task arguments and the raw result tuple are dropped as soon as they are no
  longer needed, followed by `gc.collect()` + `devices.torch_gc()`.
- The `modules.api.api.Api` bridge is built lazily — it is only needed for
  API-submitted tasks.

### Fixed — concurrency

- `POST /agent-scheduler/v1/task/{id}/run` no longer starts a competing
  generation thread after a racy `progress.current_task` check; it prioritises
  the task and wakes the single worker.
- The worker waits out any UI-initiated generation before starting a task.
- Auto-requeued failed tasks back off for 3 s instead of spinning.

### Added

- `Unload all models between queued tasks` (off) — calls Forge's
  `unload_all_models()` after each task.
- `Log VRAM usage after each queued task` (off) — allocated / reserved / free
  VRAM and loaded-model count after each task.
- `Save the checkpoint chosen by a queued task to config.json` (off) — so an
  unattended queue does not rewrite the UI defaults.
- `agent_scheduler/forge_compat.py` — all Forge-specific glue in one place,
  behind feature checks so A1111 / SD.Next still work.
- `javascript/agent-scheduler-neo.js` — hand-written enqueue helpers, kept out
  of the minified bundle.

### Known limitations

- With `Task queue UI placement = Append to main UI`, the Enqueue dependency is
  still registered after launch (the queue UI cannot be built earlier in that
  mode). The extension logs a warning; one page reload is needed. The default
  "As a tab" placement is unaffected.
- API-submitted tasks still use `override_settings` for checkpoint/VAE, matching
  the stock WebUI API contract.
