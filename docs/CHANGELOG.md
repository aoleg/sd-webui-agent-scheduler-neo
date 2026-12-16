# Changelog

## Unreleased

### Fixed

- **Forge Neo: switching the checkpoint during a queued batch changed the model of its remaining images.** Forge Neo reads the global selection again before every image. Checkpoint, VAE / text-encoder and dtype choices made while a UI task runs are now held and applied when it ends.
- **Forge Neo: after a queued task the WebUI stayed on the task's model while the dropdown showed another.** The user's selection is put back after each task, and Enqueue during a task stores the selection the dropdown shows.
- **The task's model was selected before the generation lock was taken**, so it could reach a generation started from the UI in between.
- **A `Model: ...` entry in Override settings was dropped by Enqueue.** It now picks the task's checkpoint, as it does for Generate, unless another one is chosen in the Enqueue dropdown.

## aoleg fork — security fix for queue import (2026-12-14)

Fixes [issue #1](https://github.com/aoleg/sd-webui-agent-scheduler-neo/issues/1): a queue import could run arbitrary code, and any web page could send one. Update if your WebUI is reachable from other machines (`--listen`, `--share`), and also if it is not: the cross-site part works against a WebUI on 127.0.0.1 through any browser on the same machine. It was there since the original extension, on every host.

### Fixed

- **Imported tasks could run code.** A task's script arguments are stored as pickle, and `POST /agent-scheduler/v1/import` stored the pickle from the uploaded file as it was, so it was unpickled when the task ran. Imported script arguments now go through a restricted loader that builds only plain data (lists, dicts, strings, numbers, numpy arrays, PIL images, enum members, ControlNet units) and stores them again. A task with anything else is skipped, and the import says which and why. Queues exported by this extension import as before.
- **Any web page could call the extension's routes.** A browser sends a POST with a body and no `Content-Type` to another origin without a CORS preflight, and FastAPI reads such a body as JSON, so a page on any site could import a queue, clear it or resume it on a WebUI listening on 127.0.0.1. All routes now refuse requests the browser marks as coming from another site, and requests whose `Origin` is not the WebUI itself. Origins allowed with `--cors-allow-origins` or `--cors-allow-origins-regex` still pass. Scripts and API clients send no `Origin` and are not affected.
- **`--api-auth` did not cover every route.** Import, export, the unbookmark route and the sampler and checkpoint lists were open without credentials. They now ask for them like the other routes.

## aoleg fork — reForge support (2026-12-14)

The extension now runs on reForge (Panchovix's fork, Gradio 6, native ComfyUI backend) as well as Forge Neo, from one code base. Forge Neo behaves as before.

Tested on the GPU with Forge Neo `neo-2.34` (Gradio 4.40) and reForge `f1.0.0v2-v1.10.1RC-v2.0.0-127-g86047729` (Gradio 6.33), SDXL checkpoints: txt2img with and without Hires. fix, img2img, a checkpoint switch between queued tasks, an API task with a callback, Pause / Resume, unload, Task History. A queued task gives the same image, pixel for pixel, as the host's own Generate button with the same settings. On reForge also: Sketch and Inpaint tasks, an Anima checkpoint with its text encoder, VAE and text-encoder switches, and unloading between tasks.

### Added

- **A host layer** (`agent_scheduler/hosts/`): Forge Neo, reForge and A1111 each have a class for how they switch models, run work on the main thread and free memory. `forge_compat.py` calls the detected one.
- **reForge: txt2img and img2img tasks**, including Sketch, Inpaint, Inpaint sketch and Inpaint upload with their images and masks. The img2img mode comes from the page, since reForge has no component for it.
- **reForge: Task Queue and Task History** on Gradio 6: tabs mounted lazily, grids set up when their tab first shows, the History gallery's image index read from the gallery.
- **reForge: checkpoint and role-file switching.** A task stores the checkpoint, text encoder, VAE, audio VAE, latent upscaler, CLIP vision and audio encoder. They are set without their callbacks, and reForge loads them inside the generation.
- **reForge: "Queue with all checkpoints" keeps the current model family.**
- **reForge: unloading** through reForge's own `unload_model_weights` (VRAM only, models stay in RAM), and a VRAM log with free memory and the loaded-model count from `comfy.model_management`.
- **reForge: layout.** The Compact prompt layout puts Enqueue beside the generate box. "Append to main UI" falls back to a tab with a log line.
- **reForge: API tasks** with reForge's request fields, the model family fields included. Their base64 media fields are kept in the task and left out of the queue and history lists.

### Fixed

- `POST /agent-scheduler/v1/unload-models` answered 500 on reForge; its main thread has no `condition`.
- The Enqueue keyboard shortcut is read from the options, not from the Settings textbox, which reForge only builds when Settings is opened.
- **A failed API task stopped the queue** (all hosts). The WebUI API starts its job under its own task id and finishes it only when the generation succeeds, so after a failure `progress.current_task` stayed set and the runner waited for it forever. API tasks now run under the queue's task id (`force_task_id`), which the runner clears.
- **`callback_url` was never called for a failed or interrupted task** (all hosts): the callback read the images of a result that does not exist. It now sends the status with no files.
- **An API task with a `callback_url` jumped ahead of the queue** (all hosts). Saving the callback URL rewrote the task with `bookmarked` NULL, and the queue sorts by `bookmarked` first, where SQLite puts NULL before False. Such tasks also escaped "Auto delete queue history". A new task is now saved unbookmarked, and NULL counts as not bookmarked, also for rows already stored.

### Known limitations

- reForge's Video and Audio tabs have no Enqueue button, and the API queues only txt2img and img2img.
- "Append to main UI" is not supported on reForge; the queue is a tab there.
- On reForge, unloading frees VRAM only; reForge keeps the models in RAM.
- On reForge, "Queue with all checkpoints" queues only the current model family.
- API role-file overrides on reForge take the labels of reForge's settings (`"sd_text_encoder": "TE: qwen_3_600m"`), not file names.
- Not tested on the GPU: Krea2 and other native families besides Anima, the model family fields of an API request in a real generation, `vae` on an API task, and "Save the checkpoint chosen by a queued task to config.json" on reForge.
- A1111 and SD.Next are kept working on a best-effort basis and were not tested for this release.

## aoleg fork — Compact layout, idle unload, queue controls

Five things taken as ideas from `bluelovers/sd-webui-agent-scheduler` and written anew for this fork.

### Fixed

- **No Enqueue button with Forge Neo's Compact prompt layout.** The button was mounted into `{tab}_actions_column` or `{tab}_toprow`, and the Compact layout creates neither; the compact check itself read `compact_prompt_box`, an A1111 option Forge Neo does not have. The button now goes into `{tab}_results` under the generate box, or into `{tab}_prompt_container` for the "Between Prompt and Generate button" placement.
- **The stored error of a failed task carried the timing / VRAM statistics and HTML entities.** Only the `<div class='error'>` block is taken now, and it is unescaped.

### Added

- **Queue status and controls beside Enqueue.** Pause / Resume, Unload models, and a status line ("Queue running, 3 waiting"). The buttons have no Gradio events; the bundle calls the HTTP API, so nothing is added to the config snapshot. Two settings, both on: `Show the queue status` for the line, which takes height, and `Show Pause / Resume and Unload models at the Enqueue button` for the buttons, which do not. Without the line, the queue state is in the tooltip of the Pause / Resume button.
- **A notice when a task is queued into a paused queue**, and "Queued (paused)" on the button.
- **`Unload all models after this many idle minutes`** (0 = never). One daemon timer; counts from the end of the last generation, queued or manual; holds WebUI's queue lock while it unloads and does nothing while a job runs.
- **Task list highlights.** Running row in the queue; failed and interrupted rows in the history; a mark on tasks that finished while the page was open, cleared by a click and kept in memory only.
- **Copy button in the Prompt and Negative Prompt cells**, with a hidden-textarea fallback for pages opened over plain HTTP from another machine.
- `GET /agent-scheduler/v1/queue/status` and `POST /agent-scheduler/v1/unload-models`.

### Changed

- `javascript/agent-scheduler.iife.js` is again a plain build of `ui/`. The committed bundle had been edited by hand to call the helpers in `agent-scheduler-neo.js`; the TypeScript now does that itself.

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
- **Sampler / Steps / Seed appear in the task list again.** Forge Neo moved them
  out of `txt2img_create_processing` into built-in always-on scripts
  (`modules/processing_scripts/sampler.py`, `seed.py`), so they exist only
  inside the script-argument blob and the grid columns were always blank. They
  are now snapshotted at enqueue time — deserializing every queued task's script
  arguments on each list refresh would be far too slow. Tasks queued before this
  change fall back to deriving them on read.
- **Editing Sampler / Steps on a pending task works.** Those edits were written
  into `params["args"]`, where nothing ever read them; they are now written back
  into the script-argument list. Editing uses raw pickle helpers rather than
  `deserialize_script_args`, which strips the `is_cnet` marker off serialized
  ControlNet units and would corrupt them on the way back out.
- **The Task Queue "Output" panel is no longer an upload dropzone.** A
  `gr.Gallery` defaults to `interactive=True` in Gradio 4; both galleries are
  display-only and now say so (matching Forge's own output panel).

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

### Added — extension-settings safety

- **Detect an always-on script layout change.** Script arguments are purely
  positional: every script reads `p.script_args[args_from:args_to]`, so
  installing, removing or updating an extension reassigns every slice after it.
  A task queued under the old layout would silently feed its settings to a
  different script. The layout is now recorded at enqueue time and a task that
  no longer matches fails with a clear message instead of generating with
  scrambled parameters.
- **Built-in scripts win when resolving `steps` / `seed`.** Third-party
  extensions are free to name an argument `seed` (ComfyUI-SPEED and
  NDDG_Great_Nodes both do); WebUI's own `modules/processing_scripts` are now
  consulted first so the task list shows the real sampler seed.

### Known limitations

- With `Task queue UI placement = Append to main UI`, the Enqueue dependency is
  still registered after launch (the queue UI cannot be built earlier in that
  mode). The extension logs a warning; one page reload is needed. The default
  "As a tab" placement is unaffected.
- API-submitted tasks still use `override_settings` for checkpoint/VAE, matching
  the stock WebUI API contract.
- Extension settings are captured positionally, as WebUI itself stores them.
  Changing which extensions are installed invalidates queued tasks; they are
  detected and rejected rather than run with the wrong settings, so re-queue
  after installing or removing an extension.
- Settings an extension keeps in `shared.opts` (the Settings tab) rather than in
  its own UI controls are global: a queued task uses whatever the value is when
  it runs, not when it was queued. None of ComfyUI-SPEED, NDDG_Great_Nodes,
  Neo-VAE-Utils or neo_jankhidiffusion do this.
