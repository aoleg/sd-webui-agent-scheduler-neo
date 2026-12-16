# Agent Scheduler Neo (Yet Another Fork)

Agent Scheduler Neo is a task queue for **Forge Neo** (`sd-webui-forge-classic`) and the new **reForge** (Gradio 6). It lets you stack up txt2img and img2img jobs instead of babysitting one generation at a time.

I went looking for a working scheduler extension for Forge Neo and found two forks, both half-working. The UI was unreliable, VRAM crept up over a long queue, and neither could switch checkpoints between queued tasks, which was also broken in the original Forge. I had Claude do a full overhaul of the extension to fix those three things properly.

The base is [sd-webui-agent-scheduler](https://github.com/ArtVentureX/sd-webui-agent-scheduler) by ArtVentureX, reached by way of the Gradio 4 ports from supersonic13, cataclisma, and Byt3Sh0ck. Those ports carried A1111's assumptions over unchanged, and several of those assumptions are simply wrong on Forge Neo. The reasoning behind each fix is written out below so it can be checked, not taken on faith. No generation code is touched; this is a UI/UX layer plus a queue runner.

## Compatibility

- Forge Neo (`sd-webui-forge-classic`) 2.2x to 2.34, Gradio 4.40
- reForge (Panchovix's `stable-diffusion-webui-reForge`, Gradio 6.33, native ComfyUI backend), tested at `f1.0.0v2-v1.10.1RC-v2.0.0-127-g86047729`; see [On reForge](#on-reforge)
- Also runs on A1111 and SD.Next; every host-specific path sits behind a feature check in `agent_scheduler/forge_compat.py` and `agent_scheduler/hosts/`

## On reForge

The same extension runs on reForge; it detects the host at start-up and logs `[AgentScheduler] Host: reForge`. txt2img and img2img tasks (img2img, Sketch, Inpaint, Inpaint sketch, Inpaint upload) queue, run and show in Task History as on Forge Neo. A few things work differently there:

- **Model selection.** A task stores the checkpoint and reForge's role files: text encoder, VAE, audio VAE, latent upscaler, CLIP vision and audio encoder. When the task runs, these are written to the settings without their callbacks, and reForge loads what changed when the generation starts, on its own main thread. This works in both checkpoint load modes and with more than one checkpoint kept loaded. Dtypes, devices and attention settings are machine settings and are not stored with a task.
- **Queue with all checkpoints** queues only the checkpoints of the current model family (SDXL, SD 1.5, Anima, Krea2, ...). The captured steps, CFG, sampler and family controls belong to that family. Picking a folder in the Enqueue checkpoint list still queues everything in it.
- **Unloading** (the ⏏ button, the idle timer, "Unload all models between queued tasks") frees VRAM only. reForge keeps the models in RAM, as its own "Unload SD checkpoint to RAM" does, so the next generation does not read them from disk again.
- **VRAM log.** torch's allocated / reserved figures stay near zero on reForge, because its dynamic VRAM sits outside torch's caching allocator. Watch the log's `free` value and `loaded models`, or `nvidia-smi`.
- **Layout.** With reForge's "Compact prompt layout", Enqueue goes under the generate box, outside it, where Interrupt and Skip do not cover it. "Append to main UI" is not supported; the queue is a tab, and a log line says so.
- **API tasks.** `POST /agent-scheduler/v1/queue/txt2img` and `/img2img` take reForge's own request fields, the model family fields (`variant`, `recipes`, `shift`, `reference_images`, ...) included. `checkpoint` and `vae` work as on Forge Neo. The other role files go in `override_settings` (`sd_text_encoder`, `sd_audio_vae`, `sd_latent_upscaler`, `sd_clip_vision`, `sd_audio_encoder`) as the labels of reForge's settings, for example `"sd_text_encoder": "TE: qwen_3_600m"`; reForge sets them before a new checkpoint loads and refuses an unknown one with a 422, which fails the task.
- **Not covered.** The Video and Audio tabs have no Enqueue button, and the API queues only txt2img and img2img.
- **Install.** `install.py` installs SQLAlchemy into reForge's venv on the first start, as on Forge Neo.

## What was wrong, and what changed

### Why did Enqueue only work after pressing F5?

Short answer: its click handler was registered too late for the browser to see it.

Longer answer: `Blocks.launch()` takes a snapshot of `blocks.config`, and that snapshot is what every browser fetches from `/config` to wire up event handlers. Upstream registered the Enqueue button's `click()` inside `on_app_started`, which runs *after* `launch()`. So the handler existed on the server but was missing from the page the browser had already built. Reloading re-fetched the config, by then updated, which is why F5 "fixed" it and why it looked random: it worked only if the browser fetched `/config` after the `app_started` callbacks had finished, a race the auto-launched browser usually lost.

The old fork's fix was a blind `location.reload()` on first load. That's gone. The button is now bound from `on_ui_tabs`, which runs after both txt2img and img2img register their Generate handlers and *before* `launch()`. So the dependency is in the very first config any browser sees.

One exception: the "Append to main UI" placement option still binds late, by construction, since that UI can only be built after launch. The extension logs a warning and still needs one reload there. "As a tab", the default, is unaffected.

### Why did Enqueue drop 3 to 5 of your generation arguments?

Short answer: it ran the argument list through a function built for a different button.

Longer answer: the JS handler passed everything through Forge's `create_submit_args()`, which strips the last 3, 4, or 5 values on the assumption that Gradio appended the output components' current values, the way it does for Generate. Enqueue's dependency declares no outputs, so Gradio passes only the inputs, nothing extra. `create_submit_args` then trimmed real arguments whenever it found an array sitting at index −5, −4, or −3, and the tail of that argument list is script arguments. So whether enqueueing worked at all came down to which extensions you happened to have installed. Nothing gets trimmed now, and the Python side raises a clear error instead of silently mis-mapping if the list is ever short.

### Why did a task name break every other argument?

Short answer: the task name and a checkbox were smuggled through a string meant for something else, and recovered by guessing at its shape.

Longer answer: upstream packed both the task name and the "queue with all checkpoints" flag into the task-id argument, then tried to recover the layout by pattern-matching that string: does it start with `task(`, or is it longer than 8 characters with a dash in it. A task named `night` matches neither pattern, so the handler took the wrong branch and shifted every following argument by one slot. Both values now travel in their own hidden argument, as JSON.

### Why didn't per-task checkpoint selection do anything?

Short answer: the override was written in a format Forge Neo doesn't recognize, so it was silently thrown away.

Longer answer: upstream appended `"Model hash: <title>"` to `override_settings_texts`. That string gets resolved through `OptionInfo.infotext`, and on Forge Neo the setting for `sd_model_checkpoint` is tagged `"Model"`, not `"Model hash"`. There's no `"VAE"` entry either. Both overrides were discarded before the task ran, so every queued task used whatever checkpoint happened to already be loaded. "Queue with all checkpoints" did nothing.

This fork skips the infotext round-trip entirely. It calls Forge's own `main_entry.checkpoint_change()` and `refresh_model_loading_parameters()` before the task runs, the same path the checkpoint dropdown itself uses. That also sidesteps a second problem: `process_images` restores the previous `override_settings` value in a `finally` block, which leaves `processing.need_global_unload` set and forces a full model unload and reload before the *next* generation, even if it uses the same checkpoint. Consecutive tasks on one checkpoint now cost nothing extra. VAE and text-encoder selection are captured at enqueue time and replayed the same way, and left alone if they can't be resolved rather than being cleared.

### Can I switch the checkpoint while a task is running?

Short answer: yes, on Forge Neo. The running task keeps its own model, and your choice applies when the task is done.

Longer answer: Forge Neo has one global model selection and reads it again before every image of a batch, so a checkpoint picked during a task with Batch Count above 1 used to switch the rest of that batch. Checkpoint, VAE / text-encoder and dtype choices made while a queued task runs are now held until it ends. Afterwards your own selection is put back, so the dropdown and the next Generate agree. Enqueue during a task stores what the dropdown shows, not the running task's model. This covers tasks queued from the UI, not generations started with Generate.

### Why were task results garbled, and out-of-memory errors never caught?

Short answer: Forge Neo's functions return one more value than A1111's, and upstream read fixed positions.

Longer answer: Forge Neo's `txt2img` and `img2img` return five values, not four; a video output was inserted at index 1. Upstream read `result[1]` as the generation info, but that's the video's `gr.update` object, and scanned `result[2]` for the string `"CUDA out of memory"`, but that's actually the generation info. So task history stored a `{'__type__': 'update', ...}` dict instead of real infotext, and out-of-memory errors were never detected. The payload is now located by content, not position, and OOM detection also checks `main_thread.last_exception`, which is where Forge actually records the cause.

### Why did img2img sketch and inpaint lose their masks?

Short answer: the image-argument map assumed A1111's data shape.

Longer answer: A1111 packs the inpaint canvas into a single dict-valued argument, `init_img_with_mask["image"]` and `["mask"]`, and has a separate original for inpaint-sketch, `inpaint_color_sketch_orig`. Forge Neo's ForgeCanvas instead passes flat background and foreground images under `*_fg` names. The map is now derived from whichever signature is actually in use, instead of hard-coded.

### Why did VRAM grow over a long unattended queue?

None of these is individually large, but they all sit on the path a queue runs down for hours at a time.

- **A duplicate live-preview poller.** `showTaskProgress` called `submit()` and `submit_img2img()` just to mirror previews into the main gallery, which started a second `/internal/progress` poll loop per task. Every poll decodes the current latent (the in-progress image, before the final decode step) through the VAE on whatever HTTP worker thread served the request, and each distinct thread doing CUDA work allocates its own cuBLAS/cuDNN handles and workspace memory that never gets released. This poller is gone; the scheduler's own gallery poller was already doing the job.
- **A new worker thread every drain cycle.** `execute_pending_tasks_threading()` spawned a fresh thread each time it ran, and API tasks generate inline on that thread, the same per-thread CUDA cost, once per cycle. There's now exactly one long-lived worker.
- **Live-preview state not cleared.** `State.begin()` clears `current_latent` and `current_image`, but `State.end()` doesn't. Between queued tasks, that pinned a CUDA tensor for as long as the runner sat idle. Now cleared explicitly.
- **A retained task object in `main_thread.loop()`.** Its `task` local stays bound after the work finishes, holding the full argument list (init images, ControlNet units) and every produced `PIL.Image` until the next generation replaces it. A no-op task is now pushed through the loop after each queued one, to let that go.
- **`progress.pending_tasks` never drained.** Entries were added at enqueue time and only ever removed by `progress.start_task`, so anything deleted or cleared before running stayed in that dict for the life of the process, and `/internal/progress` sorts the whole thing on every poll.

### Could a queued task run twice?

Short answer: yes. The API's "run now" endpoint started its own generation thread after checking `progress.current_task`, which could race both the queue worker and any generation already running from the UI. It now just prioritizes the task and wakes the one worker thread instead of starting a second.

### Why was there no Enqueue button with the Compact prompt layout?

Short answer: the button was mounted into containers that the Compact layout does not create.

Longer answer: with Settings → UI Alternatives → Prompt Layout set to Compact, Forge Neo moves the prompts into the Generation tab and builds the generate box unrendered, then renders it at the top of the results column. There is no `txt2img_toprow` and no `txt2img_actions_column`. The extension looked for exactly those two, found neither, and created no button at all; the check it used for a compact layout (`compact_prompt_box`) is an A1111 option that Forge Neo does not have. The button now goes under the generate box in the results column, or under the negative prompt when the placement is "Between Prompt and Generate button". It sits beside the generate box, not inside it, because Forge lays Interrupt and Skip out as overlays that cover the whole box.

### Why did a failed task's error end with "Time taken: 4.2 sec."?

Short answer: the tags were stripped from the whole HTML log, statistics included.

Longer answer: a failed generation returns `<div class='error'>` with the HTML-escaped message, followed by the timing and VRAM block. Removing the tags from all of it stored the statistics as part of the error, and left `&#x27;` and `&lt;` in the text. The error block is now taken alone and unescaped.

## On the generation tabs

Beside **Enqueue** there are two small buttons, and under it one line of text:

- **⏸ / ▶** pauses or resumes the queue. A running task finishes; nothing new starts while paused.
- **⏏** unloads all models from VRAM and RAM, the same as Settings → Actions → Unload All Models. It does nothing while a generation is running. On reForge it frees VRAM only and keeps the models in RAM, the same as reForge's Settings → Actions → Unload SD checkpoint to RAM.
- The status line reads "Queue empty", "Queue running, 3 waiting" or "Queue paused, 3 waiting". It is updated every 5 seconds while the queue works and every 30 seconds otherwise, and not at all while the browser tab is in the background.

A task that goes into a paused queue just sits there, which is easy to miss from the txt2img tab. The Enqueue button now answers "Queued (paused)" and a notice says so.

The buttons and the status line have one setting each. The buttons take no height; the status line takes one line. With the status line off, the queue state is in the tooltip of the ⏸ / ▶ button, and ▶ is shown in amber while the queue is paused. With both off, Enqueue looks as before.

## In the task lists

- The running task has a tinted row in the Task Queue.
- Failed and interrupted tasks have tinted rows in the Task History.
- A task that finished while the page was open is shown in bold with a mark at the left edge until you click it. This is kept in the page only; a reload starts clean.
- The Prompt and Negative Prompt cells have a copy button, shown while the pointer is on the row. It also works when WebUI is opened from another machine over plain HTTP, where browsers do not offer the clipboard API.

## New settings (Settings → Agent Scheduler)

| Setting | Default | What it does |
| --- | --- | --- |
| Show the queue status | on | The status line under Enqueue. Needs a UI reload. |
| Show Pause / Resume and Unload models at the Enqueue button | on | The two buttons beside Enqueue. Needs a UI reload. |
| Unload all models after this many idle minutes | 0 (never) | Counts from the end of the last generation, queued or manual, and then unloads all models from VRAM and RAM (VRAM only on reForge). Nothing is unloaded while something runs. The next generation loads the models again. |
| Unload all models between queued tasks | off | Calls Forge's `unload_all_models()` after every task, or reForge's `unload_model_weights()` (VRAM only). Slower, but keeps VRAM flat on long unattended runs. |
| Log VRAM usage after each queued task | off | Prints allocated / reserved / free VRAM and the loaded-model count to the console after each task. |
| Save the checkpoint chosen by a queued task to config.json | off | Off by default so an unattended queue doesn't rewrite your UI defaults. |

## Diagnosing VRAM growth

1. Turn on **Log VRAM usage after each queued task** and queue 10 or more tasks.
2. If `reserved` climbs steadily while `allocated` returns to baseline, that's allocator fragmentation or per-thread CUDA workspaces; try turning off **Live previews** (Settings → Live previews) for a run and compare.
3. If `loaded models` grows, models aren't being released; turn on **Unload all models between queued tasks**.
4. If `allocated` itself climbs, something is holding onto tensors; the log is what to report if you file an issue.

## API additions

- `GET /agent-scheduler/v1/queue/status` returns `current_task_id`, `total_pending_tasks`, `paused` and `running` without the task list, so it is cheap to poll.
- `POST /agent-scheduler/v1/unload-models` unloads all models and answers `{"success": ..., "message": ...}`. It refuses while a generation is running.
- A task queued with `callback_url` calls back when it fails or is interrupted too, with its `status` and no files. It used to call back only when it was done.

## Security

- The extension's routes refuse browser requests from other sites, so a web page cannot queue, clear or import tasks on your WebUI. A browser-based tool on another origin that calls the API needs that origin in `--cors-allow-origins`. Scripts and API clients send no `Origin` and are not affected.
- With `--api-auth`, every route asks for the credentials.
- **Import** accepts only plain data in a task's script arguments (lists, dicts, strings, numbers, numpy arrays, PIL images, enum members, ControlNet units). Even so, import queue files only from people you trust: a task can still name any checkpoint, prompt or output setting.

## Installation

Clone into `extensions/`:

```bash
git clone <this-repo-url> extensions/sd-webui-agent-scheduler-neo
```

`sqlalchemy` installs automatically on first launch.

## Building the UI bundle

`javascript/agent-scheduler.iife.js` and `style.css` are prebuilt from the TypeScript and SCSS in `ui/`, with no edits by hand. `javascript/agent-scheduler-neo.js` holds the hand-written enqueue helpers, which the bundle calls; they are kept separate so the Forge-specific behavior stays readable.

```bash
cd ui && yarn install && yarn build
```

## Credits

- [ArtVentureX/sd-webui-agent-scheduler](https://github.com/ArtVentureX/sd-webui-agent-scheduler), the original extension
- supersonic13, cataclisma, Byt3Sh0ck, for the Gradio 4 / Forge Neo ports this builds on
- [bluelovers/sd-webui-agent-scheduler](https://github.com/bluelovers/sd-webui-agent-scheduler), where the ideas for the Compact layout support, the idle unload, the controls beside Enqueue and the list highlights come from; the code here is written anew
- Haoming02, for [sd-webui-forge-classic](https://github.com/Haoming02/sd-webui-forge-classic)