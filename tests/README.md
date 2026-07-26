# Tests

Standalone scripts, no pytest and no running WebUI needed. They stub `modules.*`
and reproduce the Forge Neo signatures verbatim, so they pin down the three
things the naive ports got wrong. Run them with the WebUI's Python (they need
`gradio` for the binding test):

```bash
"<forge>/venv/Scripts/python.exe" tests/test_enqueue_binding.py
"<forge>/venv/Scripts/python.exe" tests/test_argument_mapping.py
"<forge>/venv/Scripts/python.exe" tests/test_result_parsing.py
```

Each exits non-zero on failure.

| Script | What it pins down |
| --- | --- |
| `test_enqueue_binding.py` | Rebuilds the `create_ui()` ordering and asserts the Enqueue dependency is present in the config snapshot `launch()` serves — the F5 bug. |
| `test_argument_mapping.py` | Round-trips the real txt2img/img2img argument layouts, checks the ForgeCanvas image-arg names are detected, and shows `create_submit_args()` dropping 5 real arguments off a realistic input list. |
| `test_result_parsing.py` | Locates the generation info in Forge Neo's 5-value return (and A1111's 4-value one), and checks OOM detection on both the error HTML and `main_thread.last_exception`. |
| `test_ui_params.py` | Recovers steps / sampler / scheduler / seed from the always-on script arguments (where Forge Neo keeps them), checks inline edits write back to the right slot, and shows why editing must use the raw pickle helpers instead of `deserialize_script_args`. |
| `test_extension_args.py` | Reproduces the real argument layout of ComfyUI-SPEED, NDDG_Great_Nodes (×2), Neo-VAE-Utils and neo_jankhidiffusion, and asserts every extension's settings survive the enqueue → store → run round trip untouched. Also checks the built-in Seed script wins over an extension that happens to name an argument `seed`, and that removing an extension is caught rather than silently shifting arguments. |

`tests/test_enqueue_binding.py` uses Gradio's own `js=` kwarg rather than the
WebUI's patched `_js=`, since it runs without the WebUI's Gradio patches.
