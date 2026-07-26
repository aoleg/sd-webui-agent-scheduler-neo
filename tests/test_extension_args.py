"""
Verify that queued tasks keep the settings of third-party always-on extensions.

Extension parameters are not named arguments of txt2img/img2img -- they are
appended positionally to the script-argument list, and each script reads its own
`p.script_args[args_from:args_to]` slice. This reproduces the real layout of the
extensions installed alongside Forge Neo:

    ComfyUI-SPEED       SpeedForgeScript          11 args
    NDDG_Great_Nodes    GreatConditioningModifier  7 args
    NDDG_Great_Nodes    GreatMultiplySigmas       13 args
    Neo-VAE-Utils       NeoVAEUtils                6 args
    neo_jankhidiffusion NeoRAUNet                 27 args

...pushes it through the full enqueue -> store -> run round trip, and asserts
every slice comes back byte-identical.
"""

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _mod(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


def txt2img_create_processing(id_task, request, prompt, negative_prompt, prompt_styles, n_iter, batch_size, cfg_scale, distilled_cfg_scale, height, width, enable_hr, denoising_strength, hr_scale, hr_upscaler, hr_second_pass_steps, hr_resize_x, hr_resize_y, hr_checkpoint_name, hr_additional_modules, hr_sampler_name, hr_scheduler, hr_prompt, hr_negative_prompt, hr_cfg, hr_distilled_cfg, override_settings_texts, *args, force_enable_hr=False):
    ...


def img2img(id_task, request, mode, prompt, negative_prompt, prompt_styles, init_img, sketch, sketch_fg, init_img_with_mask, init_img_with_mask_fg, inpaint_color_sketch, inpaint_color_sketch_fg, init_img_inpaint, init_mask_inpaint, mask_blur, mask_alpha, inpainting_fill, n_iter, batch_size, cfg_scale, distilled_cfg_scale, image_cfg_scale, denoising_strength, selected_scale_tab, height, width, scale_by, resize_mode, inpaint_full_res, inpaint_full_res_padding, inpainting_mask_invert, img2img_batch_input_dir, img2img_batch_output_dir, img2img_batch_inpaint_mask_dir, override_settings_texts, img2img_batch_use_png_info, img2img_batch_png_info_props, img2img_batch_png_info_dir, img2img_batch_source_type, img2img_batch_upload, *args):
    ...


class BaseScript:
    alwayson = True
    filename = ""

    def title(self):
        return self.NAME

    def process(self, p, *args):  # the WebUI base signature: names nothing
        ...


# ---- WebUI built-ins (modules/processing_scripts) --------------------------
BUILTIN = "T:/webui/modules/processing_scripts/x.py"


class ScriptSampler(BaseScript):
    NAME = "Sampler"
    filename = BUILTIN

    def setup(self, p, steps, sampler_name, scheduler):
        ...


class ScriptSeed(BaseScript):
    NAME = "Seed"
    filename = BUILTIN

    def setup(self, p, seed, seed_checkbox, subseed, subseed_strength, seed_resize_from_w, seed_resize_from_h):
        ...


# ---- third-party extensions, verbatim signatures ---------------------------
EXT = "T:/webui/extensions/{}/scripts/x.py"


class SpeedForgeScript(BaseScript):
    NAME = "ComfyUI-SPEED"
    filename = EXT.format("ComfyUI-SPEED")
    N = 11

    # note: declares its own `seed`, on before_process_batch
    def before_process_batch(self, p, enabled, transform, mode, model_preset, scales, delta, manual_sigmas, spectrum_A, spectrum_beta, seed, apply_hr, *args, **kwargs):
        ...


class GreatConditioningModifier(BaseScript):
    NAME = "NDDG Conditioning Modifier"
    filename = EXT.format("NDDG_Great_Nodes")
    N = 7

    def before_process_batch(self, p, enable, method, target, strength, seed, apply_to_hr, debug, **kwargs):
        ...


class GreatMultiplySigmas(BaseScript):
    NAME = "NDDG Multiply Sigmas"
    filename = EXT.format("NDDG_Great_Nodes")
    N = 13

    def process(self, p, enable, factor_global, start_factor, end_factor, zone_start, zone_end, skip_first, curve_type, curve_strength, guard, apply_to_hr, show_preview, debug, *args):
        ...


class NeoVAEUtils(BaseScript):
    NAME = "Neo VAE Utils"
    filename = EXT.format("Neo-VAE-Utils")
    N = 6


class NeoRAUNet(BaseScript):
    NAME = "Neo RAUNet"
    filename = EXT.format("neo_jankhidiffusion")
    N = 27

    def process(self, p, enable, *args):
        ...


BUILTINS = [(ScriptSampler(), 3), (ScriptSeed(), 6)]
EXTENSIONS = [(cls(), cls.N) for cls in (SpeedForgeScript, GreatConditioningModifier, GreatMultiplySigmas, NeoVAEUtils, NeoRAUNet)]


class Runner:
    def __init__(self, entries):
        self.alwayson_scripts = []
        cursor = 1  # index 0 is the script-selector dropdown
        for script, count in entries:
            script.args_from = cursor
            script.args_to = cursor + count
            cursor += count
            self.alwayson_scripts.append(script)
        self.inputs = [None] * cursor


runner = Runner(BUILTINS + EXTENSIONS)

modules = _mod("modules")
_mod("modules.sd_samplers", samplers=[], samplers_for_img2img=[], all_samplers=[])
_mod("modules.scripts", scripts_txt2img=runner, scripts_img2img=runner, Script=object)
_mod("modules.shared", opts=types.SimpleNamespace(CLIP_stop_at_last_layers=2))
_mod("modules.sd_vae", vae_dict={})
_mod("modules.images", read_info_from_image=lambda img: (None, None))
_mod("modules.txt2img", txt2img_create_processing=txt2img_create_processing, txt2img=None)
_mod("modules.img2img", img2img=img2img)
_mod("modules.infotext_utils", create_override_settings_dict=lambda x: {})
_mod("modules.sd_models", CheckpointInfo=object, get_closet_checkpoint_match=lambda x: None)
_mod("modules.api")
_mod("modules.api.models", StableDiffusionTxt2ImgProcessingAPI=object, StableDiffusionImg2ImgProcessingAPI=object)
for sub in ("sd_samplers", "scripts", "shared", "sd_vae", "images", "txt2img", "img2img", "infotext_utils", "sd_models", "api"):
    setattr(modules, sub, sys.modules[f"modules.{sub}"])

from agent_scheduler import task_helpers as th  # noqa: E402

failures = 0


def check(label, cond, extra=""):
    global failures
    if not cond:
        failures += 1
    print(f"{'PASS' if cond else 'FAIL'} {label}{(' -- ' + extra) if extra else ''}")


# --- a configured, non-default value for every extension argument -----------
EXT_VALUES = {
    "ComfyUI-SPEED": [True, "spectrum", "advanced", "SDXL", "1.0, 0.8, 0.6", 0.35,
                      "12.0, 7.5, 3.2", 1.4, 0.85, 424242, True],
    "NDDG Conditioning Modifier": [True, "slerp", "both", 0.73, 991, True, False],
    "NDDG Multiply Sigmas": [True, 1.07, 0.95, 1.12, 0.1, 0.85, 2, "cosine", 0.6, True, True, False, False],
    "Neo VAE Utils": [True, "Wan2.1_VAE_upscale2x.safetensors", "Upscale", "lanczos", 0.55, True],
    "Neo RAUNet": [True, "advanced", "SDXL", "high", "bicubic", "bislerp", "3", "8,9", "percent",
                   0.02, 0.72, "bicubic", "bislerp", "4", "5,6", 0.05, 0.68, 4, "bicubic",
                   "bislerp", 0.4, 0.9, True, "ca_start: 0.1\nca_end: 0.6", True, 1.2, False],
}

script_args = [0] * len(runner.inputs)
script_args[1:4] = [34, "DPM++ 2M SDE", "Karras"]                    # Sampler
script_args[4:10] = [8675309, True, 111, 0.15, 0, 0]                 # Seed
for script, _count in EXTENSIONS:
    script_args[script.args_from:script.args_to] = EXT_VALUES[script.NAME]

print(f"script arg list: {len(script_args)} values across {len(runner.alwayson_scripts)} always-on scripts\n")

# --- 1. built-in params are not shadowed by extension `seed`/`mode` args ----
found = th.extract_ui_params(script_args, False)
check("steps comes from the Sampler script", found.get("steps") == 34, repr(found.get("steps")))
check("sampler_name", found.get("sampler_name") == "DPM++ 2M SDE")
check("scheduler", found.get("scheduler") == "Karras")
check(
    "seed comes from the Seed script, not ComfyUI-SPEED's seed",
    found.get("seed") == 8675309,
    f"got {found.get('seed')!r}; ComfyUI-SPEED's is 424242",
)

# --- 2. full enqueue -> store -> run round trip ------------------------------
gradio_args = ["task(x)", "a cat", "blurry", ["style"], 2, 1, 6.0, 3.0, 1024, 896,
               False, 0.6, 2.0, "Latent", 0, 0, 0, "Use same checkpoint",
               ["Use same choices"], "Use same sampler", "Use same scheduler",
               "", "", 6.0, 3.0, []] + script_args

named, split_script_args = th.map_ui_task_args_list_to_named_args(list(gradio_args), False)
check("script args split off intact", split_script_args == script_args, f"{len(split_script_args)} values")

blob = th.serialize_script_args(list(split_script_args))
restored = th.deserialize_script_args(blob)
rebuilt = th.map_named_args_to_ui_task_args_list(named, restored, False)
run_script_args = rebuilt[len(th.get_ui_arg_names(False)):]

for script, _count in EXTENSIONS:
    expected = EXT_VALUES[script.NAME]
    actual = run_script_args[script.args_from:script.args_to]
    check(f"{script.NAME} ({len(expected)} args) survives the round trip", actual == expected, repr(actual))

check("nothing shifted: total length preserved", len(run_script_args) == len(script_args))

# --- 3. layout guard --------------------------------------------------------
layout = th.get_script_layout(False)
check("layout snapshot counts every argument", layout["count"] == len(runner.inputs), repr(layout["count"]))

fatal, msg = th.describe_script_layout_change(layout, False)
check("unchanged layout raises nothing", not fatal and msg is None, repr(msg))

# simulate the user disabling neo_jankhidiffusion and reloading the UI
sys.modules["modules.scripts"].scripts_txt2img = Runner(BUILTINS + EXTENSIONS[:-1])
sys.modules["modules.scripts"].scripts_img2img = sys.modules["modules.scripts"].scripts_txt2img
fatal, msg = th.describe_script_layout_change(layout, False)
check("removing an extension is detected as fatal", fatal, repr(msg))
print(f"     message: {msg}")

sys.exit(1 if failures else 0)
