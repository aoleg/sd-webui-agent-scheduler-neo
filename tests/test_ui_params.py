"""
Check that steps / sampler_name / scheduler / seed are recovered from the
always-on script arguments.

On Forge Neo these are not parameters of `txt2img_create_processing` at all --
they live in modules/processing_scripts/{sampler,seed}.py, i.e. inside the
opaque script-argument list. The signatures and `args_from`/`args_to` layout
below mirror `ScriptRunner.setup_ui`, where `self.inputs[0]` is the script
selector dropdown.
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


# --- verbatim built-in script signatures (Forge Neo) -------------------------
class ScriptSampler:
    alwayson = True
    args_from, args_to = 1, 4

    def title(self):
        return "Sampler"

    def setup(self, p, steps, sampler_name, scheduler):
        ...


class ScriptSeed:
    alwayson = True
    args_from, args_to = 4, 10

    def title(self):
        return "Seed"

    def setup(self, p, seed, seed_checkbox, subseed, subseed_strength, seed_resize_from_w, seed_resize_from_h):
        ...


class ThirdPartyScript:
    """A script that only names its args on `process`, and one we know nothing about."""

    alwayson = True
    args_from, args_to = 10, 12

    def title(self):
        return "Something Else"

    def process(self, p, enabled, strength):
        ...


class Runner:
    def __init__(self):
        self.alwayson_scripts = [ScriptSampler(), ScriptSeed(), ThirdPartyScript()]


runner = Runner()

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


# index 0 is the script-selector dropdown; then sampler(1-3), seed(4-9), other(10-11)
script_args = [
    0,              # 0  script selector
    28,             # 1  steps
    "DPM++ 2M",     # 2  sampler_name
    "Karras",       # 3  scheduler
    12345,          # 4  seed
    False,          # 5  seed_checkbox
    -1,             # 6  subseed
    0.0,            # 7  subseed_strength
    0,              # 8  seed_resize_from_w
    0,              # 9  seed_resize_from_h
    True,           # 10 enabled
    0.8,            # 11 strength
]

found = th.extract_ui_params(script_args, False)
print("extracted:", found)
check("steps", found.get("steps") == 28)
check("sampler_name", found.get("sampler_name") == "DPM++ 2M")
check("scheduler", found.get("scheduler") == "Karras")
check("seed", found.get("seed") == 12345)
check("subseed", found.get("subseed") == -1)
check("no unrelated keys leak in", set(found) <= set(th.UI_PARAM_KEYS), repr(set(found)))

# --- editing writes back into the right slot --------------------------------
edited = list(script_args)
check("apply steps", th.apply_ui_param(edited, False, "steps", 40))
check("apply sampler", th.apply_ui_param(edited, False, "sampler_name", "Euler a"))
check("steps landed at index 1", edited[1] == 40, repr(edited[:4]))
check("sampler landed at index 2", edited[2] == "Euler a", repr(edited[:4]))
check("nothing else moved", edited[3:] == script_args[3:])
check("unknown key is refused", not th.apply_ui_param(edited, False, "not_a_param", 1))

# --- raw round trip must preserve ControlNet markers ------------------------
cnet_args = [0, 28, "DPM++ 2M", "Karras", {"is_cnet": True, "module": "canny", "weight": 1.0}]
blob = th.dump_raw_script_args(cnet_args)
restored = th.load_raw_script_args(blob)
check("raw round trip is lossless", restored == cnet_args, repr(restored))
lossy = th.deserialize_script_args(th.dump_raw_script_args(cnet_args))
check(
    "deserialize_script_args would have dropped is_cnet",
    "is_cnet" not in lossy[4],
    "which is why editing uses the raw helpers",
)

sys.exit(1 if failures else 0)
