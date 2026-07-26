"""Exercise forge_compat's result parsing with the real return shapes."""

import json
import sys
import types

EXT = r"t:\claude\github\agent-scheduler\aoleg\sd-webui-agent-scheduler-neo"
sys.path.insert(0, EXT)

# --- minimal stubs so forge_compat imports without a running webui ----------
modules = types.ModuleType("modules")
shared = types.ModuleType("modules.shared")


class _State:
    oom = False


shared.state = _State()
shared.opts = types.SimpleNamespace(forge_additional_modules=[])
shared.config_filename = "config.json"
modules.shared = shared
sys.modules["modules"] = modules
sys.modules["modules.shared"] = shared

main_thread = types.ModuleType("modules_forge.main_thread")
main_thread.last_exception = None
modules_forge = types.ModuleType("modules_forge")
modules_forge.main_thread = main_thread
sys.modules["modules_forge"] = modules_forge
sys.modules["modules_forge.main_thread"] = main_thread

from agent_scheduler import forge_compat  # noqa: E402

GENINFO = json.dumps(
    {
        "prompt": "a cat",
        "all_prompts": ["a cat"],
        "all_seeds": [1234],
        "infotexts": ["a cat\nSteps: 20, Sampler: Euler"],
        "index_of_first_image": 0,
    }
)

PERF = "<div class='performance'><p class='time'>Time taken: 4.2 sec.</p></div>"

CASES = {
    # Forge Neo: (gallery, video, geninfo, info_html, comments_html)
    "forge_neo_ok": (
        ({"__type__": "update", "value": ["img"]}, {"__type__": "update", "value": None}, GENINFO, "<p>info</p>", "" + PERF),
        GENINFO,
        False,
    ),
    # A1111: (gallery, geninfo, info_html, comments_html)
    "a1111_ok": (
        (["img"], GENINFO, "<p>info</p>", "" + PERF),
        GENINFO,
        False,
    ),
    # wrap_gradio_call_no_job error path: extra_outputs + error html
    "forge_error": (
        (None, None, "", "", "<div class='error'>RuntimeError: boom</div>" + PERF),
        None,
        False,
    ),
    "forge_oom": (
        (None, None, "", "", "<div class='error'>CUDA out of memory. Tried to allocate 2 GiB</div>" + PERF),
        None,
        True,
    ),
}

failures = 0
for name, (result, expected_geninfo, expected_oom) in CASES.items():
    geninfo, log_html = forge_compat.parse_generation_result(result)
    oom = forge_compat.result_is_oom(result, log_html)
    ok = geninfo == expected_geninfo and oom == expected_oom
    failures += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'} {name}: geninfo={'<found>' if geninfo else None} oom={oom}")
    if not ok:
        print(f"     expected geninfo={'<found>' if expected_geninfo else None} oom={expected_oom}")

# main_thread.last_exception == "OOM" must also be detected
main_thread.last_exception = "OOM"
geninfo, log_html = forge_compat.parse_generation_result(CASES["forge_error"][0])
oom = forge_compat.result_is_oom(CASES["forge_error"][0], log_html)
print(f"{'PASS' if oom else 'FAIL'} last_exception=OOM detected: {oom}")
failures += 0 if oom else 1
main_thread.last_exception = None

# The upstream indices, for contrast: what result[1] actually was on Forge Neo
upstream_res = CASES["forge_neo_ok"][0][1]
print(f"\nupstream `res = result[1]` on Forge Neo yields: {upstream_res!r}")
print("   -> stored as the task's generation info (a video gr.update, not the geninfo)")

sys.exit(1 if failures else 0)
