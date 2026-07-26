/*
 * Agent Scheduler Neo -- enqueue helpers.
 *
 * These live outside the bundled `agent-scheduler.iife.js` so the Forge-Neo
 * specific behaviour stays readable and reviewable.  They are only ever called
 * from click handlers, so load order relative to the bundle does not matter.
 *
 * Background: the Enqueue button's Gradio dependency declares no outputs.  When
 * Gradio 4 invokes a `js` handler it passes `inputs.concat(outputs)` -- with no
 * outputs that is just the inputs.  Forge's own `create_submit_args()` assumes
 * the opposite and strips the last 3, 4 or 5 values whenever it finds an array
 * at index -5/-4/-3.  Since the tail of the input list is script arguments, and
 * plenty of extensions expose list-valued controls, that quietly truncated the
 * payload -- which extension set you had installed decided whether enqueueing
 * worked at all.  Nothing here trims anything.
 */

/* Per-tab options for the *next* Enqueue click (task name, all-checkpoints). */
const agent_scheduler_pending_options = { txt2img: null, img2img: null };

function agent_scheduler_set_options(is_img2img, options) {
    agent_scheduler_pending_options[is_img2img ? "img2img" : "txt2img"] = options;
}

/*
 * Consume the options queued for this tab and hand them to the backend as a
 * JSON string in a dedicated argument slot.  Upstream smuggled the task name
 * (and the "all checkpoints" marker) through the task-id argument, then tried
 * to recover the argument layout by pattern-matching that string -- a task name
 * shorter than 9 characters without a dash shifted every argument by one.
 */
function agent_scheduler_take_options(is_img2img) {
    const key = is_img2img ? "img2img" : "txt2img";
    const options = agent_scheduler_pending_options[key] || {};
    agent_scheduler_pending_options[key] = null;
    return JSON.stringify(options);
}
