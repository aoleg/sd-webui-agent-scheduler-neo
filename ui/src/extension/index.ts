import {
  CellClassParams,
  CellClickedEvent,
  createGrid,
  GridApi,
  GridOptions,
  ICellRendererParams,
  ITooltipParams,
  RowHighlightPosition,
  RowNode,
  ValueFormatterParams,
  ValueGetterParams,
} from 'ag-grid-community';
import { Notyf } from 'notyf';

import bookmark from '../assets/icons/bookmark.svg?raw';
import bookmarked from '../assets/icons/bookmark-filled.svg?raw';
import cancelIcon from '../assets/icons/cancel.svg?raw';
import copyIcon from '../assets/icons/copy.svg?raw';
import deleteIcon from '../assets/icons/delete.svg?raw';
import playIcon from '../assets/icons/play.svg?raw';
import rotateIcon from '../assets/icons/rotate.svg?raw';
import saveIcon from '../assets/icons/save.svg?raw';
import searchIcon from '../assets/icons/search.svg?raw';
import { getHighlightPosition, getPixelOnRow, getRowNodeAtPixel } from '../utils/ag-grid';
import { debounce } from '../utils/debounce';
import { extractArgs } from '../utils/extract-args';

import { createHistoryTasksStore } from './stores/history.store';
import { createPendingTasksStore } from './stores/pending.store';
import { createSharedStore } from './stores/shared.store';
import { ProgressResponse, ResponseStatus, Task, TaskStatus } from './types';

import 'ag-grid-community/styles/ag-grid.css';
import 'ag-grid-community/styles/ag-theme-alpine.css';
import 'notyf/notyf.min.css';
import './index.scss';

let notyf: Notyf | undefined;

/** Options for the *next* Enqueue click; see javascript/agent-scheduler-neo.js. */
type EnqueueOptions = { name?: string; allCheckpoints?: boolean };

/** GET /agent-scheduler/v1/queue/status */
type QueueStatus = {
  current_task_id: string | null;
  total_pending_tasks: number;
  paused: boolean;
  running: boolean;
};

declare global {
  let opts: object;
  function gradioApp(): HTMLElement;
  function randomId(): string;
  function origRandomId(): string;
  function get_tab_index(name: string): number;
  function create_submit_args(args: any[]): any[];
  function requestProgress(
    id: string,
    progressContainer: HTMLElement,
    imagesContainer: HTMLElement,
    onDone?: () => void,
    onProgress?: (res: ProgressResponse) => void
  ): void;
  function onUiLoaded(callback: () => void): void;
  // reForge only: called for each element matching selector as it mounts
  function onElementMounted(selector: string, callback: (element: HTMLElement) => void): void;
  function onOptionsAvailable(callback: () => void): void;
  function notify(response: ResponseStatus): void;
  function submit(...args: any[]): any[];
  function submit_txt2img(...args: any[]): any[];
  function submit_img2img(...args: any[]): any[];
  function submit_enqueue(...args: any[]): any[];
  function submit_enqueue_img2img(...args: any[]): any[];
  // javascript/agent-scheduler-neo.js -- hand-written, outside this bundle
  function agent_scheduler_set_options(is_img2img: boolean, options: EnqueueOptions): void;
  function agent_scheduler_take_options(is_img2img: boolean): string;
  function agent_scheduler_status_filter_changed(value: string): void;
  function appendContextMenuOption(selector: string, label: string, callback: () => void): void;
  function modalSaveImage(event: Event): void;
}

const sharedStore = createSharedStore({
  uiAsTab: true,
  selectedTab: 'pending',
});

const pendingStore = createPendingTasksStore({
  current_task_id: null,
  total_pending_tasks: 0,
  pending_tasks: [],
  paused: false,
});

const historyStore = createHistoryTasksStore({
  total: 0,
  tasks: [],
});

// load samplers and checkpoints
const samplers: string[] = [];
const checkpoints: string[] = ['System'];

const sharedGridOptions: GridOptions<Task> = {
  // default col def properties get applied to all columns
  defaultColDef: {
    sortable: false,
    filter: true,
    resizable: true,
    suppressMenu: true,
  },
  // each entry here represents one column
  columnDefs: [
    {
      field: 'name',
      headerName: 'Task Id',
      cellDataType: 'text',
      minWidth: 240,
      maxWidth: 240,
      pinned: 'left',
      rowDrag: true,
      valueGetter: ({ data }: ValueGetterParams<Task, string>) => data?.name ?? data?.id,
      cellClass: ({ data }: CellClassParams<Task, string>) => {
        if (data == null) return;

        return ['cursor-pointer', `task-${data.status}`];
      },
    },
    {
      field: 'type',
      headerName: 'Type',
      minWidth: 80,
      maxWidth: 80,
      editable: false,
    },
    {
      field: 'editing',
      editable: false,
      hide: true,
    },
    {
      headerName: 'Params',
      children: [
        {
          field: 'params.prompt',
          headerName: 'Prompt',
          cellDataType: 'text',
          minWidth: 200,
          maxWidth: 400,
          autoHeight: true,
          wrapText: true,
          cellClass: 'wrap-cell',
          cellRenderer: promptCellRenderer,
        },
        {
          field: 'params.negative_prompt',
          headerName: 'Negative Prompt',
          cellDataType: 'text',
          minWidth: 200,
          maxWidth: 400,
          autoHeight: true,
          wrapText: true,
          cellClass: 'wrap-cell',
          cellRenderer: promptCellRenderer,
        },
        {
          field: 'params.checkpoint',
          headerName: 'Checkpoint',
          cellDataType: 'text',
          minWidth: 150,
          maxWidth: 300,
          valueFormatter: ({ value }: ValueFormatterParams<Task, string | undefined>) =>
            value ?? 'System',
          cellEditor: 'agSelectCellEditor',
          cellEditorParams: () => ({ values: checkpoints }),
        },
        {
          field: 'params.sampler_name',
          headerName: 'Sampler',
          cellDataType: 'text',
          width: 150,
          minWidth: 150,
          cellEditor: 'agSelectCellEditor',
          cellEditorParams: () => ({ values: samplers }),
        },
        {
          field: 'params.steps',
          headerName: 'Steps',
          cellDataType: 'number',
          minWidth: 80,
          maxWidth: 80,
          filter: 'agNumberColumnFilter',
          cellEditor: 'agNumberCellEditor',
          cellEditorParams: {
            min: 1,
            max: 150,
            precision: 0,
            step: 1,
          },
        },
        {
          field: 'params.cfg_scale',
          headerName: 'CFG Scale',
          cellDataType: 'number',
          width: 100,
          minWidth: 100,
          filter: 'agNumberColumnFilter',
          cellEditor: 'agNumberCellEditor',
          cellEditorParams: {
            min: 1,
            max: 30,
            precision: 1,
            step: 0.5,
          },
        },
        {
          field: 'params.size',
          headerName: 'Size',
          minWidth: 110,
          maxWidth: 110,
          editable: false,
          valueGetter: ({ data }: ValueGetterParams<Task, string | undefined>) => {
            const params = data?.params;
            return params != null ? `${params.width} × ${params.height}` : undefined;
          },
        },
        {
          field: 'params.batch',
          headerName: 'Batching',
          minWidth: 100,
          maxWidth: 100,
          editable: false,
          valueGetter: ({ data }: ValueGetterParams<Task, string>) => {
            const params = data?.params;
            return params != null ? `${params.batch_size} × ${params.n_iter}` : '1 × 1';
          },
        },
      ],
    },
    {
      field: 'created_at',
      headerName: 'Queued At',
      minWidth: 180,
      editable: false,
      valueFormatter: ({ value }: ValueFormatterParams<Task, number>) =>
        value != null ? new Date(value).toLocaleString(document.documentElement.lang) : '',
    },
    {
      field: 'updated_at',
      headerName: 'Updated At',
      minWidth: 180,
      editable: false,
      valueFormatter: ({ value }: ValueFormatterParams<Task, number>) =>
        value != null ? new Date(value).toLocaleString(document.documentElement.lang) : '',
    },
  ],

  getRowId: ({ data }) => data.id,
  rowSelection: 'single', // allow rows to be selected
  animateRows: true, // have rows animate to new positions when sorted
  pagination: true,
  paginationAutoPageSize: true,
  suppressCopyRowsToClipboard: true,
  enableBrowserTooltips: true,
};

function initSearchInput(selector: string) {
  const searchContainer = gradioApp().querySelector<HTMLDivElement>(selector);
  if (searchContainer == null) {
    throw new Error(`Search container '${selector}' not found.`);
  }
  const searchInput = searchContainer.getElementsByTagName('input')[0];
  if (searchInput == null) {
    throw new Error('Search input not found.');
  }
  searchInput.classList.add('ts-search-input');

  const searchIconContainer = document.createElement('div');
  searchIconContainer.className = 'ts-search-icon';
  searchIconContainer.innerHTML = searchIcon;
  searchInput.parentElement!.appendChild(searchIconContainer);

  return searchInput;
}

// function initImport(selector: string) {
//   const importContainer = gradioApp().querySelector<HTMLDivElement>(selector);
//   if (importContainer == null) {
//     throw new Error(`Import container '${selector}' not found.`);
//   }
//   const importInput = importContainer.getElementsByTagName('input')[0];
//   if (importInput == null) {
//     throw new Error('Import input not found.');
//   }
//   return importInput;
// }

async function getNotyf() {
  if (notyf == null) {
    const Notyf = await import('notyf');
    notyf = new Notyf.Notyf({
      position: { x: 'center', y: 'bottom' },
      duration: 3000,
      types: [{ type: 'warning', background: '#d97706', icon: false }],
    });
  }
  return notyf;
}

async function notify(response: ResponseStatus) {
  const toast = await getNotyf();
  if (response.success) {
    toast.success(response.message);
  } else {
    toast.error(response.message);
  }
}

async function notifyWarning(message: string) {
  (await getNotyf()).open({ type: 'warning', message });
}

window.notify = notify;
window.origRandomId = window.randomId;

/**
 * `navigator.clipboard` exists only in a secure context, and a WebUI opened
 * from another machine on the LAN (http://192.168...) is not one. The hidden
 * textarea is the way that still works there.
 */
function copyWithTextarea(text: string): boolean {
  const area = document.createElement('textarea');
  area.value = text;
  area.setAttribute('readonly', '');
  area.style.position = 'fixed';
  area.style.top = '0';
  area.style.left = '-9999px';
  document.body.appendChild(area);
  area.select();
  let copied = false;
  try {
    copied = document.execCommand('copy'); // eslint-disable-line deprecation/deprecation
  } catch {
    copied = false;
  }
  area.remove();
  return copied;
}

function copyToClipboard(text: string): Promise<boolean> {
  if (window.isSecureContext && navigator.clipboard != null) {
    return navigator.clipboard.writeText(text).then(
      () => true,
      () => copyWithTextarea(text)
    );
  }
  return Promise.resolve(copyWithTextarea(text));
}

/** Prompt text plus a copy button that shows while the pointer is on the row. */
function promptCellRenderer({ value }: ICellRendererParams<Task, string | undefined>) {
  const node = document.createElement('div');
  node.className = 'ts-prompt-cell';

  const text = document.createElement('span');
  text.textContent = value ?? '';
  node.appendChild(text);

  if (value != null && value !== '') {
    const button = document.createElement('button');
    button.type = 'button';
    button.title = 'Copy';
    button.className = 'ts-btn-copy';
    button.innerHTML = copyIcon;
    // A click on the button is not a click on the row: no selection change,
    // and a double click must not put the queue row into edit mode.
    ['mousedown', 'dblclick'].forEach(type =>
      button.addEventListener(type, e => e.stopPropagation())
    );
    button.addEventListener('click', e => {
      e.preventDefault();
      e.stopPropagation();
      copyToClipboard(value).then(copied =>
        notify({
          success: copied,
          message: copied ? 'Copied to the clipboard.' : 'The browser refused to copy.',
        })
      );
    });
    node.appendChild(button);
  }

  return node;
}

/* ------------------------------------------------------------------------- */
/* Queue state under the Enqueue button                                       */
/* ------------------------------------------------------------------------- */

const QUEUE_POLL_ACTIVE_MS = 5 * 1000;
const QUEUE_POLL_IDLE_MS = 30 * 1000;

let queueStatus: QueueStatus | null = null;
let queuePollTimer: ReturnType<typeof setTimeout> | null = null;

/** The Enqueue wrappers (one per tab) that carry the status line, the buttons or both. */
function queueControlRows() {
  return Array.from(gradioApp().querySelectorAll<HTMLElement>('.agent-scheduler-has-controls'));
}

function describeQueue(status: QueueStatus) {
  const count = status.total_pending_tasks;
  if (status.paused) {
    return count > 0 ? `Queue paused, ${count} waiting` : 'Queue paused';
  }
  if (status.running) {
    // the running task is still counted as pending
    return count > 1 ? `Queue running, ${count - 1} waiting` : 'Queue running';
  }
  return count > 0 ? `Queue: ${count} waiting` : 'Queue empty';
}

function renderQueueStatus() {
  const status = queueStatus;
  if (status == null) return;

  queueControlRows().forEach(row => {
    row.classList.toggle('queue-paused', status.paused);
    row.classList.toggle('queue-running', status.running && !status.paused);

    const text = describeQueue(status);

    const label = row.querySelector<HTMLElement>('.agent-scheduler-queue-status');
    if (label != null) {
      label.textContent = text;
      label.title = status.paused
        ? 'Queued tasks wait until the queue is resumed.'
        : 'Queued tasks run one after another.';
    }

    // The status line can be switched off on its own; the buttons then still
    // tell the queue state on hover.
    const pause = row.querySelector<HTMLElement>('.agent-scheduler-pause');
    if (pause != null) {
      pause.title = `${text}. Pause the task queue; the running task finishes.`;
    }
    const resume = row.querySelector<HTMLElement>('.agent-scheduler-resume');
    if (resume != null) {
      resume.title = `${text}. Resume the task queue.`;
    }
  });
}

async function refreshQueueStatus() {
  try {
    const response = await fetch('/agent-scheduler/v1/queue/status');
    if (response.ok) {
      queueStatus = (await response.json()) as QueueStatus;
      renderQueueStatus();
    }
  } catch {
    // WebUI is restarting or gone; the last known state stays on screen
  }
  return queueStatus;
}

function scheduleQueuePoll() {
  if (queuePollTimer != null) {
    clearTimeout(queuePollTimer);
    queuePollTimer = null;
  }
  // Nothing to keep current with neither status line nor buttons, or when
  // nobody looks at the page.
  if (document.hidden || queueControlRows().length === 0) return;

  const active =
    queueStatus != null &&
    (queueStatus.running || (queueStatus.total_pending_tasks > 0 && !queueStatus.paused));
  queuePollTimer = setTimeout(
    () => refreshQueueStatus().then(scheduleQueuePoll),
    active ? QUEUE_POLL_ACTIVE_MS : QUEUE_POLL_IDLE_MS
  );
}

function refreshQueueStatusSoon(delays: number[] = [0]) {
  delays.forEach(delay => setTimeout(() => refreshQueueStatus().then(scheduleQueuePoll), delay));
}

function initQueueControls() {
  const postAndNotify = (button: HTMLButtonElement, action: () => Promise<ResponseStatus>) => {
    if (button.disabled) return;
    button.disabled = true;
    action()
      .then(notify, () => notify({ success: false, message: 'WebUI did not answer.' }))
      .then(() => {
        button.disabled = false;
        refreshQueueStatusSoon();
      });
  };

  // One listener for every row, so that a row which mounts later (img2img on
  // reForge) works too.
  gradioApp().addEventListener('click', e => {
    const target = e.target as Element | null;
    const row = target?.closest?.('.agent-scheduler-has-controls');
    if (row == null) return;

    const pause = target!.closest<HTMLButtonElement>('.agent-scheduler-pause');
    if (pause != null) {
      postAndNotify(pause, pendingStore.pauseQueue);
      return;
    }
    const resume = target!.closest<HTMLButtonElement>('.agent-scheduler-resume');
    if (resume != null) {
      postAndNotify(resume, pendingStore.resumeQueue);
      return;
    }
    const unload = target!.closest<HTMLButtonElement>('.agent-scheduler-unload');
    if (unload != null) {
      postAndNotify(unload, () =>
        fetch('/agent-scheduler/v1/unload-models', { method: 'POST' }).then(r => r.json())
      );
    }
  });

  // The WebUI's tooltip code can put a button's own title back after a row
  // mounts (reForge), so the queue state goes into the title on hover too.
  gradioApp().addEventListener('mouseover', e => {
    const target = e.target as Element | null;
    if (target?.closest?.('.agent-scheduler-pause, .agent-scheduler-resume') != null) {
      renderQueueStatus();
    }
  });

  // Show the last known state in a row as soon as its parts mount (img2img on
  // reForge; Gradio 6 mounts the row before its children). Each part can be
  // switched off in the settings, so each is waited for on its own.
  ['txt2img', 'img2img'].forEach(tab => {
    ['_enqueue_status .agent-scheduler-queue-status', '_enqueue_pause', '_enqueue_resume', '_enqueue_unload'].forEach(
      suffix =>
        whenMounted(`#${tab}${suffix}`, () => {
          renderQueueStatus();
          scheduleQueuePoll();
        })
    );
  });

  // The Task Queue tab pauses, resumes and reloads through this store.
  pendingStore.subscribe((curr, prev) => {
    if (
      curr.paused !== prev.paused ||
      curr.total_pending_tasks !== prev.total_pending_tasks ||
      curr.current_task_id !== prev.current_task_id
    ) {
      refreshQueueStatusSoon();
    }
  });

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      scheduleQueuePoll(); // stops the timer
    } else {
      refreshQueueStatusSoon();
    }
  });

  refreshQueueStatusSoon();
}

function showTaskProgress(task_id: string, type: string | undefined, callback: () => void) {
  // delay progress request until the options loaded
  if (Object.keys(opts).length === 0) {
    setTimeout(() => showTaskProgress(task_id, type, callback), 500);
    return;
  }

  const args = extractArgs(requestProgress);

  const gallery = gradioApp().querySelector<HTMLDivElement>(
    '#agent_scheduler_current_task_images'
  )!;

  // A1111 version
  if (args.includes('progressbarContainer')) {
    requestProgress(task_id, gallery, gallery, callback);
  } else {
    // Vlad version
    const progressDiv = document.createElement('div');
    progressDiv.className = 'progressDiv';
    gallery.parentElement!.insertBefore(progressDiv, gallery);
    requestProgress(
      task_id,
      gallery,
      gallery,
      () => {
        progressDiv.remove();
        callback();
      },
      res => {
        const perc = `${Math.round(res.progress * 100.0)}%`;
        const eta = res.paused ? 'Paused' : `ETA: ${Math.round(res.eta)}s`;
        progressDiv.innerText = `${perc} ${eta}`;
        progressDiv.style.background = `linear-gradient(to right, var(--primary-500) 0%, var(--primary-800) ${perc}, var(--neutral-700) ${perc})`;
      }
    );
  }

  // NOTE: upstream also monkey-patched randomId and called submit() /
  // submit_img2img() here, purely to mirror live previews into the main tab's
  // gallery. That starts a *second* /internal/progress poll loop for every
  // task, and each poll decodes the current latent through the VAE on whatever
  // HTTP worker thread served it. Over an unattended queue that doubles the
  // concurrent GPU work for no benefit; the poller above already drives the
  // Agent Scheduler gallery.
}

// Forge Neo (Gradio 4) mounts every tab at load. reForge (Gradio 6) mounts a
// tab panel, and a closed accordion's content, the first time it is opened, so
// anything outside txt2img may not exist yet when onUiLoaded runs.
function whenMounted(selector: string, callback: (element: HTMLElement) => void) {
  const element = gradioApp().querySelector<HTMLElement>(selector);
  if (element != null) {
    callback(element);
    return;
  }

  let done = false;
  const once = (el: HTMLElement) => {
    if (done) return;
    done = true;
    callback(el);
  };

  if (typeof onElementMounted === 'function') {
    onElementMounted(selector, once);
  } else {
    const retry = () => {
      const el = gradioApp().querySelector<HTMLElement>(selector);
      if (el != null) once(el);
      else setTimeout(retry, 500);
    };
    setTimeout(retry, 500);
  }
}

// Gradio 6 mounts the children of a tab one by one, so a component can be there
// before its siblings: wait for every element the caller is going to use.
function whenAllMounted(selectors: string[], callback: () => void) {
  const [first, ...rest] = selectors;
  if (first == null) {
    callback();
    return;
  }
  whenMounted(first, () => whenAllMounted(rest, callback));
}

const PENDING_TAB_ELEMENTS = [
  '#agent_scheduler_pending_tasks_grid',
  '#agent_scheduler_action_reload',
  '#agent_scheduler_action_pause',
  '#agent_scheduler_action_resume',
  '#agent_scheduler_action_clear_queue',
  '#agent_scheduler_action_import',
  '#agent_scheduler_import_file',
  '#agent_scheduler_action_export',
  '#agent_scheduler_action_search input',
];

const HISTORY_TAB_ELEMENTS = [
  '#agent_scheduler_history_tasks_grid',
  '#agent_scheduler_action_refresh_history',
  '#agent_scheduler_action_clear_history',
  '#agent_scheduler_action_requeue',
  '#agent_scheduler_history_selected_task textarea',
  '#agent_scheduler_action_search_history input',
];

// reForge sets a component's tooltip once, from gradio_config, so a button
// that Gradio unmounts and mounts again (a row the server hides and shows, as
// the History result actions) comes back without one: fill it in on hover.
function initTooltipRefill() {
  type ConfigComponent = { props?: { elem_id?: string; webui_tooltip?: string } };
  const components: ConfigComponent[] =
    (window as unknown as { gradio_config?: { components?: ConfigComponent[] } }).gradio_config
      ?.components ?? [];
  const tooltips = new Map<string, string>();
  components.forEach(({ props }) => {
    if (props?.elem_id?.startsWith('agent_scheduler') && props.webui_tooltip) {
      tooltips.set(props.elem_id, props.webui_tooltip);
    }
  });
  if (tooltips.size === 0) return;

  gradioApp().addEventListener('mouseover', e => {
    const element = (e.target as Element | null)?.closest?.<HTMLElement>('[id^="agent_scheduler"]');
    const tooltip = element != null ? tooltips.get(element.id) : undefined;
    if (element != null && tooltip != null && !element.title) element.title = tooltip;
  });
}

// Shown and not display:none; false for a tab that is not mounted yet.
function isShown(selector: string) {
  const element = gradioApp().querySelector<HTMLElement>(selector);
  return element != null && element.style.display !== 'none' && element.getClientRects().length > 0;
}

function initQueueHandler() {
  const getUiCheckpoint = (is_img2img: boolean) => {
    // The dropdown itself, not the wrapper's first input: its row is hidden by
    // default, and Gradio 6 leaves a hidden row out of the DOM, so reForge has
    // no such input and the next one in the wrapper would be the options box.
    const enqueue_checkpoint = gradioApp().querySelector<HTMLInputElement>(
      `#${is_img2img ? 'img2img_enqueue_checkpoint' : 'txt2img_enqueue_checkpoint'} input`
    );
    if (enqueue_checkpoint != null) {
      const checkpoint = enqueue_checkpoint.value;
      if (checkpoint === 'Runtime Checkpoint' || checkpoint !== 'Current Checkpoint') {
        return checkpoint;
      }
    }

    // "Current Checkpoint": the one selected in the UI, else the server's
    const setting_sd_model = gradioApp().querySelector<HTMLInputElement>(
      '#setting_sd_model_checkpoint input'
    );
    return setting_sd_model?.value || 'Current Checkpoint';
  };

  const enqueueButton = (isImg2Img: boolean) =>
    gradioApp().querySelector<HTMLButtonElement>(isImg2Img ? '#img2img_enqueue' : '#txt2img_enqueue');

  // reForge, like A1111, has no component for the img2img mode: its own
  // submit_img2img() writes the active mode tab into a placeholder. The mode
  // travels with the options, and the server puts it where the placeholder is.
  const withImg2ImgMode = (options: string, isImg2Img: boolean) => {
    if (!isImg2Img || typeof get_tab_index !== 'function') return options;
    try {
      const parsed = JSON.parse(options || '{}');
      parsed.img2imgMode = get_tab_index('mode_img2img');
      return JSON.stringify(parsed);
    } catch {
      return options;
    }
  };

  const makeSubmitEnqueue =
    (isImg2Img: boolean) =>
    (...args: any[]) => {
      const button = enqueueButton(isImg2Img);
      // Deliberately NOT create_submit_args(): that helper strips the last 3-5
      // values on the assumption that Gradio appended the output components'
      // current values. This dependency declares no outputs, so there is
      // nothing to strip -- and because the tail of the list is script
      // arguments (often list-valued), the heuristic silently truncated real
      // generation arguments depending on which extensions happened to be
      // installed. `img2img_selected_tab` is a real Gradio component in Forge
      // Neo, so the img2img mode must not be injected over slot 2 either.
      const res = Array.from(args);
      res[0] = getUiCheckpoint(isImg2Img);
      res[1] = withImg2ImgMode(agent_scheduler_take_options(isImg2Img), isImg2Img);

      if (button != null) {
        // A task queued into a paused queue just sits there. Say so where the
        // user is looking, with the state as last seen...
        button.innerText = queueStatus?.paused === true ? 'Queued (paused)' : 'Queued';
        setTimeout(() => {
          button.innerText = 'Enqueue';
          if (!sharedStore.getState().uiAsTab) {
            if (sharedStore.getState().selectedTab === 'pending') {
              pendingStore.refresh();
            }
          }
        }, 1000);
      }

      // ...and, once the task is registered, with the state as it really is.
      setTimeout(() => {
        refreshQueueStatus().then(status => {
          scheduleQueuePoll();
          if (status?.paused === true) {
            notifyWarning('Task queued, but the queue is paused. Resume it to run the task.');
          }
        });
      }, 700);
      refreshQueueStatusSoon([3000]);

      return res;
    };

  window.submit_enqueue = makeSubmitEnqueue(false);
  window.submit_enqueue_img2img = makeSubmitEnqueue(true);
  const clickEnqueue = (isImg2Img: boolean) => enqueueButton(isImg2Img)?.click();

  initQueueControls();

  // detect queue button placement
  const interrogateCol = gradioApp().querySelector<HTMLDivElement>('.interrogate-col');
  if (interrogateCol != null && interrogateCol.childElementCount > 2) {
    interrogateCol.classList.add('has-queue-button');
  }

  // setup keyboard shortcut: from the options, since the Settings tab may not
  // be mounted (reForge); the setting's own textarea is the fallback
  const setupShortcut = () => {
    const value =
      ((opts as Record<string, unknown>)['queue_keyboard_shortcut'] as string | undefined) ??
      gradioApp().querySelector<HTMLTextAreaElement>('#setting_queue_keyboard_shortcut textarea')
        ?.value;
    if (value == null || value.includes('Disabled')) return;

    const parts = value.split('+');
    const code = parts.pop();

    const handleShortcut = (e: KeyboardEvent) => {
      if (e.code !== code) return;
      if (parts.includes('Shift') && !e.shiftKey) return;
      if (parts.includes('Alt') && !e.altKey) return;
      if (parts.includes('Command') && !e.metaKey) return;
      if ((parts.includes('Control') || parts.includes('Ctrl')) && !e.ctrlKey) return;

      e.preventDefault();
      e.stopPropagation();

      const activeTab = get_tab_index('tabs');
      if (activeTab === 0) {
        clickEnqueue(false);
      } else if (activeTab === 1) {
        clickEnqueue(true);
      }
    };

    window.addEventListener('keydown', handleShortcut);

    whenMounted('#txt2img_prompt textarea', el => el.addEventListener('keydown', handleShortcut));
    whenMounted('#img2img_prompt textarea', el => el.addEventListener('keydown', handleShortcut));
  };
  if (typeof onOptionsAvailable === 'function') {
    onOptionsAvailable(setupShortcut);
  } else {
    setupShortcut();
  }

  // watch for current task id change
  pendingStore.subscribe((curr, prev) => {
    const id = curr.current_task_id;
    if (id !== prev.current_task_id && id != null) {
      const task = curr.pending_tasks.find(t => t.id === id);
      showTaskProgress(id, task?.type, pendingStore.refresh);
    }
  });

  // context menu
  const queueWithTaskName = (img2img = false) => {
    const name = prompt('Enter task name');
    if (name == null) return;
    agent_scheduler_set_options(img2img, { name });
    clickEnqueue(img2img);
  };
  const queueWithEveryCheckpoint = (img2img = false) => {
    agent_scheduler_set_options(img2img, { allCheckpoints: true });
    clickEnqueue(img2img);
  };

  appendContextMenuOption('#txt2img_enqueue', 'Queue with task name', () => queueWithTaskName());
  appendContextMenuOption('#txt2img_enqueue', 'Queue with all checkpoints', () =>
    queueWithEveryCheckpoint()
  );
  appendContextMenuOption('#img2img_enqueue', 'Queue with task name', () =>
    queueWithTaskName(true)
  );
  appendContextMenuOption('#img2img_enqueue', 'Queue with all checkpoints', () =>
    queueWithEveryCheckpoint(true)
  );

  // preview modal save button
  const origModalSaveImage = window.modalSaveImage;
  window.modalSaveImage = (event: Event) => {
    const save = gradioApp().querySelector<HTMLButtonElement>('#agent_scheduler_save');
    if (save != null && isShown('#tab_agent_scheduler')) {
      save.click();
      event.preventDefault();
    } else {
      origModalSaveImage(event);
    }
  };
}

function initTabChangeHandler() {
  sharedStore.subscribe((curr, prev) => {
    if (!curr.uiAsTab || curr.selectedTab !== prev.selectedTab) {
      if (curr.selectedTab === 'pending') {
        pendingStore.refresh();
      } else {
        historyStore.refresh();
      }
    }
  });

  // watch for tab activation
  const observer = new MutationObserver(mutationsList => {
    mutationsList.forEach(styleChange => {
      const tab = styleChange.target as HTMLElement;
      const visible = tab.style.display !== 'none';
      if (!visible) return;

      switch (tab.id) {
        case 'tab_agent_scheduler':
          if (sharedStore.getState().selectedTab === 'pending') {
            pendingStore.refresh();
          } else {
            historyStore.refresh();
          }
          break;
        case 'agent_scheduler_pending_tasks_tab':
          sharedStore.setSelectedTab('pending');
          break;
        case 'agent_scheduler_history_tab':
          sharedStore.setSelectedTab('history');
          break;
      }
    });
  });
  const tab = gradioApp().querySelector('#tab_agent_scheduler');
  if (tab != null) {
    observer.observe(tab, { attributeFilter: ['style'] });
  } else {
    sharedStore.setState({ uiAsTab: false });
  }
  // the sub-tabs mount when first opened on reForge
  whenMounted('#agent_scheduler_pending_tasks_tab', el =>
    observer.observe(el, { attributeFilter: ['style'] })
  );
  whenMounted('#agent_scheduler_history_tab', el => {
    observer.observe(el, { attributeFilter: ['style'] });
    if (isShown('#agent_scheduler_history_tab')) {
      sharedStore.setSelectedTab('history');
    }
  });
}

function initPendingTab() {
  const store = pendingStore;

  // load data for edit
  sharedStore.getSamplers().then(res => samplers.push(...res));
  sharedStore.getCheckpoints().then(res => checkpoints.push(...res));

  // init actions
  const refreshButton = gradioApp().querySelector<HTMLButtonElement>(
    '#agent_scheduler_action_reload'
  )!;
  refreshButton.addEventListener('click', () => store.refresh());

  const pauseButton = gradioApp().querySelector<HTMLButtonElement>(
    '#agent_scheduler_action_pause'
  )!;
  pauseButton.addEventListener('click', () => store.pauseQueue().then(notify));

  const resumeButton = gradioApp().querySelector<HTMLButtonElement>(
    '#agent_scheduler_action_resume'
  )!;
  resumeButton.addEventListener('click', () => store.resumeQueue().then(notify));

  const clearButton = gradioApp().querySelector<HTMLButtonElement>(
    '#agent_scheduler_action_clear_queue'
  )!;
  clearButton.addEventListener('click', () => {
    if (confirm('Are you sure you want to clear the queue?')) {
      store.clearQueue().then(notify);
    }
  });

  const importButton = gradioApp().querySelector<HTMLButtonElement>(
    '#agent_scheduler_action_import'
  )!;
  const importInput = gradioApp().querySelector<HTMLInputElement>('#agent_scheduler_import_file')!;

  importButton.addEventListener('click', () => {
    importInput.click();
  });
  importInput.addEventListener('change', e => {
    if (e.target === null) return;

    const files = importInput.files;
    if (files == null || files.length === 0) return;

    const file = files[0];
    const reader = new FileReader();
    reader.onload = () => {
      const data = reader.result as string;
      store
        .importQueue(data)
        .then(notify)
        .then(() => {
          importInput.value = '';
          store.refresh();
        });
    };
    reader.readAsText(file);
  });

  const exportButton = gradioApp().querySelector<HTMLButtonElement>(
    '#agent_scheduler_action_export'
  )!;
  exportButton.addEventListener('click', () => {
    store.exportQueue().then(data => {
      const dataStr = 'data:text/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(data));
      const dlAnchorElem = document.createElement('a');
      dlAnchorElem.setAttribute('href', dataStr);
      dlAnchorElem.setAttribute('download', `agent-scheduler-${Date.now()}.json`);
      dlAnchorElem.click();
    });
  });

  // watch for queue status change
  const updateUiState = (state: ReturnType<typeof store.getState>) => {
    if (state.paused) {
      pauseButton.classList.add('hide', 'hidden');
      resumeButton.classList.remove('hide', 'hidden');
    } else {
      pauseButton.classList.remove('hide', 'hidden');
      resumeButton.classList.add('hide', 'hidden');
    }
  };
  store.subscribe(updateUiState);
  updateUiState(store.getState());

  let lastHighlightedRow: RowNode<Task> | null;

  let pageMoveTimeout: ReturnType<typeof setTimeout> | null;

  const PAGE_MOVE_TIMEOUT_MS = 1.5 * 1000;
  const PAGE_MOVE_Y_MARGIN = 45 / 2; // half of default (min) rowHeight

  const clearPageMoveTimeout = () => {
    if (pageMoveTimeout != null) {
      clearTimeout(pageMoveTimeout);
      pageMoveTimeout = null;
    }
  };
  const updatePageMoveTimeout = (api: GridApi<Task>, pixel: number) => {
    if (lastHighlightedRow == null) {
      clearPageMoveTimeout();
      return;
    }

    const firstRowIndexOfPage = api.paginationGetPageSize() * api.paginationGetCurrentPage();
    const lastRowIndexOfPage = Math.min(
      api.paginationGetPageSize() * (api.paginationGetCurrentPage() + 1) - 1,
      api.getDisplayedRowCount() - 1
    );

    const rowIndex = lastHighlightedRow.rowIndex!;
    if (rowIndex === firstRowIndexOfPage) {
      if (getPixelOnRow(api, lastHighlightedRow, pixel) > PAGE_MOVE_Y_MARGIN) {
        clearPageMoveTimeout();
        return;
      }
      if (pageMoveTimeout == null) {
        pageMoveTimeout = setTimeout(() => {
          if (api.paginationGetCurrentPage() > 0) {
            api.paginationGoToPreviousPage();
            highlightRow(api);
          }
          pageMoveTimeout = null;
        }, PAGE_MOVE_TIMEOUT_MS);
      }
    } else if (rowIndex === lastRowIndexOfPage) {
      if (
        getPixelOnRow(api, lastHighlightedRow, pixel) <
        lastHighlightedRow.rowHeight! - PAGE_MOVE_Y_MARGIN
      ) {
        clearPageMoveTimeout();
        return;
      }
      if (pageMoveTimeout == null) {
        pageMoveTimeout = setTimeout(() => {
          if (api.paginationGetCurrentPage() < api.paginationGetTotalPages() - 1) {
            api.paginationGoToNextPage();
            highlightRow(api);
          }
          pageMoveTimeout = null;
        }, PAGE_MOVE_TIMEOUT_MS);
      }
    }
  };

  let lastPixel: number | null;

  const clearHighlightedRow = () => {
    clearPageMoveTimeout();
    lastPixel = null;
    if (lastHighlightedRow != null) {
      lastHighlightedRow.setHighlighted(null);
      lastHighlightedRow = null;
    }
  };
  const highlightRow = (api: GridApi<Task>, pixel?: number) => {
    if (pixel == null) {
      if (lastPixel == null) return;
      pixel = lastPixel;
    } else {
      lastPixel = pixel;
    }

    const rowNode = getRowNodeAtPixel(api, pixel) as RowNode<Task> | undefined;
    if (rowNode == null) return;

    const highlight = getHighlightPosition(api, rowNode, pixel);
    if (lastHighlightedRow != null && rowNode.id !== lastHighlightedRow.id) {
      clearHighlightedRow();
    }
    rowNode.setHighlighted(highlight);
    lastHighlightedRow = rowNode;
    updatePageMoveTimeout(api, pixel);
  };

  // init grid
  const gridOptions: GridOptions<Task> = {
    ...sharedGridOptions,
    editType: 'fullRow',
    rowClassRules: {
      'task-row-running': ({ data }) => data?.status === 'running',
    },
    defaultColDef: {
      ...sharedGridOptions.defaultColDef,
      editable: ({ data }) => data?.status === 'pending',
      cellDataType: false,
    },
    // each entry here represents one column
    columnDefs: [
      {
        field: 'priority',
        hide: true,
        sort: 'asc',
      },
      ...sharedGridOptions.columnDefs!,
      {
        headerName: 'Action',
        pinned: 'right',
        minWidth: 110,
        maxWidth: 110,
        resizable: false,
        editable: false,
        valueGetter: ({ data }) => data?.id,
        cellClass: 'pending-actions',
        cellRenderer: ({ api, value, data }: ICellRendererParams<Task, string>) => {
          if (data == null || value == null) return;

          const node = document.createElement('div');
          node.innerHTML = `
          <div class="inline-flex mt-1 edit-actions" role="group">
            <button type="button" title="Save" class="ts-btn-action primary ts-btn-save">
              ${saveIcon}
            </button>
            <button type="button" title="Cancel" class="ts-btn-action secondary ts-btn-cancel">
              ${cancelIcon}
            </button>
          </div>
          <div class="inline-flex mt-1 control-actions" role="group">
            <button type="button" title="Run" class="ts-btn-action primary ts-btn-run"
              ${data.status === 'running' ? 'disabled' : ''}>
              ${playIcon}
            </button>
            <button type="button" title="${data.status === 'pending' ? 'Delete' : 'Interrupt'}"
              class="ts-btn-action stop ts-btn-delete">
              ${data.status === 'pending' ? deleteIcon : cancelIcon}
            </button>
          </div>
          `;

          const btnSave = node.querySelector<HTMLButtonElement>('button.ts-btn-save')!;
          btnSave.addEventListener('click', () => {
            api.showLoadingOverlay();
            pendingStore.updateTask(data.id, data).then(res => {
              notify(res);
              api.hideOverlay();
              api.stopEditing(false);
            });
          });

          const btnCancel = node.querySelector<HTMLButtonElement>('button.ts-btn-cancel')!;
          btnCancel.addEventListener('click', () => api.stopEditing(true));

          const btnRun = node.querySelector<HTMLButtonElement>('button.ts-btn-run')!;
          btnRun.addEventListener('click', () => {
            api.showLoadingOverlay();
            store.runTask(value).then(() => api.hideOverlay());
          });
          const btnDelete = node.querySelector<HTMLButtonElement>('button.ts-btn-delete')!;
          btnDelete.addEventListener('click', () => {
            api.showLoadingOverlay();
            store.deleteTask(value).then(res => {
              notify(res);
              api.applyTransaction({ remove: [data] });
              api.hideOverlay();
            });
          });

          return node;
        },
      },
    ],
    onColumnMoved: ({ api }) => {
      const colState = api.getColumnState();
      const colStateStr = JSON.stringify(colState);
      localStorage.setItem('agent_scheduler:queue_col_state', colStateStr);
    },
    onSortChanged: ({ api }) => {
      const colState = api.getColumnState();
      const colStateStr = JSON.stringify(colState);
      localStorage.setItem('agent_scheduler:queue_col_state', colStateStr);
    },
    onColumnResized: ({ api }) => {
      const colState = api.getColumnState();
      const colStateStr = JSON.stringify(colState);
      localStorage.setItem('agent_scheduler:queue_col_state', colStateStr);
    },
    onGridReady: ({ api }) => {
      // init quick search input
      const searchInput = initSearchInput('#agent_scheduler_action_search');
      searchInput.addEventListener(
        'keyup',
        debounce(function () {
          api.updateGridOptions({ quickFilterText: this.value });
        }, 200)
      );

      const updateRowData = (state: ReturnType<typeof store.getState>) => {
        api.updateGridOptions({ rowData: state.pending_tasks });

        if (state.current_task_id != null) {
          const node = api.getRowNode(state.current_task_id);
          if (node != null) {
            api.refreshCells({ rowNodes: [node], force: true });
          }
        }

        api.clearFocusedCell();
        api.autoSizeAllColumns();
      };
      store.subscribe(updateRowData);
      updateRowData(store.getState());

      // restore col state
      const colStateStr = localStorage.getItem('agent_scheduler:queue_col_state');
      if (colStateStr != null) {
        const colState = JSON.parse(colStateStr);
        api.applyColumnState({ state: colState, applyOrder: true });
      }
    },
    onRowDragEnter: ({ api, y }) => highlightRow(api, y),
    onRowDragMove: ({ api, y }) => highlightRow(api, y),
    onRowDragLeave: () => clearHighlightedRow(),
    onRowDragEnd: ({ api, node }) => {
      const highlightedRow = lastHighlightedRow;
      if (highlightedRow == null) {
        clearHighlightedRow();
        return;
      }

      const id = node.data?.id;
      const highlightedId = highlightedRow.data?.id;
      if (id == null || highlightedId == null || id === highlightedId) {
        clearHighlightedRow();
        return;
      }

      let index = -1,
        overIndex = -1;
      const tasks = [...store.getState().pending_tasks].sort((a, b) => a.priority - b.priority);
      for (let i = 0; i < tasks.length; i++) {
        if (tasks[i].id === id) {
          index = i;
        }
        if (tasks[i].id === highlightedId) {
          overIndex = i;
        }
        if (index !== -1 && overIndex !== -1) {
          break;
        }
      }
      if (index === -1 || overIndex === -1) {
        clearHighlightedRow();
        return;
      }
      if (highlightedRow.highlighted === RowHighlightPosition.Below) {
        overIndex += 1;
      }
      if (overIndex === index || overIndex === index + 1) {
        clearHighlightedRow();
        return;
      }

      const overId = tasks[overIndex]?.id ?? 'bottom';

      api.showLoadingOverlay();
      store.moveTask(id, overId).then(() => {
        clearHighlightedRow();
        api.hideOverlay();
      });
    },
    onRowEditingStarted: ({ api, data, node }) => {
      if (data == null) return;

      node.setDataValue('editing', true);
      api.refreshCells({ rowNodes: [node], force: true });
    },
    onRowEditingStopped: ({ api, data, node }) => {
      if (data == null) return;

      node.setDataValue('editing', false);
      api.refreshCells({ rowNodes: [node], force: true });
    },
    onRowValueChanged: ({ api, data }) => {
      if (data == null) return;

      api.showLoadingOverlay();
      pendingStore.updateTask(data.id, data).then(res => {
        notify(res);
        api.hideOverlay();
      });
    },
  };

  const eGridDiv = gradioApp().querySelector<HTMLDivElement>(
    '#agent_scheduler_pending_tasks_grid'
  )!;

  if (typeof eGridDiv.dataset.pageSize === 'string') {
    const pageSize = parseInt(eGridDiv.dataset.pageSize, 10);

    if (pageSize > 0) {
      gridOptions.paginationAutoPageSize = false;
      gridOptions.paginationPageSize = pageSize;
    }
  }

  createGrid(eGridDiv, gridOptions);
}

function initHistoryTab() {
  const store = historyStore;

  // init actions
  const refreshButton = gradioApp().querySelector<HTMLButtonElement>(
    '#agent_scheduler_action_refresh_history'
  )!;
  refreshButton.addEventListener('click', () => store.refresh());
  const clearButton = gradioApp().querySelector<HTMLButtonElement>(
    '#agent_scheduler_action_clear_history'
  )!;
  clearButton.addEventListener('click', () => {
    if (!confirm('Are you sure you want to clear the history?')) return;
    store.clearHistory().then(notify);
  });
  const requeueButton = gradioApp().querySelector<HTMLButtonElement>(
    '#agent_scheduler_action_requeue'
  )!;
  requeueButton.addEventListener('click', () => {
    store.requeueFailedTasks().then(notify);
  });

  const eGridDiv = gradioApp().querySelector<HTMLDivElement>(
    '#agent_scheduler_history_tasks_grid'
  )!;
  const resultTaskId = gradioApp().querySelector<HTMLTextAreaElement>(
    '#agent_scheduler_history_selected_task textarea'
  )!;
  // the infotext of the image picked in the gallery comes from the gallery's
  // select event on the server

  window.agent_scheduler_status_filter_changed = value => {
    store.onFilterStatus(value?.toLowerCase() as TaskStatus | undefined);
  };

  // Tasks that finished while this page was open stand out until looked at.
  // "Was open" means: not in the first, unfiltered history load. Kept in
  // memory only -- a reload starts clean, which is the point.
  let knownIds: Set<string> | null = null;
  let oldestKnown = 0;
  const seenIds = new Set<string>();

  const isUnread = (task: Task | undefined) =>
    task != null &&
    knownIds != null &&
    !knownIds.has(task.id) &&
    !seenIds.has(task.id) &&
    task.created_at >= oldestKnown;

  store.subscribe((curr, prev) => {
    const filter = curr.status as string | undefined; // the dropdown also sends "all"
    const filtered = filter != null && filter !== '' && filter !== 'all';
    if (knownIds != null || curr.tasks === prev.tasks || filtered) return;

    knownIds = new Set(curr.tasks.map(task => task.id));
    // A full page means older tasks exist beyond it. One of those sliding into
    // view after a delete is old news, not a new result.
    if (curr.total > curr.tasks.length && curr.tasks.length > 0) {
      oldestKnown = Math.min(...curr.tasks.map(task => task.created_at));
    }
  });

  const markSeen = (id: string) => {
    if (knownIds == null || knownIds.has(id) || seenIds.has(id)) return;

    seenIds.add(id);
    // one row element per pinned section; the class rule itself only runs
    // again when the row data changes
    eGridDiv
      .querySelectorAll(`.ag-row[row-id="${CSS.escape(id)}"]`)
      .forEach(row => row.classList.remove('task-row-unread'));
  };

  // init grid
  const gridOptions: GridOptions<Task> = {
    ...sharedGridOptions,
    readOnlyEdit: true,
    rowClassRules: {
      'task-row-failed': ({ data }) => data?.status === 'failed',
      'task-row-interrupted': ({ data }) => data?.status === 'interrupted',
      'task-row-unread': ({ data }) => isUnread(data),
    },
    defaultColDef: {
      ...sharedGridOptions.defaultColDef,
      sortable: true,
      editable: ({ colDef }) => colDef?.field === 'name',
    },
    // each entry here represents one column
    columnDefs: [
      {
        headerName: '',
        field: 'bookmarked',
        minWidth: 55,
        maxWidth: 55,
        pinned: 'left',
        sort: 'desc',
        tooltipValueGetter: ({ value }: ITooltipParams<Task, boolean | undefined, any>) =>
          value === true ? 'Unbookmark' : 'Bookmark',
        cellClass: ({ value }: CellClassParams<Task, boolean | undefined>) => [
          'cursor-pointer',
          'pt-3',
          value === true ? 'ts-bookmarked' : 'ts-bookmark',
        ],
        cellRenderer: ({ value }: ICellRendererParams<Task, boolean | undefined>) =>
          value === true ? bookmarked : bookmark,
        onCellClicked: ({
          api,
          data,
          value,
          event,
        }: CellClickedEvent<Task, boolean | undefined>) => {
          if (data == null) return;

          if (event != null) {
            event.stopPropagation();
            event.preventDefault();
          }

          markSeen(data.id);
          const bookmarked = value === true;
          store.bookmarkTask(data.id, !bookmarked).then(res => {
            notify(res);
            api.applyTransaction({
              update: [{ ...data, bookmarked: !bookmarked }],
            });
          });
        },
      },
      {
        field: 'priority',
        hide: true,
        sort: 'desc',
      },
      {
        ...sharedGridOptions.columnDefs![0],
        rowDrag: false,
      },
      ...sharedGridOptions.columnDefs!.slice(1),
      {
        headerName: 'Action',
        pinned: 'right',
        minWidth: 110,
        maxWidth: 110,
        resizable: false,
        valueGetter: ({ data }) => data?.id,
        cellRenderer: ({ api, data, value }: ICellRendererParams<Task, string | undefined>) => {
          if (data == null || value == null) return;

          const node = document.createElement('div');
          node.innerHTML = `
          <div class="inline-flex mt-1" role="group">
            <button type="button" title="Requeue" class="ts-btn-action primary ts-btn-run">
              ${rotateIcon}
            </button>
            <button type="button" title="Delete" class="ts-btn-action stop ts-btn-delete">
              ${deleteIcon}
            </button>
          </div>
          `;

          const btnRun = node.querySelector<HTMLButtonElement>('button.ts-btn-run')!;
          btnRun.addEventListener('click', e => {
            e.preventDefault();
            e.stopPropagation();
            store.requeueTask(value).then(notify);
          });
          const btnDelete = node.querySelector<HTMLButtonElement>('button.ts-btn-delete')!;
          btnDelete.addEventListener('click', e => {
            e.preventDefault();
            e.stopPropagation();
            api.showLoadingOverlay();
            pendingStore.deleteTask(value).then(res => {
              notify(res);
              api.applyTransaction({ remove: [data] });
              api.hideOverlay();
            });
          });

          return node;
        },
      },
    ],
    rowSelection: 'single',
    suppressRowDeselection: true,
    onColumnMoved: ({ api }) => {
      const colState = api.getColumnState();
      const colStateStr = JSON.stringify(colState);
      localStorage.setItem('agent_scheduler:history_col_state', colStateStr);
    },
    onSortChanged: ({ api }) => {
      const colState = api.getColumnState();
      const colStateStr = JSON.stringify(colState);
      localStorage.setItem('agent_scheduler:history_col_state', colStateStr);
    },
    onColumnResized: ({ api }) => {
      const colState = api.getColumnState();
      const colStateStr = JSON.stringify(colState);
      localStorage.setItem('agent_scheduler:history_col_state', colStateStr);
    },
    onGridReady: ({ api }) => {
      // init quick search input
      const searchInput = initSearchInput('#agent_scheduler_action_search_history');
      searchInput.addEventListener(
        'keyup',
        debounce(function () {
          api.updateGridOptions({ quickFilterText: this.value });
        }, 200)
      );

      const updateRowData = (state: ReturnType<typeof store.getState>) => {
        api.updateGridOptions({ rowData: state.tasks });
        api.clearFocusedCell();
        api.autoSizeAllColumns();
      };
      store.subscribe(updateRowData);
      updateRowData(store.getState());

      // restore col state
      const colStateStr = localStorage.getItem('agent_scheduler:history_col_state');
      if (colStateStr != null) {
        const colState = JSON.parse(colStateStr);
        api.applyColumnState({ state: colState, applyOrder: true });
      }
    },
    onRowClicked: ({ data }) => {
      if (data != null) markSeen(data.id);
    },
    onSelectionChanged: ({ api }) => {
      const [selected] = api.getSelectedRows();
      if (selected == null) return;
      markSeen(selected.id);
      resultTaskId.value = selected.id;
      resultTaskId.dispatchEvent(new Event('input', { bubbles: true }));
    },
    onCellEditRequest: ({ api, data, colDef, newValue }) => {
      if (colDef.field !== 'name') return;

      const name = newValue as string | undefined;
      if (name == null) return;

      api.showLoadingOverlay();
      historyStore.renameTask(data.id, name).then(res => {
        notify(res);
        const newData = { ...data, name };
        api.applyTransaction({ update: [newData] });
        api.hideOverlay();
      });
    },
  };
  if (typeof eGridDiv.dataset.pageSize === 'string') {
    const pageSize = parseInt(eGridDiv.dataset.pageSize, 10);

    if (pageSize > 0) {
      gridOptions.paginationAutoPageSize = false;
      gridOptions.paginationPageSize = pageSize;
    }
  }

  createGrid(eGridDiv, gridOptions);
}

// The enqueue handlers must exist as soon as the main tabs are up -- they do
// not depend on the Agent Scheduler tab being rendered.
onUiLoaded(function () {
  initQueueHandler();
});

let agentSchedulerInitialized = false;
onUiLoaded(function initAgentScheduler() {
  // delay ui init until dom is available
  if (gradioApp().querySelector('#agent_scheduler_tabs') == null) {
    setTimeout(initAgentScheduler, 500);
    return;
  }

  if (agentSchedulerInitialized) return;
  agentSchedulerInitialized = true;
  initTabChangeHandler();
  initTooltipRefill();
  // On reForge a grid mounts in a tab that is already shown, which the style
  // observer of initTabChangeHandler never sees change: load it now.
  whenAllMounted(PENDING_TAB_ELEMENTS, () => {
    initPendingTab();
    if (isShown('#agent_scheduler_pending_tasks_tab')) pendingStore.refresh();
  });
  whenAllMounted(HISTORY_TAB_ELEMENTS, () => {
    initHistoryTab();
    if (isShown('#agent_scheduler_history_tab')) historyStore.refresh();
  });
});
