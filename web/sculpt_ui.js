// The Wasm viewer owns the open/closed state; measure the active trigger only
// when that state or the layout changes so popouts follow both responsive docks.
const sculptUI = document.getElementById('sculpt-ui');

function activePopoverTrigger() {
  return [...sculptUI.querySelectorAll('button[aria-expanded="true"][aria-controls]:not(.project-trigger)')]
    .find(button => button.getClientRects().length > 0);
}

function positionPopover() {
  const trigger = activePopoverTrigger();
  if (!trigger) return;

  const popover = document.getElementById(trigger.getAttribute('aria-controls'));
  const rect = trigger.getBoundingClientRect();
  const layout = trigger.closest('.sculpt-panel, .sculpt-mobile');
  const dock = layout.querySelector('.sculpt-dock');
  const topbar = layout.querySelector('.sculpt-topbar').getBoundingClientRect();
  const help = trigger.closest('.sculpt-topbar') !== null;
  const settings = help ? dock.querySelector('.sculpt-settings') : trigger.closest('.sculpt-settings');
  const dockTop = dock.getBoundingClientRect().top;
  const settingsTop = settings?.getBoundingClientRect().top ?? dockTop;
  const barTop = Math.min(dockTop, settingsTop);
  const anchor = rect.left + rect.width / 2;
  const width = popover.offsetWidth;
  const left = Math.max(topbar.left, Math.min(anchor - width * 0.31, topbar.right - width));
  const gap = 20;
  popover.style.setProperty('--popover-left', `${left}px`);
  popover.style.setProperty('--popover-arrow', `${anchor - left}px`);
  if (help) {
    const top = topbar.bottom + gap;
    popover.style.setProperty('--popover-top', `${top}px`);
    popover.style.setProperty('--popover-height', `${Math.max(80, barTop - top - 12)}px`);
  } else {
    popover.style.setProperty('--popover-bottom', `${innerHeight - barTop + gap}px`);
    popover.style.setProperty('--popover-height', `${Math.max(80, barTop - topbar.bottom - gap - 12)}px`);
  }
}

new MutationObserver(records => {
  positionPopover();
  if (records.some(record => record.attributeName === 'data-foldout') && sculptUI.dataset.foldout === 'help') {
    document.querySelector('#sculpt-panel-help .sculpt-popover-close').focus({ preventScroll: true });
  }
}).observe(sculptUI, {
  attributes: true,
  attributeFilter: ['data-foldout', 'data-deformation', 'data-subtract', 'hidden'],
});
const dockObserver = new ResizeObserver(positionPopover);
for (const dock of sculptUI.querySelectorAll('.sculpt-dock, .sculpt-settings, .sculpt-topbar')) {
  dockObserver.observe(dock);
}
window.addEventListener('resize', positionPopover);

// Use the original trigger to close the panel so the Wasm state and expanded
// attributes follow the same path as an ordinary toggle.
function closePopover(trigger) {
  trigger.click();
  trigger.focus({ preventScroll: true });
}

sculptUI.addEventListener('click', event => {
  if (!event.target.closest('.sculpt-popover-close')) return;
  const trigger = activePopoverTrigger();
  if (trigger) closePopover(trigger);
});

// A physical keyboard can also dismiss the help card. On compact/touch
// layouts keep the optional keyboard reference collapsed by default.
window.addEventListener('keydown', event => {
  if (event.key !== 'Escape') return;
  const trigger = activePopoverTrigger();
  if (trigger?.getAttribute('aria-controls') === 'sculpt-panel-help') closePopover(trigger);
});
const compact = window.matchMedia('(max-width: 720px), (any-pointer: coarse)');
const keyboardHelp = document.getElementById('sculpt-help-keyboard');
function syncHelpLayout() {
  keyboardHelp.open = !compact.matches;
  positionPopover();
}
compact.addEventListener('change', syncHelpLayout);
syncHelpLayout();
