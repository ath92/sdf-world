// The Wasm viewer owns the open/closed state; measure the active trigger only
// when that state or the layout changes so popouts follow both responsive docks.
const sculptUI = document.getElementById('sculpt-ui');

function activePopoverTrigger() {
  return [...sculptUI.querySelectorAll('button[aria-expanded="true"][aria-controls]')]
    .find(button => button.getClientRects().length > 0);
}

function positionPopover() {
  const trigger = activePopoverTrigger();
  if (!trigger) return;

  const popover = document.getElementById(trigger.getAttribute('aria-controls'));
  const rect = trigger.getBoundingClientRect();
  const dock = trigger.closest('.sculpt-dock');
  const topbar = dock.parentElement.querySelector('.sculpt-topbar').getBoundingClientRect();
  const settings = trigger.closest('.sculpt-settings');
  const dockTop = dock.getBoundingClientRect().top;
  const settingsTop = settings?.getBoundingClientRect().top ?? dockTop;
  const barTop = Math.min(dockTop, settingsTop);
  const anchor = rect.left + rect.width / 2;
  const width = popover.offsetWidth;
  const left = Math.max(topbar.left, Math.min(anchor - width * 0.31, topbar.right - width));
  const gap = 20;
  popover.style.setProperty('--popover-left', `${left}px`);
  popover.style.setProperty('--popover-bottom', `${innerHeight - barTop + gap}px`);
  popover.style.setProperty('--popover-arrow', `${anchor - left}px`);
  popover.style.setProperty('--popover-height', `${Math.max(80, barTop - topbar.bottom - gap - 12)}px`);
}

new MutationObserver(positionPopover).observe(sculptUI, {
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
sculptUI.addEventListener('click', event => {
  if (!event.target.closest('.sculpt-popover-close')) return;
  const trigger = activePopoverTrigger();
  trigger?.click();
  trigger?.focus({ preventScroll: true });
});
