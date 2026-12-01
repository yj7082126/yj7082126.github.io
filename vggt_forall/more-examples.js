const tabs = [...document.querySelectorAll('.example-tab')];
const panels = [...document.querySelectorAll('.example-panel')];

function activateExample(slug) {
  for (const tab of tabs) {
    const selected = tab.dataset.example === slug;
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
  }
  for (const panel of panels) {
    panel.hidden = panel.id !== `panel-${slug}`;
    if (panel.hidden) continue;
    for (const iframe of panel.querySelectorAll('iframe[data-src]')) {
      if (!iframe.hasAttribute('src')) iframe.src = iframe.dataset.src;
    }
  }
}

for (const [index, tab] of tabs.entries()) {
  tab.addEventListener('click', () => activateExample(tab.dataset.example));
  tab.addEventListener('keydown', event => {
    const next = event.key === 'ArrowRight' ? (index + 1) % tabs.length :
      event.key === 'ArrowLeft' ? (index - 1 + tabs.length) % tabs.length :
      event.key === 'Home' ? 0 : event.key === 'End' ? tabs.length - 1 : null;
    if (next === null) return;
    event.preventDefault();
    activateExample(tabs[next].dataset.example);
    tabs[next].focus();
  });
}
activateExample(tabs[0].dataset.example);

const modeLabels = {clean:'Clean RGB',gt:'Projected GT',pred:'Direct 2D prediction',overlay:'Projected GT + prediction'};
for (const panel of panels) for (const button of panel.querySelectorAll('.frame-mode')) {
  button.addEventListener('click', () => {
    const mode = button.dataset.mode;
    for (const item of panel.querySelectorAll('.frame-mode')) item.setAttribute('aria-pressed', String(item === button));
    for (const img of panel.querySelectorAll('.frame-card img')) {
      img.src = img.src.replace(/-(clean|gt|pred|overlay)\.jpg$/, `-${mode}.jpg`);
      img.alt = `Frame ${Number(img.dataset.frame)}: ${modeLabels[mode].toLowerCase()}`;
    }
  });
}

const dialog = document.querySelector('#frame-dialog');
for (const button of document.querySelectorAll('.frame-card .zoom-trigger')) button.addEventListener('click', () => {
  const img = button.querySelector('img');
  dialog.querySelector('img').src = img.src;
  dialog.querySelector('img').alt = img.alt;
  dialog.querySelector('.dialog-caption').textContent = img.alt;
  dialog.showModal();
});
dialog.querySelector('.dialog-close').addEventListener('click', () => dialog.close());
dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });
