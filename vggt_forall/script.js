const dialog = document.querySelector('#image-dialog');
const expanded = dialog.querySelector('img');
const caption = dialog.querySelector('.dialog-caption');
let lastTrigger;

function openImage(trigger, src, alt, label) {
  lastTrigger = trigger;
  expanded.src = src;
  expanded.alt = alt;
  caption.textContent = label;
  dialog.showModal();
}

for (const img of document.querySelectorAll('.frame-card img')) {
  const trigger = document.createElement('button');
  trigger.type = 'button';
  trigger.className = 'zoom-trigger';
  trigger.setAttribute('aria-label', `Enlarge figure: ${img.alt}`);
  img.replaceWith(trigger);
  trigger.append(img);
  trigger.addEventListener('click', () => {
    const label = `${trigger.closest('figure').querySelector('figcaption')?.textContent ?? ''} ${img.dataset.modeLabel ?? ''}`.trim();
    openImage(trigger, img.src, img.alt, label);
  });
}

for (const trigger of document.querySelectorAll('[data-zoom-src]')) {
  trigger.addEventListener('click', () => openImage(trigger, trigger.dataset.zoomSrc, trigger.dataset.zoomAlt, trigger.dataset.zoomCaption));
}

dialog.querySelector('.dialog-close').addEventListener('click', () => dialog.close());
dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });
dialog.addEventListener('close', () => { expanded.removeAttribute('src'); lastTrigger?.focus(); });

const modeLabels = {clean:'Clean RGB',gt:'Projected GT',pred:'Direct 2D prediction',overlay:'Projected GT + direct prediction'};
for (const button of document.querySelectorAll('.frame-mode')) {
  button.addEventListener('click', () => {
    const mode = button.dataset.mode;
    for (const item of document.querySelectorAll('.frame-mode')) item.setAttribute('aria-pressed', String(item === button));
    for (const img of document.querySelectorAll('.frame-card img')) {
      img.src = `assets/frames/${img.dataset.frame}-${mode}.jpg`;
      img.alt = `Frame ${Number(img.dataset.frame)}: ${modeLabels[mode].toLowerCase()}`;
      img.dataset.modeLabel = modeLabels[mode];
      img.closest('.zoom-trigger').setAttribute('aria-label', `Enlarge ${img.alt}`);
    }
  });
}

