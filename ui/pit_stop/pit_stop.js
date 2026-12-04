const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

function initialize(dock) {
  const pit = dock.querySelector('.pit');
  const car = dock.querySelector('.pit-car');
  const radio = dock.querySelector('.pit-radio-message');
  const clarify = dock.querySelector('.pit-clarify');
  const form = clarify.querySelector('form');
  const input = form.querySelector('input');
  const note = dock.querySelector('.pit-note');
  const lifetime = new AbortController();
  let data;
  let trigger;
  let segment;
  let sequence;
  let phase;
  let entering = false;
  let submitted = false;
  let previousFocus;
  let cancelAnimation;

  function stopAnimation() {
    cancelAnimation?.();
    cancelAnimation = undefined;
  }

  function after(ms, callback, element, animationName) {
    stopAnimation();
    function ended(event) {
      if (event.target === element && event.animationName === animationName) complete();
    }
    function complete() {
      stopAnimation();
      if (dock.isConnected) callback();
    }
    const timer = setTimeout(complete, ms);
    element?.addEventListener('animationend', ended);
    cancelAnimation = () => {
      clearTimeout(timer);
      element?.removeEventListener('animationend', ended);
    };
  }

  function close(restoreFocus = true) {
    stopAnimation();
    const focusedInside = dock.contains(dock.getRootNode().activeElement);
    dock.hidden = true;
    if (restoreFocus && (focusedInside || document.activeElement === document.body)) {
      const fallback = document.querySelector('.stChatInput textarea, .st-key-predict_podium button');
      const invoker = previousFocus?.isConnected && !previousFocus.matches('body, :disabled') ? previousFocus : fallback;
      invoker?.focus({ preventScroll: true });
    }
    previousFocus = undefined;
  }

  function send(action, text) {
    if (submitted) return;
    submitted = true;
    if (action === 'dismiss') {
      if (!dock.hidden) close();
    } else {
      dock.focus({ preventScroll: true });
      dock.querySelectorAll('button, input').forEach(control => { control.disabled = true; });
    }
    trigger('action', { action, text, segment });
  }

  dock.addEventListener('keydown', event => {
    if (event.key === 'Escape' && phase === 'clarify') {
      event.preventDefault();
      send('dismiss');
    }
  }, { signal: lifetime.signal });
  dock.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (button?.dataset.action) send(button.dataset.action);
    if (button?.dataset.option) send('continue', button.dataset.option);
  }, { signal: lifetime.signal });
  form.addEventListener('submit', event => {
    event.preventDefault();
    if (input.value.trim()) send('continue', input.value.trim());
  }, { signal: lifetime.signal });

  function transmit(message) {
    const transmission = `“${message}”`;
    if (radio.textContent !== transmission) radio.textContent = transmission;
    radio.title = transmission;
  }

  function paintControls() {
    clarify.hidden = phase !== 'clarify';
    note.hidden = clarify.hidden;
    if (phase === 'clarify') {
      clarify.querySelector('p').textContent = data.message;
      clarify.querySelector('.reply-options').replaceChildren(...data.options.map(option => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'reply';
        button.dataset.option = option;
        button.textContent = option;
        return button;
      }));
      note.textContent = 'Waiting for your instructions.';
      input.focus();
    }
  }

  function reveal(success) {
    phase = 'reveal';
    const reduced = reducedMotion();
    if (success && data.target) {
      const cards = document.querySelectorAll(data.target);
      for (const card of cards) {
        card.animate([
          { outline: `2px solid ${reduced ? '#46a675' : '#35cb7c'}`, outlineOffset: '1px' },
          { outline: '2px solid transparent', outlineOffset: '1px' },
        ], { duration: reduced ? 280 : 1450, easing: 'ease-out' });
      }
      cards[0]?.scrollIntoView({ block: 'nearest', behavior: 'instant' });
    }
    function finish() {
      close();
      send('dismiss');
    }
    if (reduced) finish();
    else {
      dock.style.setProperty('--pit-height', `${dock.offsetHeight}px`);
      dock.classList.add('exiting');
      after(success ? 450 : 210, finish, dock, 'pit-dock-out');
    }
  }

  function release() {
    dock.classList.add('green-flag');
    if (reducedMotion()) {
      after(45, () => reveal(true));
      return;
    }
    after(310, () => {
      phase = 'launch';
      pit.dataset.state = phase;
      transmit('Green flag. Go, go, go!');
      after(610, () => reveal(true), car, 'pit-exit');
    });
  }

  function update(next, setTriggerValue) {
    trigger = setTriggerValue;
    if (!next?.id) {
      if (!dock.hidden) close();
      segment = undefined;
      return;
    }
    const newSegment = segment !== next.segment;
    const parked = next.resumed || (!dock.hidden && ['clarify', 'error'].includes(phase));
    if (newSegment) {
      stopAnimation();
      segment = next.segment;
      sequence = undefined;
      submitted = false;
      phase = undefined;
      entering = false;
      input.value = '';
      dock.querySelectorAll('button, input').forEach(control => { control.disabled = false; });
      dock.classList.remove('exiting', 'green-flag');
    }
    data = next;
    if (dock.hidden && !submitted) {
      previousFocus = document.activeElement;
      dock.hidden = false;
    }
    if (sequence === data.sequence || (data.state === 'ready' && ['launch', 'reveal'].includes(phase))) return;
    sequence = data.sequence;
    transmit(data.radio);

    const previousPhase = phase;
    if (data.running && newSegment && !parked && !reducedMotion()) {
      phase = 'arrival';
      entering = true;
      after(820, () => {
        entering = false;
        phase = 'work';
        pit.dataset.state = phase;
      }, car, 'pit-enter');
    } else if (!data.running || !entering) {
      entering = false;
      phase = data.running && data.state === 'arrival' ? 'work' : data.state;
    }
    pit.dataset.state = phase;
    if (phase === previousPhase) return;
    paintControls();
    if (phase === 'ready') release();
    else if (['error', 'refusal'].includes(phase)) after(reducedMotion() ? 0 : 220, () => reveal(false));
    else if (!data.running) stopAnimation();
  }

  return {
    update,
    close,
    dispose() {
      close(false);
      lifetime.abort();
    },
  };
}

export default function mount({ parentElement, data, setStateValue, setTriggerValue }) {
  const dock = parentElement.querySelector('.pit-dock');
  if (!dock || dock.raceControlUnavailable) return;
  try {
    if (!dock.raceControl) {
      dock.raceControl = initialize(dock);
      setStateValue('available', true);
    }
    dock.raceControl.update(data, setTriggerValue);
  } catch (error) {
    dock.raceControl?.close();
    dock.raceControlUnavailable = true;
    setStateValue('available', false);
    console.warn('The Race Control dock could not render.', error);
  }
  return () => {
    queueMicrotask(() => {
      if (!dock.isConnected) dock.raceControl?.dispose();
    });
  };
}
