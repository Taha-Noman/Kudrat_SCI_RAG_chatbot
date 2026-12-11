const byId = id => document.getElementById(id);
const inspector = byId('inspector');
const initialInspector = inspector.cloneNode(true);
const question = byId('question');
const history = [];
let busy = false;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function inspect(result) {
  if (result.route === 'emergency') {
    inspector.replaceChildren(element('div', 'Emergency contact source', 'smalltitle'));
  } else {
    inspector.replaceChildren(element('div', 'English search query', 'smalltitle'),
      element('p', result.query),
      element('p', result.retrieved + ' retrieved · ' + result.evidence.length + ' passed to the answer model'));
  }
  for (const source of result.evidence) {
    const detail = element('details');
    detail.append(element('summary', '[' + source.label + '] ' + source.title + (source.cited ? ' · cited' : '')));
    const location = source.pages.length ? 'Page ' + source.pages.join(', ') : source.section;
    detail.append(element('p', [source.organisation, location, source.publication_date || 'Publication date unavailable'].filter(Boolean).join(' · ')),
      element('p', source.text, 'excerpt'));
    if (/^https?:\/\//i.test(source.url)) {
      const link = element('a', 'Open original source');
      link.href = source.url;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      detail.append(link);
    }
    inspector.append(detail);
  }
}

function turn(who, text, className) {
  const node = element('div', undefined, 'turn ' + className);
  node.append(element('strong', who), element('p', text));
  byId('messages').append(node);
  byId('stream').scrollTop = byId('stream').scrollHeight;
  return node;
}

byId('compose').addEventListener('submit', async event => {
  event.preventDefault();
  const text = question.value.trim();
  if (!text || busy) return;
  busy = true;
  question.readOnly = true;
  byId('send').disabled = byId('reset').disabled = true;
  byId('welcome').hidden = true;
  const draft = turn('You', text, 'user');
  byId('status').textContent = 'Preparing a reply…';
  try {
    const response = await fetch('/api/ask', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question: text, history: history.slice(-3)})});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Could not complete the request.');
    const reply = turn('Companion', data.answer, 'assistant');
    if (data.evidence.length) {
      const sources = element('button', 'Inspect sources', 'plain');
      sources.type = 'button';
      sources.addEventListener('click', () => {
        inspect(data);
        byId('evidence-title').focus();
      });
      reply.append(sources);
      inspect(data);
    } else {
      inspector.replaceChildren(element('p', 'This reply did not use the knowledge library.', 'intro'));
    }
    if (data.retain_turn === true) {
      history.push({question: text, answer: data.answer});
      if (history.length > 3) history.shift();
    }
    question.value = '';
    byId('status').textContent = '';
  } catch (error) {
    draft.remove();
    byId('welcome').hidden = byId('messages').childElementCount > 0;
    byId('status').textContent = error.message || 'Connection interrupted. Try again.';
  } finally {
    busy = false;
    byId('send').disabled = byId('reset').disabled = false;
    question.readOnly = false;
    question.focus();
  }
});

byId('evidence-title').tabIndex = -1;
question.addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    byId('compose').requestSubmit();
  }
});
for (const button of document.querySelectorAll('.suggestions button')) {
  button.addEventListener('click', () => {
    question.value = button.textContent;
    byId('compose').requestSubmit();
  });
}
byId('reset').addEventListener('click', () => {
  history.length = 0;
  byId('messages').replaceChildren();
  inspector.replaceChildren(...initialInspector.cloneNode(true).childNodes);
  byId('welcome').hidden = false;
  question.value = '';
  byId('status').textContent = '';
  question.focus();
});
fetch('/api/info').then(r => r.json()).then(info => {
  byId('counts').textContent = info.passages + ' passages · ' + info.sources + ' sources';
}).catch(() => { byId('counts').textContent = 'Index details unavailable.'; });
