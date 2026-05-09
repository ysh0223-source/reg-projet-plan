const API_BASE = '/api';
let activeCategory = 'all';

async function checkHealth() {
  const badge = document.getElementById('health-badge');
  try {
    const res = await fetch(`${API_BASE}/health`);
    const data = await res.json();
    if (data.status === 'ok') {
      badge.textContent = `✅ 연결됨 · 벡터 ${data.index_vector_count.toLocaleString()}개`;
      badge.className = 'ok';
    } else {
      badge.textContent = `⚠️ ${data.status}`;
      badge.className = 'error';
    }
  } catch {
    badge.textContent = '❌ 서버 연결 실패';
    badge.className = 'error';
  }
}

async function runSearch(query) {
  const topK = parseInt(document.getElementById('top-k-select').value, 10);
  const btn = document.getElementById('search-btn');
  const resultSection = document.getElementById('result-section');
  const loading = document.getElementById('loading');
  const answerCard = document.getElementById('answer-card');
  const contextsSection = document.getElementById('contexts-section');

  if (!query.trim()) return;

  btn.disabled = true;
  resultSection.classList.remove('hidden');
  loading.classList.remove('hidden');
  answerCard.classList.add('hidden');
  contextsSection.classList.add('hidden');

  try {
    const res = await fetch(`${API_BASE}/search`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, top_k: topK, category: activeCategory }),
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || '검색 실패');
    }

    const data = await res.json();
    renderResult(data);
  } catch (e) {
    document.getElementById('answer-text').textContent = `오류: ${e.message}`;
    answerCard.classList.remove('hidden');
  } finally {
    loading.classList.add('hidden');
    btn.disabled = false;
  }
}

function renderResult(data) {
  document.getElementById('query-echo').textContent = `"${data.query}"`;
  document.getElementById('answer-text').textContent = data.answer;

  const srcEl = document.getElementById('sources-list');
  if (data.sources.length) {
    srcEl.innerHTML = '📚 출처: ' + data.sources
      .map(s => `<span class="source-tag">${s}</span>`)
      .join('');
  } else {
    srcEl.innerHTML = '';
  }

  document.getElementById('answer-card').classList.remove('hidden');

  if (data.contexts.length) {
    renderContexts(data.contexts);
    document.getElementById('contexts-section').classList.remove('hidden');
  }
}

function renderContexts(contexts) {
  const list = document.getElementById('contexts-list');
  list.innerHTML = contexts.map((ctx) => {
    const scoreClass = ctx.score >= 0.8 ? 'high' : ctx.score >= 0.6 ? 'mid' : 'low';
    return `
      <div class="context-item">
        <div class="context-meta">
          <span>📄 ${ctx.source}</span>
          <span class="score-badge ${scoreClass}">유사도 ${(ctx.score * 100).toFixed(1)}%</span>
        </div>
        <div class="context-text">${escapeHtml(ctx.text)}</div>
      </div>`;
  }).join('');
}

async function uploadPdf(file) {
  const status = document.getElementById('upload-status');
  status.textContent = '⏳ 업로드 및 색인 중...';

  const form = new FormData();
  form.append('file', file);

  try {
    const res = await fetch(`${API_BASE}/upload`, { method: 'POST', body: form });
    const data = await res.json();
    if (data.status === 'success') {
      status.textContent = `✅ ${data.filename} — ${data.chunks_created}개 청크 색인 완료`;
      checkHealth();
    } else {
      status.textContent = '❌ 업로드 실패';
    }
  } catch (e) {
    status.textContent = `❌ 오류: ${e.message}`;
  }
}

document.getElementById('search-btn').addEventListener('click', () => {
  runSearch(document.getElementById('query-input').value);
});

document.getElementById('query-input').addEventListener('keydown', e => {
  if (e.key === 'Enter') runSearch(e.target.value);
});

document.querySelectorAll('.ex-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const q = btn.textContent;
    document.getElementById('query-input').value = q;
    runSearch(q);
  });
});

document.getElementById('pdf-upload').addEventListener('change', e => {
  const file = e.target.files[0];
  if (file) uploadPdf(file);
});

document.getElementById('toggle-contexts').addEventListener('click', function () {
  const list = document.getElementById('contexts-list');
  list.classList.toggle('hidden');
  this.textContent = list.classList.contains('hidden')
    ? '▼ 검색된 원문 컨텍스트 보기'
    : '▲ 컨텍스트 접기';
});

function escapeHtml(str) {
  return str
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    activeCategory = btn.dataset.category;
  });
});

checkHealth();
