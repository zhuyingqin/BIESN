/* Research Wiki Viewer — static, zero-build, works with any research-wiki/ directory
 * Navigation is driven by index.md (no manifest file needed).
 * Extras parsed: gap_map.md, log.md, query_pack.md at top level.
 *
 * Usage: serve this directory over HTTP (file:// blocks fetch):
 *   cd research-wiki && python -m http.server 8000
 *   open http://localhost:8000
 */

const TOP_LEVEL_FILES = [
  { path: 'index.md',      title: '首页索引', group: '核心' },
  { path: 'gap_map.md',    title: 'Gap Map',  group: '核心' },
  { path: 'query_pack.md', title: 'Query Pack', group: '核心' },
  { path: 'log.md',        title: 'Log (时间线)', group: '核心' },
];

const SECTION_TITLES = {
  papers:      '📄 Papers',
  ideas:       '💡 Ideas',
  experiments: '🧪 Experiments',
  claims:      '✅ Claims',
};

// -------- marked configuration --------
marked.setOptions({
  breaks: false,
  gfm: true,
  headerIds: true,
  highlight(code, lang) {
    if (window.hljs && lang && hljs.getLanguage(lang)) {
      try { return hljs.highlight(code, { language: lang }).value; } catch {}
    }
    return code;
  },
});

// -------- boot --------
async function init() {
  await loadProjectMeta();
  const sections = await parseIndex();
  buildNav(sections);
  attachSearch();

  window.addEventListener('hashchange', onHashChange);
  const startPath = decodeURIComponent(window.location.hash.slice(1)) || 'index.md';
  loadFile(startPath);
}

async function loadProjectMeta() {
  // Read project title from index.md, fallback: directory name
  try {
    const r = await fetch('index.md');
    if (!r.ok) return;
    const text = await r.text();
    const match = text.match(/\*\*Project\*\*:\s*(.+)/);
    if (match) {
      document.getElementById('project-subtitle').textContent = match[1].trim();
    }
  } catch {}
}

// -------- parse index.md into navigation structure --------
async function parseIndex() {
  const sections = { papers: [], ideas: [], experiments: [], claims: [] };
  try {
    const r = await fetch('index.md');
    if (!r.ok) return sections;
    const text = await r.text();

    const lines = text.split(/\r?\n/);
    let current = null;
    for (const line of lines) {
      const h = line.match(/^##\s+(Papers|Ideas|Experiments|Claims)\b/i);
      if (h) { current = h[1].toLowerCase(); continue; }
      if (!current) continue;
      // Match: - [Title](relative/path.md) — desc
      const m = line.match(/\[([^\]]+)\]\(([^)]+\.md)\)(?:\s*[—-]\s*(.+))?/);
      if (m) {
        sections[current].push({
          title: m[1].trim(),
          path:  m[2].trim(),
          desc:  (m[3] || '').trim(),
        });
      }
    }
  } catch (e) {
    console.warn('Failed to parse index.md:', e);
  }
  return sections;
}

// -------- build navigation DOM --------
function buildNav(sections) {
  const nav = document.getElementById('nav');
  nav.innerHTML = '';

  // Core group (wiki convention: these files are always expected; missing ones 404 silently on click)
  const core = createGroup('核心');
  for (const f of TOP_LEVEL_FILES) {
    core.appendChild(createNavItem(f.title, f.path));
  }
  nav.appendChild(core);

  // Each section
  let total = TOP_LEVEL_FILES.length;
  for (const key of Object.keys(SECTION_TITLES)) {
    const items = sections[key] || [];
    if (!items.length) continue;
    const group = createGroup(SECTION_TITLES[key]);
    for (const it of items) {
      group.appendChild(createNavItem(it.title, it.path, it.desc));
      total++;
    }
    nav.appendChild(group);
  }

  document.getElementById('stats').textContent = `${total} 个页面`;
}

function createGroup(title) {
  const g = document.createElement('div');
  g.className = 'nav-group';
  const t = document.createElement('div');
  t.className = 'nav-group-title';
  t.textContent = title;
  g.appendChild(t);
  return g;
}

function createNavItem(title, path, desc) {
  const a = document.createElement('a');
  a.className = 'nav-item';
  a.textContent = title;
  a.href = '#' + path;
  a.dataset.path = path;
  if (desc) a.title = desc;
  return a;
}

// -------- load + render a markdown file --------
async function loadFile(path) {
  if (!path) return;
  const content = document.getElementById('content');

  // Mark active
  document.querySelectorAll('.nav-item').forEach(el => {
    el.classList.toggle('active', el.dataset.path === path);
  });

  content.innerHTML = '<p class="loading">载入中…</p>';

  try {
    const r = await fetch(path, { cache: 'no-cache' });
    if (!r.ok) throw new Error(`HTTP ${r.status} — ${path}`);
    const md = await r.text();

    // Extract YAML frontmatter, render compact
    let body = md;
    let fm = null;
    const fmMatch = md.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n([\s\S]*)$/);
    if (fmMatch) {
      fm = fmMatch[1];
      body = fmMatch[2];
    }

    let html = '';
    if (fm) html += `<div class="frontmatter">${escapeHtml(fm)}</div>`;
    html += marked.parse(body);
    content.innerHTML = html;

    // Rewrite .md links → hash navigation (resolve relative to current dir)
    const baseDir = path.includes('/') ? path.replace(/\/[^/]+$/, '/') : '';
    content.querySelectorAll('a[href]').forEach(a => {
      const href = a.getAttribute('href');
      if (!href) return;
      if (/^(https?:|mailto:|#)/.test(href)) return;
      if (href.endsWith('.md')) {
        const resolved = resolvePath(baseDir, href);
        a.setAttribute('href', '#' + resolved);
      }
    });

    // Re-point relative images (keep them relative to the page)
    content.querySelectorAll('img[src]').forEach(img => {
      const src = img.getAttribute('src');
      if (!src || /^(https?:|data:)/.test(src)) return;
      img.setAttribute('src', resolvePath(baseDir, src));
    });

    // Render KaTeX formulas if library is loaded
    if (window.renderMathInElement) {
      renderMathInElement(content, {
        delimiters: [
          { left: '$$', right: '$$', display: true },
          { left: '$',  right: '$',  display: false },
          { left: '\\(', right: '\\)', display: false },
          { left: '\\[', right: '\\]', display: true },
        ],
        throwOnError: false,
      });
    }

    // Highlight code blocks
    if (window.hljs) {
      content.querySelectorAll('pre code').forEach(el => {
        try { hljs.highlightElement(el); } catch {}
      });
    }

    content.parentElement.scrollTop = 0;
    document.title = extractTitle(body) || 'Research Wiki';
  } catch (e) {
    content.innerHTML =
      `<div class="welcome">
        <h1>⚠️ 无法加载</h1>
        <p><code>${escapeHtml(path)}</code></p>
        <p style="color:#c00">${escapeHtml(e.message)}</p>
        <p style="margin-top:20px">请确认通过 HTTP 服务访问 (例如 <code>python -m http.server</code>)，且文件存在。</p>
      </div>`;
  }
}

function extractTitle(md) {
  const m = md.match(/^#\s+(.+)/m);
  return m ? m[1].trim() : null;
}

function resolvePath(base, rel) {
  if (!base || rel.startsWith('/')) return rel.replace(/^\//, '');
  const parts = (base + rel).split('/');
  const out = [];
  for (const p of parts) {
    if (!p || p === '.') continue;
    if (p === '..') out.pop();
    else out.push(p);
  }
  return out.join('/');
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, c => ({
    '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;','\'':'&#39;'
  }[c]));
}

// -------- search filter --------
function attachSearch() {
  const input = document.getElementById('search');
  input.addEventListener('input', () => {
    const q = input.value.trim().toLowerCase();
    document.querySelectorAll('.nav-group').forEach(group => {
      let visibleInGroup = 0;
      group.querySelectorAll('.nav-item').forEach(item => {
        const hay = (item.textContent + ' ' + (item.title || '')).toLowerCase();
        const show = !q || hay.includes(q);
        item.style.display = show ? '' : 'none';
        if (show) visibleInGroup++;
      });
      group.style.display = visibleInGroup ? '' : 'none';
    });
  });
}

// -------- hash routing --------
function onHashChange() {
  const p = decodeURIComponent(window.location.hash.slice(1));
  if (p) loadFile(p);
}

init();
