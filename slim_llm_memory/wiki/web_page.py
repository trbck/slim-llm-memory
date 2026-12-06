"""The front end of ``slim-memory wiki serve``: one page, no build step, no outside requests.

It follows the rules of the sibling ``ui`` kit without importing it: the kit's ``--ui-*`` tokens
(copied by value, light and dark), a fixed frame of regions, every action a command with a visible
shortcut, a Ctrl/Cmd+K palette that lists the last used commands first, the view and the selection in
the address bar, no motion, and text from the vault shown through ``textContent`` only: pages are
drawn as headings, lists, tables and links built node by node, never as markup from the vault.
The Ask view follows the kit's agent panel: a conversation that survives a reload, with what the
agent read listed under each answer.
"""

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Wiki</title>
<script>
(function () {
  var saved = null;
  try { saved = localStorage.getItem("ui-theme"); } catch (e) {}
  var dark = saved ? saved === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
  if (dark) document.documentElement.setAttribute("data-theme", "dark");
})();
</script>
<style>
:root {
  --ui-bg: #f4f5f7;
  --ui-panel: #ffffff;
  --ui-raised: #eceef2;
  --ui-select: #d9e9f5;
  --ui-line: #d5d9e0;
  --ui-line-strong: #76808f;
  --ui-fg: #1a1d21;
  --ui-fg-muted: #535c6c;
  --ui-accent: #00669f;
  --ui-up: #0d6e86;
  --ui-down: #b93c0a;
  --ui-warn: #7a5300;
  --ui-row: 28px;
  --ui-font: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --ui-mono: ui-monospace, "SF Mono", "Cascadia Mono", Menlo, Consolas, monospace;
  color-scheme: light;
}
:root[data-theme="dark"] {
  --ui-bg: #101317;
  --ui-panel: #171b21;
  --ui-raised: #20262e;
  --ui-select: #1a3147;
  --ui-line: #2e3640;
  --ui-line-strong: #6b7685;
  --ui-fg: #e4e7ec;
  --ui-fg-muted: #a3adba;
  --ui-accent: #56b4e9;
  --ui-up: #22b8c8;
  --ui-down: #f0803c;
  --ui-warn: #e69f00;
  color-scheme: dark;
}
* { box-sizing: border-box; }
html, body { height: 100%; }
body {
  margin: 0;
  background: var(--ui-bg);
  color: var(--ui-fg);
  font: 13px/1.4 var(--ui-font);
  font-variant-numeric: tabular-nums;
}
button, input, textarea, select { font: inherit; color: inherit; }
:focus-visible { outline: 2px solid var(--ui-accent); outline-offset: -2px; }
[hidden] { display: none !important; }
.ui-kbd {
  font: 11px var(--ui-mono);
  color: var(--ui-fg-muted);
  border: 1px solid var(--ui-line);
  border-radius: 4px;
  padding: 0 5px;
  white-space: nowrap;
}
.ui-muted { color: var(--ui-fg-muted); }
.ui-skip {
  position: fixed; top: 4px; left: 4px; z-index: 70; padding: 4px 10px;
  background: var(--ui-panel); border: 1px solid var(--ui-line-strong); border-radius: 4px;
  transform: translateY(-200%);
}
.ui-skip:focus { transform: none; }

.shell {
  height: 100%;
  display: grid;
  grid-template: "top top" 36px "nav main" minmax(0, 1fr) "status status" 24px / 168px minmax(0, 1fr);
}
.top { grid-area: top; display: flex; align-items: center; gap: 12px; padding: 0 12px;
       background: var(--ui-panel); border-bottom: 1px solid var(--ui-line); }
.top h1 { font-size: 13px; margin: 0; font-weight: 600; }
.top .grow { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.nav { grid-area: nav; background: var(--ui-panel); border-right: 1px solid var(--ui-line); padding: 8px 0; }
.nav a { display: flex; justify-content: space-between; align-items: center; height: var(--ui-row);
         padding: 0 12px; color: inherit; text-decoration: none; }
.nav a[aria-current="page"] { background: var(--ui-select); font-weight: 600; }
.main { grid-area: main; min-height: 0; overflow: auto; padding: 12px; }
.main:focus { outline: none; }
.status { grid-area: status; display: flex; gap: 16px; align-items: center; padding: 0 12px; font-size: 12px;
          background: var(--ui-panel); border-top: 1px solid var(--ui-line); color: var(--ui-fg-muted);
          white-space: nowrap; overflow: hidden; }
.status .err { color: var(--ui-down); overflow: hidden; text-overflow: ellipsis; }

.btn { height: var(--ui-row); padding: 0 10px; display: inline-flex; align-items: center; gap: 8px;
       background: var(--ui-raised); border: 1px solid var(--ui-line); border-radius: 4px; cursor: pointer; }
a.btn { color: inherit; text-decoration: none; }
.btn.primary { background: var(--ui-accent); border-color: var(--ui-accent); color: var(--ui-panel); }
.btn.primary .ui-kbd { color: inherit; border-color: currentColor; }
.btn:disabled { opacity: 0.6; cursor: default; }
.panel { background: var(--ui-panel); border: 1px solid var(--ui-line); border-radius: 6px; }
.panel > h2 { font-size: 12px; margin: 0; padding: 0 10px; height: var(--ui-row); line-height: var(--ui-row);
              border-bottom: 1px solid var(--ui-line); color: var(--ui-fg-muted); font-weight: 600;
              display: flex; align-items: center; gap: 8px; white-space: nowrap; }
.panel > h2 > span { overflow: hidden; text-overflow: ellipsis; }
.filter { margin-left: auto; flex: 0 1 36%; min-width: 60px; height: 20px; padding: 0 6px; font-weight: 400;
          background: var(--ui-bg); border: 1px solid var(--ui-line); border-radius: 4px; }
.pick { flex: 1; min-width: 0; height: var(--ui-row); padding: 0 6px; background: var(--ui-bg);
        border: 1px solid var(--ui-line-strong); border-radius: 4px; }
.pad { padding: 10px; }
.field { display: flex; flex-direction: column; gap: 3px; min-width: 0; }
.field label { font-size: 12px; color: var(--ui-fg-muted); }
.field input, .field textarea { background: var(--ui-bg); border: 1px solid var(--ui-line-strong);
                                border-radius: 4px; padding: 5px 8px; width: 100%; }
.field textarea { height: 180px; resize: vertical; font-family: var(--ui-mono); font-size: 12px; }
.row { display: flex; gap: 10px; flex-wrap: wrap; align-items: end; }
.row .field { flex: 1 1 160px; }
.stack { display: flex; flex-direction: column; gap: 12px; }
.note { min-height: 20px; }

.list { min-height: calc(var(--ui-row) * 4); max-height: 100%; overflow: auto; }
.opt { display: flex; align-items: center; gap: 10px; min-height: var(--ui-row); padding: 2px 10px;
       border-bottom: 1px solid var(--ui-line); cursor: default; }
.opt[aria-selected="true"] { background: var(--ui-select); }
.opt.active { box-shadow: inset 2px 0 0 var(--ui-accent); }
.opt .name { font-weight: 600; white-space: nowrap; }
.opt .rest { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
             color: var(--ui-fg-muted); }
.opt .tag { font: 11px var(--ui-mono); white-space: nowrap; }
.opt .tag.who { flex: 0 1 auto; max-width: 38%; overflow: hidden; text-overflow: ellipsis; color: var(--ui-fg-muted); }
.opt .what { flex: 1 1 60%; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tag.ok { color: var(--ui-up); } .tag.bad { color: var(--ui-down); } .tag.wait { color: var(--ui-warn); }
.empty { padding: 10px; color: var(--ui-fg-muted); }

.split { display: grid; grid-template-columns: minmax(220px, 340px) minmax(0, 1fr); gap: 12px; height: 100%; }
.split > .panel { min-height: 0; display: flex; flex-direction: column; }
.split .list, .split .body { flex: 1; min-height: 0; overflow: auto; }
.md { padding: 10px 14px; line-height: 1.55; overflow-wrap: anywhere; max-width: 84ch; }
.md h1 { font-size: 18px; margin: 4px 0 8px; }
.md h2 { font-size: 14px; margin: 14px 0 4px; }
.md h3 { font-size: 13px; margin: 10px 0 4px; }
.md p { margin: 0 0 8px; }
.md ul, .md ol { margin: 0 0 8px; padding-left: 22px; }
.md code { font: 12px var(--ui-mono); background: var(--ui-raised); padding: 0 4px; border-radius: 3px; }
.md a { color: var(--ui-accent); }
.md .scroll { overflow-x: auto; margin: 0 0 8px; }
.md table { border-collapse: collapse; font-size: 12px; }
.md th, .md td { border: 1px solid var(--ui-line); padding: 2px 8px; text-align: left; vertical-align: top; }
.md .front { font: 11px/1.5 var(--ui-mono); color: var(--ui-fg-muted); white-space: pre-wrap;
             border-bottom: 1px solid var(--ui-line); padding-bottom: 6px; margin-bottom: 8px; }
.md.raw { white-space: pre-wrap; font: 12px/1.5 var(--ui-mono); max-width: none; }
.sub { font-size: 12px; margin: 0; padding: 4px 10px; color: var(--ui-fg-muted); font-weight: 600;
       border-top: 1px solid var(--ui-line); border-bottom: 1px solid var(--ui-line); }
.bar { display: flex; gap: 10px; align-items: center; padding: 6px 10px; border-bottom: 1px solid var(--ui-line);
       flex-wrap: wrap; }
.bar .grow { flex: 1; min-width: 0; }

.log { display: flex; flex-direction: column; gap: 12px; padding: 12px 14px; }
.msg { max-width: 84ch; overflow-wrap: anywhere; }
.msg.user { align-self: flex-end; background: var(--ui-select); border-radius: 6px; padding: 6px 10px;
            white-space: pre-wrap; }
.msg.user .as { display: block; font-size: 11px; color: var(--ui-fg-muted); }
.msg.bot { border-left: 2px solid var(--ui-accent); padding-left: 12px; }
.msg.bot .md { padding: 0; }
.msg.bot .md > :last-child { margin-bottom: 0; }
.msg .bad { color: var(--ui-down); }
.cites { padding-top: 6px; font-size: 12px; color: var(--ui-fg-muted); }
.cites a, .status a { color: var(--ui-accent); }
.status a.late { color: var(--ui-down); }
.chips { display: flex; gap: 6px; flex-wrap: wrap; padding: 8px 10px 0; border-top: 1px solid var(--ui-line); }
.chip { font-size: 12px; border-radius: 14px; height: 24px; }
.ask-row { display: flex; gap: 8px; align-items: flex-end; padding: 8px 10px 10px; }
.ask-row textarea { flex: 1; min-width: 0; height: 52px; min-height: 30px; max-height: 200px; resize: vertical;
                    background: var(--ui-bg); border: 1px solid var(--ui-line-strong); border-radius: 4px;
                    padding: 5px 8px; }

.veil { position: fixed; inset: 0; z-index: 60; background: rgba(0, 0, 0, 0.35);
        display: flex; justify-content: center; align-items: flex-start; padding: 12vh 12px 12px; }
.sheet { width: 100%; max-width: 560px; max-height: 70vh; display: flex; flex-direction: column;
         background: var(--ui-panel); border: 1px solid var(--ui-line-strong); border-radius: 8px; overflow: hidden; }
.sheet input { border: 0; border-bottom: 1px solid var(--ui-line); background: transparent; padding: 10px 12px;
               width: 100%; }
.sheet .list { min-height: 0; }
.opt .keys { margin-left: auto; display: flex; gap: 4px; }

@media (max-width: 720px) {
  .shell { grid-template: "top" 36px "nav" auto "main" minmax(0, 1fr) "status" 24px / minmax(0, 1fr); }
  .nav { display: flex; padding: 0; border-right: 0; border-bottom: 1px solid var(--ui-line); }
  .nav a { flex: 1; justify-content: center; gap: 6px; padding: 0 6px; }
  .split { grid-template-columns: minmax(0, 1fr); height: auto; }
  .split .list { max-height: 200px; }
  .nav .ui-kbd { display: none; }
  #view-chat .log { min-height: 240px; }
  .top .hide-narrow { display: none; }
}
</style>
</head>
<body>
<a class="ui-skip" href="#main">Skip to content</a>
<div class="shell">
  <header class="top" data-ui-region="top bar" tabindex="-1">
    <h1>Wiki</h1>
    <span class="grow ui-muted" id="vault"></span>
    <button class="btn" id="btn-sync" type="button">Sync <span class="ui-kbd">s</span></button>
    <button class="btn" id="btn-palette" type="button">Commands <span class="ui-kbd" data-keys="Mod+K"></span></button>
    <button class="btn hide-narrow" id="btn-keys" type="button">Shortcuts <span class="ui-kbd">?</span></button>
    <button class="btn" id="btn-theme" type="button"><span id="theme-name">Dark</span> <span class="ui-kbd">t</span></button>
  </header>

  <nav class="nav" data-ui-region="navigation" tabindex="-1" aria-label="Views">
    <a href="#/inbox" data-view="inbox">Inbox <span class="ui-kbd">Alt+1</span></a>
    <a href="#/topics" data-view="topics">Topics <span class="ui-kbd">Alt+2</span></a>
    <a href="#/actions" data-view="actions">Actions <span class="ui-kbd">Alt+3</span></a>
    <a href="#/wiki" data-view="wiki">Wiki <span class="ui-kbd">Alt+4</span></a>
    <a href="#/ledger" data-view="ledger">Ledger <span class="ui-kbd">Alt+5</span></a>
    <a href="#/chat" data-view="chat">Ask <span class="ui-kbd">Alt+7</span></a>
  </nav>

  <main class="main" id="main" data-ui-region="content" tabindex="-1">
    <section id="view-inbox" class="stack" hidden>
      <div class="panel">
        <h2>Paste</h2>
        <form class="pad stack" id="paste-form">
          <div class="field">
            <label for="paste-text">Text <span class="ui-kbd">n</span> puts the cursor here</label>
            <textarea id="paste-text" spellcheck="false"></textarea>
          </div>
          <div class="row">
            <div class="field"><label for="paste-title">Title (optional)</label><input id="paste-title"></div>
            <div class="field"><label for="paste-source">Where it is from (optional)</label><input id="paste-source"></div>
            <div class="field"><label for="paste-topic">Topic (optional; empty lets the model file it)</label><input id="paste-topic"></div>
            <button class="btn primary" type="submit" id="btn-send">Send <span class="ui-kbd" data-keys="Mod+Enter"></span></button>
          </div>
          <div class="row">
            <div class="field">
              <label for="file-pick">Or add text files <span class="ui-kbd">u</span> .txt, .md or a .vtt transcript;
                dropping them on this page works too</label>
              <input type="file" id="file-pick" multiple accept=".md,.txt,.vtt,text/plain">
            </div>
          </div>
          <div class="note" id="paste-note" role="status"></div>
        </form>
      </div>
      <div class="panel">
        <h2>Recent</h2>
        <div class="list" id="recent" role="listbox" tabindex="0" aria-label="Recent items"></div>
      </div>
    </section>

    <section id="view-topics" class="split" hidden>
      <div class="panel">
        <h2><span>Topics</span><input class="filter" id="topics-filter" placeholder="Filter  f" aria-label="Filter the topics"
                                      autocomplete="off" spellcheck="false"></h2>
        <div class="list" id="topics" role="listbox" tabindex="0" aria-label="Topics"></div>
      </div>
      <div class="panel">
        <div class="bar">
          <strong class="grow" id="topic-name">No topic selected</strong>
          <button class="btn primary" id="btn-theme-run" type="button" hidden>Theme <span class="ui-kbd">p</span></button>
          <button class="btn" id="btn-topic-ledger" type="button" hidden>Ledger <span class="ui-kbd">l</span></button>
          <button class="btn" id="btn-rename" type="button" hidden>Rename <span class="ui-kbd">e</span></button>
          <button class="btn" id="btn-move" type="button" hidden>Move item <span class="ui-kbd">m</span></button>
          <a class="btn" id="topic-open" hidden>Open in Obsidian <span class="ui-kbd">o</span></a>
        </div>
        <div class="body">
          <div class="md" id="topic-text"></div>
          <h3 class="sub" id="topic-docs-head" hidden>Items in this topic: Enter opens the note, m moves the marked one</h3>
          <div class="list" id="topic-docs" role="listbox" tabindex="0" aria-label="Items in this topic"></div>
        </div>
      </div>
    </section>

    <section id="view-actions" class="split" hidden>
      <div class="panel">
        <h2>Actions</h2>
        <div class="list" id="actions" role="listbox" tabindex="0" aria-label="Actions"></div>
      </div>
      <div class="panel">
        <div class="bar">
          <strong class="grow" id="action-name">No action selected</strong>
          <a class="btn" id="action-open" hidden>Open in Obsidian <span class="ui-kbd">o</span></a>
          <button class="btn primary" id="btn-run" type="button" disabled>Run <span class="ui-kbd" data-keys="Mod+Enter"></span></button>
        </div>
        <div class="body">
          <div class="pad stack">
            <div id="action-goal" class="ui-muted"></div>
            <div class="row" id="action-params"></div>
            <div class="note" id="action-note" role="status"></div>
          </div>
          <div class="md" id="action-text"></div>
        </div>
      </div>
    </section>

    <section id="view-wiki" class="split" hidden>
      <div class="panel">
        <h2><span>Pages</span><input class="filter" id="pages-filter" placeholder="Filter  f" aria-label="Filter the pages"
                                     autocomplete="off" spellcheck="false"></h2>
        <div class="list" id="pages" role="listbox" tabindex="0" aria-label="Wiki pages"></div>
      </div>
      <div class="panel">
        <div class="bar">
          <strong class="grow" id="wiki-name">No page selected</strong>
          <a class="btn" id="wiki-open" hidden>Open in Obsidian <span class="ui-kbd">o</span></a>
        </div>
        <div class="body">
          <div class="md" id="wiki-text"></div>
        </div>
      </div>
    </section>

    <section id="view-ledger" class="split" hidden>
      <div class="panel">
        <h2><span id="ledger-head">Ledger</span><input class="filter" id="ledger-filter" placeholder="Filter  f"
            aria-label="Filter the ledger" autocomplete="off" spellcheck="false"></h2>
        <div class="list" id="ledger" role="listbox" tabindex="0" aria-label="Ledger entries"></div>
      </div>
      <div class="panel">
        <div class="bar">
          <strong class="grow" id="entry-kind">No entry marked</strong>
          <button class="btn" id="btn-all" type="button"><span id="all-name">Show done</span> <span class="ui-kbd">a</span></button>
          <button class="btn primary" id="btn-done" type="button" disabled><span id="done-name">Done</span> <span class="ui-kbd">x</span></button>
        </div>
        <div class="body">
          <div class="md" id="entry-text"></div>
        </div>
      </div>
    </section>

    <section id="view-chat" class="split" hidden>
      <div class="panel">
        <div class="bar">
          <label for="role-pick" class="ui-muted">For <span class="ui-kbd">w</span></label>
          <select class="pick" id="role-pick" aria-label="Whose next steps"></select>
        </div>
        <h2><span id="steps-head">Next steps</span><input class="filter" id="steps-filter" placeholder="Filter  f"
            aria-label="Filter the next steps" autocomplete="off" spellcheck="false"></h2>
        <div class="list" id="steps" role="listbox" tabindex="0" aria-label="Next steps"></div>
        <div class="pad ui-muted" id="steps-hint">Enter opens the note · <span class="ui-kbd">q</span> asks about the
          marked step · <span class="ui-kbd">x</span> ticks it off</div>
      </div>
      <div class="panel">
        <div class="bar">
          <strong class="grow" id="chat-title">Ask the wiki</strong>
          <button class="btn" id="btn-chat-new" type="button" disabled>New conversation <span class="ui-kbd">Alt+0</span></button>
        </div>
        <div class="body log" id="chat-log" role="log" aria-label="Conversation"></div>
        <div class="chips" id="chat-chips"></div>
        <form class="ask-row" id="chat-form">
          <textarea id="chat-text" aria-label="Your question" placeholder="Ask about the notes: Enter sends, Shift+Enter starts a new line"></textarea>
          <button class="btn primary" type="submit" id="btn-ask">Ask <span class="ui-kbd">Enter</span></button>
        </form>
      </div>
    </section>
  </main>

  <footer class="status" data-ui-region="status bar" tabindex="-1">
    <span id="st-counts">…</span>
    <span id="st-sync"></span>
    <a id="st-late" href="#/chat" hidden></a>
    <span id="st-job" role="status"></span>
    <span class="err" id="st-error" role="alert"></span>
  </footer>
</div>

<div class="veil" id="palette" hidden>
  <div class="sheet" role="dialog" aria-modal="true" aria-label="Commands">
    <input id="palette-input" placeholder="Type a command" autocomplete="off" spellcheck="false"
           role="combobox" aria-expanded="true" aria-controls="palette-list">
    <div class="list" id="palette-list" role="listbox" aria-label="Commands"></div>
  </div>
</div>
<div class="veil" id="ask" hidden>
  <div class="sheet" role="dialog" aria-modal="true" aria-labelledby="ask-label">
    <div class="bar"><strong class="grow" id="ask-label"></strong><span class="ui-kbd">Enter</span><span class="ui-kbd">Esc</span></div>
    <input id="ask-input" autocomplete="off" spellcheck="false" list="ask-topics" aria-labelledby="ask-label">
    <datalist id="ask-topics"></datalist>
    <div class="pad ui-muted" id="ask-hint"></div>
  </div>
</div>
<div class="veil" id="keys" hidden>
  <div class="sheet" role="dialog" aria-modal="true" aria-label="Shortcuts">
    <div class="bar"><strong class="grow">Shortcuts</strong><span class="ui-kbd">Esc</span></div>
    <div class="list" id="keys-list"></div>
  </div>
</div>

<script>
"use strict";
var MAC = /Mac|iPhone|iPad/.test(navigator.platform);
var $ = function (id) { return document.getElementById(id); };

function el(tag, attrs) {
  var node = document.createElement(tag);
  for (var key in (attrs || {})) {
    if (key === "text") node.textContent = attrs[key];
    else if (key === "class") node.className = attrs[key];
    else node.setAttribute(key, attrs[key]);
  }
  for (var i = 2; i < arguments.length; i++) if (arguments[i]) node.appendChild(arguments[i]);
  return node;
}
function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
function showKeys(keys) { return keys.replace("Mod", MAC ? "Cmd" : "Ctrl"); }
function store(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(key);
    localStorage.setItem(key, value);
  } catch (e) {}
  return null;
}

/* ── state ─────────────────────────────────────────────────────────── */
var VIEWS = ["inbox", "topics", "actions", "wiki", "ledger", "chat"];
var FILTERS = { topics: "topics", wiki: "pages", ledger: "ledger", chat: "steps" };   // view → its list
var NEW = [{ path: "new:visit", name: "New since my last visit" }, { path: "new:1", name: "New in the last day" },
           { path: "new:7", name: "New in the last 7 days" }];
var lastVisit = Number(store("wiki-visit")) || 0;          // when this page was opened the time before
store("wiki-visit", String(Date.now()));
function newMinutes(path) {
  if (path === "new:visit") return lastVisit ? Math.max(1, Math.ceil((Date.now() - lastVisit) / 60000)) : 10080;
  return (Number(path.slice(4)) || 1) * 1440;
}
var ADHOC = "Your own goal";
var state = { view: "inbox", selected: "", topics: [], actions: [], openPath: "", lastPaste: null, undoTimer: 0,
              recentTimer: 0, running: "", job: "", raw: false, showDone: false, themes: [], pages: { topic: "", action: "", wiki: "" } };

function fail(message) { $("st-error").textContent = message || ""; }
function busy(message) { $("st-job").textContent = message || ""; }

function api(path, body) {
  var options = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  return fetch(path, options).then(function (response) {
    return response.json().then(function (data) {
      if (!response.ok) throw new Error(data.error || ("request failed: " + response.status));
      return data;
    });
  });
}

/* ── one background job at a time: sync, move, rename ──────────────── */
function startJob(path, body, label, done) {
  if (state.job) { fail("Wait: another change is still running."); return; }
  state.job = "starting"; busy(label + "… a model call can take a minute or more."); fail("");
  api(path, body).then(function (started) { state.job = started.key; watchJob(started.key, label, done); })
    .catch(function (error) { state.job = ""; busy(""); fail(label + " not started: " + error.message); });
}
function watchJob(key, label, done) {
  api("/api/recent").then(function (rows) {
    var row = rows.filter(function (r) { return r.key === key; })[0];
    if (row && row.status === "running") { setTimeout(function () { watchJob(key, label, done); }, 1000); return; }
    state.job = "";
    if (!row) { busy(""); return; }
    if (row.status === "failed") { busy(""); fail(label + " failed: " + row.detail); return; }
    busy(label + " done: " + row.detail);
    done(row);
  }).catch(function (error) { state.job = ""; busy(""); fail(error.message); });
}
function syncNow() {
  startJob("/api/sync", {}, "Sync", function () { refresh(); });
}
$("btn-sync").addEventListener("click", syncNow);

/* ── pages: Markdown drawn as nodes; a [[link]] opens in the Wiki view ─ */
function inline(parent, text) {
  var re = /\[\[([^\]|]+)(?:\|([^\]]+))?\]\]|`([^`]+)`|\*\*([^*]+)\*\*/g, last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) parent.appendChild(document.createTextNode(text.slice(last, m.index)));
    if (m[1] !== undefined) {
      var target = m[1].split("#")[0].trim();
      parent.appendChild(el("a", { href: "#/wiki/" + encodeURIComponent(target), text: (m[2] || m[1]).trim() }));
    } else if (m[3] !== undefined) parent.appendChild(el("code", { text: m[3] }));
    else parent.appendChild(el("strong", { text: m[4] }));
    last = re.lastIndex;
  }
  if (last < text.length) parent.appendChild(document.createTextNode(text.slice(last)));
}
function renderMarkdown(box, text) {
  var lines = text.replace(/\r/g, "").split("\n"), i = 0, para = [], list = null, table = null;
  function flush() {
    if (para.length) { var p = el("p"); inline(p, para.join(" ")); box.appendChild(p); para = []; }
    list = null; table = null;
  }
  if (lines[0] === "---") {
    var end = lines.indexOf("---", 1);
    if (end > 0) { box.appendChild(el("div", { "class": "front", text: lines.slice(1, end).join("\n") })); i = end + 1; }
  }
  for (; i < lines.length; i++) {
    var t = lines[i].trim(), m;
    if (!t || /^<!--.*-->$/.test(t)) { flush(); continue; }
    if ((m = /^(#{1,6})\s+(.*)$/.exec(t))) {
      flush();
      var h = el("h" + Math.min(m[1].length, 3)); inline(h, m[2]); box.appendChild(h);
      continue;
    }
    if ((m = /^([-*]|\d+[.)])\s+(.*)$/.exec(t))) {
      var tag = /^\d/.test(m[1]) ? "OL" : "UL";
      if (!list || list.tagName !== tag) { flush(); list = el(tag.toLowerCase()); box.appendChild(list); }
      var li = el("li"); inline(li, m[2]); list.appendChild(li);
      continue;
    }
    if (t.charAt(0) === "|") {
      var cells = t.replace(/^\||\|$/g, "").split("|").map(function (c) { return c.trim(); });
      if (cells.every(function (c) { return /^:?-+:?$/.test(c); })) continue;
      if (!table) { flush(); table = el("table"); box.appendChild(el("div", { "class": "scroll" }, table)); }
      var tr = el("tr"), kind = table.firstChild ? "td" : "th";
      cells.forEach(function (c) { var cell = el(kind); inline(cell, c); tr.appendChild(cell); });
      table.appendChild(tr);
      continue;
    }
    if (list || table) flush();
    para.push(t);
  }
  flush();
}
function drawPage(where) {
  var box = $(where + "-text"), text = state.pages[where] || "";
  clear(box);
  box.className = state.raw ? "md raw" : "md";
  if (state.raw) box.textContent = text; else renderMarkdown(box, text);
}
function setPage(where, text) { state.pages[where] = text || ""; drawPage(where); }
function toggleRaw() { state.raw = !state.raw; ["topic", "action", "wiki"].forEach(drawPage); }

/* ── lists: arrow keys, Home, End, Enter ───────────────────────────── */
function rowText(row) {
  if (row._text === undefined) {
    row._text = Object.keys(row).map(function (k) { return typeof row[k] === "string" ? row[k] : ""; }).join(" ").toLowerCase();
  }
  return row._text;
}
function fillList(box, rows, render, onPick, selectedKey, emptyText) {
  clear(box);
  box._args = [box, rows, render, onPick, selectedKey, emptyText];
  var words = (box._filter || "").toLowerCase().split(/\s+/).filter(Boolean), all = rows.length;
  if (words.length) rows = rows.filter(function (row) {
    return words.every(function (w) { return rowText(row).indexOf(w) >= 0; });
  });
  box._rows = rows; box._pick = onPick;
  if (!rows.length) {
    box.appendChild(el("div", { "class": "empty", text: all ? "Nothing matches the filter. Esc clears it." : emptyText }));
    if (box._onActive) box._onActive(null);
    return;
  }
  rows.forEach(function (row, i) {
    var option = render(row);
    option.setAttribute("role", "option");
    option.id = box.id + "-" + i;
    option.classList.add("opt");
    option.setAttribute("aria-selected", String(row.key === selectedKey));
    option.addEventListener("click", function () { setActive(box, i); if (onPick && !box._enterOnly) onPick(row); });
    box.appendChild(option);
  });
  var start = rows.findIndex(function (row) { return row.key === selectedKey; });
  setActive(box, start < 0 ? 0 : start, true);
}
function setActive(box, index, quiet) {
  var options = box.querySelectorAll(".opt");
  if (!options.length) return;
  index = Math.max(0, Math.min(options.length - 1, index));
  options.forEach(function (o, i) { o.classList.toggle("active", i === index); });
  box._active = index;
  if (box._onActive) box._onActive((box._rows || [])[index]);
  box.setAttribute("aria-activedescendant", options[index].id);
  if (!quiet) options[index].scrollIntoView({ block: "nearest" });
}
function listKey(event) {
  var box = event.currentTarget, rows = box._rows || [];
  if (!rows.length) return;
  var i = box._active || 0;
  if (event.key === "ArrowDown") setActive(box, i + 1);
  else if (event.key === "ArrowUp") setActive(box, i - 1);
  else if (event.key === "Home") setActive(box, 0);
  else if (event.key === "End") setActive(box, rows.length - 1);
  else if (event.key === "Enter" && box._pick) box._pick(rows[box._active || 0]);
  else return;
  event.preventDefault();
}
["recent", "topics", "topic-docs", "actions", "pages", "ledger", "steps"].forEach(function (id) { $(id).addEventListener("keydown", listKey); });
["topics", "pages", "ledger", "steps"].forEach(function (id) {
  var input = $(id + "-filter"), box = $(id);
  function apply() { box._filter = input.value; if (box._args) fillList.apply(null, box._args); }
  input.addEventListener("input", apply);
  input.addEventListener("keydown", function (event) {
    if (event.key === "Escape") { input.value = ""; apply(); box.focus(); event.preventDefault(); event.stopPropagation(); }
    else if (event.key === "ArrowDown" || event.key === "Enter") { box.focus(); event.preventDefault(); }
  });
});
function focusFilter() { var id = FILTERS[state.view]; if (id) { $(id + "-filter").focus(); $(id + "-filter").select(); } }

/* ── the address bar holds the view and the selection ──────────────── */
function go(view, selected) {
  var hash = "#/" + view + (selected ? "/" + encodeURIComponent(selected) : "");
  if (location.hash === hash) route(); else location.hash = hash;
}
function route() {
  var parts = location.hash.replace(/^#\/?/, "").split("/");
  var view = VIEWS.indexOf(parts[0]) >= 0 ? parts[0] : "inbox";
  var selected = "";
  try { selected = decodeURIComponent(parts.slice(1).join("/")); } catch (e) {}
  state.view = view; state.selected = selected; state.openPath = "";
  VIEWS.forEach(function (name) { $("view-" + name).hidden = name !== view; });
  document.querySelectorAll(".nav a").forEach(function (a) {
    if (a.dataset.view === view) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
  document.title = "Wiki · " + view + (selected ? " · " + selected : "");
  clearInterval(state.recentTimer);
  if (view === "inbox") { loadRecent(); state.recentTimer = setInterval(loadRecent, 5000); }
  if (view === "topics") loadTopics();
  if (view === "actions") loadActions();
  if (view === "wiki") loadPages();
  if (view === "ledger") loadLedger();
  if (view === "chat") loadChat();
  if (state.focusNext) { var next = $(state.focusNext); state.focusNext = ""; if (next) next.focus(); }
}
function goFocus(view, selected, id) {                       // the view may still be hidden when go() returns
  state.focusNext = id;
  go(view, selected);
}
window.addEventListener("hashchange", route);

/* ── inbox ─────────────────────────────────────────────────────────── */
function tagFor(status) {
  var kind = status === "failed" ? "bad" : (status === "filed" || status === "done") ? "ok" : "wait";
  return el("span", { "class": "tag " + kind, text: status });
}
function loadRecent() {
  return api("/api/recent").then(function (rows) {
    rows.forEach(function (row) { row.key = row.key; });
    fillList($("recent"), rows, function (row) {
      var detail = row.status === "filed" ? "→ " + row.detail : row.detail;
      return el("div", {}, tagFor(row.status), el("span", { "class": "name", text: row.title }),
                el("span", { "class": "rest", text: detail, title: detail }));
    }, function (row) {
      if (row.status === "filed") go("topics", row.detail);
      if (row.status === "done" && row.kind === "run") go("wiki", row.detail);
    }, "", "Nothing yet. Paste text above and send it.");
    fail("");
  }).catch(function (error) { fail(error.message); });
}
function sendPaste() {
  var box = $("paste-text"), text = box.value;
  if (!text.trim()) { $("paste-note").textContent = "The text box is empty."; box.focus(); return; }
  var body = { text: text, title: $("paste-title").value, source: $("paste-source").value, topic: $("paste-topic").value };
  box.value = ""; $("paste-title").value = ""; $("paste-source").value = ""; $("paste-topic").value = "";
  state.lastPaste = body;
  var note = $("paste-note");
  clear(note);
  note.appendChild(el("span", { text: "Saved to the inbox; filing runs in the background. " }));
  var undo = el("button", { "class": "btn", type: "button" }, el("span", { text: "Put the text back" }),
                el("span", { "class": "ui-kbd", text: showKeys("Mod+Z") }));
  undo.addEventListener("click", undoPaste);
  note.appendChild(undo);
  clearTimeout(state.undoTimer);
  state.undoTimer = setTimeout(function () { state.lastPaste = null; clear(note); }, 10000);
  api("/api/paste", body).then(loadRecent).catch(function (error) {
    fail(error.message); undoPaste(); $("paste-note").textContent = "Not saved: " + error.message;
  });
}
function undoPaste() {
  var last = state.lastPaste;
  if (!last) return;
  $("paste-text").value = last.text; $("paste-title").value = last.title;
  $("paste-source").value = last.source; $("paste-topic").value = last.topic;
  state.lastPaste = null; clearTimeout(state.undoTimer);
  $("paste-note").textContent = "Text is back in the box. The saved inbox file stays; delete it in the vault if unwanted.";
  $("paste-text").focus();
}
$("paste-form").addEventListener("submit", function (event) { event.preventDefault(); sendPaste(); });
function sendFiles(files) {
  var list = Array.prototype.slice.call(files || []), note = $("paste-note"), sent = 0, bad = [];
  if (!list.length) return;
  note.textContent = "Sending " + list.length + (list.length === 1 ? " file…" : " files…");
  list.forEach(function (file) {
    var reader = new FileReader();
    reader.onload = function () {
      var data = String(reader.result).split(",")[1] || "";
      api("/api/upload", { name: file.name, data: data }).catch(function (error) {
        bad.push(file.name + ": " + error.message);
      }).then(function () {
        sent += 1;
        if (sent < list.length) return;
        note.textContent = bad.length ? "Not saved: " + bad.join("; ")
                                      : "Saved to the inbox; filing runs in the background.";
        $("file-pick").value = "";
        loadRecent();
      });
    };
    reader.onerror = function () { bad.push(file.name + ": cannot be read"); reader.onload(); };
    reader.readAsDataURL(file);
  });
}
$("file-pick").addEventListener("change", function () { sendFiles($("file-pick").files); });
document.addEventListener("dragover", function (event) { event.preventDefault(); });
document.addEventListener("drop", function (event) {
  event.preventDefault();
  if (event.dataTransfer && event.dataTransfer.files.length) { go("inbox"); sendFiles(event.dataTransfer.files); }
});

/* ── topics ────────────────────────────────────────────────────────── */
function loadTopics() {
  api("/api/themes").then(function (rows) { state.themes = rows; }).catch(function () {});
  return api("/api/topics").then(function (rows) {
    state.topics = rows;
    rows.forEach(function (row) { row.key = row.name; });
    fillList($("topics"), rows, function (row) {
      return el("div", { title: row.line }, el("span", { "class": "name", text: row.name }),
                el("span", { "class": "rest", text: row.line }), el("span", { "class": "tag", text: String(row.items) }));
    }, function (row) { go("topics", row.name); }, state.selected, "No topics yet. Paste something in the Inbox.");
    if (state.selected) return loadTopic(state.selected);
    $("topic-name").textContent = "No topic selected"; setPage("topic", "");
    clear($("topic-docs")); $("topic-docs")._rows = []; $("topic-open").hidden = true;
    $("btn-rename").hidden = true; $("btn-move").hidden = true; $("topic-docs-head").hidden = true;
    $("btn-topic-ledger").hidden = true; $("btn-theme-run").hidden = true;
    fail("");
  }).catch(function (error) { fail(error.message); });
}
function loadTopic(name) {
  return api("/api/topic?name=" + encodeURIComponent(name)).then(function (topic) {
    $("topic-name").textContent = topic.name;
    setPage("topic", topic.text || "This topic has no page yet.");
    setOpen("topic-open", topic.text ? topic.path : "");
    $("btn-rename").hidden = false; $("btn-move").hidden = !topic.docs.length; $("topic-docs-head").hidden = false;
    $("btn-topic-ledger").hidden = false; $("btn-theme-run").hidden = !topic.docs.length;
    topic.docs.forEach(function (doc) { doc.key = doc.doc; });
    $("topic-docs")._enterOnly = true;
    fillList($("topic-docs"), topic.docs, function (doc) {
      return el("div", { title: doc.summary }, el("span", { "class": "name", text: doc.doc }),
                el("span", { "class": "rest", text: doc.summary }));
    }, function (doc) {
      if (doc.link) go("wiki", doc.link); else fail("This item is kept outside the vault: " + doc.doc);
    }, "", "No items in this topic.");
    fail("");
  }).catch(function (error) { fail(error.message); });
}
function setOpen(id, path) {
  var link = $(id);
  state.openPath = path || "";
  link.hidden = !path;
  if (path) link.setAttribute("href", "obsidian://open?path=" + encodeURIComponent(path));
}
function showPage(path, where) {
  if (path.indexOf("new:") === 0) {
    return api("/api/changes?minutes=" + newMinutes(path)).then(function (page) {
      setPage(where, page.text); setOpen(where + "-open", "");
      $("wiki-name").textContent = NEW.filter(function (n) { return n.path === path; }).map(function (n) { return n.name; })[0] || path;
      fail("");
    }).catch(function (error) { fail(error.message); });
  }
  return api("/api/page?path=" + encodeURIComponent(path)).then(function (page) {
    setPage(where, page.text);
    setOpen(where + "-open", page.path);
    if (where === "wiki") $("wiki-name").textContent = page.link || page.path;
    fail("");
  }).catch(function (error) {
    if (where === "wiki") { $("wiki-name").textContent = path; setPage("wiki", ""); setOpen("wiki-open", ""); }
    fail(error.message);
  });
}

/* ── hand corrections: a small sheet asks for one name ─────────────── */
var askDone = null;
function ask(label, hint, value, done, choices) {
  lastFocus = document.activeElement;
  $("ask-label").textContent = label; $("ask-hint").textContent = hint;
  var options = $("ask-topics");
  clear(options);
  (choices || state.topics.map(function (topic) { return topic.name; })).forEach(function (name) {
    options.appendChild(el("option", { value: name }));
  });
  askDone = done;
  $("ask").hidden = false; $("ask-input").value = value || ""; $("ask-input").focus(); $("ask-input").select();
}
$("ask-input").addEventListener("keydown", function (event) {
  if (event.key !== "Enter") return;
  event.preventDefault();
  var value = $("ask-input").value.trim(), done = askDone;
  if (!value) return;
  closeOverlays();
  if (done) done(value);
});
function markedDoc() {
  var box = $("topic-docs"), rows = box._rows || [];
  return state.view === "topics" && state.selected ? rows[box._active || 0] || null : null;
}
function moveItem() {
  var doc = markedDoc();
  if (!doc) return;
  ask("Move " + doc.doc + " to which topic?",
      "An existing topic or a new name. The item stays there: later syncs do not file it again.", "",
      function (topic) {
        startJob("/api/move", { doc: doc.doc, topic: topic }, "Move", function () { loadStatus(); route(); });
      });
}
function renameTopic() {
  var old = state.selected;
  if (state.view !== "topics" || !old) return;
  ask("Rename " + old + " to", "If the new name is already a topic, the two are merged.", old, function (name) {
    if (name === old) return;
    startJob("/api/rename", { old: old, "new": name }, "Rename", function () { loadStatus(); go("topics"); });
  });
}
function runTheme() {
  var topic = state.selected, names = state.themes.map(function (t) { return t.name; });
  if (state.view !== "topics" || !topic) return;
  if (!names.length) { fail("No themes yet: add [themes.<name>] to wiki.toml."); return; }
  ask("Which theme for " + topic + "?", "One of: " + names.join(", ") + ". The page opens in the Wiki view when it is written.",
      names.length === 1 ? names[0] : "", function (theme) {
        startJob("/api/run", { theme: theme, topic: topic }, "Theme " + theme, function (row) { go("wiki", row.detail); });
      }, names);
}
$("btn-theme-run").addEventListener("click", runTheme);
$("btn-move").addEventListener("click", moveItem);
$("btn-rename").addEventListener("click", renameTopic);

/* ── ledger: what the notes commit people to ───────────────────────── */
var KIND_NAMES = { ACTION: "Action item", DECISION: "Decision", QUESTION: "Open question", RISK: "Risk" };
function markedEntry() {
  var box = $("ledger"), rows = box._rows || [];
  return state.view === "ledger" ? rows[box._active || 0] || null : null;
}
function showEntry(row) {
  var box = $("entry-text");
  clear(box);
  $("btn-done").disabled = !row;
  $("entry-kind").textContent = row ? KIND_NAMES[row.kind] + (row.done ? ", done " + row.done_on : "") : "No entry marked";
  $("done-name").textContent = row && row.done ? "Reopen" : "Done";
  if (!row) return;
  box.appendChild(el("h2", { text: row.text }));
  var facts = el("ul");
  [["Owner", row.owner || "not named"], ["Due", row.due || "not given"], ["Topic", row.topic],
   ["In the wiki for", row.age_days + (row.age_days === 1 ? " day" : " days")]].forEach(function (pair) {
    facts.appendChild(el("li", {}, el("strong", { text: pair[0] + ": " }), document.createTextNode(pair[1])));
  });
  if (row.done_by) facts.appendChild(el("li", {}, el("strong", { text: "Settled by: " }),
    document.createTextNode(row.done_by + (row.done_how ? " (" + row.done_how + ")" : ""))));
  var source = el("li", {}, el("strong", { text: "Source: " }));
  if (row.link) source.appendChild(el("a", { href: "#/wiki/" + encodeURIComponent(row.link), text: row.link }));
  else source.appendChild(document.createTextNode(row.doc));
  facts.appendChild(source);
  box.appendChild(facts);
}
function loadLedger(keep) {
  return api("/api/ledger").then(function (rows) {
    var topic = state.selected, shown = rows.filter(function (row) {
      return (state.showDone || !row.done) && (!topic || row.topic === topic);
    });
    shown.forEach(function (row) { row.key = row.id; });
    var open = rows.filter(function (row) { return !row.done && (!topic || row.topic === topic); }).length;
    $("ledger-head").textContent = "Ledger" + (topic ? " of " + topic : "") + ": " + open + " open";
    $("all-name").textContent = state.showDone ? "Hide done" : "Show done";
    $("ledger")._onActive = showEntry;
    $("ledger")._enterOnly = true;
    fillList($("ledger"), shown, function (row) {
      var who = [row.owner, row.due].filter(Boolean).join(", ");
      return el("div", { title: row.text },
                el("span", { "class": "tag " + (row.done ? "ok" : (row.overdue || row.age_days > 7) ? "bad" : "wait"),
                             text: row.done ? "done" : row.overdue ? "overdue" : row.kind.toLowerCase() }),
                el("span", { "class": "what", text: row.text }),
                el("span", { "class": "tag who", text: who || (row.age_days + "d"), title: who }));
    }, function (row) { if (row.link) go("wiki", row.link); }, keep || "",
       topic ? "Nothing open in this topic." : "Nothing here yet. Entries are taken from notes when they are filed.");
    if (!shown.length) showEntry(null);
    fail("");
  }).catch(function (error) { fail(error.message); });
}
function toggleDone() {
  var row = markedEntry();
  if (!row) return;
  api("/api/done", { id: row.id, done: !row.done }).then(function () { loadLedger(row.id); })
    .catch(function (error) { fail(error.message); });
}
function toggleShowDone() { state.showDone = !state.showDone; loadLedger(); }
$("btn-done").addEventListener("click", toggleDone);
$("btn-all").addEventListener("click", toggleShowDone);
$("btn-topic-ledger").addEventListener("click", function () { go("ledger", state.selected); });

/* ── ask: the next steps of a role, and questions to the wiki ──────── */
var chat = { messages: [], waiting: false, since: 0, timer: 0, who: null, lastDone: null, draft: null };
try { chat.messages = JSON.parse(store("wiki-chat") || "[]"); } catch (e) { chat.messages = []; }
if (!Array.isArray(chat.messages)) chat.messages = [];
function saveChat() { store("wiki-chat", JSON.stringify(chat.messages.slice(-40))); }
function chatRole() { return state.view === "chat" ? state.selected : (store("wiki-role") || ""); }
function loadChat() {
  var role = state.selected;
  drawChat();
  api("/api/roles").then(function (rows) {
    var pick = $("role-pick"), known = false;
    clear(pick);
    rows.forEach(function (r) {
      var label = r.label + (r.kind === "role" ? " (role)" : "") + " · " + r.open + " open"
                + (r.overdue ? ", " + r.overdue + " overdue" : "");
      var option = el("option", { value: r.name, text: label });
      if (r.name.toLowerCase() === role.toLowerCase()) { option.selected = true; known = true; }
      pick.appendChild(option);
    });
    if (!known) {
      var extra = el("option", { value: role, text: role + " · nothing open" });
      extra.selected = true; pick.appendChild(extra);
    }
  }).catch(function (error) { fail(error.message); });
  return loadSteps();
}
function loadSteps(keep) {
  return api("/api/next?role=" + encodeURIComponent(state.selected)).then(function (data) {
    chat.who = data;
    data.steps.forEach(function (row) { row.key = row.id; });
    $("steps-head").textContent = "Next steps: " + data.open + " open" + (data.overdue ? ", " + data.overdue + " overdue" : "");
    $("chat-title").textContent = data.kind === "everyone" ? "Ask the wiki" : "Ask the wiki as " + data.label;
    $("steps")._enterOnly = true;
    fillList($("steps"), data.steps, function (row) {
      var who = data.kind === "owner" ? "" : row.owner;       // an owner's own list need not name them on every row
      return el("div", { title: row.text + " (" + row.topic + ")" },
                el("span", { "class": "tag " + (row.overdue ? "bad" : "wait"),
                             text: row.overdue ? "overdue" : row.kind.toLowerCase() }),
                el("span", { "class": "what", text: row.text }),
                el("span", { "class": "tag who", text: who || (row.due ? "" : row.topic), title: who || row.topic }),
                row.due ? el("span", { "class": "tag", text: row.due }) : null);
    }, function (row) { if (row.link) go("wiki", row.link); else fail("This note is kept outside the vault: " + row.doc); },
       keep || "", data.kind === "everyone" ? "Nothing is open. Entries are taken from notes when they are filed."
                                             : "Nothing is open for " + data.label + ".");
    drawChips();
    fail("");
  }).catch(function (error) { fail(error.message); });
}
$("role-pick").addEventListener("change", function () {
  store("wiki-role", $("role-pick").value);
  go("chat", $("role-pick").value);
});
function markedStep() {
  var box = $("steps"), rows = box._rows || [];
  return state.view === "chat" ? rows[box._active || 0] || null : null;
}
function stepDone() {
  var row = markedStep();
  if (!row) return;
  api("/api/done", { id: row.id, done: true }).then(function () {
    chat.lastDone = row;
    busy("Ticked off: " + row.text + ". " + showKeys("Mod+Z") + " puts it back.");
    loadSteps(); loadStatus();
  }).catch(function (error) { fail(error.message); });
}
function stepBack() {
  var row = chat.lastDone;
  if (!row) return;
  api("/api/done", { id: row.id, done: false }).then(function () {
    chat.lastDone = null; busy("Open again: " + row.text);
    loadSteps(row.id); loadStatus();
  }).catch(function (error) { fail(error.message); });
}
function askStep() {
  var row = markedStep();
  if (row) sendQuestion("What do the notes say about this, and what is the first thing to do: " + row.text);
}
function chipQuestions() {
  var who = chat.who || { kind: "everyone", overdue: 0 }, mine = who.kind === "owner";
  var out = [mine ? "What are my next steps?" : "What are the next steps?"];
  if (who.overdue) out.push(mine ? "What am I late on, and what does it hold up?" : "What is overdue, and who owns it?");
  out.push("What was decided recently?", "Which questions and risks are still open?");
  return out;
}
function drawChips() {
  var box = $("chat-chips");
  clear(box);
  chipQuestions().forEach(function (question) {
    var chip = el("button", { "class": "btn chip", type: "button", text: question });
    chip.addEventListener("click", function () { sendQuestion(question); });
    box.appendChild(chip);
  });
}
function linkCites(box, sources) {                           // a [2] in the answer opens the note it stands for
  var byNumber = {}, walker = document.createTreeWalker(box, NodeFilter.SHOW_TEXT), nodes = [], node;
  sources.forEach(function (s) { byNumber[s.n] = s; });
  while ((node = walker.nextNode())) nodes.push(node);
  nodes.forEach(function (node) {
    var text = node.nodeValue, re = /\[(\d+)\]/g, last = 0, m, parts = document.createDocumentFragment(), found = false;
    if (node.parentNode.tagName === "A") return;
    while ((m = re.exec(text))) {
      var source = byNumber[m[1]];
      if (!source || !source.link) continue;
      parts.appendChild(document.createTextNode(text.slice(last, m.index)));
      parts.appendChild(el("a", { href: "#/wiki/" + encodeURIComponent(source.link), title: source.label, text: m[0] }));
      last = re.lastIndex; found = true;
    }
    if (!found) return;
    parts.appendChild(document.createTextNode(text.slice(last)));
    node.parentNode.replaceChild(parts, node);
  });
}
function answerNode(message) {
  var box = el("div", { "class": "msg bot" }), body = el("div", { "class": "md" }), sources = message.sources || [];
  if (message.error) {
    body.appendChild(el("p", { "class": "bad", text: "The model did not answer: " + message.error }));
    if (sources.length) body.appendChild(el("p", { text: "This is what the wiki holds for the question:" }));
  } else { renderMarkdown(body, message.text || ""); linkCites(body, sources); }
  box.appendChild(body);
  var shown = message.error ? sources : sources.filter(function (s) { return (message.cited || []).indexOf(s.n) >= 0; });
  var uncited = !message.error && !shown.length && sources.length > 0;   // a small model may leave the [n] out
  if (uncited) shown = sources;
  if (shown.length) {
    var list = el("div", { "class": "cites" });
    if (uncited) list.appendChild(el("div", { text: "The answer names no sources. It was written from:" }));
    shown.forEach(function (s) {
      var line = el("div", {}, document.createTextNode("[" + s.n + "] "));
      line.appendChild(s.link ? el("a", { href: "#/wiki/" + encodeURIComponent(s.link), text: s.label })
                              : document.createTextNode(s.label));
      list.appendChild(line);
    });
    box.appendChild(list);
  }
  return box;
}
function drawWaiting() {
  var node = $("chat-wait"), seconds = Math.round((Date.now() - chat.since) / 1000);
  if (!node) return;
  node.textContent = chat.draft && chat.draft.text ? "Writing… " + seconds + " s."
    : "Reading the notes… " + seconds + " s. A model call can take a minute or more.";
}
function drawDraft() {                                       // the answer so far, while the model writes it
  var body = $("chat-draft"), log = $("chat-log");
  if (!body || !chat.draft) return;
  var atEnd = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
  clear(body); renderMarkdown(body, chat.draft.text);
  body.parentNode.hidden = !chat.draft.text;
  drawWaiting();
  if (atEnd) log.scrollTop = log.scrollHeight;               // follow the text unless the reader scrolled up
}
function readLines(response, each) {                         // one JSON value per line, handed on as it arrives
  var reader = response.body.getReader(), decoder = new TextDecoder(), rest = "";
  function take(text) {
    var lines = (rest + text).split("\n");
    rest = lines.pop();
    lines.forEach(function (line) { if (line.trim()) each(JSON.parse(line)); });
  }
  function step() {
    return reader.read().then(function (part) {
      if (part.done) { take(decoder.decode() + "\n"); return undefined; }
      take(decoder.decode(part.value, { stream: true }));
      return step();
    });
  }
  return step();
}
function drawChat() {
  var log = $("chat-log");
  clear(log);
  if (!chat.messages.length && !chat.waiting) {
    log.appendChild(el("div", { "class": "empty", text: "Ask anything about the notes, or pick a question below. "
      + "An answer cites the notes it comes from; the next steps on the left need no model." }));
  }
  chat.messages.forEach(function (message) {
    if (message.role !== "user") { log.appendChild(answerNode(message)); return; }
    var mine = el("div", { "class": "msg user" });
    if (message.as) mine.appendChild(el("span", { "class": "as", text: "as " + message.as }));
    mine.appendChild(document.createTextNode(message.text));
    log.appendChild(mine);
  });
  if (chat.waiting) {
    log.appendChild(el("div", { "class": "msg bot", hidden: "" }, el("div", { "class": "md", id: "chat-draft" })));
    log.appendChild(el("div", { "class": "msg bot ui-muted", id: "chat-wait" }));
    drawDraft(); drawWaiting();
  }
  if (chat.waiting) log.setAttribute("aria-busy", "true"); else log.removeAttribute("aria-busy");
  log.scrollTop = log.scrollHeight;
  $("btn-ask").disabled = chat.waiting;
  $("btn-chat-new").disabled = chat.waiting || !chat.messages.length;
}
function sendQuestion(text) {
  text = (text === undefined ? $("chat-text").value : text).trim();
  if (!text) { $("chat-text").focus(); return; }
  if (chat.waiting) { fail("Wait: the last question is still being answered."); return; }
  var history = chat.messages.filter(function (m) { return m.text; }).slice(-6).map(function (m) {
    return { role: m.role, text: m.text };
  });
  var who = chat.who && chat.who.kind !== "everyone" ? chat.who.label : "";
  chat.messages.push({ role: "user", text: text, as: who });
  $("chat-text").value = "";
  chat.waiting = true; chat.since = Date.now(); fail("");
  saveChat(); drawChat();
  chat.timer = setInterval(drawWaiting, 1000);
  var draft = chat.draft = { role: "assistant", text: "", error: "", cited: [], sources: [] }, ended = false;
  fetch("/api/chat/stream", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: text, role: chatRole(), history: history }) }).then(function (response) {
    if (!response.ok) {
      return response.json().then(function (data) { throw new Error(data.error || ("request failed: " + response.status)); });
    }
    return readLines(response, function (event) {
      if (event.type === "sources") {
        draft.sources = event.sources.map(function (s) { return { n: s.n, label: s.label, link: s.link }; });
      } else if (event.type === "text") { draft.text += event.text; drawDraft(); }
      else if (event.type === "done") { draft.text = event.answer; draft.error = event.error; draft.cited = event.cited; ended = true; }
    });
  }).then(function () {
    if (!ended) throw new Error("the answer stopped before its end");
  }).catch(function (error) { draft.text = ""; draft.error = error.message; }).then(function () {
    chat.messages.push(draft);
    chat.waiting = false; chat.draft = null; clearInterval(chat.timer);
    saveChat(); drawChat();
  });
}
function newChat() {
  if (chat.waiting) return;
  chat.messages = []; saveChat(); drawChat(); $("chat-text").focus();
}
$("chat-form").addEventListener("submit", function (event) { event.preventDefault(); sendQuestion(); });
$("chat-text").addEventListener("keydown", function (event) {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); sendQuestion(); }
});
$("btn-chat-new").addEventListener("click", newChat);

/* ── wiki reader ───────────────────────────────────────────────────── */
function loadPages() {
  return api("/api/pages").then(function (rows) {
    rows = NEW.map(function (n) { return { path: n.path, name: n.name, kind: "new" }; }).concat(rows);
    rows.forEach(function (row) { row.key = row.path; });
    var wanted = state.selected, shown = wanted;
    if (wanted && wanted.indexOf("new:") !== 0 && wanted.slice(-3) !== ".md") shown = wanted + ".md";
    if (!wanted && rows.length) { wanted = shown = rows[0].path; }
    fillList($("pages"), rows, function (row) {
      return el("div", { title: row.path }, el("span", { "class": "tag", text: row.kind }),
                el("span", { "class": "name", text: row.name }));
    }, function (row) { go("wiki", row.path); }, shown, "No pages yet. Press s to sync.");
    if (wanted) return showPage(wanted, "wiki");
    $("wiki-name").textContent = "No page selected"; setPage("wiki", ""); setOpen("wiki-open", "");
    fail("");
  }).catch(function (error) { fail(error.message); });
}

/* ── actions ───────────────────────────────────────────────────────── */
function currentAction() {
  return state.actions.filter(function (a) { return a.name === state.selected; })[0] || null;
}
function loadActions() {
  return api("/api/actions").then(function (rows) {
    rows.unshift({ name: ADHOC, goal: "Type any goal, and a role if you like; the answer is a cited page.",
                   role: "", params: ["goal", "role", "days"], adhoc: true });
    state.actions = rows;
    rows.forEach(function (row) { row.key = row.name; });
    fillList($("actions"), rows, function (row) {
      return el("div", { title: row.goal }, el("span", { "class": "name", text: row.name }),
                el("span", { "class": "rest", text: row.goal }));
    }, function (row) { go("actions", row.name); }, state.selected, "No actions in wiki.toml yet.");
    var action = currentAction(), params = $("action-params");
    clear(params);
    $("action-name").textContent = action ? action.name : "No action selected";
    $("action-goal").textContent = action ? (action.role ? "As " + action.role + ": " : "") + action.goal
      + (action.days ? " (only what was filed in the last " + action.days + (action.days === 1 ? " day)" : " days)") : "") : "";
    $("btn-run").disabled = !action || !!state.running;
    if (!state.running) { $("action-note").textContent = ""; }
    (action ? action.params : []).forEach(function (name) {
      var input = el("input", { id: "param-" + name, "data-param": name });
      var label = !action.adhoc || name === "goal" ? name
                : name === "role" ? "role (optional)" : "only the last N days (optional)";
      params.appendChild(el("div", { "class": "field" }, el("label", { "for": "param-" + name, text: label }), input));
    });
    fail("");
  }).catch(function (error) { fail(error.message); });
}
function runAction() {
  var action = currentAction();
  if (!action || state.running) return;
  var params = {}, missing = null;
  document.querySelectorAll("#action-params input").forEach(function (input) {
    params[input.dataset.param] = input.value;
    var optional = action.adhoc && input.dataset.param !== "goal";
    if (!input.value.trim() && !missing && !optional) missing = input;
  });
  if (missing) { $("action-note").textContent = "Fill in: " + missing.dataset.param; missing.focus(); return; }
  $("action-note").textContent = "Running… a model call can take a minute or more.";
  $("btn-run").disabled = true;
  var body = action.adhoc ? { goal: params.goal, role: params.role, days: params.days }
                          : { name: action.name, params: params };
  api("/api/run", body).then(function (started) {
    state.running = started.key;
    waitForRun(started.key);
  }).catch(function (error) { $("action-note").textContent = "Not started: " + error.message; $("btn-run").disabled = false; });
}
function waitForRun(key) {
  api("/api/recent").then(function (rows) {
    var row = rows.filter(function (r) { return r.key === key; })[0];
    if (row && row.status === "running") { setTimeout(function () { waitForRun(key); }, 1000); return; }
    state.running = ""; $("btn-run").disabled = !currentAction();
    if (!row) { $("action-note").textContent = "The run is no longer listed."; return; }
    if (row.status === "failed") { $("action-note").textContent = "Failed: " + row.detail; return; }
    $("action-note").textContent = "Page written: " + row.detail;
    showPage(row.detail, "action");
  }).catch(function (error) { state.running = ""; $("btn-run").disabled = false; fail(error.message); });
}
$("btn-run").addEventListener("click", runAction);

/* ── status bar, theme ─────────────────────────────────────────────── */
function loadStatus() {
  return api("/api/status").then(function (s) {
    $("vault").textContent = s.vault;
    $("st-counts").textContent = s.topics + " topics · " + s.items + " items · " + s.pending + " waiting";
    $("st-sync").textContent = s.last_sync ? "last sync " + s.last_sync.replace("T", " ") : "not synced yet";
    return api("/api/roles");
  }).then(function (rows) {
    var all = rows[0] || { open: 0, overdue: 0 }, late = $("st-late");
    late.hidden = !all.open;
    late.className = all.overdue ? "late" : "";
    late.textContent = all.overdue ? all.overdue + " overdue of " + all.open + " open steps" : all.open + " open steps";
  }).catch(function (error) { fail(error.message); });
}
function refresh() { loadStatus(); route(); }
function setTheme(dark) {
  if (dark) document.documentElement.setAttribute("data-theme", "dark");
  else document.documentElement.removeAttribute("data-theme");
  $("theme-name").textContent = dark ? "Light" : "Dark";
}
function switchTheme() {
  var dark = document.documentElement.getAttribute("data-theme") !== "dark";
  setTheme(dark); store("ui-theme", dark ? "dark" : "light");
}
setTheme(document.documentElement.getAttribute("data-theme") === "dark");
$("btn-theme").addEventListener("click", switchTheme);

/* ── one command list feeds the hotkeys, the palette and the sheet ─── */
var COMMANDS = [
  { id: "go-inbox", title: "Go to Inbox", keys: "Alt+1", run: function () { go("inbox"); } },
  { id: "go-topics", title: "Go to Topics", keys: "Alt+2", run: function () { go("topics"); } },
  { id: "go-actions", title: "Go to Actions", keys: "Alt+3", run: function () { go("actions"); } },
  { id: "go-wiki", title: "Go to Wiki: index, filing log, topic and action pages", keys: "Alt+4",
    run: function () { go("wiki"); } },
  { id: "go-new", title: "Go to what is new since my last visit", keys: "Alt+6",
    run: function () { go("wiki", "new:visit"); } },
  { id: "go-ledger", title: "Go to Ledger: action items, decisions, open questions, risks", keys: "Alt+5",
    run: function () { go("ledger"); } },
  { id: "go-chat", title: "Go to Ask: next steps for a role, and questions to the wiki", keys: "Alt+7",
    run: function () { go("chat", chatRole()); } },
  { id: "ask-focus", title: "Ask: put the cursor in the question box", keys: "/",
    run: function () { goFocus("chat", chatRole(), "chat-text"); } },
  { id: "ask-send", title: "Ask: send the question", keys: "Mod+Enter", when: "chat", run: function () { sendQuestion(); } },
  { id: "ask-step", title: "Ask: ask about the marked step", keys: "q", when: "chat",
    ready: function () { return !!markedStep() && !chat.waiting; }, run: askStep },
  { id: "step-done", title: "Ask: tick the marked step off", keys: "x", when: "chat",
    ready: function () { return !!markedStep(); }, run: stepDone },
  { id: "step-back", title: "Ask: put the last ticked step back", keys: "Mod+Z", when: "chat",
    ready: function () { return !!chat.lastDone; }, run: stepBack },
  { id: "pick-role", title: "Ask: choose whose next steps to show", keys: "w",
    run: function () { goFocus("chat", chatRole(), "role-pick"); } },
  { id: "new-chat", title: "Ask: start a new conversation", keys: "Alt+0", when: "chat",
    ready: function () { return !chat.waiting && chat.messages.length > 0; }, run: newChat },
  { id: "filter-list", title: "Filter the list of this view", keys: "f",
    ready: function () { return !!FILTERS[state.view]; }, run: focusFilter },
  { id: "run-theme", title: "Topics: turn a theme on the shown topic (meeting prep, brief, handover)", keys: "p",
    when: "topics", ready: function () { return !!state.selected; }, run: runTheme },
  { id: "topic-ledger", title: "Topics: show the ledger of the shown topic", keys: "l", when: "topics",
    ready: function () { return !!state.selected; }, run: function () { go("ledger", state.selected); } },
  { id: "toggle-done", title: "Ledger: tick the marked entry off, or reopen it", keys: "x", when: "ledger",
    ready: function () { return !!markedEntry(); }, run: toggleDone },
  { id: "show-done", title: "Ledger: show or hide entries that are done", keys: "a", when: "ledger",
    run: toggleShowDone },
  { id: "sync-now", title: "Sync: file everything that is waiting", keys: "s", run: syncNow },
  { id: "move-item", title: "Topics: move the marked item to another topic", keys: "m", when: "topics",
    ready: function () { return !!markedDoc(); }, run: moveItem },
  { id: "rename-topic", title: "Topics: rename or merge the shown topic", keys: "e", when: "topics",
    ready: function () { return !!state.selected; }, run: renameTopic },
  { id: "toggle-raw", title: "Switch between the formatted page and its Markdown text", keys: "v", run: toggleRaw },
  { id: "new-paste", title: "Paste: put the cursor in the text box", keys: "n",
    run: function () { goFocus("inbox", "", "paste-text"); } },
  { id: "add-files", title: "Inbox: add text files (.txt, .md, .vtt)", keys: "u",
    run: function () { go("inbox"); $("file-pick").click(); } },
  { id: "send-paste", title: "Paste: send the text", keys: "Mod+Enter", when: "inbox", run: sendPaste },
  { id: "undo-paste", title: "Paste: put the last sent text back", keys: "Mod+Z", when: "inbox",
    ready: function () { return !!state.lastPaste && !$("paste-text").value; }, run: undoPaste },
  { id: "run-action", title: "Actions: run the selected action", keys: "Mod+Enter", when: "actions", run: runAction },
  { id: "open-obsidian", title: "Open the shown page in Obsidian", keys: "o",
    run: function () { if (state.openPath) location.href = "obsidian://open?path=" + encodeURIComponent(state.openPath); } },
  { id: "refresh", title: "Refresh", keys: "r", run: refresh },
  { id: "theme", title: "Switch between light and dark", keys: "t", run: switchTheme },
  { id: "palette", title: "Show the command palette", keys: "Mod+K", run: openPalette },
  { id: "keys", title: "Show the shortcuts", keys: "?", run: openKeys },
  { id: "next-region", title: "Move the keyboard to the next region", keys: "F6", run: function () { cycleRegion(1); } },
  { id: "prev-region", title: "Move the keyboard to the previous region", keys: "Shift+F6",
    run: function () { cycleRegion(-1); } }
];
function usable(command) {
  return (!command.when || command.when === state.view) && (!command.ready || command.ready());
}
function runCommand(command) {
  var used = JSON.parse(store("wiki-commands") || "[]").filter(function (id) { return id !== command.id; });
  used.unshift(command.id);
  store("wiki-commands", JSON.stringify(used.slice(0, 20)));
  command.run();
}
function keysOf(event) {
  var key = event.key.length === 1 ? event.key.toUpperCase() : event.key;
  if (event.altKey && /^Digit\d$/.test(event.code)) key = event.code.slice(5);
  var parts = [];
  if (event.metaKey || event.ctrlKey) parts.push("Mod");
  if (event.altKey) parts.push("Alt");
  if (event.shiftKey && (key.length > 1 || parts.length)) parts.push("Shift");
  parts.push(key);
  return parts.join("+");
}
function typing(target) {
  return target && (target.tagName === "TEXTAREA" || target.tagName === "INPUT" || target.tagName === "SELECT"
                    || target.isContentEditable);
}
document.addEventListener("keydown", function (event) {
  if (event.key === "Escape") { if (closeOverlays()) event.preventDefault(); return; }
  if (!$("palette").hidden) { paletteKey(event); return; }
  if (!$("keys").hidden || !$("ask").hidden) return;
  var pressed = keysOf(event), plain = pressed.indexOf("+") < 0 && pressed.length === 1;
  if (plain && typing(event.target)) return;
  for (var i = 0; i < COMMANDS.length; i++) {
    var command = COMMANDS[i], want = command.keys.length === 1 ? command.keys.toUpperCase() : command.keys;
    if (want === pressed && usable(command)) { event.preventDefault(); runCommand(command); return; }
  }
});
function cycleRegion(step) {
  var regions = Array.prototype.slice.call(document.querySelectorAll("[data-ui-region]"));
  var at = regions.findIndex(function (r) { return r.contains(document.activeElement); });
  regions[(at + step + regions.length) % regions.length].focus();
}

/* ── palette and shortcut sheet ────────────────────────────────────── */
var lastFocus = null;
function paletteRows(filter) {
  var used = JSON.parse(store("wiki-commands") || "[]");
  var words = filter.toLowerCase().split(/\s+/).filter(Boolean);
  return COMMANDS.filter(usable).filter(function (c) {
    return c.id !== "palette" && words.every(function (w) { return c.title.toLowerCase().indexOf(w) >= 0; });
  }).map(function (c, i) {
    var rank = used.indexOf(c.id);
    return { key: c.id, command: c, order: rank < 0 ? 100 + i : rank };
  }).sort(function (a, b) { return a.order - b.order; });
}
function commandRow(row) {
  var keys = el("span", { "class": "keys" }, el("span", { "class": "ui-kbd", text: showKeys(row.command.keys) }));
  return el("div", {}, el("span", { text: row.command.title }), keys);
}
function drawPalette() {
  fillList($("palette-list"), paletteRows($("palette-input").value), commandRow, function (row) {
    closeOverlays(); runCommand(row.command);
  }, "", "No command matches.");
}
function openPalette() {
  lastFocus = document.activeElement;
  $("palette").hidden = false; $("palette-input").value = ""; drawPalette(); $("palette-input").focus();
}
function paletteKey(event) {
  var box = $("palette-list");
  if (["ArrowDown", "ArrowUp", "Home", "End", "Enter"].indexOf(event.key) >= 0 && (event.key.indexOf("Arrow") === 0 || event.key === "Enter")) {
    listKey({ key: event.key, currentTarget: box, preventDefault: function () { event.preventDefault(); } });
  }
}
$("palette-input").addEventListener("input", drawPalette);
function openKeys() {
  lastFocus = document.activeElement;
  var rows = COMMANDS.map(function (c) { return { key: c.id, command: c }; });
  fillList($("keys-list"), rows, commandRow, null, "", "");
  $("keys").hidden = false; $("keys-list").setAttribute("tabindex", "0"); $("keys-list").focus();
}
function closeOverlays() {
  var open = !$("palette").hidden || !$("keys").hidden || !$("ask").hidden;
  $("palette").hidden = true; $("keys").hidden = true; $("ask").hidden = true;
  if (open && lastFocus && lastFocus.focus) lastFocus.focus();
  return open;
}
["palette", "keys", "ask"].forEach(function (id) {
  $(id).addEventListener("mousedown", function (event) { if (event.target === $(id)) closeOverlays(); });
});
$("btn-palette").addEventListener("click", openPalette);
$("btn-keys").addEventListener("click", openKeys);
document.querySelectorAll("[data-keys]").forEach(function (node) { node.textContent = showKeys(node.dataset.keys); });

/* ── start: the frame is already on screen; data fills in ──────────── */
route();
loadStatus();
setInterval(loadStatus, 15000);
</script>
</body>
</html>
"""
