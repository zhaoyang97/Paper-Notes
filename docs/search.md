---
title: 搜索
search:
  exclude: true
hide:
  - toc
  - navigation
---

<h1 class="pn-search-heading">搜索</h1>

<div id="pn-search-root">
  <div class="pn-search-bar-wrap">
    <div class="pn-search-bar">
      <svg class="pn-search-bar__icon" viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M9.5 3A6.5 6.5 0 0 1 16 9.5c0 1.61-.59 3.09-1.56 4.23l.27.27h.79l5 5-1.5 1.5-5-5v-.79l-.27-.27A6.516 6.516 0 0 1 9.5 16 6.5 6.5 0 0 1 3 9.5 6.5 6.5 0 0 1 9.5 3m0 2C7 5 5 7 5 9.5S7 14 9.5 14 14 12 14 9.5 12 5 9.5 5Z"/></svg>
      <input id="pn-search-input" type="search" autocomplete="off" autocapitalize="off" spellcheck="false" placeholder="搜索论文标题、方法名或关键词（支持中英文，如 diffusion、注意力机制）…" aria-label="搜索论文笔记">
      <button type="button" id="pn-search-clear-input" class="pn-search-clear-input" aria-label="清空搜索词" hidden>&times;</button>
      <kbd class="pn-search-bar__kbd" aria-hidden="true">/</kbd>
    </div>
    <button type="button" id="pn-filter-toggle" class="pn-filter-toggle" aria-expanded="false" aria-controls="pn-search-sidebar">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M6 13h12v-2H6m-3-5v2h18V6M10 18h4v-2h-4v2Z"/></svg>
      <span>筛选</span>
      <span id="pn-filter-toggle-badge" class="pn-filter-toggle__badge" hidden></span>
    </button>
  </div>

  <div id="pn-active-filters" class="pn-active-filters" hidden></div>

  <div class="pn-search-layout">
    <aside id="pn-search-sidebar" class="pn-search-sidebar" aria-label="搜索筛选">
      <div id="pn-search-box" class="pn-search-refine">
        <div class="pn-search-venues">
          <div class="pn-search-venue-heading">
            <span>会议范围</span>
            <div class="pn-filter-actions">
              <button type="button" id="pn-venues-select-all" class="pn-filter-action">全选</button>
              <button type="button" id="pn-venues-clear-all" class="pn-filter-action">清除全选</button>
            </div>
          </div>
          <fieldset id="pn-search-conference-filter" aria-label="按会议筛选" disabled>
            <legend>会议</legend>
            <div id="pn-search-conferences"></div>
          </fieldset>
        </div>
        <fieldset id="pn-search-area" disabled>
          <div class="pn-area-heading">
            <legend>研究领域</legend>
            <div class="pn-filter-actions">
              <button type="button" class="pn-filter-action pn-area-select-all">全选</button>
              <button type="button" class="pn-filter-action pn-area-clear">清除全选</button>
              <button type="button" class="pn-filter-action pn-area-toggle-all">全部展开</button>
            </div>
          </div>
          <input type="search" id="pn-area-filter-input" class="pn-area-filter-input" placeholder="快速定位子领域…" aria-label="过滤研究领域" autocomplete="off" spellcheck="false">
          <div class="pn-area-help">大类勾选可全选子领域；数字为所选会议中的论文数。</div>
          <div class="pn-area-groups"></div>
        </fieldset>
      </div>
    </aside>

    <section class="pn-search-main" aria-label="搜索结果">
      <div class="pn-results-toolbar">
        <div id="pn-search-status" role="status" aria-live="polite"></div>
        <div id="pn-sort-wrap" class="pn-sort-wrap" hidden>
          <label for="pn-sort-select" class="pn-sort-label">排序</label>
          <select id="pn-sort-select" class="pn-sort-select" aria-label="排序方式">
            <option value="relevance">相关度优先</option>
            <option value="newest">最新会议优先</option>
          </select>
        </div>
      </div>
      <div id="pn-search-empty-guide" class="pn-empty-guide" hidden></div>
      <ol id="pn-search-results"></ol>
    </section>
  </div>
</div>
