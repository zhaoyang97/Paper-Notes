/* Full-page search results for paper-notes.
 *
 * Loaded on every page via `extra_javascript`, but only activates on the
 * dedicated /search/ page (detected by the #pn-search-root container). It
 * reuses the slimmed `search/search_index.json` we already ship (title +
 * keywords + tags after hooks/slim_search_index.py), so no lunr.js and no
 * Material search worker are involved — the scoring is a small, predictable,
 * CJK-aware token overlap that we fully control.
 *
 * Why a custom scorer instead of lunr: the corpus fields are short (title +
 * ~5 keywords), so weighted token coverage + a title-substring bonus ranks
 * better and more predictably than BM25's length-normalisation (which the
 * dropdown UI already has to fight with a client-side re-rank).
 */
(function () {
  "use strict";

  var LANG =
    (document.documentElement.lang || "zh").toLowerCase().indexOf("en") === 0
      ? "en"
      : "zh";

  var T = {
    zh: {
      placeholder: "搜索论文标题、方法名或关键词（支持中英文，如 diffusion、注意力机制）…",
      loading: "正在加载搜索索引…",
      empty: "输入关键词开始搜索（匹配标题 + 关键词）",
      none: "没有找到匹配的笔记。",
      count: function (n, from, to, page, pages) {
        return pages > 1
          ? "找到 " + n + " 条结果（第 " + from + "-" + to + " 条 / 共 " + pages + " 页）"
          : "找到 " + n + " 条结果";
      },
      deep: function (q) {
        return "在 Bing 上全文深搜「" + q + "」";
      },
      failed: "搜索索引加载失败，请稍后重试。",
      prev: "上一页",
      next: "下一页",
      allConferences: "全部会议",
      expandAll: "全部展开",
      collapseAll: "全部收起",
      clearAll: "重置全部",
      recentTitle: "最近搜索",
      hotTitle: "热门主题速查",
      tipsTitle: "搜索小技巧",
      tips: [
        "支持中英文混合或同义词扩展，例如搜「扩散模型」会自动召回 diffusion。",
        "直接粘贴论文完整标题可精准定位到对应笔记。",
        "左侧可先按会议缩小范围，再用大类或子领域组合筛选，无需输入关键词也能直接浏览。",
        "在任意页面按 / 键可快速进入搜索，点击结果中的关键词或领域标签可立即切换检索。"
      ],
      hotQueries: ["diffusion", "reasoning", "agent", "3DGS", "multimodal", "RLHF", "video generation", "robotics"]
    },
    en: {
      placeholder: "Search titles, methods, or keywords (e.g. diffusion, reasoning, 3DGS)…",
      loading: "Loading search index…",
      empty: "Type a keyword to search (matches title + keywords)",
      none: "No matching notes found.",
      count: function (n, from, to, page, pages) {
        return pages > 1
          ? n + " results (showing " + from + "-" + to + " of page " + page + "/" + pages + ")"
          : n + " results";
      },
      deep: function (q) {
        return "Full-text search \u201C" + q + "\u201D on Bing";
      },
      failed: "Failed to load the search index. Please try again later.",
      prev: "Previous",
      next: "Next",
      allConferences: "All conferences",
      expandAll: "Expand all",
      collapseAll: "Collapse all",
      clearAll: "Reset all",
      recentTitle: "Recent searches",
      hotTitle: "Popular topics",
      tipsTitle: "Search tips",
      tips: [
        "Paste an exact paper title to jump straight to its note.",
        "Combine conference checkboxes and research field groups on the left — you can browse without typing a query.",
        "Press / anywhere on the site to open or focus search.",
        "Click any keyword chip or field badge in the results to refine your search."
      ],
      hotQueries: ["diffusion", "reasoning", "agent", "3DGS", "multimodal", "RLHF", "video generation", "robotics"]
    }
  }[LANG];

  var DISTINCTIONS = {
    "best-paper": "Best Paper",
    "best-student-paper": "Best Student Paper",
    "best-paper-runner-up": "Best Paper Runner-up",
    "best-social-impact-paper": "Best Social Impact Paper",
    "best-resource-paper": "Best Resource Paper",
    "best-theme-paper": "Best Theme Paper",
    "honorable-mention": "Honorable Mention",
    "outstanding-paper": "Outstanding Paper",
    oral: "Oral",
    spotlight: "Spotlight",
    highlight: "Highlight",
    "sac-highlight": "SAC Highlight"
  };

  var PAGE_SIZE = 50;
  var MAX_PAGE_LINKS = 7;
  var RECENT_KEY = "pn_recent_searches_" + LANG;
  var docsCache = null; // pre-tokenised docs, built once per page load
  var conferenceNames = [];
  var building = false;
  var waiters = [];
  var globalShortcutBound = false;

  function loadRecent() {
    try {
      var raw = localStorage.getItem(RECENT_KEY);
      var arr = raw ? JSON.parse(raw) : [];
      return Array.isArray(arr) ? arr.filter(function (s) { return typeof s === "string" && s.trim(); }).slice(0, 6) : [];
    } catch (e) {
      return [];
    }
  }

  function saveRecent(q) {
    q = (q || "").trim();
    if (q.length < 2) return;
    try {
      var arr = loadRecent().filter(function (item) { return item.toLowerCase() !== q.toLowerCase(); });
      arr.unshift(q);
      localStorage.setItem(RECENT_KEY, JSON.stringify(arr.slice(0, 6)));
    } catch (e) {}
  }

  function bindGlobalShortcut() {
    if (globalShortcutBound) return;
    globalShortcutBound = true;
    document.addEventListener("keydown", function (e) {
      if (e.key !== "/" || e.ctrlKey || e.metaKey || e.altKey) return;
      var active = document.activeElement;
      if (active && (active.tagName === "INPUT" || active.tagName === "TEXTAREA" || active.tagName === "SELECT" || active.isContentEditable)) {
        return;
      }
      var input = document.getElementById("pn-search-input");
      if (input) {
        e.preventDefault();
        input.focus();
        input.select();
        return;
      }
      var link = document.querySelector(".pn-header-search");
      if (link && link.href) {
        e.preventDefault();
        location.href = link.href;
      }
    });
  }

  function base() {
    var i = location.pathname.indexOf("/search/");
    return i >= 0 ? location.pathname.slice(0, i + 1) : "/";
  }

  function expand(q) {
    // Reuse the bilingual (中↔英) expansion dictionary from overrides/main.html
    // when available to match related terms across languages.
    try {
      return typeof window.__pnExpand === "function" ? window.__pnExpand(q) : q;
    } catch (e) {
      return q;
    }
  }

  // CJK-aware tokenizer: Latin tokens (len >= 2) + CJK unigrams & bigrams.
  // Applied identically at index time and query time so the two are consistent.
  function tokenize(s) {
    if (!s) return [];
    s = s.toLowerCase().replace(/\$[^$]*\$/g, " ").replace(/\u200b/g, " ");
    var parts = s.split(/[^a-z0-9\u4e00-\u9fff]+/);
    var out = [];
    for (var i = 0; i < parts.length; i++) {
      var p = parts[i];
      if (!p) continue;
      if (/[\u4e00-\u9fff]/.test(p)) {
        var buf = "";
        for (var j = 0; j < p.length; j++) {
          var ch = p.charAt(j);
          if (ch >= "\u4e00" && ch <= "\u9fff") {
            if (buf) {
              if (buf.length >= 2) out.push(buf);
              buf = "";
            }
            out.push(ch); // unigram
            var nx = p.charAt(j + 1);
            if (nx >= "\u4e00" && nx <= "\u9fff") out.push(ch + nx); // bigram
          } else {
            buf += ch;
          }
        }
        if (buf && buf.length >= 2) out.push(buf);
      } else if (p.length >= 2) {
        out.push(p);
      }
    }
    return out;
  }

  function addTokens(map, text, weight) {
    var toks = tokenize(text);
    for (var i = 0; i < toks.length; i++) {
      var t = toks[i];
      if (!map[t] || map[t] < weight) map[t] = weight;
    }
  }

  // Site taxonomy labels; unknown historical slugs fall back to readable names.
  var AREA_LABELS = {
    "3d_vision": "3D 视觉",
    "3d_reconstruction": "重建与渲染",
    "3d_generation": "3D 生成与编辑",
    "3d_understanding": "3D 表示与场景理解",
    "depth_stereo": "深度、法线与立体",
    "localization_slam": "几何匹配与定位",
    "aigc_detection": "AIGC 检测",
    "anomaly_detection": "异常检测",
    "audio_speech": "音频/语音",
    "autonomous_driving": "自动驾驶",
    "causal_inference": "因果推理",
    "code_intelligence": "代码智能",
    "computational_biology": "计算生物",
    "dialogue": "对话系统",
    "earth_science": "地球科学",
    "federated_learning": "联邦学习",
    "graph_learning": "图学习",
    "hallucination": "幻觉检测",
    "human_understanding": "人体理解",
    "image_generation": "图像生成",
    "image_restoration": "图像恢复",
    "information_retrieval": "信息检索/RAG",
    "interpretability": "可解释性",
    "knowledge_editing": "知识编辑",
    "learning_theory": "学习理论",
    "llm_agent": "LLM Agent",
    "llm_alignment": "对齐 / RLHF",
    "llm_efficiency": "LLM 效率",
    "llm_evaluation": "LLM 评测",
    "llm_nlp": "LLM 其他",
    "llm_pretraining": "预训练",
    "llm_reasoning": "LLM Reasoning",
    "llm_safety": "安全",
    "medical_imaging": "医学图像",
    "medical_nlp": "医疗 LLM",
    "model_compression": "模型压缩",
    "moe": "MoE / 混合专家",
    "multilingual_mt": "多语言/翻译",
    "multimodal_vlm": "多模态 VLM",
    "vlm_reasoning": "VLM Reasoning",
    "vlm_efficiency": "VLM Efficiency",
    "nlp_understanding": "NLP 理解",
    "nlp_generation": "文本生成",
    "object_detection": "目标检测",
    "optimization": "优化/理论",
    "others": "其他",
    "physics": "物理/科学计算",
    "recommender": "推荐系统",
    "reinforcement_learning": "强化学习",
    "remote_sensing": "遥感",
    "robotics": "机器人/具身智能",
    "scientific_computing": "科学计算",
    "segmentation": "语义分割",
    "self_supervised": "自监督/表示学习",
    "signal_comm": "信号/通信",
    "social_computing": "社会计算",
    "time_series": "时间序列",
    "video_generation": "视频生成",
    "video_understanding": "视频理解",
    "active_learning": "主动学习",
    "ai_for_science": "AI 科学研究",
    "financial_nlp": "金融 NLP",
    "information_extraction": "信息抽取",
    "ai_safety": "AI 安全",
    "bayesian_learning": "贝叶斯学习",
    "benchmarks": "基准评测",
    "combinatorial_optimization": "组合优化",
    "distributed_training": "分布式训练",
    "game_theory": "博弈论",
    "generative_model": "时间序列生成",
    "generative_models": "生成模型",
    "healthcare": "医疗健康",
    "knowledge_graph": "知识图谱",
    "materials_science": "材料科学",
    "neural_networks": "神经网络",
    "neuroscience": "神经科学",
    "quantum_computing": "量子计算",
    "representation_learning": "表示学习",
    "tabular": "表格数据学习"
  };

  function prettyArea(a) {
    if (Object.prototype.hasOwnProperty.call(AREA_LABELS, a)) return AREA_LABELS[a];
    return a.replace(/[_-]+/g, " ").replace(/\b\w/g, function (c) {
      return c.toUpperCase();
    });
  }

  function prettyConference(conference) {
    return conference.replace(/(\D)(\d{4})$/, "$1 $2");
  }

  function conferenceParts(conference) {
    var match = /^(.*?)(\d{4})$/.exec(conference);
    return {
      name: match ? match[1] : conference,
      year: match ? parseInt(match[2], 10) : 0
    };
  }

  function siteConferenceOrder() {
    // Homepage cards and primary navigation share the same generated order.
    var links = document.querySelectorAll(".md-sidebar--primary a[href]");
    var siteBase = base();
    var seen = Object.create(null);
    var order = [];
    for (var i = 0; i < links.length; i++) {
      try {
        var pathname = new URL(links[i].href, location.href).pathname;
        if (pathname.indexOf(siteBase) !== 0) continue;
        var conference = pathname.slice(siteBase.length).replace(/\/+$/, "");
        if (!/^[a-z]+\d{4}$/i.test(conference) || seen[conference]) continue;
        seen[conference] = true;
        order.push(conference);
      } catch (e) {}
    }
    return order;
  }

  function conferenceInputs(filter) {
    return filter.querySelectorAll("input[data-conference]");
  }

  function selectedConferences(filter) {
    var inputs = conferenceInputs(filter);
    var selected = [];
    for (var i = 0; i < inputs.length; i++) {
      if (inputs[i].checked) selected.push(inputs[i].getAttribute("data-conference"));
    }
    return selected;
  }

  function syncAllConferences(filter) {
    var all = filter.querySelector("#pn-search-all-conferences");
    if (!all) return;
    var inputs = conferenceInputs(filter);
    var checked = 0;
    for (var i = 0; i < inputs.length; i++) {
      if (inputs[i].checked) checked++;
    }
    all.checked = checked === inputs.length;
    all.indeterminate = checked > 0 && checked < inputs.length;
  }

  function applyConferenceSelection(filter, selected) {
    var wanted = null;
    if (selected !== null) {
      wanted = Object.create(null);
      for (var i = 0; i < selected.length; i++) wanted[selected[i]] = true;
    }
    var inputs = conferenceInputs(filter);
    for (var j = 0; j < inputs.length; j++) {
      inputs[j].checked = wanted === null || !!wanted[inputs[j].getAttribute("data-conference")];
    }
    syncAllConferences(filter);
    return selectedConferences(filter);
  }

  function appendConferenceOption(container, conference, labelText) {
    var label = document.createElement("label");
    label.className = "pn-conference-option";
    var input = document.createElement("input");
    input.type = "checkbox";
    input.setAttribute("data-conference", conference);
    var text = document.createElement("span");
    text.textContent = labelText;
    label.appendChild(input);
    label.appendChild(text);
    container.appendChild(label);
  }

  function populateConferences(filter, selected) {
    // Start with the site's conferences, even in a small preview index.
    var siteOrder = siteConferenceOrder();
    var conferences = Array.from(new Set(siteOrder.concat(docsCache.map(function (doc) {
      return doc.venue;
    }))));
    conferences.sort(function (a, b) {
      var ai = siteOrder.indexOf(a);
      var bi = siteOrder.indexOf(b);
      if (ai !== bi) {
        return (ai < 0 ? siteOrder.length : ai) - (bi < 0 ? siteOrder.length : bi);
      }
      var ap = conferenceParts(a);
      var bp = conferenceParts(b);
      return ap.name.localeCompare(bp.name) || bp.year - ap.year || a.localeCompare(b);
    });

    conferenceNames = conferences;
    var container = filter.querySelector("#pn-search-conferences");
    container.innerHTML = "";
    for (var j = 0; j < conferences.length; j++) {
      appendConferenceOption(container, conferences[j], prettyConference(conferences[j]));
    }
    filter.disabled = false;
    return applyConferenceSelection(filter, selected);
  }

  function buildDocs(raw) {
    var docs = [];
    for (var i = 0; i < raw.length; i++) {
      var d = raw[i];
      var loc = d.location || "";
      if (!loc || loc.indexOf("#") >= 0) continue; // section anchors
      var segs = loc.replace(/\/+$/, "").split("/");
      if (segs.length < 3) continue; // skip conf-root / area-index pages
      var title = (d.title || "").trim();
      if (!title) continue;
      var kw = d.text || "";
      var kwList = kw ? kw.split(/[,\u3001]\s*/).filter(Boolean) : [];
      var tags = (d.tags || []).join(" ");
      var map = Object.create(null);
      addTokens(map, title, 3);
      addTokens(map, kw, 2);
      addTokens(map, tags, 2);
      docs.push({
        loc: loc,
        title: title,
        venue: segs[0],
        distinctions: (d.distinctions || []).filter(function (key) {
          return Object.prototype.hasOwnProperty.call(DISTINCTIONS, key);
        }),
        areaKey: segs[1],
        kw: kw,
        kwList: kwList,
        map: map,
        titleNorm: title.toLowerCase(),
        titleKey: window.__pnSearchTitle.key(title),
        kwNorm: kw.toLowerCase(),
        tlen: title.length
      });
    }
    return docs;
  }

  function ensureIndex(cb) {
    if (docsCache) {
      cb(null);
      return;
    }
    waiters.push(cb);
    if (building) return;
    building = true;
    fetch(base() + "search/search_index.json")
      .then(function (r) {
        return r.json();
      })
      .then(function (data) {
        docsCache = buildDocs(data.docs || []);
        flush(null);
      })
      .catch(function (err) {
        flush(err);
      });
    function flush(err) {
      building = false;
      var ws = waiters;
      waiters = [];
      for (var i = 0; i < ws.length; i++) ws[i](err);
    }
  }

  function runSearch(q, conferences, distinction, area) {
    var queryDistinction = window.__pnSearchTitle.distinction(q);
    var conferenceSet = null;
    if (conferences !== null) {
      conferenceSet = Object.create(null);
      for (var c = 0; c < conferences.length; c++) conferenceSet[conferences[c]] = true;
    }
    var areaSet = area ? new Set(area) : null;
    function inScope(doc) {
      if (conferenceSet && !conferenceSet[doc.venue]) return false;
      if (areaSet && !areaSet.has(doc.areaKey)) return false;
      if (queryDistinction && doc.distinctions.indexOf(queryDistinction) < 0) return false;
      return !distinction || (distinction === "any"
        ? doc.distinctions.length > 0 : doc.distinctions.indexOf(distinction) >= 0);
    }
    if (queryDistinction || (!q && (distinction || area))) return docsCache.filter(inScope).map(function (doc) {
      return { doc: doc };
    });
    var key = window.__pnSearchTitle.key(q);
    if (key) {
      var exact = docsCache.filter(function (doc) {
        return doc.titleKey === key;
      });
      if (exact.length) {
        return exact.filter(inScope).map(function (doc) { return { doc: doc }; });
      }
    }

    var qn = q.toLowerCase().replace(/\s+/g, " ").trim();
    var qToks = [];
    var seen = Object.create(null);
    var raw = tokenize(expand(q));
    for (var i = 0; i < raw.length; i++) {
      if (!seen[raw[i]]) {
        seen[raw[i]] = 1;
        qToks.push(raw[i]);
      }
    }
    if (!qToks.length) return [];
    var hits = [];
    for (var d = 0; d < docsCache.length; d++) {
      var doc = docsCache[d];
      if (!inScope(doc)) continue;
      var s = 0,
        matched = 0;
      for (var k = 0; k < qToks.length; k++) {
        var w = doc.map[qToks[k]];
        if (w) {
          s += w;
          matched++;
        }
      }
      if (s <= 0) continue;
      s *= 0.4 + 0.6 * (matched / qToks.length); // favour matching all terms
      if (qn.length >= 2) {
        if (doc.titleNorm.indexOf(qn) >= 0) s += 12; // near-exact title match
        else if (doc.kwNorm.indexOf(qn) >= 0) s += 4;
      }
      hits.push({ doc: doc, s: s });
    }
    hits.sort(function (a, b) {
      return b.s - a.s || a.doc.tlen - b.doc.tlen;
    });
    return hits;
  }

  function esc(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  // Build the set of strings to highlight from a query: whole whitespace-
  // separated phrases (exact user input + bilingual expansions) plus the
  // search tokens (CJK bigrams + Latin words; single CJK chars are dropped to
  // avoid highlighting one stray character everywhere). Longest first so
  // "\u56fe\u50cf\u62fc\u8d34" wins over its "\u56fe\u50cf" sub-bigram during range marking.
  function highlightTerms(q) {
    var ex = expand(q);
    var set = Object.create(null);
    var phrases = ex.toLowerCase().split(/\s+/);
    for (var i = 0; i < phrases.length; i++) {
      var p = phrases[i].replace(/[^a-z0-9\u4e00-\u9fff]+/g, "");
      if (p.length >= 2) set[p] = 1;
    }
    var toks = tokenize(ex);
    for (var j = 0; j < toks.length; j++) {
      if (toks[j].length >= 2) set[toks[j]] = 1;
    }
    var out = [];
    for (var k in set) out.push(k);
    out.sort(function (a, b) {
      return b.length - a.length;
    });
    return out;
  }

  // HTML-escape `text` while wrapping any span that matches a highlight term
  // in <mark>. Matching is done on the raw (case-folded) string and the output
  // is escaped per-character, so HTML entities can never be corrupted.
  function hl(text, terms) {
    var n = text.length;
    if (!n || !terms.length) return esc(text);
    var low = text.toLowerCase();
    var mark = new Array(n);
    for (var i = 0; i < n; i++) mark[i] = false;
    for (var t = 0; t < terms.length; t++) {
      var term = terms[t];
      var tl = term.length;
      if (!tl) continue;
      var from = 0,
        idx;
      while ((idx = low.indexOf(term, from)) !== -1) {
        for (var m = idx; m < idx + tl; m++) mark[m] = true;
        from = idx + tl;
      }
    }
    var out = "",
      open = false;
    for (var c = 0; c < n; c++) {
      if (mark[c] && !open) {
        out += '<mark class="pn-mark">';
        open = true;
      } else if (!mark[c] && open) {
        out += "</mark>";
        open = false;
      }
      out += esc(text.charAt(c));
    }
    if (open) out += "</mark>";
    return out;
  }

  function deepHost() {
    if (/papernotes\.org$/.test(location.hostname)) return location.hostname;
    return LANG === "en" ? "en.papernotes.org" : "papernotes.org";
  }

  function deepLink(q) {
    var href =
      "https://www.bing.com/search?q=site:" +
      deepHost() +
      "+" +
      encodeURIComponent(q);
    return (
      '<a class="pn-deep" href="' +
      href +
      '" target="_blank" rel="noopener">' +
      esc(T.deep(q)) +
      "</a>"
    );
  }

  function getQ() {
    var m = /[?&]q=([^&]*)/.exec(location.search);
    return m ? decodeURIComponent(m[1].replace(/\+/g, " ")) : "";
  }

  function getPage() {
    var m = /[?&]page=(\d+)/.exec(location.search);
    var p = m ? parseInt(m[1], 10) : 1;
    return p > 0 ? p : 1;
  }

  function getConferences() {
    var m = /[?&]conference=([^&]*)/.exec(location.search);
    if (!m) return null;
    try {
      var value = decodeURIComponent(m[1].replace(/\+/g, " "));
      return value === "none" ? [] : value.split(",").filter(Boolean);
    } catch (e) {
      return null;
    }
  }

  // Site taxonomy plus legacy areas still linked from conference navigation.
  var AREA_GROUPS = [
    ["LLM", ["llm_reasoning", "llm_agent", "llm_alignment", "llm_safety", "ai_safety", "hallucination", "llm_evaluation", "llm_efficiency", "llm_pretraining", "knowledge_editing", "llm_nlp"]],
    ["LLM 应用", ["nlp_understanding", "nlp_generation", "dialogue", "multilingual_mt", "information_retrieval", "code_intelligence", "knowledge_graph", "financial_nlp", "information_extraction"]],
    ["生成与多模态", ["image_generation", "video_generation", "multimodal_vlm", "vlm_reasoning", "vlm_efficiency", "audio_speech", "aigc_detection", "generative_models", "generative_model"]],
    ["视觉感知", ["3d_vision", "3d_reconstruction", "3d_generation", "3d_understanding", "depth_stereo", "localization_slam", "object_detection", "segmentation", "image_restoration", "remote_sensing", "anomaly_detection", "human_understanding", "video_understanding"]],
    ["决策与具身", ["autonomous_driving", "robotics", "reinforcement_learning", "recommender", "game_theory"]],
    ["基础与理论", ["self_supervised", "optimization", "learning_theory", "causal_inference", "interpretability", "model_compression", "graph_learning", "federated_learning", "time_series", "active_learning", "bayesian_learning", "benchmarks", "combinatorial_optimization", "distributed_training", "neural_networks", "representation_learning", "tabular"]],
    ["科学与跨学科", ["medical_imaging", "medical_nlp", "computational_biology", "physics", "scientific_computing", "earth_science", "signal_comm", "social_computing", "ai_for_science", "healthcare", "materials_science", "neuroscience", "quantum_computing"]],
    ["其他", ["others"]],
  ];

  function areaCheckbox(container, labelText, className) {
    var label = document.createElement("label");
    label.className = className;
    var input = document.createElement("input");
    input.type = "checkbox";
    label.append(input, labelText);
    container.appendChild(label);
    return input;
  }

  function syncAreaSelection(filter) {
    var selected = [];
    var total = 0;
    filter.querySelectorAll(".pn-area-group").forEach(function (group) {
      var children = group.querySelectorAll("input[data-area]");
      var checked = group.querySelectorAll("input[data-area]:checked");
      var parent = group.querySelector(".pn-area-parent input");
      total += children.length;
      parent.checked = checked.length === children.length;
      parent.indeterminate = checked.length > 0 && !parent.checked;
      group.querySelector(".pn-area-count").textContent = checked.length
        ? checked.length + "/" + children.length : children.length;
      checked.forEach(function (input) { selected.push(input.dataset.area); });
    });
    return selected.length === total ? null : selected;
  }

  function getSort() {
    var m = /[?&]sort=([^&]*)/.exec(location.search);
    return m && m[1] === "newest" ? "newest" : "relevance";
  }

  function sortHits(hits, sortMode) {
    if (sortMode !== "newest") return hits;
    return hits.slice().sort(function (a, b) {
      var ay = conferenceParts(a.doc.venue).year;
      var by = conferenceParts(b.doc.venue).year;
      if (by !== ay) return by - ay;
      var sa = a.s || 0;
      var sb = b.s || 0;
      if (sb !== sa) return sb - sa;
      return a.doc.venue.localeCompare(b.doc.venue) || a.doc.title.localeCompare(b.doc.title);
    });
  }

  function updateAreaCounts(filter, conferences) {
    var scope = new Set(conferences);
    var counts = new Map();
    docsCache.forEach(function (doc) {
      if (scope.has(doc.venue)) counts.set(doc.areaKey, (counts.get(doc.areaKey) || 0) + 1);
    });
    filter.querySelectorAll(".pn-area-group").forEach(function (group) {
      var groupTotal = 0;
      group.querySelectorAll("input[data-area]").forEach(function (input) {
        var count = counts.get(input.dataset.area) || 0;
        groupTotal += count;
        var badge = input.parentElement.querySelector(".pn-area-paper-count");
        badge.textContent = count.toLocaleString(LANG);
        badge.dataset.empty = String(count === 0);
        badge.setAttribute("aria-label", LANG === "zh" ? count + " 篇论文" : count + " papers");
      });
      var parentTotal = group.querySelector(".pn-area-parent-papers");
      if (parentTotal) parentTotal.textContent = "(" + groupTotal.toLocaleString(LANG) + ")";
    });
  }

  function populateAreas(filter, selected) {
    var indexed = new Set(docsCache.map(function (doc) { return doc.areaKey; }));
    var wanted = selected === null ? null : new Set(selected);
    var groups = AREA_GROUPS.map(function (group) {
      group[1].forEach(function (area) { indexed.delete(area); });
      return [group[0], group[1].slice()];
    });
    var other = groups[groups.length - 1][1];
    other.push.apply(other, Array.from(indexed).sort());
    var root = filter.querySelector(".pn-area-groups");
    root.replaceChildren();
    groups.forEach(function (group, index) {
      if (!group[1].length) return;
      var panel = document.createElement("div");
      panel.className = "pn-area-group";
      var header = document.createElement("div");
      header.className = "pn-area-header";
      var parent = areaCheckbox(header, group[0], "pn-area-parent");
      var parentPapers = document.createElement("span");
      parentPapers.className = "pn-area-parent-papers";
      parent.parentElement.appendChild(parentPapers);
      var children = document.createElement("div");
      children.id = "pn-area-children-" + index;
      children.className = "pn-area-children";
      children.setAttribute("role", "group");
      children.setAttribute("aria-label", group[0]);
      group[1].forEach(function (area) {
        var child = areaCheckbox(children, prettyArea(area), "pn-area-child");
        child.dataset.area = area;
        child.checked = wanted === null || wanted.has(area);
        var badge = document.createElement("span");
        badge.className = "pn-area-paper-count";
        child.parentElement.appendChild(badge);
      });
      var expand = document.createElement("button");
      expand.type = "button";
      expand.className = "pn-area-expand";
      expand.setAttribute("aria-controls", children.id);
      expand.setAttribute("aria-label", LANG === "zh" ? group[0] + "的子领域" : group[0] + " subfields");
      var count = document.createElement("span");
      count.className = "pn-area-count";
      expand.appendChild(count);
      function setExpanded(open) {
        expand.setAttribute("aria-expanded", String(open));
        children.hidden = !open;
      }
      setExpanded(wanted !== null && !!children.querySelector("input:checked"));
      expand.addEventListener("click", function () { setExpanded(children.hidden); });
      parent.addEventListener("change", function () {
        children.querySelectorAll("input").forEach(function (child) { child.checked = parent.checked; });
        if (parent.checked) setExpanded(true);
      });
      header.appendChild(expand);
      panel.append(header, children);
      root.appendChild(panel);
    });
    filter.disabled = false;
    return syncAreaSelection(filter);
  }

  function updateConferenceSummary(conferences) {
    var el = document.getElementById("pn-search-venue-summary");
    if (!el) return;
    el.textContent = conferences.length === conferenceNames.length
      ? T.allConferences
      : conferences.length === 1 ? prettyConference(conferences[0])
      : LANG === "zh" ? "已选 " + conferences.length + " 个会议" : conferences.length + " selected";
  }

  function searchUrl(q, page, conferences, distinction, area, sortMode) {
    var nq = (q || "").trim();
    var params = [];
    if (nq) params.push("q=" + encodeURIComponent(nq));
    if (conferences !== null && conferences.length !== conferenceNames.length) {
      params.push(
        "conference=" + encodeURIComponent(conferences.length ? conferences.join(",") : "none")
      );
    }
    if (area !== null) params.push("area=" + encodeURIComponent(area.length ? area.join(",") : "none"));
    if (distinction) params.push("distinction=" + encodeURIComponent(distinction));
    if (sortMode === "newest") params.push("sort=newest");
    if ((nq || distinction || (area && area.length)) && page > 1) params.push("page=" + page);
    return base() + "search/" + (params.length ? "?" + params.join("&") : "");
  }

  function replaceSearchUrl(q, page, conferences, distinction, area, sortMode) {
    try {
      history.replaceState(null, "", searchUrl(q, page, conferences, distinction, area, sortMode));
    } catch (e) {}
  }

  function ensurePager(list) {
    var pager = document.getElementById("pn-search-pagination");
    if (!pager) {
      pager = document.createElement("nav");
      pager.id = "pn-search-pagination";
      pager.className = "pn-pager";
      pager.setAttribute("aria-label", LANG === "zh" ? "搜索结果分页" : "Search result pages");
      list.insertAdjacentElement("afterend", pager);
    }
    return pager;
  }

  function pageAnchor(q, conferences, page, label, className) {
    return (
      '<button type="button" class="pn-page ' +
      className +
      '" data-page="' +
      page +
      '" data-query="' +
      encodeURIComponent(q) +
      '" data-conferences="' +
      encodeURIComponent((conferences || []).join(",")) +
      '">' +
      esc(label) +
      "</button>"
    );
  }

  function renderPager(pager, q, conferences, page, totalPages) {
    if (!pager) return;
    if (totalPages <= 1) {
      pager.innerHTML = "";
      return;
    }

    var half = Math.floor(MAX_PAGE_LINKS / 2);
    var start = Math.max(1, page - half);
    var end = Math.min(totalPages, start + MAX_PAGE_LINKS - 1);
    start = Math.max(1, end - MAX_PAGE_LINKS + 1);

    var html = "";
    html +=
      page > 1
        ? pageAnchor(q, conferences, page - 1, T.prev, "pn-prev")
        : '<span class="pn-page pn-prev pn-disabled">' + esc(T.prev) + "</span>";

    if (start > 1) {
      html += pageAnchor(q, conferences, 1, "1", "pn-number");
      if (start > 2) html += '<span class="pn-page pn-ellipsis">…</span>';
    }

    for (var p = start; p <= end; p++) {
      html +=
        p === page
          ? '<span class="pn-page pn-number pn-current" aria-current="page">' + p + "</span>"
          : pageAnchor(q, conferences, p, String(p), "pn-number");
    }

    if (end < totalPages) {
      if (end < totalPages - 1) html += '<span class="pn-page pn-ellipsis">…</span>';
      html += pageAnchor(q, conferences, totalPages, String(totalPages), "pn-number");
    }

    html +=
      page < totalPages
        ? pageAnchor(q, conferences, page + 1, T.next, "pn-next")
        : '<span class="pn-page pn-next pn-disabled">' + esc(T.next) + "</span>";

    pager.innerHTML = html;
  }

  function renderEmptyGuide(guideEl) {
    if (!guideEl) return;
    var recent = loadRecent();
    var html = "";
    if (recent.length) {
      html += '<div class="pn-guide-section"><div class="pn-guide-title">' + esc(T.recentTitle) + '</div><div class="pn-guide-chips">' +
        recent.map(function (term) {
          return '<button type="button" class="pn-guide-chip" data-suggest-q="' + esc(term) + '">' + esc(term) + "</button>";
        }).join("") +
        "</div></div>";
    }
    html += '<div class="pn-guide-section"><div class="pn-guide-title">' + esc(T.hotTitle) + '</div><div class="pn-guide-chips">' +
      T.hotQueries.map(function (term) {
        return '<button type="button" class="pn-guide-chip" data-suggest-q="' + esc(term) + '">' + esc(term) + "</button>";
      }).join("") +
      "</div></div>";
    html += '<div class="pn-guide-section"><div class="pn-guide-title">' + esc(T.tipsTitle) + '</div><ul class="pn-guide-tips">' +
      T.tips.map(function (tip) { return "<li>" + esc(tip) + "</li>"; }).join("") +
      "</ul></div>";
    guideEl.innerHTML = html;
    guideEl.hidden = false;
  }

  function renderActiveFilters(container, badgeEl, conferences, area, distinction) {
    if (!container) return;
    var chips = [];
    var activeCount = 0;
    if (conferences && conferences.length !== conferenceNames.length) {
      activeCount += Math.max(1, conferences.length);
      if (conferences.length === 0) {
        chips.push('<button type="button" class="pn-filter-chip" data-clear-conferences="1">' +
          esc(LANG === "zh" ? "会议: 未选" : "Conferences: None") +
          '<span class="pn-filter-chip__x" aria-hidden="true">&times;</span></button>');
      } else if (conferences.length <= 4) {
        conferences.forEach(function (v) {
          chips.push('<button type="button" class="pn-filter-chip" data-remove-conference="' + esc(v) + '">' +
            esc(prettyConference(v)) +
            '<span class="pn-filter-chip__x" aria-hidden="true">&times;</span></button>');
        });
      } else {
        chips.push('<button type="button" class="pn-filter-chip" data-clear-conferences="1">' +
          esc(LANG === "zh" ? "会议: 已选 " + conferences.length + " 个" : "Conferences: " + conferences.length) +
          '<span class="pn-filter-chip__x" aria-hidden="true">&times;</span></button>');
      }
    }
    if (area !== null) {
      activeCount += Math.max(1, area.length);
      if (area.length === 0) {
        chips.push('<button type="button" class="pn-filter-chip" data-select-all-areas="1">' +
          esc(LANG === "zh" ? "领域: 未选" : "Fields: None") +
          '<span class="pn-filter-chip__x" aria-hidden="true">&times;</span></button>');
      } else if (area.length <= 5) {
        area.forEach(function (a) {
          chips.push('<button type="button" class="pn-filter-chip" data-remove-area="' + esc(a) + '">' +
            esc(prettyArea(a)) +
            '<span class="pn-filter-chip__x" aria-hidden="true">&times;</span></button>');
        });
      } else {
        chips.push('<button type="button" class="pn-filter-chip" data-select-all-areas="1">' +
          esc(LANG === "zh" ? "领域: 已选 " + area.length + " 个" : "Fields: " + area.length) +
          '<span class="pn-filter-chip__x" aria-hidden="true">&times;</span></button>');
      }
    }
    if (distinction) {
      activeCount += 1;
      var dLabel = distinction === "any" ? (LANG === "zh" ? "有展示或获奖标记" : "Marked papers") : DISTINCTIONS[distinction];
      chips.push('<button type="button" class="pn-filter-chip" data-clear-distinction="1">' +
        esc(dLabel) +
        '<span class="pn-filter-chip__x" aria-hidden="true">&times;</span></button>');
    }
    if (badgeEl) {
      badgeEl.textContent = String(activeCount);
      badgeEl.hidden = activeCount === 0;
    }
    if (!chips.length) {
      container.innerHTML = "";
      container.hidden = true;
      return;
    }
    chips.push('<button type="button" class="pn-filter-chip pn-filter-chip--reset" data-reset-all="1">' + esc(T.clearAll) + "</button>");
    container.innerHTML = chips.join("");
    container.hidden = false;
  }

  function render(status, list, pager, guideEl, sortWrap, q, page, conferences, distinction, area, sortMode) {
    q = (q || "").trim();
    var hasAreaBrowse = Array.isArray(area);
    if (!q && !distinction && !hasAreaBrowse) {
      status.textContent = T.empty;
      list.innerHTML = "";
      renderPager(pager, q, conferences, 1, 0);
      if (sortWrap) sortWrap.hidden = true;
      renderEmptyGuide(guideEl);
      return;
    }
    if (guideEl) guideEl.hidden = true;
    status.textContent = T.loading;
    list.innerHTML = "";
    renderPager(pager, q, conferences, 1, 0);
    ensureIndex(function (err) {
      if (err) {
        status.textContent = T.failed;
        return;
      }
      var hits = sortHits(runSearch(q, conferences, distinction, area), sortMode);
      var fallback = q ? " · " + deepLink(q) : "";
      if (!hits.length) {
        replaceSearchUrl(q, 1, conferences, distinction, area, sortMode);
        if (sortWrap) sortWrap.hidden = true;
        var filtered = area || distinction || (conferences && conferences.length < conferenceNames.length);
        var reset = LANG === "zh" ? "清除筛选" : "Clear filters";
        status.innerHTML = esc(T.none) + (filtered
          ? ' · <button type="button" class="pn-search-reset">' + esc(reset) + "</button>"
          : "") + fallback;
        return;
      }
      if (sortWrap) sortWrap.hidden = false;
      var totalPages = Math.ceil(hits.length / PAGE_SIZE);
      page = Math.min(Math.max(page || 1, 1), totalPages);
      replaceSearchUrl(q, page, conferences, distinction, area, sortMode);
      var start = (page - 1) * PAGE_SIZE;
      var end = Math.min(start + PAGE_SIZE, hits.length);
      var label = distinction === "any" ? (LANG === "zh" ? "有展示或获奖标记" : "Marked papers") : DISTINCTIONS[distinction];
      status.innerHTML = (label ? "<strong>" + esc(label) + "</strong> · " : "") +
        T.count(hits.length, start + 1, end, page, totalPages) + fallback;
      var terms = highlightTerms(q);
      var b = base();
      var html = "";
      for (var i = start; i < end; i++) {
        var doc = hits[i].doc;
        var venueLabel = prettyConference(doc.venue);
        var badges = '<span class="pn-meta-badge pn-meta-badge--venue">' + esc(venueLabel) + "</span>";
        if (doc.distinctions.length) {
          doc.distinctions.forEach(function (key) {
            badges += '<span class="pn-meta-badge pn-meta-badge--distinction">' + esc(DISTINCTIONS[key]) + "</span>";
          });
        }
        badges += '<button type="button" class="pn-meta-badge pn-meta-badge--area" data-pick-area="' + esc(doc.areaKey) + '">' +
          esc(prettyArea(doc.areaKey)) + "</button>";
        html +=
          '<li class="pn-hit">' +
          '<a class="pn-hit-link" href="' +
          b +
          doc.loc +
          '">' +
          hl(doc.title, terms) +
          "</a>" +
          '<div class="pn-hit-meta">' +
          badges +
          "</div>" +
          (doc.kwList && doc.kwList.length
            ? '<div class="pn-hit-kw">' +
              doc.kwList
                .map(function (k) {
                  return '<button type="button" class="pn-kw" data-pick-kw="' + esc(k) + '">' + hl(k, terms) + "</button>";
                })
                .join("") +
              "</div>"
            : "") +
          "</li>";
      }
      list.innerHTML = html;
      renderPager(pager, q, conferences, page, totalPages);
    });
  }

  function init() {
    bindGlobalShortcut();
    var root = document.getElementById("pn-search-root");
    if (!root) return; // not the search page
    if (root.dataset.pnBound === "1") return;
    root.dataset.pnBound = "1";
    var input = document.getElementById("pn-search-input");
    var clearInputBtn = document.getElementById("pn-search-clear-input");
    var filterToggle = document.getElementById("pn-filter-toggle");
    var filterBadge = document.getElementById("pn-filter-toggle-badge");
    var sidebar = document.getElementById("pn-search-sidebar");
    var activeFiltersEl = document.getElementById("pn-active-filters");
    var conferenceFilter = document.getElementById("pn-search-conference-filter");
    var areaFilter = document.getElementById("pn-search-area");
    var areaFilterInput = document.getElementById("pn-area-filter-input");
    var areaToggleAll = areaFilter ? areaFilter.querySelector(".pn-area-toggle-all") : null;
    var status = document.getElementById("pn-search-status");
    var sortWrap = document.getElementById("pn-sort-wrap");
    var sortSelect = document.getElementById("pn-sort-select");
    var guideEl = document.getElementById("pn-search-empty-guide");
    var list = document.getElementById("pn-search-results");
    if (!input || !conferenceFilter || !areaFilter || !status || !list) return;
    var pager = ensurePager(list);

    input.placeholder = T.placeholder;

    var areaParam = new URLSearchParams(location.search).get("area");
    var area = areaParam === null ? null : (areaParam === "none" ? [] : areaParam.split(",").filter(Boolean));
    var initialQ = getQ();
    var initialPage = getPage();
    var initialConferences = getConferences();
    var sortMode = getSort();
    var distinction = new URLSearchParams(location.search).get("distinction") || "";
    if (distinction !== "any" && !Object.prototype.hasOwnProperty.call(DISTINCTIONS, distinction)) distinction = "";
    if (initialQ) input.value = initialQ;
    if (sortSelect) sortSelect.value = sortMode;

    function syncClearBtn() {
      if (clearInputBtn) clearInputBtn.hidden = !input.value.trim();
    }
    syncClearBtn();

    if (filterToggle && sidebar) {
      if (initialQ && !area && !initialConferences && window.matchMedia("(max-width: 59.984375em)").matches) {
        sidebar.classList.add("pn-sidebar-collapsed");
        filterToggle.setAttribute("aria-expanded", "false");
      } else {
        filterToggle.setAttribute("aria-expanded", "true");
      }
      filterToggle.addEventListener("click", function () {
        var collapsed = sidebar.classList.toggle("pn-sidebar-collapsed");
        filterToggle.setAttribute("aria-expanded", String(!collapsed));
      });
    }

    function syncToggleAllLabel() {
      if (!areaToggleAll) return;
      var groups = areaFilter.querySelectorAll(".pn-area-children");
      var anyClosed = false;
      for (var i = 0; i < groups.length; i++) {
        if (groups[i].hidden) { anyClosed = true; break; }
      }
      areaToggleAll.textContent = anyClosed ? T.expandAll : T.collapseAll;
    }

    var timer = null;
    var ready = false;
    function update(immediate, page, queryOverride, conferencesOverride) {
      if (!ready) return;
      var q = typeof queryOverride === "string" ? queryOverride : input.value;
      if (typeof queryOverride === "string" && input.value !== q) input.value = q;
      syncClearBtn();
      var conferences = Array.isArray(conferencesOverride)
        ? applyConferenceSelection(conferenceFilter, conferencesOverride)
        : selectedConferences(conferenceFilter);
      var nq = q.trim();

      page = nq || distinction || (area && area.length) ? page || 1 : 1;
      renderActiveFilters(activeFiltersEl, filterBadge, conferences, area, distinction);
      replaceSearchUrl(nq, page, conferences, distinction, area, sortMode);
      if (timer) {
        clearTimeout(timer);
        timer = null;
      }
      if (immediate) {
        if (nq) saveRecent(nq);
        render(status, list, pager, guideEl, sortWrap, q, page, conferences, distinction, area, sortMode);
      } else {
        timer = setTimeout(function () {
          if (nq) saveRecent(nq);
          render(status, list, pager, guideEl, sortWrap, q, page, conferences, distinction, area, sortMode);
        }, 180);
      }
    }

    input.addEventListener("input", function () {
      update(false, 1);
    });
    input.addEventListener("keydown", function (e) {
      if (e.key === "Enter") {
        e.preventDefault();
        update(true, 1);
      } else if (e.key === "Escape" && input.value) {
        e.preventDefault();
        input.value = "";
        update(true, 1);
      }
    });
    if (clearInputBtn) {
      clearInputBtn.addEventListener("click", function () {
        input.value = "";
        update(true, 1);
        input.focus();
      });
    }
    if (sortSelect) {
      sortSelect.addEventListener("change", function () {
        sortMode = sortSelect.value === "newest" ? "newest" : "relevance";
        update(true, 1);
      });
    }
    var venuesSelectAll = document.getElementById("pn-venues-select-all");
    var venuesClearAll = document.getElementById("pn-venues-clear-all");
    if (venuesSelectAll) {
      venuesSelectAll.addEventListener("click", function () {
        var all = applyConferenceSelection(conferenceFilter, null);
        updateConferenceSummary(all);
        updateAreaCounts(areaFilter, all);
        update(true, 1);
      });
    }
    if (venuesClearAll) {
      venuesClearAll.addEventListener("click", function () {
        var none = applyConferenceSelection(conferenceFilter, []);
        updateConferenceSummary(none);
        updateAreaCounts(areaFilter, none);
        update(true, 1);
      });
    }
    conferenceFilter.addEventListener("change", function (e) {
      if (e.target && e.target.id === "pn-search-all-conferences") {
        var inputs = conferenceInputs(conferenceFilter);
        for (var i = 0; i < inputs.length; i++) inputs[i].checked = e.target.checked;
      }
      syncAllConferences(conferenceFilter);
      var conferences = selectedConferences(conferenceFilter);
      updateConferenceSummary(conferences);
      updateAreaCounts(areaFilter, conferences);
      update(true, 1);
    });
    areaFilter.addEventListener("change", function () {
      area = syncAreaSelection(areaFilter);
      syncToggleAllLabel();
      update(true, 1);
    });
    if (areaToggleAll) {
      areaToggleAll.addEventListener("click", function () {
        var panels = areaFilter.querySelectorAll(".pn-area-group");
        var openAll = areaToggleAll.textContent === T.expandAll;
        panels.forEach(function (panel) {
          var btn = panel.querySelector(".pn-area-expand");
          var box = panel.querySelector(".pn-area-children");
          if (btn && box) {
            btn.setAttribute("aria-expanded", String(openAll));
            box.hidden = !openAll;
          }
        });
        syncToggleAllLabel();
      });
    }
    if (areaFilterInput) {
      areaFilterInput.addEventListener("input", function () {
        var term = areaFilterInput.value.trim().toLowerCase();
        areaFilter.querySelectorAll(".pn-area-group").forEach(function (panel) {
          var headerText = (panel.querySelector(".pn-area-parent") || {}).textContent || "";
          var groupMatches = term && headerText.toLowerCase().indexOf(term) >= 0;
          var anyVisible = false;
          panel.querySelectorAll(".pn-area-child").forEach(function (childLabel) {
            var slug = (childLabel.querySelector("input[data-area]") || {}).dataset ? childLabel.querySelector("input[data-area]").dataset.area : "";
            var match = !term || groupMatches || childLabel.textContent.toLowerCase().indexOf(term) >= 0 || slug.toLowerCase().indexOf(term) >= 0;
            childLabel.hidden = !match;
            if (match) anyVisible = true;
          });
          panel.hidden = !anyVisible;
          if (term && anyVisible) {
            var btn = panel.querySelector(".pn-area-expand");
            var box = panel.querySelector(".pn-area-children");
            if (btn && box) {
              btn.setAttribute("aria-expanded", "true");
              box.hidden = false;
            }
          } else if (!term) {
            var btn2 = panel.querySelector(".pn-area-expand");
            var box2 = panel.querySelector(".pn-area-children");
            var hasChecked = !!panel.querySelector("input[data-area]:checked");
            if (btn2 && box2) {
              btn2.setAttribute("aria-expanded", String(hasChecked));
              box2.hidden = !hasChecked;
            }
          }
        });
        syncToggleAllLabel();
      });
    }
    function clearAreas() {
      areaFilter.querySelectorAll("input[data-area]:checked").forEach(function (input) { input.checked = false; });
      area = syncAreaSelection(areaFilter);
    }
    function selectAllAreas() {
      areaFilter.querySelectorAll("input[data-area]").forEach(function (input) { input.checked = true; });
      area = syncAreaSelection(areaFilter);
    }
    function resetAllFilters() {
      distinction = "";
      var all = applyConferenceSelection(conferenceFilter, null);
      selectAllAreas();
      updateConferenceSummary(all);
      updateAreaCounts(areaFilter, all);
      update(true, 1);
      input.focus();
    }
    var areaSelectAllBtn = areaFilter.querySelector(".pn-area-select-all");
    if (areaSelectAllBtn) {
      areaSelectAllBtn.addEventListener("click", function () {
        selectAllAreas();
        update(true, 1);
      });
    }
    areaFilter.querySelector(".pn-area-clear").addEventListener("click", function () {
      clearAreas();
      update(true, 1);
      input.focus();
    });
    status.addEventListener("click", function (event) {
      if (!event.target.closest(".pn-search-reset")) return;
      resetAllFilters();
    });
    if (activeFiltersEl) {
      activeFiltersEl.addEventListener("click", function (event) {
        var btn = event.target.closest("button");
        if (!btn) return;
        if (btn.dataset.resetAll) {
          resetAllFilters();
          return;
        }
        if (btn.dataset.clearConferences) {
          var all = applyConferenceSelection(conferenceFilter, null);
          updateConferenceSummary(all);
          updateAreaCounts(areaFilter, all);
          update(true, 1);
          return;
        }
        if (btn.dataset.removeConference) {
          var remaining = selectedConferences(conferenceFilter).filter(function (v) { return v !== btn.dataset.removeConference; });
          var next = applyConferenceSelection(conferenceFilter, remaining.length ? remaining : null);
          updateConferenceSummary(next);
          updateAreaCounts(areaFilter, next);
          update(true, 1);
          return;
        }
        if (btn.dataset.selectAllAreas) {
          selectAllAreas();
          update(true, 1);
          return;
        }
        if (btn.dataset.removeArea) {
          var box = areaFilter.querySelector('input[data-area="' + btn.dataset.removeArea + '"]');
          if (box) box.checked = false;
          area = syncAreaSelection(areaFilter);
          update(true, 1);
          return;
        }
        if (btn.dataset.clearDistinction) {
          distinction = "";
          update(true, 1);
        }
      });
    }
    if (guideEl) {
      guideEl.addEventListener("click", function (event) {
        var btn = event.target.closest("[data-suggest-q]");
        if (!btn) return;
        update(true, 1, btn.dataset.suggestQ);
        input.focus();
      });
    }
    list.addEventListener("click", function (event) {
      var kwBtn = event.target.closest("[data-pick-kw]");
      if (kwBtn) {
        update(true, 1, kwBtn.dataset.pickKw);
        try { input.scrollIntoView({ block: "nearest" }); } catch (e) {}
        return;
      }
      var areaBtn = event.target.closest("[data-pick-area]");
      if (areaBtn) {
        var slug = areaBtn.dataset.pickArea;
        areaFilter.querySelectorAll("input[data-area]").forEach(function (cb) {
          cb.checked = cb.dataset.area === slug;
        });
        area = syncAreaSelection(areaFilter);
        var targetInput = areaFilter.querySelector('input[data-area="' + slug + '"]');
        if (targetInput) {
          var grp = targetInput.closest(".pn-area-group");
          if (grp) {
            var expandBtn = grp.querySelector(".pn-area-expand");
            var box = grp.querySelector(".pn-area-children");
            if (expandBtn && box) {
              expandBtn.setAttribute("aria-expanded", "true");
              box.hidden = false;
            }
          }
        }
        update(true, 1);
      }
    });
    pager.addEventListener("click", function (e) {
      var target = e.target.closest("[data-page]");
      if (!target) return;
      e.preventDefault();
      var query = "";
      try {
        query = decodeURIComponent(target.getAttribute("data-query") || "");
      } catch (err) {}
      try {
        var href = target.getAttribute("href");
        var hrefQuery = href ? new URL(href, location.href).searchParams.get("q") : "";
        if (hrefQuery) query = hrefQuery;
      } catch (err) {}
      var conferences = [];
      try {
        var encoded = decodeURIComponent(target.getAttribute("data-conferences") || "");
        conferences = encoded ? encoded.split(",") : [];
      } catch (err) {}
      update(
        true,
        parseInt(target.getAttribute("data-page"), 10) || 1,
        query || input.value || getQ(),
        conferences
      );
      try {
        status.scrollIntoView({ block: "start" });
      } catch (err) {}
    });

    status.textContent = T.loading;
    ensureIndex(function (err) {
      if (err) {
        status.textContent = T.failed;
        return;
      }
      initialConferences = populateConferences(conferenceFilter, initialConferences);
      updateConferenceSummary(initialConferences);
      area = populateAreas(areaFilter, area);
      updateAreaCounts(areaFilter, initialConferences);
      syncToggleAllLabel();
      renderActiveFilters(activeFiltersEl, filterBadge, initialConferences, area, distinction);
      ready = true;
      render(status, list, pager, guideEl, sortWrap, input.value, input.value === initialQ ? initialPage : 1, initialConferences, distinction, area, sortMode);
    });
    if (!distinction && !window.matchMedia("(pointer: coarse)").matches) {
      input.focus({ preventScroll: true });
    }
  }

  // Material instant navigation replaces <main> without a full reload, so hook
  // its document$ observable (emits on first load and after each instant nav).
  // Fall back to DOMContentLoaded when Material's bundle is unavailable.
  if (window.document$ && typeof window.document$.subscribe === "function") {
    window.document$.subscribe(init);
  } else {
    document.addEventListener("DOMContentLoaded", init);
  }
})();
