"use strict";
const $ = (s, root = document) => root.querySelector(s);
const esc = (v) =>
  String(v ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const pretty = (v) => JSON.stringify(v, null, 2);
const num = (v, d = 4) =>
  typeof v === "number" && Number.isFinite(v) ? v.toFixed(d) : "—";
const signed = (v) =>
  typeof v === "number" ? (v > 0 ? "+" : "") + num(v, 6) : "未测量";
const pct = (v) => (typeof v === "number" ? (v * 100).toFixed(2) + "%" : "—");
const bytes = (n) =>
  n > 1048576
    ? (n / 1048576).toFixed(1) + " MB"
    : (n / 1024).toFixed(1) + " KB";
const date = (n) =>
  n
    ? new Date(n * 1000).toLocaleString("zh-CN", {
        timeZone: "Asia/Shanghai",
        hour12: false,
      })
    : "未记录时间";
const labels = {
  ic: "IC",
  ric: "RankIC",
  ret: "RET",
  icir: "ICIR",
  ricir: "RankICIR",
  ret_sharpe: "Sharpe",
  ic_std: "IC 标准差",
  ric_std: "RankIC 标准差",
  ret_std: "收益标准差",
  retir: "RETIR",
  ret_mdd: "最大回撤",
};
const eventNames = {
  parent_selection: "选择父因子",
  llm_request: "LLM 请求",
  llm_response: "LLM 响应",
  llm_error: "模型调用或响应校验异常",
  actor_feedback: "Actor 反馈与节点角色",
  llm_retry: "等待重试",
  invalid_llm_response: "响应校验失败",
  understanding: "初始理解",
  understanding_update: "更新理解",
  edit_proposals: "干预提案",
  faithfulness: "预测与实测排名一致性",
  mechanism: "反事实实测",
  invalid_mechanism: "干预无效",
  proposal: "新因子提案",
  candidate: "可执行候选因子",
  factor: "因子评价",
  replacement: "替换决策",
  update: "轮次结束",
  invalid: "公式无效",
  llm_parent_skipped: "父因子跳过",
};
const reasons = {
  score_improvement: "综合评分提高",
  equivalent_simplification: "等价结构简化",
  no_score_improvement: "未超过父因子评分",
  no_eligible_children: "候选未通过准入条件",
  no_children: "没有可用子代",
  retained: "保留父因子",
};
const state = {
  view: "overview",
  round: null,
  parent: 0,
  tab: "parents",
  parentTab: "evidence",
  split: "Test",
  allMetrics: false,
  eventType: "",
  eventQuery: "",
  eventPage: 0,
  poolQuery: "",
  file: null,
  chain: null,
};
let meta,
  current,
  snapshot = null,
  lineage = null,
  memory = null,
  requestVersion = 0;
const cache = new Map(),
  rawValues = new Map();
let rawId = 0;
function raw(value, label = "查看全部字段") {
  const id = "raw-" + ++rawId;
  rawValues.set(id, value);
  return `<details data-raw="${id}"><summary>${esc(label)}</summary><div></div></details>`;
}
function tag(text, kind = "") {
  return `<span class="pill ${kind}">${esc(text)}</span>`;
}
function formula(s) {
  return `<div class="expression">${esc(s)}</div>`;
}
function stat(label, value, sub) {
  return `<div class="stat"><label>${esc(label)}</label><strong class="num">${esc(value)}</strong><small>${esc(sub)}</small></div>`;
}
function panel(title, content, sub = "") {
  return `<section class="panel"><div class="panel-head"><div><h2>${esc(title)}</h2>${sub ? `<p>${esc(sub)}</p>` : ""}</div></div>${content}</section>`;
}
function fmtMetric(key, value) {
  return key === "ret" || key === "ret_mdd" ? pct(value) : num(value);
}
async function api(path) {
  if (snapshot) {
    if (path.startsWith("/api/text/"))
      return {
        text: new TextDecoder().decode(snapshotFile(decodeURIComponent(path.slice(10)))),
      };
    return snapshot.api[path];
  }
  const r = await fetch(path, { cache: "no-store" });
  if (!r.ok) throw Error(`${r.status} ${path}`);
  return r.json();
}
function from64(s) {
  return Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
}
function snapshotFile(name) {
  const saved = snapshot.files[name];
  return saved.text !== undefined
    ? new TextEncoder().encode(saved.text)
    : from64(saved.base64);
}
function fileURL(name) {
  if (!snapshot) return "/files/" + encodeURIComponent(name);
  return URL.createObjectURL(
    new Blob([snapshotFile(name)], {
      type: name.endsWith(".png") ? "image/png" : "application/octet-stream",
    }),
  );
}
function download(name) {
  const a = document.createElement("a");
  a.href = fileURL(name);
  a.download = name;
  a.click();
  if (snapshot) setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
async function getRound(n) {
  if (!cache.has(n)) cache.set(n, await api("/api/round/" + n));
  return cache.get(n);
}
function events(r = current) {
  return (r?.records || []).map((x) => ({ ...x.value, __line: x.line }));
}
function selectedParents() {
  const es = events();
  const selection = es.find((e) => e.event === "parent_selection");
  return (
    selection?.parents || [
      ...new Set(
        es.filter((e) => e.parent || e.factor).map((e) => e.parent || e.factor),
      ),
    ]
  );
}
function parentEvents(expr) {
  const es = events();
  const proposals = es
    .filter((e) => e.event === "proposal" && e.parent === expr)
    .map((e) => e.expression);
  return es.filter(
    (e) =>
      e.factor === expr ||
      e.parent === expr ||
      (["invalid", "factor"].includes(e.event) &&
        proposals.includes(e.expression)),
  );
}
function routeLabel(route) {
  return ({ local: "局部竞争", global: "全局竞争" })[route] || "—";
}
function v3Run() {
  return "no_ast_tags" in meta.args;
}
// The Actor emits its parse result directly after each proposal. Critic decisions
// use the parsed expression, which can differ from the spelling in the prompt.
const proposalCache = new WeakMap();
function scoredProposals() {
  if (proposalCache.has(current)) return proposalCache.get(current);
  const es = events();
  const contests = new Map();
  for (const d of es.filter((e) => e.event === "replacement")) {
    for (const c of d.candidates || []) contests.set(JSON.stringify([d.parent, c.expression]), [d, c]);
  }
  const closed = es.some((e) => e.event === "update");
  const rows = [];
  es.forEach((p, i) => {
    if (p.event !== "proposal") return;
    const next = es[i + 1];
    const candidate = next?.event === "candidate" ? next : null;
    const error = next?.event === "invalid" ? next : null;
    const duplicate = candidate && !("orientation" in candidate);
    const [d, c] = candidate && !duplicate ? contests.get(JSON.stringify([p.parent, candidate.expression])) || [] : [];
    const won = !!d?.child && d.child === c.expression;
    const status = error ? "公式无效" : duplicate ? "重复提交" : won ? "入池 " + d.child_id :
      c?.eligible === false ? "相关性超限" : c ? "竞争未胜出" : closed ? "无决策记录" : "等待决策";
    rows.push({ p, candidate, error, d, c, status, won });
  });
  proposalCache.set(current, rows);
  return rows;
}
function proposalTable(rows) {
  return `<div class="table-wrap"><table><thead><tr><th>父因子</th><th>子代公式</th><th>竞争路径</th><th>去留</th><th class="num">候选评分</th><th class="num">目标评分</th></tr></thead><tbody>${rows.map(({p, candidate, d, c, status, won}) => `<tr class="click-row" data-proposal-parent="${esc(p.parent)}" data-line="${p.__line}"><td>${esc(p.parent_id)}</td><td>${formula(candidate?.expression || p.expression)}</td><td>${routeLabel(d?.route)}</td><td>${tag(status, won ? "" : "neutral")}</td><td class="num">${num(c?.score)}</td><td class="num">${num(d?.target_score)}</td></tr>`).join("")}</tbody></table></div>`;
}
function candidateDetail({p, candidate, error, d, c, status, won}, i) {
  const refs = (p.evidence_refs || []).map((id) => `<button data-evidence="${esc(id)}">证据 ${esc(id)} ↗</button>`).join("");
  const terms = [["ic", "IC"], ["mc", "边际贡献"], ["div", "多样性"], ["to", "换手"]];
  return `<section class="evidence" id="proposal-${p.__line}"><h3>子代 ${i + 1} ${tag(status, won ? "" : "neutral")}</h3>
    ${formula(candidate?.expression || p.expression)}<p class="prose">${esc(p.description)}</p>
    <div class="flow"><span>${esc(p.provenance)}</span>${refs}</div>
    ${error ? `<p class="note warn">${esc(error.error)}</p>` : ""}
    ${d ? `<div class="subsection"><h3>${routeLabel(d.route)} · 竞争目标</h3>${formula(d.target)}
      <p class="note">候选评分 ${num(c.score)} · 目标评分 ${num(d.target_score)} · 最大相关性 ${num(c.max_correlation)} · 准入上限 ${num(meta.args.correlation_threshold, 2)}</p>
      ${c.terms ? `<div class="table-wrap"><table><thead><tr>${terms.map(([, label]) => `<th>${label} 分量</th>`).join("")}</tr></thead><tbody><tr>${terms.map(([k]) => `<td class="num">${num(c.terms[k])}</td>`).join("")}</tr></tbody></table></div>` : ""}</div>` : ""}
    ${raw({proposal:p, candidate, invalid:error, decision:d}, "提案、解析结果与决策原文")}</section>`;
}
function parentInfo(expr) {
  const es = events();
  const selection = es.find((e) => e.event === "parent_selection");
  const member = selection?.members?.find((e) => e.expression === expr) || {};
  const decisions = es.filter((e) => e.event === "replacement" && e.parent === expr);
  const decision = decisions[0];
  const wins = decisions.filter((e) => e.child).length;
  const summary = v3Run() ? (decisions.length ? `${wins} / ${decisions.length} 次胜出` :
    es.some((e) => e.event === "update") ? "无竞争记录" : "等待决策") :
    decision?.child ? "已替换" : decision ? "已保留" : "待决策";
  const index = current.before?.exprs?.indexOf(expr);
  return {
    member,
    decision, decisions, summary,
    id:
      decision?.parent_id ||
      (index >= 0 ? current.before?.factor_ids?.[index] : null) ||
      "父因子",
    chain:
      decision?.chain_id ||
      (index >= 0 ? current.before?.chain_ids?.[index] : null),
  };
}
function header() {
  $("#run-name").textContent = meta.name;
  $("#run-status").textContent =
    `${meta.args.instrument.toUpperCase()} · seed ${meta.args.seed} · ${meta.complete}/${meta.planned} 轮已完成`;
  $("#round-count").textContent = meta.rounds.filter((r) => r.number > 0).length + " / " + meta.planned;
  $("#round-nav").innerHTML = meta.rounds
    .map(
      (r) =>
        `<button data-round="${r.number}" class="${state.view === "round" && state.round === r.number ? "active" : ""}"><span>${r.number === 0 ? "初始池" : `Round ${String(r.number).padStart(2, "0")}`}</span><small>${r.number === 0 ? `${r.pool_size} 个种子` : r.complete ? `+${r.admitted} 入池` : "记录中"}</small></button>`,
    )
    .join("");
  $$("#global-nav button").forEach((b) =>
    b.classList.toggle("active", b.dataset.view === state.view),
  );
  $("#breadcrumb").textContent =
    state.view === "round"
      ? `轮次回放 / Round ${state.round}`
      : { overview: "实验总览", lineage: "因子谱系", files: "文件与完整日志" }[
          state.view
        ];
  $("#mode").textContent = snapshot ? "离线快照" : "实时读取";
  $("#footer").textContent =
    `${meta.path} · 数据读取时间 ${new Date(meta.generated_at).toLocaleString("zh-CN", { timeZone: "Asia/Shanghai", hour12: false })}（北京时间）`;
  $("#refresh").disabled = !!snapshot;
  $("#refresh").title = snapshot
    ? "离线快照固定于导出时间"
    : "重新读取磁盘上的实验产物";
}
function $$(s, root = document) {
  return [...root.querySelectorAll(s)];
}
const searchLabels = { utility: "训练池 RankIC", offspring: "子代提案", admitted: "入池次数" };
function chart(key, rows = meta.rounds) {
  const label = searchLabels[key] || labels[key];
  const value = (r) => key in searchLabels ? r[key] : r.metrics?.[state.split]?.[key];
  const points = rows
    .filter((r) => typeof value(r) === "number")
    .map((r) => ({ x: r.number, y: value(r) }));
  if (!points.length)
    return `<div class="chart"><h3>${label}</h3><div class="empty">无记录</div></div>`;
  const w = 340,
    h = 145,
    p = { l: 44, r: 12, t: 12, b: 25 },
    lo = Math.min(...points.map((p) => p.y)),
    hi = Math.max(...points.map((p) => p.y));
  const pad = (hi - lo || Math.max(Math.abs(hi) * 0.08, 0.01)) * 0.15,
    min = lo - pad,
    max = hi + pad;
  const X = (x) =>
      p.l + (x / Math.max(1, ...points.map((p) => p.x))) * (w - p.l - p.r),
    Y = (y) => p.t + ((max - y) / (max - min)) * (h - p.t - p.b);
  const line = points
    .map(
      (v, i) => (i ? "L" : "M") + X(v.x).toFixed(2) + "," + Y(v.y).toFixed(2),
    )
    .join(" ");
  const currentPoint =
    (state.view === "round" ? points.find((p) => p.x === state.round) : null) ||
    points.at(-1);
  return `<div class="chart"><h3><span>${label}</span><span class="big num">${key === "admitted" || key === "offspring" ? currentPoint.y : fmtMetric(key, currentPoint.y)}</span></h3><svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${label} 逐轮变化">${[
    0, 0.5, 1,
  ]
    .map((t) => {
      let y = p.t + t * (h - p.t - p.b);
      return `<line class="grid" x1="${p.l}" x2="${w - p.r}" y1="${y}" y2="${y}"/><text x="${p.l - 7}" y="${y + 3}" text-anchor="end">${num(max - t * (max - min), key === "admitted" || key === "offspring" ? 0 : 3)}</text>`;
    })
    .join(
      "",
    )}<path class="series" d="${line}"/>${points.map((v) => `<circle data-round="${v.x}" class="mark ${v.x === currentPoint.x ? "current" : ""}" cx="${X(v.x)}" cy="${Y(v.y)}" r="${v.x === currentPoint.x ? 4.5 : 3}"><title>Round ${v.x} · ${label} ${num(v.y, 6)} · 点击查看</title></circle>`).join("")}${[...new Set([0, Math.floor(points.at(-1).x / 2), points.at(-1).x])].map((x) => `<text x="${X(x)}" y="${h - 5}" text-anchor="middle">R${x}</text>`).join("")}</svg></div>`;
}
function charts() {
  const keys = state.allMetrics
    ? Object.keys(labels)
    : ["ric", "ret_sharpe", "ret_mdd"];
  return `<section class="panel"><div class="panel-head"><div><h2>指标轨迹</h2><p>点击曲线节点进入轮次；数值按原始 metrics 文件展示</p></div><div class="controls"><button data-split="Test" class="${state.split === "Test" ? "active" : ""}">Test</button><button data-split="Validation" class="${state.split === "Validation" ? "active" : ""}">Validation</button><button id="all-metrics">${state.allMetrics ? "收起" : "全部 11 项指标"}</button></div></div><div class="charts">${keys.map((k) => chart(k)).join("")}</div></section>`;
}
function overview() {
  const done = meta.rounds.filter((r) => r.complete);
  const last = done.at(-1);
  const rounds = done.filter((r) => r.number > 0);
  const total = (key) => rounds.reduce((sum, r) => sum + (r[key] || 0), 0);
  const evaluated = meta.rounds.filter((r) => r.evaluated).length;
  const trainCharts = panel("搜索过程", `<div class="charts">${chart("utility", done)}${chart("offspring", rounds)}${chart("admitted", rounds)}</div>`, "横轴为搜索轮次。点击数据点可查看当轮日志。");
  const stages = [
    ["evidence", "父因子与干预", "选择来源、AST 路径与实测证据"],
    ["candidates", "Actor 子代", "提案来源与引用的机制"],
    ["changes", "Critic 决策", "逐个核对竞争目标与入池结果"],
    ["pool", "因子池", "轮末权重与节点标签"],
  ];
  const workflow = last?.number ? panel(`第 ${last.number} 轮回放`, `<div class="workflow">${stages.map(([key, title, detail]) => `<button data-stage="${key}" data-round="${last.number}"><b>${title} ↗</b><small>${detail}</small></button>`).join("")}</div>`) : "";
  const status = meta.complete < meta.planned ? "搜索进行中" : evaluated === meta.planned + 1 ? "回测完成" : "搜索完成 · 等待回测写入";
  return `<div class="heading"><div><h1>实验总览</h1><p>${esc(meta.args.instrument.toUpperCase())} · ${esc(meta.args.ablation || "CF")} · seed ${esc(meta.args.seed)} · ${esc(meta.name.split("_").slice(5).join("_"))}</p></div>${tag(status)}</div>
    <div class="stats">${stat("已完成轮次", `${meta.complete} / ${meta.planned}`, `初始池 ${meta.rounds[0]?.pool_size ?? "—"} 个因子`)}${stat("子代提案", total("offspring"), "已完成轮次的提交数，含重复及无效公式")}${stat("入池次数", total("admitted"), "已完成轮次中的子代替换次数")}${stat("训练池 RankIC", num(last?.utility, 5), `初始池 ${num(meta.rounds[0]?.utility, 5)}`)}</div>
    ${workflow}${trainCharts}${evaluated ? charts() : panel("样本外回测", '<p class="muted">等待 Validation 和 Test 指标写入。</p>')}${meta.warnings.length ? `<div class="note warn">${meta.warnings.length} 行日志无法解析，完整内容可在事件记录和文件中查看。</div>` : ""}<section class="panel"><div class="panel-head"><div><h2>演化时间线</h2><p>进入一轮，追溯它的父因子、证据和每个候选的去留</p></div></div><div class="table-wrap"><table><thead><tr><th>轮次</th><th>状态</th><th class="num">提案</th><th class="num">入池</th><th class="num">${state.split} RankIC</th><th class="num">${state.split} Sharpe</th><th class="num">训练池 RankIC</th><th class="num">异常事件</th><th></th></tr></thead><tbody>${meta.rounds.map((r) => `<tr class="click-row" data-round="${r.number}"><td><strong>${r.number === 0 ? "初始化" : "Round " + String(r.number).padStart(2, "0")}</strong></td><td>${tag(r.number === 0 ? "种子池" : !r.complete ? "未完成" : !r.responses && r.skipped ? "接口失败 / 空轮" : r.admitted ? "有替换" : "保留池", !r.responses && r.skipped ? "bad" : "")}</td><td class="num">${r.offspring}</td><td class="num">${r.admitted}</td><td class="num">${num(r.metrics?.[state.split]?.ric)}</td><td class="num">${num(r.metrics?.[state.split]?.ret_sharpe)}</td><td class="num">${num(r.utility)}</td><td class="num ${r.errors ? "amber" : ""}">${r.errors}</td><td><button data-round="${r.number}" aria-label="打开第 ${r.number} 轮">查看 ↗</button></td></tr>`).join("")}</tbody></table></div></section>${panel(
    "运行配置",
    `<div class="schema">${Object.entries(meta.args)
      .map(
        ([k, v]) =>
          `<dt>${esc(k)}</dt><dd class="mono">${esc(v === null ? "null" : v)}</dd>`,
      )
      .join("")}</div>`,
  )}`;
}
function roundView() {
  const s = meta.rounds.find((r) => r.number === state.round);
  const update = events().find((e) => e.event === "update");
  const previous = meta.rounds.find((r) => r.number === state.round - 1);
  return `<div class="heading"><div><h1>${state.round === 0 ? "初始因子池" : `Round ${String(state.round).padStart(2, "0")}`} <span class="pill">${s.complete ? "已完成" : "记录未完成"}</span></h1><p>${state.round === 0 ? "搜索起点 · 种子因子及组合权重" : `${s.parents} 个父因子 · ${s.offspring} 个子代提案 · ${s.admitted} 次替换 · ${s.requests} 次模型请求`}</p></div><div class="controls"><button data-round="${state.round - 1}" ${state.round === 0 ? "disabled" : ""}>← 上一轮</button><button data-round="${state.round + 1}" ${!meta.rounds.some((r) => r.number === state.round + 1) ? "disabled" : ""}>下一轮 →</button></div></div><div class="stats">${stat("训练池 RankIC", num(s.utility), `相对上一轮 ${signed(s.utility != null && previous?.utility != null ? s.utility - previous.utility : null)}`)}${stat("Test RankIC", num(s.metrics?.Test?.ric), `初始池 ${num(meta.rounds[0]?.metrics?.Test?.ric)}`)}${stat("Test Sharpe", num(s.metrics?.Test?.ret_sharpe), `最大回撤 ${pct(s.metrics?.Test?.ret_mdd)}`)}${stat("异常 / 跳过", `${s.errors} / ${s.skipped}`, "包含无效机制、无效响应及接口异常")}</div><section class="panel"><div class="tabs">${[
    ["parents", "父因子回放"],
    ["changes", "新因子与去留"],
    ["pool", "本轮完整池"],
    ["metrics", "回测指标"],
    ["events", "全部事件"],
  ]
    .map(
      ([key, label]) =>
        `<button data-tab="${key}" class="${state.tab === key ? "active" : ""}">${label}</button>`,
    )
    .join("")}</div><div id="round-body">${roundBody()}</div></section>`;
}
function roundBody() {
  return {
    parents: parentExplorer,
    changes: changesView,
    pool: poolView,
    metrics: metricsView,
    events: eventsView,
  }[state.tab]();
}
function parentExplorer() {
  const parents = selectedParents();
  if (!parents.length)
    return `<div class="empty">初始化阶段没有父因子演化。<button data-tab="pool">查看 ${current.pool?.exprs?.length || 0} 个种子因子</button></div>`;
  state.parent = Math.min(state.parent, parents.length - 1);
  return `<div class="explorer"><nav class="parents" aria-label="本轮父因子">${parents
    .map((expr, i) => {
      const { id, summary, member } = parentInfo(expr);
      return `<button data-parent="${i}" class="${state.parent === i ? "active" : ""}"><span class="row"><strong>${esc(id)}</strong>${tag(summary)}</span><div class="expression">${esc(expr)}</div><span class="source">${member.source === "low_contribution" ? "低贡献组抽样" : member.source === "random" ? "随机抽样" : "来源未记录"}</span></button>`;
    })
    .join(
      "",
    )}</nav><article class="detail">${parentDetail(parents[state.parent])}</article></div>`;
}
function parentDetail(expr) {
  const es = parentEvents(expr),
    { id, decision, decisions, summary, member, chain } = parentInfo(expr);
  const feedback = es.find((e) => e.event === "actor_feedback");
  const understanding = es.find((e) => e.event === "understanding");
  const updated = es.find((e) => e.event === "understanding_update");
  return `<div class="panel-head"><h2>${esc(id)} <small class="muted">${esc(chain || "")} 因子链</small></h2>${chain ? `<button data-chain="${esc(chain)}">查看谱系 ↗</button>` : ""}</div>${formula(expr)}<div class="flow"><span>① 选择 · ${member.source === "low_contribution" ? "低贡献" : "随机/其他"}</span><span class="sep">→</span><span>② 干预 · ${es.filter((e) => e.event === "mechanism").length}</span><span class="sep">→</span><span>③ 提案 · ${es.filter((e) => e.event === "proposal").length}</span><span class="sep">→</span><span class="done">④ ${esc(summary)}</span></div><div class="note">删除贡献 ${signed(member.deletion_credit)}${v3Run() ? "" : " · " + esc(reasons[decision?.reason] || decision?.reason || summary)}</div><div class="tabs">${[
    ["evidence", "干预与反馈"],
    ["candidates", "子代与评分"],
    ["llm", "LLM 全记录"],
    ["history", "此链历史"],
  ]
    .map(
      ([k, t]) =>
        `<button data-ptab="${k}" class="${state.parentTab === k ? "active" : ""}">${t}</button>`,
    )
    .join("")}</div>${
    state.parentTab === "evidence"
      ? `${understanding ? `<section><h3>最初理解</h3><p class="prose">${esc(understanding.understanding)}</p></section>` : ""}<div class="subsection"><h3>反事实实验</h3>${
          es
            .filter(
              (e) => e.event === "mechanism" || e.event === "invalid_mechanism",
            )
            .map((e) => mechanism(e, feedback))
            .join("") || '<div class="empty">没有机制实测记录</div>'
        }</div>${feedback ? raw({evidence: feedback.evidence, roles: feedback.roles}, "Actor 收到的证据与角色判定") : ""}${updated ? `<section class="subsection"><h3>证据后的理解更新</h3><div class="note prose">${esc(updated.updated_understanding)}</div></section>` : ""}`
      : state.parentTab === "candidates"
        ? candidates(expr)
        : state.parentTab === "llm"
          ? llmView(es)
          : historyView(chain)
  }${raw(member, "父代选择原始字段")}${decisions.length ? raw(decisions, "本父因子的全部竞争决策") : ""}`;
}
function mechanism(e, feedback) {
  const p = e.proposal || e;
  const invalid = e.event === "invalid_mechanism";
  if (!invalid && (v3Run() || "pn" in e || "pn_rank" in e)) {
    const outcomes = ("pn" in e || "pn_rank" in e)
      ? [["pn", "PN · 原胜日转为非胜日"], ["ps", "PS · 原非胜日转胜"]]
      : [["delta_ic", "Δ IC"], ["delta_ric", "Δ RankIC"]];
    const role = feedback?.roles?.[e.id];
    return `<section class="evidence" id="mechanism-${esc(e.id)}"><h3>${tag(e.id)} AST ${esc(pretty(e.path))} ${role ? tag("Actor · " + role) : ""}</h3>
      <p class="prose">${esc(e.claim)}</p><p class="small muted">${esc(e.kind)} · 替换为 ${esc(e.replacement)}</p>${formula(e.counterfactual)}
      <div class="evidence-grid">${outcomes.map(([key, label]) => `<div><span>${label}</span><strong class="num">${key.startsWith("delta") ? signed(e[key]) : pct(e[key])}</strong>${e[key + "_rank"] != null ? `<small>预测排名 ${esc(e[key + "_rank"])}</small>` : ""}</div>`).join("")}</div>${raw(e, "机制原始记录")}</section>`;
  }
  const fields = [
    ["delta_ic", "Δ |RankIC|", "delta_cf"],
    ["delta_pool", "Δ Pool", "pool_credit"],
    ["distance", "Distance", "signal_distance"],
  ];
  return `<section class="evidence" id="mechanism-${esc(e.id || "invalid-" + e.__line)}"><h3>${tag(e.id || "无效干预", invalid ? "bad" : "")}<span>AST 路径 ${esc(pretty(p.path))}</span><small class="muted">日志 #${e.__line}</small></h3><p class="prose">${esc(p.description)}</p>${p.claim || p.reason ? `<p class="note prose">${esc(p.claim || p.reason)}</p>` : ""}<div class="edit">${formula(e.expression || "原结构见 AST 路径")}<span class="arrow">→</span>${formula(p.replacement)}</div>${invalid ? `<div class="note warn">${esc(e.error)}</div>` : `<div class="evidence-grid">${fields.map(([k, label, old]) => `<div><span class="muted">${label}</span><strong class="num">${signed(e[k] ?? e[old])}</strong><span>预测 ${esc(p.prediction?.[k] || "未记录")} · ${e.prediction_error?.[k] === true ? '<span class="red">方向不符</span>' : e.prediction_error?.[k] === false ? '<span class="green">方向吻合</span>' : "未判定"}</span></div>`).join("")}</div><p class="small muted" style="margin-top:10px">覆盖变化 ${num(e.coverage_change, 6)} · 共同样本排名相关 ${num(e.common_rank_correlation, 6)}</p><details><summary>完整反事实公式</summary><div>${formula(e.counterfactual)}</div></details>`}${raw(e, "机制全部字段")}</section>`;
}
function candidates(expr) {
  if (v3Run()) {
    return scoredProposals().filter(({p}) => p.parent === expr).map(candidateDetail).join("")
      || '<p class="empty">该父因子尚无子代提案。</p>';
  }
  const es = parentEvents(expr),
    { decision } = parentInfo(expr);
  const proposals = es.filter((e) => e.event === "proposal");
  if (!proposals.length)
    return `<div class="empty">没有子代提案${decision ? " · " + esc(reasons[decision.reason] || decision.reason || (decision.child ? "替换父因子" : "保留父因子")) : ""}</div>`;
  const v3 = current.pool?.search_policy === "alphacream_v3" || decision?.candidates?.some((c) => "ic" in c);
  const scoreFields = [[v3 ? "ic" : "reward", v3 ? "IC" : "RankIC"], ["pool_credit", "Pool credit"],
    ["max_correlation", "相关性"], ["cost", "Cost"], ["complexity", "复杂度"], ["score", "评分"]];
  return `${decision ? `<p class="small muted">父因子评分 ${num(decision.parent_score, 6)}${"parent_group_score" in decision ? ` · 父因子等价组评分 ${num(decision.parent_group_score, 6)}` : ""} · 子代在 Train 上竞争</p>` : ""}${proposals
    .map((p, i) => {
      const c = decision?.candidates?.find(
        (c) => c.expression === p.expression,
      );
      const invalid = es.find(
        (e) => e.event === "invalid" && e.expression === p.expression,
      );
      const admitted = decision?.child === p.expression;
      return `<section class="evidence"><h3>子代 ${i + 1} ${tag(admitted ? "入池 " + (decision.child_id || "") : invalid ? "无效" : !c ? "未进入候选评分" : "未入池", invalid ? "bad" : admitted ? "" : "warn")}</h3>${formula(p.expression)}<p class="prose" style="margin-top:10px">${esc(p.description)}</p><div class="controls" style="margin:10px 0">${(p.evidence_refs || []).map((id) => `<button data-evidence="${esc(id)}">证据 ${esc(id)} ↗</button>`).join("") || '<span class="small muted">探索提案，无直接证据引用</span>'}</div>${
        c
          ? `<div class="table-wrap"><table><thead><tr>${scoreFields.map(([, label]) => `<th>${label}</th>`).join("")}</tr></thead><tbody><tr>${scoreFields.map(([k]) => `<td class="num">${num(c[k], k === "complexity" ? 0 : 6)}</td>`).join("")}</tr></tbody></table></div><div class="flow">${[
              ["correlation_ok", "相关性门槛"],
              ["credit_ok", "正贡献门槛"],
              ["representative", "等价组代表"],
              ["eligible", "可竞争"],
            ]
              .filter(([key]) => key in c)
              .map(
                ([k, t]) =>
                  `<span class="${c[k] === true ? "green" : c[k] === false ? "red" : ""}">${t} ${c[k] === true ? "✓" : c[k] === false ? "✕" : "—"}</span>`,
              )
              .join("")}</div>`
          : `<div class="note warn">${esc(invalid?.error || "日志没有此提案的评分记录，可能在解析、去重阶段被过滤。")}</div>`
      }${raw({ proposal: p, candidate: c || null, invalid: invalid || null }, "提案与评价全部字段")}</section>`;
    })
    .join("")}`;
}
function calls(es) {
  const map = new Map();
  for (const e of es.filter((e) => e.task && e.attempt)) {
    const key = e.task + "|" + e.attempt;
    let c = map.get(key);
    if (!c) {
      c = { task: e.task, attempt: e.attempt, records: [] };
      map.set(key, c);
    }
    c.records.push(e);
    if (e.event === "llm_request") c.request = e;
    if (e.event === "llm_response") c.response = e;
    if (e.event === "llm_error") c.error = e;
  }
  return [...map.values()];
}
function llmView(es) {
  return `<div class="note">展示日志实际保存的内容。&lt;think&gt; 块单独展开；reasoning_chars 仅是字符计数，未保存的独立 reasoning_content 无法还原。日志行号用于核对并发请求的记录顺序。</div>${
    calls(es)
      .map((c) => {
        const text = c.response?.response || "";
        const thinks = [...text.matchAll(/<think>([\s\S]*?)<\/think>/gi)].map(
          (m) => m[1],
        );
        const final = text.replace(/<think>[\s\S]*?<\/think>/gi, "").trim();
        const orphan = text.includes("<think>") && !text.includes("</think>");
        return `<section class="evidence"><div class="call-head"><h3>${c.task === "reasoning" ? "反事实推理" : "子代生成"} · 第 ${c.attempt} 次尝试</h3>${tag(c.error ? "调用或校验异常" : c.response ? "收到响应" : "等待 / 未记录响应", c.error ? "bad" : "")}</div><p class="small muted">${date(c.request?.started_at)} · ${num(c.response?.elapsed_seconds ?? c.error?.elapsed_seconds, 1)} 秒 · finish ${esc(c.response?.finish_reason || "—")} · tokens ${c.response?.usage?.total_tokens ?? "—"}</p>${c.records
          .filter(
            (e) =>
              e.event === "invalid_llm_response" ||
              e.event === "llm_error" ||
              e.event === "llm_retry",
          )
          .map(
            (e) =>
              `<div class="note warn">${esc(eventNames[e.event])} · ${esc(e.error_detail || e.error || "等待 " + num(e.wait_seconds, 1) + " 秒")}</div>`,
          )
          .join(
            "",
          )}${c.request ? `${raw(c.request.system_prompt, "System prompt · 全文")}${raw(c.request.user_prompt, "User prompt · 全文（包含历史上下文）")}` : ""}${thinks.length ? raw(thinks.join("\n\n"), "模型日志中的思考文本 <think> · " + thinks.join("").length.toLocaleString() + " 字符") : c.response ? `<p class="small muted">${orphan ? "存在未闭合的 think 块，请查看原始响应。" : "本次 content 未包含完整 think 块。"} 独立推理字段计数 ${c.response.reasoning_chars ?? "未记录"}。</p>` : ""}${c.response ? raw(orphan ? text : final, "模型最终回答 · 全文") : ""}${raw(c.records, "请求 / 响应 / 校验 / 重试的全部字段")}</section>`;
      })
      .join("") || '<div class="empty">无 LLM 调用记录</div>'
  }`;
}
function changesView() {
  if (v3Run()) {
    const rows = scoredProposals();
    return `<div class="panel-head"><div><h2>${rows.length} 个子代提案</h2><p>点击一行可查看该父因子的证据、竞争目标与评分分量。</p></div></div>${rows.length ? proposalTable(rows) : '<p class="empty">本轮尚无子代提案。</p>'}`;
  }
  const es = events(),
    proposals = es.filter((e) => e.event === "proposal");
  return `<div class="panel-head"><div><h2>本轮 ${proposals.length} 个新提案</h2><p>点击提案回到对应父因子的证据与评分</p></div></div><div class="table-wrap"><table><thead><tr><th>父因子</th><th>子代公式</th><th>结果</th><th>依据</th><th class="num">评分</th></tr></thead><tbody>${proposals
    .map((p) => {
      const { id, decision } = parentInfo(p.parent),
        c = decision?.candidates?.find((c) => c.expression === p.expression),
        invalid = es.find(
          (e) => e.event === "invalid" && e.expression === p.expression,
        ),
        admitted = decision?.child === p.expression;
      return `<tr class="click-row" data-proposal-parent="${esc(p.parent)}"><td>${esc(id)}</td><td style="min-width:250px;max-width:650px">${formula(p.expression)}<div class="small muted">${esc(p.description)}</div></td><td>${tag(admitted ? "入池 " + (decision.child_id || "") : invalid ? "无效" : c ? "未入池" : "未评分", admitted ? "" : invalid ? "bad" : "warn")}</td><td>${esc((p.evidence_refs || []).join(", ") || "探索")}</td><td class="num">${num(c?.score, 6)}</td></tr>`;
    })
    .join(
      "",
    )}</tbody></table></div>${proposals.length ? "" : '<div class="empty">本轮没有子代提案</div>'}`;
}
function poolView() {
  const pool = current.pool;
  if (!pool) return '<div class="empty">尚无保存的池</div>';
  const before = new Set(current.before?.factor_ids || []);
  return `<div class="panel-head"><div><h2>${pool.exprs.length} 个池成员</h2><p>权重按保存的池快照展示；RankIC 为训练集单因子评价</p></div><div class="controls"><input id="pool-query" aria-label="搜索池成员" placeholder="搜索公式或 factor ID" value="${esc(state.poolQuery)}"></div></div><div class="table-wrap"><table><thead><tr><th>ID / 链</th><th>公式</th><th>状态</th><th class="num">RankIC</th><th class="num">Cost</th><th class="num">OLS 权重</th></tr></thead><tbody>${pool.exprs
    .map((expr, i) => ({ expr, i }))
    .filter(({ expr, i }) =>
      (expr + " " + pool.factor_ids?.[i])
        .toLowerCase()
        .includes(state.poolQuery.toLowerCase()),
    )
    .map(({ expr, i }) => {
      const m = pool.metrics?.[i] || {};
      return `<tr><td><button data-chain="${esc(pool.chain_ids?.[i] || pool.factor_ids?.[i] || "")}">${esc(pool.factor_ids?.[i] || i)}</button><div class="small muted">${esc(pool.chain_ids?.[i] || "")}</div></td><td style="min-width:250px">${formula(expr)}${pool.ast_tags?.[pool.factor_ids?.[i]] ? raw(pool.ast_tags[pool.factor_ids[i]], "查看 AST 节点与标签") : ""}</td><td>${tag(state.round === 0 ? "种子" : before.has(pool.factor_ids?.[i]) ? "沿用" : "本轮新入池")}</td><td class="num">${num(m.reward ?? m.ic, 6)}</td><td class="num">${num(m.cost, 6)}</td><td class="num">${num(pool.weights?.[i], 6)}</td></tr>`;
    })
    .join("")}</tbody></table></div>${raw(pool, "完整池快照（含所有字段）")}`;
}
function metricsView() {
  if (!Object.keys(current.metrics || {}).length)
    return '<p class="muted">等待本轮池快照的 Validation 和 Test 回测结果。</p>';
  const prev = meta.rounds.find((r) => r.number === state.round - 1);
  return `<div class="table-wrap"><table><thead><tr><th>指标</th><th class="num">Validation</th><th class="num">相对上一轮</th><th class="num">Test</th><th class="num">相对上一轮</th></tr></thead><tbody>${Object.entries(
    labels,
  )
    .map(
      ([key, label]) =>
        `<tr><td>${label}</td>${["Validation", "Test"].map((s) => `<td class="num">${fmtMetric(key, current.metrics?.[s]?.[key])}</td><td class="num">${signed(current.metrics?.[s]?.[key] != null && prev?.metrics?.[s]?.[key] != null ? current.metrics[s][key] - prev.metrics[s][key] : null)}</td>`).join("")}</tr>`,
    )
    .join("")}</tbody></table></div>${raw(current.metrics, "指标原始精度")}`;
}
function eventsView() {
  const es = events(),
    types = [...new Set(es.map((e) => e.event))];
  const filtered = es.filter(
    (e) =>
      (!state.eventType || state.eventType === e.event) &&
      (!state.eventQuery ||
        JSON.stringify(e)
          .toLowerCase()
          .includes(state.eventQuery.toLowerCase())),
  );
  const pageSize = 40,
    pages = Math.max(1, Math.ceil(filtered.length / pageSize));
  state.eventPage = Math.min(state.eventPage, pages - 1);
  return `<div class="controls"><select id="event-type" aria-label="事件类型"><option value="">全部事件类型</option>${types.map((t) => `<option value="${esc(t)}" ${state.eventType === t ? "selected" : ""}>${esc(eventNames[t] || t)} (${es.filter((e) => e.event === t).length})</option>`).join("")}</select><input id="event-query" placeholder="全文搜索公式、错误、提示词…" aria-label="全文搜索事件" value="${esc(state.eventQuery)}"><button data-download="round_${state.round}.jsonl">下载本轮原始日志</button></div><p class="search-count">${filtered.length} / ${es.length} 条记录 · 按原始日志顺序 · 行号对应 round_${state.round}.jsonl</p>${filtered
    .slice(state.eventPage * pageSize, (state.eventPage + 1) * pageSize)
    .map((e) =>
      raw(
        e,
        `#${e.__line} · ${eventNames[e.event] || e.event} · ${e.task || ""} ${e.error || e.factor || e.parent || e.expression || ""}`,
      ),
    )
    .join(
      "",
    )}<div class="pagination"><button data-event-page="${state.eventPage - 1}" ${state.eventPage === 0 ? "disabled" : ""}>上一页</button><span>${state.eventPage + 1} / ${pages}</span><button data-event-page="${state.eventPage + 1}" ${state.eventPage + 1 === pages ? "disabled" : ""}>下一页</button></div>${current.warnings.length ? raw(current.warnings, "未解析行与原文") : ""}`;
}
function historyView(chain) {
  if (!lineage || !memory) return '<div class="empty">正在读取谱系…</div>';
  const steps = lineage.filter(
    (e) => e.chain_id === chain && e.round < state.round,
  );
  const mem = (memory[chain] || []).filter(
    (e) => (e.round ?? e.decision?.round ?? Infinity) < state.round,
  );
  return `<p class="small muted">仅显示本轮之前的历史；模型当次实际收到的历史以 User prompt 为准。</p>${chainTimeline(steps)}${mem.length ? raw(mem, "此前记忆全部字段") : ""}`;
}
function chainTimeline(steps) {
  return `<div class="chain">${steps.map((e) => `<section class="chain-item"><header><button data-goto-parent="${esc(e.parent || "")}" data-at-round="${e.round}">R${e.round} ↗</button><strong>${esc(e.child_id || e.parent_id || "")}</strong>${tag(e.outcome === "seed" ? "种子" : e.child ? "替换" : "保留")}</header>${formula(e.child || e.parent)}${e.route ? `<p class="small muted">${routeLabel(e.route)} · 竞争目标</p>${formula(e.target)}` : ""}<p class="small muted">${esc(e.child_description || reasons[e.reason] || e.reason || "")}</p>${raw(e, "该次决策全部字段")}</section>`).join("")}</div>`;
}
function lineageView() {
  const seeds = (lineage || []).filter((e) => e.outcome === "seed");
  if (!state.chain) state.chain = seeds[0]?.chain_id;
  const steps = (lineage || []).filter((e) => e.chain_id === state.chain);
  return `<div class="heading"><div><h1>因子谱系</h1><p>按子代来源追踪每条种子链。全局竞争中的被比较因子单列在决策记录中。</p></div></div><section class="panel"><div class="controls"><label for="chain-select">选择因子链</label><select id="chain-select" class="lineage-select">${seeds.map((e) => `<option value="${esc(e.chain_id)}" ${e.chain_id === state.chain ? "selected" : ""}>${esc(e.chain_id + " · " + e.child)}</option>`).join("")}</select></div><div class="flow"><span>${steps.filter((e) => e.round > 0).length} 次演化决策</span><span>${steps.filter((e) => e.round > 0 && e.child).length} 次替换</span></div>${chainTimeline(steps)}${memory?.[state.chain] ? raw(memory[state.chain], "这条链的完整 memory.json 内容") : ""}</section>`;
}
function filesView() {
  const files = meta.files;
  return `<div class="heading"><div><h1>文件与完整日志</h1><p>${files.length} 个实验文件 · 原始字段、终端输出、收益数组与图表</p></div></div><section class="panel file-layout"><nav class="file-list" aria-label="实验产物">${files.map((f) => `<button data-file="${esc(f.name)}" class="${state.file === f.name ? "active" : ""}"><span>${esc(f.name)}</span><small>${bytes(f.size)}</small></button>`).join("")}</nav><div class="detail" id="file-content">${state.file ? '<div class="empty">正在读取文件…</div>' : '<div class="empty">选择左侧文件，查看完整内容。</div>'}</div></section>`;
}
async function showFile() {
  const name = state.file;
  if (!name) return;
  const target = $("#file-content");
  const intro = `<div class="panel-head"><h2>${esc(name)}</h2><button data-download="${esc(name)}">下载原文件</button></div>`;
  if (name.endsWith(".png")) {
    target.innerHTML =
      intro +
      `<img class="artifact" src="${fileURL(name)}" alt="${esc(name)}">`;
    return;
  }
  if (name.endsWith(".npy")) {
    target.innerHTML =
      intro +
      '<div class="note">NumPy 原始收益 / 日期数组。收益曲线可选择 profit_curves.png 查看，完整数组可下载。</div>';
    return;
  }
  const r = await api("/api/text/" + encodeURIComponent(name));
  if (state.file !== name) return;
  let content = r.text;
  try {
    if (name.endsWith(".json")) content = pretty(JSON.parse(content));
  } catch {}
  target.innerHTML =
    intro +
    `<p class="small muted">完整内容 · ${content.length.toLocaleString()} 字符</p><pre>${esc(content)}</pre>`;
}
async function render(scroll = false) {
  const version = ++requestVersion;
  try {
    if (state.view === "round") current = await getRound(state.round);
    if (state.view === "lineage" || state.parentTab === "history") {
      lineage ??= await api("/api/lineage");
      memory ??= await api("/api/memory");
    }
    if (version !== requestVersion) return;
    rawValues.clear();
    header();
    $("#content").innerHTML =
      state.view === "overview"
        ? overview()
        : state.view === "round"
          ? roundView()
          : state.view === "lineage"
            ? lineageView()
            : filesView();
    if (scroll) window.scrollTo(0, 0);
    const hash = new URLSearchParams({ view: state.view });
    if (state.round != null) hash.set("round", state.round);
    if (state.view === "round") {
      hash.set("parent", state.parent);
      hash.set("tab", state.tab);
      hash.set("detail", state.parentTab);
    }
    if (state.chain) hash.set("chain", state.chain);
    history.replaceState(null, "", "#" + hash);
    if (state.view === "files") await showFile();
  } catch (e) {
    $("#content").innerHTML =
      `<div class="note warn">读取失败 · ${esc(e.message)}。请刷新重试。</div>`;
    console.error(e);
  }
}
async function gotoRound(n, parent = null) {
  if (!meta.rounds.some((r) => r.number === n)) return;
  state.view = "round";
  state.round = n;
  state.parent = 0;
  state.eventPage = 0;
  state.eventType = "";
  state.eventQuery = "";
  state.poolQuery = "";
  current = await getRound(n);
  if (parent) {
    state.tab = "parents";
    state.parent = Math.max(0, selectedParents().indexOf(parent));
  }
  await render(true);
}
document.addEventListener("click", async (e) => {
  const b = e.target.closest("button,[data-round],[data-proposal-parent]");
  if (!b || b.disabled) return;
  const d = b.dataset;
  if (d.round !== undefined) {
    if (d.stage) {
      state.tab = ["changes", "pool"].includes(d.stage) ? d.stage : "parents";
      state.parentTab = d.stage === "candidates" ? "candidates" : "evidence";
    }
    await gotoRound(+d.round);
    return;
  }
  if (d.view) {
    state.view = d.view;
    await render(true);
    return;
  }
  if (d.tab) {
    state.tab = d.tab;
    await render();
    return;
  }
  if (d.parent !== undefined) {
    state.parent = +d.parent;
    await render();
    return;
  }
  if (d.ptab) {
    state.parentTab = d.ptab;
    await render();
    return;
  }
  if (d.split) {
    state.split = d.split;
    await render();
    return;
  }
  if (b.id === "all-metrics") {
    state.allMetrics = !state.allMetrics;
    await render();
    return;
  }
  if (d.proposalParent) {
    state.parent = Math.max(0, selectedParents().indexOf(d.proposalParent));
    state.tab = "parents";
    state.parentTab = "candidates";
    await render();
    if (d.line) document.getElementById("proposal-" + d.line)?.scrollIntoView({block: "center"});
    return;
  }
  if (d.evidence) {
    state.parentTab = "evidence";
    await render();
    document
      .getElementById("mechanism-" + d.evidence)
      ?.scrollIntoView({ behavior: "smooth", block: "center" });
    return;
  }
  if (d.chain) {
    state.chain = d.chain;
    state.view = "lineage";
    await render(true);
    return;
  }
  if (d.gotoParent !== undefined) {
    state.parentTab = "evidence";
    await gotoRound(+d.atRound, d.gotoParent);
    return;
  }
  if (d.eventPage !== undefined) {
    state.eventPage = +d.eventPage;
    await render();
    return;
  }
  if (d.download) {
    download(d.download);
    return;
  }
  if (d.file) {
    state.file = d.file;
    await render();
    return;
  }
  if (b.id === "theme") {
    document.body.classList.toggle("dark");
    try {
      localStorage.setItem(
        "cf-theme",
        document.body.classList.contains("dark") ? "dark" : "light",
      );
    } catch {}
    return;
  }
  if (b.id === "refresh") {
    cache.clear();
    lineage = memory = null;
    meta = await api("/api/meta");
    await render();
  }
});
document.addEventListener(
  "toggle",
  (e) => {
    const d = e.target;
    if (!d.matches("details[data-raw]") || !d.open || d.dataset.loaded) return;
    const v = rawValues.get(d.dataset.raw);
    const text = typeof v === "string" ? v : pretty(v);
    $("div", d).innerHTML = `<pre>${esc(text)}</pre>`;
    d.dataset.loaded = "true";
  },
  true,
);
document.addEventListener("change", async (e) => {
  if (e.target.id === "event-type") {
    state.eventType = e.target.value;
    state.eventPage = 0;
    await render();
  }
  if (e.target.id === "chain-select") {
    state.chain = e.target.value;
    await render();
  }
});
let searchTimer;
document.addEventListener("input", (e) => {
  const id = e.target.id;
  if (!["event-query", "pool-query"].includes(id)) return;
  const value = e.target.value,
    pos = e.target.selectionStart;
  clearTimeout(searchTimer);
  searchTimer = setTimeout(async () => {
    if (id === "event-query") {
      state.eventQuery = value;
      state.eventPage = 0;
    } else state.poolQuery = value;
    await render();
    const input = document.getElementById(id);
    input?.focus();
    input?.setSelectionRange(pos, pos);
  }, 250);
});
async function boot() {
  try {
    if (localStorage.getItem("cf-theme") === "dark")
      document.body.classList.add("dark");
  } catch {}
  const packed = $("#snapshot");
  if (packed) {
    const stream = new Blob([from64(packed.textContent.trim())])
      .stream()
      .pipeThrough(new DecompressionStream("gzip"));
    snapshot = JSON.parse(await new Response(stream).text());
  }
  meta = await api("/api/meta");
  const hash = new URLSearchParams(location.hash.slice(1));
  if (["overview", "round", "lineage", "files"].includes(hash.get("view")))
    state.view = hash.get("view");
  state.round = +(hash.get("round") || 0);
  if (!meta.rounds.some((r) => r.number === state.round))
    state.round = meta.rounds[0]?.number || 0;
  state.parent = Math.max(0, +(hash.get("parent") || 0));
  if (
    ["parents", "changes", "pool", "metrics", "events"].includes(
      hash.get("tab"),
    )
  )
    state.tab = hash.get("tab");
  if (["evidence", "candidates", "llm", "history"].includes(hash.get("detail")))
    state.parentTab = hash.get("detail");
  state.chain = hash.get("chain");
  await render();
}
boot().catch((e) => {
  $("#content").innerHTML =
    `<div id="boot-error">无法打开实验 · ${esc(e.message)}<p>离线报告请使用新版 Chrome / Edge。在线版可重新启动 viewer.py。</p></div>`;
  console.error(e);
});
