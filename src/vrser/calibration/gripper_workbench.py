"""Standalone loopback web workbench for dual-arm AGX gripper calibration (port 8772).

Supports:
1. PiPER & NERO gripper zeroing, stroke config (70/100 mm), and width mapping calibration.
2. PiPER & NERO grasp / release force threshold calibration (e.g., 0.15 N / 0.40 N).

Never sends arm joint motion or arm enable CAN frames.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import signal
import threading
import time
from urllib.parse import urlsplit

from vrser.hardware.bridge import Feedback
from vrser.calibration.gripper_calibration import (
    ARMS,
    FORCE_CAL_PATH,
    WIDTH_CAL_PATH,
    GripperError,
    analyze_force_samples,
    classify_grip_state,
    delete_force_sample,
    interpolate_width_mm,
    load_force_calibration,
    load_width_calibration,
    record_force_sample,
    run_locked_gripper_action,
    save_force_thresholds,
    save_width_calibration,
)

from vrser.paths import PROJECT_ROOT as ROOT, config_file

HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VRSER · 双臂夹爪标定工作台</title>
<style>
:root{
  --bg:#0f1720;--panel:#16202c;--panel2:#1c2938;--border:#2b3d52;
  --text:#e8f0f7;--muted:#8fa3b8;--accent:#2dd4bf;--blue:#38bdf8;
  --amber:#fbbf24;--red:#f87171;--green:#34d399;
}
*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--text);line-height:1.45}
header{background:var(--panel);border-bottom:1px solid var(--border);padding:14px 24px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px}
header h1{margin:0;font-size:18px;font-weight:650;letter-spacing:.3px}
header .sub{font-size:12px;color:var(--muted)}
header nav a{color:var(--blue);text-decoration:none;font-size:13px;margin-left:14px;padding:6px 10px;border:1px solid var(--border);border-radius:8px}
header nav a:hover{border-color:var(--blue)}
main{max-width:1280px;margin:0 auto;padding:18px 20px 48px}
.tabs{display:flex;gap:10px;margin-bottom:16px;flex-wrap:wrap}
.tab-btn{background:var(--panel);color:var(--muted);border:1px solid var(--border);padding:10px 18px;border-radius:10px;cursor:pointer;font-size:14px;font-weight:600}
.tab-btn.active{background:var(--panel2);color:var(--accent);border-color:var(--accent)}
.arm-bar{display:flex;align-items:center;gap:10px;margin-bottom:16px;flex-wrap:wrap}
.arm-pill{padding:8px 16px;border-radius:999px;border:1px solid var(--border);background:var(--panel);color:var(--text);cursor:pointer;font-weight:600;font-size:13px}
.arm-pill.active{border-color:var(--blue);background:#153147;color:#bfe6ff}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:16px}
.card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:16px}
.card h2{margin:0 0 12px;font-size:15px;font-weight:650;display:flex;align-items:center;justify-content:space-between;gap:8px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:12px}
.stat{background:var(--panel2);border:1px solid var(--border);border-radius:10px;padding:10px}
.stat .k{font-size:11px;color:var(--muted)}
.stat .v{font-size:20px;font-weight:700;margin-top:3px;font-variant-numeric:tabular-nums}
.badge{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:650;border:1px solid var(--border)}
.badge.ok{color:var(--green);border-color:rgba(52,211,153,.4);background:rgba(52,211,153,.1)}
.badge.warn{color:var(--amber);border-color:rgba(251,191,36,.4);background:rgba(251,191,36,.1)}
.badge.err{color:var(--red);border-color:rgba(248,113,113,.4);background:rgba(248,113,113,.1)}
.badge.info{color:var(--blue);border-color:rgba(56,189,248,.4);background:rgba(56,189,248,.1)}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:8px 0}
label.field{display:flex;flex-direction:column;gap:4px;font-size:12px;color:var(--muted)}
input[type=number],input[type=text],select{background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:7px 10px;font-size:13px;min-width:86px}
button{background:var(--panel2);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:8px 12px;font-size:13px;font-weight:600;cursor:pointer}
button:hover:not(:disabled){border-color:var(--blue)}
button:disabled{opacity:.45;cursor:not-allowed}
button.primary{background:#0f766e;border-color:#14b8a6;color:#ecfeff}
button.primary:hover:not(:disabled){background:#115e59}
button.danger{background:#5b1f26;border-color:#ef4444;color:#fee2e2}
button.warn{background:#5c4213;border-color:#f59e0b;color:#fef3c7}
.presets{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}
.presets button{padding:6px 10px;font-size:12px}
table{width:100%;border-collapse:collapse;font-size:13px;margin-top:8px}
th,td{border-bottom:1px solid var(--border);padding:7px 8px;text-align:left;font-variant-numeric:tabular-nums}
th{color:var(--muted);font-size:12px;font-weight:600}
.toast{position:fixed;right:20px;bottom:20px;background:#102a36;border:1px solid var(--accent);color:var(--text);padding:10px 14px;border-radius:10px;font-size:13px;max-width:440px;display:none;z-index:99;box-shadow:0 8px 24px rgba(0,0,0,.4)}
.toast.err{background:#34151a;border-color:var(--red)}
.gauge-wrap{margin:12px 0 8px}
.gauge{position:relative;height:22px;border-radius:999px;background:var(--bg);border:1px solid var(--border);overflow:hidden}
.gauge-zone-rel{position:absolute;top:0;bottom:0;left:0;background:rgba(56,189,248,.25)}
.gauge-zone-grp{position:absolute;top:0;bottom:0;right:0;background:rgba(52,211,153,.25)}
.gauge-bar{position:absolute;top:2px;bottom:2px;left:0;background:linear-gradient(90deg,var(--blue),var(--accent));border-radius:999px;transition:width .12s linear}
.gauge-mark{position:absolute;top:0;bottom:0;width:2px;background:#fff}
.gauge-labels{display:flex;justify-content:space-between;font-size:11px;color:var(--muted);margin-top:4px}
.hint{font-size:12px;color:var(--muted);margin:6px 0}
.warn-box{background:rgba(251,191,36,.12);border:1px solid rgba(251,191,36,.45);color:#fde68a;border-radius:8px;padding:8px 10px;font-size:12px;margin-bottom:10px;display:none}
.hidden{display:none !important}
</style>
</head>
<body>
<header>
  <div>
    <h1>VRSER · 双臂夹爪标定工作台</h1>
    <div class="sub">仅发送白名单夹爪帧（0x159 / 0x477 / 0x47D），绝不触发任何机械臂关节运动；保存开度标定后 8770 自动热生效。</div>
  </div>
  <nav>
    <a href="http://127.0.0.1:8770/" target="_blank">打开 8770 双臂数字孪生 ↗</a>
  </nav>
</header>

<main>
  <div class="arm-bar">
    <span class="sub">当前标定机械臂：</span>
    <button class="arm-pill active" id="arm-piper" onclick="selectArm('piper')">PiPER · can0</button>
    <button class="arm-pill" id="arm-nero" onclick="selectArm('nero')">NERO · can1</button>
    <span id="live-badge" class="badge warn">连接中…</span>
    <span id="grip-state-badge" class="badge info">—</span>
  </div>

  <div id="teach-warn" class="warn-box"></div>

  <div class="stats">
    <div class="stat"><div class="k">原始开度读数</div><div class="v" id="st-raw">—</div></div>
    <div class="stat"><div class="k">标定后实际内距</div><div class="v" id="st-cal">—</div></div>
    <div class="stat"><div class="k">实时夹持力 |F|</div><div class="v" id="st-force">—</div></div>
    <div class="stat"><div class="k">夹爪使能 / 固件行程</div><div class="v" id="st-meta">—</div></div>
  </div>

  <div class="tabs">
    <button class="tab-btn active" id="tab-btn-width" onclick="switchTab('width')">① 夹爪零点与开度数值标定</button>
    <button class="tab-btn" id="tab-btn-force" onclick="switchTab('force')">② 夹紧 / 松开力矩阈值标定</button>
  </div>

  <!-- TAB 1: WIDTH CALIBRATION -->
  <section id="tab-width" class="grid">
    <div class="card">
      <h2>硬件准备与开合测试 <span class="sub" id="w-arm-title">PiPER</span></h2>
      <div class="hint">1. 先查最大行程，抓网球(~66mm)建议设为 100 mm。2. 若完全闭合时原始读数≠0，先点「失能夹爪」用手捏紧闭合，再点「写入硬件零点」。</div>
      <div class="row">
        <button onclick="apiAction('query_range')">查询固件行程</button>
        <button onclick="apiAction('set_range',{max_range_mm:100})">设为 100 mm 行程</button>
        <button onclick="apiAction('set_range',{max_range_mm:70})">设为 70 mm 行程</button>
      </div>
      <div class="row">
        <button class="warn" onclick="apiAction('disable')">失能夹爪（便于手捏闭合）</button>
        <button class="danger" onclick="confirmZero()">写入硬件零点 (0xAE)</button>
      </div>
      <hr style="border:none;border-top:1px solid var(--border);margin:14px 0">
      <div class="row">
        <label class="field">指令开度 (mm)<input id="cmd-width" type="number" min="0" max="105" step="1" value="50"></label>
        <label class="field">指令力矩 (N)<input id="cmd-force" type="number" min="0.1" max="2.0" step="0.1" value="0.8"></label>
        <label class="field">开合速度 (mm/s)<input id="cmd-speed" type="number" min="5" max="150" step="5" value="35"></label>
        <button class="primary" style="margin-top:16px" onclick="sendMove()">发送缓速开合</button>
      </div>
      <div class="presets">
        <span class="sub" style="align-self:center">快捷开度：</span>
        <button onclick="quickMove(0)">0 mm</button>
        <button onclick="quickMove(20)">20 mm</button>
        <button onclick="quickMove(40)">40 mm</button>
        <button onclick="quickMove(60)">60 mm</button>
        <button onclick="quickMove(75)">75 mm</button>
        <button onclick="quickMove(90)">90 mm</button>
        <button onclick="quickMove(100)">100 mm</button>
      </div>
    </div>

    <div class="card">
      <h2>开度映射标定表（原始读数 → 实测内距）</h2>
      <div class="hint">每移动到一个档位，用尺子/卡尺测量两指<strong>内侧实际间距 (mm)</strong>，填入下方点击「记录当前点」。建议测 5~7 组（含 0 mm 和最大张开），完成后点击保存。</div>
      <div class="row">
        <label class="field">当前原始读数 (mm)<input id="pt-raw" type="number" step="0.1" readonly></label>
        <label class="field">实测内侧间距 (mm)<input id="pt-actual" type="number" min="0" max="130" step="0.5" placeholder="例如 40.0"></label>
        <button class="primary" style="margin-top:16px" onclick="addWidthPoint()">记录当前点</button>
      </div>
      <table>
        <thead><tr><th>#</th><th>SDK 原始读数 (mm)</th><th>实测内距 (mm)</th><th>偏差</th><th>操作</th></tr></thead>
        <tbody id="width-tbody"></tbody>
      </table>
      <div class="row" style="margin-top:12px;justify-content:space-between">
        <button onclick="clearWidthDraft()">清空草稿</button>
        <div class="row" style="margin:0">
          <button onclick="resetWidthDraft()">还原已保存</button>
          <button class="primary" onclick="saveWidthPoints()">保存到 gripper_calibration.json</button>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: FORCE CALIBRATION -->
  <section id="tab-force" class="grid hidden">
    <div class="card">
      <h2>实时夹持力监测 & 测试 <span class="sub" id="f-arm-title">PiPER</span></h2>
      <div class="gauge-wrap">
        <div class="gauge">
          <div class="gauge-zone-rel" id="gz-rel"></div>
          <div class="gauge-zone-grp" id="gz-grp"></div>
          <div class="gauge-bar" id="g-bar" style="width:0%"></div>
          <div class="gauge-mark" id="gm-rel" title="松开上限"></div>
          <div class="gauge-mark" id="gm-grp" title="夹紧下限"></div>
        </div>
        <div class="gauge-labels"><span>0.00 N</span><span id="gl-rel">松开 ≤ 0.15 N</span><span id="gl-grp">夹紧 ≥ 0.40 N</span><span>1.50 N</span></div>
      </div>

      <div class="row">
        <label class="field">测试目标开度 (mm)<input id="f-cmd-width" type="number" min="0" max="105" step="1" value="45"></label>
        <label class="field">测试夹持力 (N)<input id="f-cmd-force" type="number" min="0.1" max="2.0" step="0.1" value="0.8"></label>
        <label class="field">开合速度 (mm/s)<input id="f-cmd-speed" type="number" min="5" max="150" step="5" value="30"></label>
        <button class="primary" style="margin-top:16px" onclick="sendForceMove()">执行缓速夹持</button>
        <button style="margin-top:16px" onclick="sendReleaseTest()">缓速张开 (95mm)</button>
      </div>

      <hr style="border:none;border-top:1px solid var(--border);margin:14px 0">
      <div class="hint">推荐组合：先测 <strong>空载松开</strong>，再分别夹 <strong>刚性块（如木块/金属块）</strong> 和 <strong>网球</strong>，最后测一次 <strong>空夹到底</strong> 做防误判对照。</div>
      <div class="row">
        <label class="field" style="flex:1">物体/工况备注<input id="sample-label" type="text" placeholder="例如：40mm刚性块 / 网球"></label>
      </div>
      <div class="row">
        <button onclick="recordSample('open_idle')">记录：空载松开</button>
        <button class="primary" onclick="recordSample('grasp_rigid')">记录：刚性块夹紧</button>
        <button class="primary" onclick="recordSample('grasp_object')">记录：网球/目标件夹紧</button>
        <button class="warn" onclick="recordSample('empty_close')">记录：空夹到底对照</button>
      </div>
    </div>

    <div class="card">
      <h2>夹紧 / 松开判定阈值与样本分析</h2>
      <div id="force-advice" class="hint" style="color:var(--accent)"></div>
      <div class="row">
        <label class="field">松开上限 (N)<input id="th-rel" type="number" min="0.01" max="1.5" step="0.01" value="0.15"></label>
        <label class="field">夹紧下限 (N)<input id="th-grp" type="number" min="0.05" max="2.0" step="0.01" value="0.40"></label>
        <label class="field">最小物体厚度 (mm)<input id="th-minw" type="number" min="0" max="50" step="0.5" value="3.0"></label>
        <label class="field">稳态确认 (ms)<input id="th-dwell" type="number" min="50" max="2000" step="50" value="250"></label>
      </div>
      <div class="row">
        <button id="btn-apply-rec" onclick="applyRecommended()" disabled>填入系统推荐阈值</button>
        <button class="primary" onclick="saveThresholds()">保存当前机械臂判定阈值</button>
      </div>
      <table>
        <thead><tr><th>类型</th><th>备注</th><th>实测内距</th><th>|F| (N)</th><th>指令</th><th></th></tr></thead>
        <tbody id="force-tbody"></tbody>
      </table>
    </div>
  </section>
</main>

<div id="toast" class="toast"></div>

<script>
let currentArm = 'piper';
let latest = null;
let widthDrafts = {piper: [], nero: []};
let draftDirty = {piper: false, nero: false};
let thresholdDirty = {piper: false, nero: false};
let lastCmd = {piper: {w: null, f: null}, nero: {w: null, f: null}};
let toastTimer = null;

const KIND_LABELS = {
  open_idle: '空载松开',
  grasp_rigid: '刚性块夹紧',
  grasp_object: '网球/目标件',
  empty_close: '空夹到底'
};

function showToast(msg, isErr=false){
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.className = 'toast' + (isErr ? ' err' : '');
  el.style.display = 'block';
  clearTimeout(toastTimer);
  toastTimer = setTimeout(()=>{ el.style.display='none'; }, 3600);
}

async function postJson(url, body){
  const res = await fetch(url, {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify(body)
  });
  const data = await res.json();
  if(!res.ok) throw new Error(data.error || ('请求失败 ' + res.status));
  return data;
}

function switchTab(name){
  document.getElementById('tab-width').classList.toggle('hidden', name !== 'width');
  document.getElementById('tab-force').classList.toggle('hidden', name !== 'force');
  document.getElementById('tab-btn-width').classList.toggle('active', name === 'width');
  document.getElementById('tab-btn-force').classList.toggle('active', name === 'force');
}

function selectArm(arm){
  currentArm = arm;
  document.getElementById('arm-piper').classList.toggle('active', arm === 'piper');
  document.getElementById('arm-nero').classList.toggle('active', arm === 'nero');
  document.getElementById('w-arm-title').textContent = arm.toUpperCase();
  document.getElementById('f-arm-title').textContent = arm.toUpperCase();
  if(latest) render(latest, true);
}

async function apiAction(action, extra={}){
  try{
    const res = await postJson('/api/gripper/' + action, {arm: currentArm, ...extra});
    if(action === 'move') lastCmd[currentArm] = {w: extra.width_mm, f: extra.force_n};
    showToast(res.message || '操作已完成');
    await pollOnce();
  }catch(err){
    showToast(err.message, true);
  }
}

function confirmZero(){
  if(!confirm(`确认写入 ${currentArm.toUpperCase()} 夹爪硬件零点？\n请确保已先点击「失能夹爪」并用手将两指完全捏紧闭合！`)) return;
  apiAction('zero');
}

function sendMove(){
  const width_mm = Number(document.getElementById('cmd-width').value);
  const force_n = Number(document.getElementById('cmd-force').value);
  const speed_mm_s = Number(document.getElementById('cmd-speed').value);
  apiAction('move', {width_mm, force_n, speed_mm_s});
}

function quickMove(mm){
  document.getElementById('cmd-width').value = mm;
  sendMove();
}

function sendForceMove(){
  const width_mm = Number(document.getElementById('f-cmd-width').value);
  const force_n = Number(document.getElementById('f-cmd-force').value);
  const speed_mm_s = Number(document.getElementById('f-cmd-speed').value);
  apiAction('move', {width_mm, force_n, speed_mm_s});
}

function sendReleaseTest(){
  const force_n = Number(document.getElementById('f-cmd-force').value) || 0.8;
  const speed_mm_s = Number(document.getElementById('f-cmd-speed').value) || 30;
  apiAction('move', {width_mm: 95, force_n, speed_mm_s});
}

function renderWidthTable(){
  const rows = widthDrafts[currentArm] || [];
  const tbody = document.getElementById('width-tbody');
  if(!rows.length){
    tbody.innerHTML = '<tr><td colspan="5" class="sub">暂无标定点，请移动夹爪后量取实际内距并添加。</td></tr>';
    return;
  }
  tbody.innerHTML = rows.map((p, i)=>{
    const diff = (p[1] - p[0]).toFixed(1);
    return `<tr><td>${i+1}</td><td>${p[0].toFixed(2)}</td><td>${p[1].toFixed(2)}</td><td>${diff > 0 ? '+'+diff : diff} mm</td><td><button style="padding:3px 8px;font-size:11px" onclick="removeWidthPoint(${i})">删除</button></td></tr>`;
  }).join('');
}

function addWidthPoint(){
  const raw = Number(document.getElementById('pt-raw').value);
  const actual = Number(document.getElementById('pt-actual').value);
  if(!Number.isFinite(raw)){ showToast('当前没有有效的夹爪原始读数', true); return; }
  if(!Number.isFinite(actual) || actual < 0){ showToast('请输入有效的实测内侧间距 (mm)', true); return; }
  const list = widthDrafts[currentArm].filter(p => Math.abs(p[0] - raw) > 0.15);
  list.push([Number(raw.toFixed(2)), Number(actual.toFixed(2))]);
  list.sort((a,b)=>a[0]-b[0]);
  widthDrafts[currentArm] = list;
  draftDirty[currentArm] = true;
  document.getElementById('pt-actual').value = '';
  renderWidthTable();
  showToast(`已记录点：原始 ${raw.toFixed(2)} mm → 实测 ${actual.toFixed(2)} mm`);
}

function removeWidthPoint(idx){
  widthDrafts[currentArm].splice(idx, 1);
  draftDirty[currentArm] = true;
  renderWidthTable();
}

function clearWidthDraft(){
  widthDrafts[currentArm] = [];
  draftDirty[currentArm] = true;
  renderWidthTable();
}

function resetWidthDraft(){
  if(!latest) return;
  const saved = latest.width_calibration[currentArm]?.points_mm || [];
  widthDrafts[currentArm] = saved.map(p => [p[0], p[1]]);
  draftDirty[currentArm] = false;
  renderWidthTable();
}

async function saveWidthPoints(){
  try{
    const res = await postJson('/api/width/save', {arm: currentArm, points_mm: widthDrafts[currentArm]});
    draftDirty[currentArm] = false;
    showToast(res.message);
    await pollOnce();
  }catch(err){
    showToast(err.message, true);
  }
}

async function recordSample(kind){
  const label = document.getElementById('sample-label').value.trim() || KIND_LABELS[kind];
  const cmd = lastCmd[currentArm] || {};
  try{
    const res = await postJson('/api/force/sample', {
      arm: currentArm, kind, label,
      cmd_width_mm: cmd.w, cmd_force_n: cmd.f
    });
    showToast(res.message);
    await pollOnce();
  }catch(err){
    showToast(err.message, true);
  }
}

async function deleteSample(id){
  try{
    const res = await postJson('/api/force/delete', {arm: currentArm, id});
    showToast(res.message);
    await pollOnce();
  }catch(err){
    showToast(err.message, true);
  }
}

function applyRecommended(){
  const an = latest?.force_analysis?.[currentArm];
  if(!an || an.recommended_release_max_n == null) return;
  document.getElementById('th-rel').value = an.recommended_release_max_n;
  document.getElementById('th-grp').value = an.recommended_grasp_min_n;
  thresholdDirty[currentArm] = true;
  showToast('已填入推荐阈值，请点击「保存当前机械臂判定阈值」生效');
}

async function saveThresholds(){
  try{
    const res = await postJson('/api/force/thresholds', {
      arm: currentArm,
      thresholds: {
        release_max_n: Number(document.getElementById('th-rel').value),
        grasp_min_n: Number(document.getElementById('th-grp').value),
        min_object_width_mm: Number(document.getElementById('th-minw').value),
        dwell_ms: Number(document.getElementById('th-dwell').value),
      }
    });
    thresholdDirty[currentArm] = false;
    showToast(res.message);
    await pollOnce();
  }catch(err){
    showToast(err.message, true);
  }
}

['th-rel','th-grp','th-minw','th-dwell'].forEach(id=>{
  document.getElementById(id).addEventListener('input', ()=>{ thresholdDirty[currentArm] = true; });
});

function render(data, forceSync=false){
  latest = data;
  const info = data.arms[currentArm];
  const g = info.gripper || {};
  const badge = document.getElementById('live-badge');
  if(g.ok){
    badge.className = 'badge ok';
    badge.textContent = `CAN 在线 · ${g.interface || info.interface || '—'}`;
  }else{
    badge.className = 'badge err';
    badge.textContent = `夹爪离线 · ${g.error || '无反馈'}`;
  }

  const teachWarn = document.getElementById('teach-warn');
  const cs = info.controller_state || {};
  if(cs.mode_code === 2 && cs.teach_code === 1){
    teachWarn.style.display = 'block';
    teachWarn.textContent = `⚠️ ${currentArm.toUpperCase()} 当前处于拖动示教模式（mode=2, teach=1），部分夹爪 CAN 控制指令可能会被控制器忽略；请先结束示教再下发开合指令。`;
  }else{
    teachWarn.style.display = 'none';
  }

  document.getElementById('st-raw').textContent = g.ok ? g.raw_width_mm.toFixed(2) + ' mm' : '—';
  document.getElementById('st-cal').textContent = g.ok ? g.actual_width_mm.toFixed(2) + ' mm' : '—';
  document.getElementById('st-force').textContent = g.ok ? `${g.abs_force_n.toFixed(3)} N (${g.force_n >= 0 ? '+' : ''}${g.force_n.toFixed(3)})` : '—';
  const rangeTxt = info.last_range_mm ? `${info.last_range_mm} mm` : '未查询';
  document.getElementById('st-meta').textContent = g.ok ? `${g.enabled ? '已使能' : '已失能'} · ${rangeTxt}` : '—';

  if(g.ok) document.getElementById('pt-raw').value = g.raw_width_mm.toFixed(2);

  const gs = info.grip_state || {};
  const gBadge = document.getElementById('grip-state-badge');
  gBadge.textContent = gs.label ? `状态：${gs.label}` : '状态：—';
  gBadge.className = 'badge ' + (gs.code === 'grasped' ? 'ok' : gs.code === 'released' ? 'info' : gs.code === 'empty_closed' ? 'err' : 'warn');

  // Sync width draft if not dirty
  for(const arm of ['piper','nero']){
    if(!draftDirty[arm]){
      const saved = data.width_calibration[arm]?.points_mm || [];
      widthDrafts[arm] = saved.map(p => [p[0], p[1]]);
    }
  }
  renderWidthTable();

  // Sync thresholds
  const th = data.force_calibration.arms[currentArm].thresholds;
  if(forceSync || !thresholdDirty[currentArm]){
    document.getElementById('th-rel').value = th.release_max_n;
    document.getElementById('th-grp').value = th.grasp_min_n;
    document.getElementById('th-minw').value = th.min_object_width_mm;
    document.getElementById('th-dwell').value = th.dwell_ms;
  }

  // Gauge
  const maxScale = 1.5;
  const relPct = Math.min(100, (th.release_max_n / maxScale) * 100);
  const grpPct = Math.min(100, (th.grasp_min_n / maxScale) * 100);
  const curPct = g.ok ? Math.min(100, (g.abs_force_n / maxScale) * 100) : 0;
  document.getElementById('gz-rel').style.width = relPct + '%';
  document.getElementById('gz-grp').style.width = Math.max(0, 100 - grpPct) + '%';
  document.getElementById('gm-rel').style.left = relPct + '%';
  document.getElementById('gm-grp').style.left = grpPct + '%';
  document.getElementById('g-bar').style.width = curPct + '%';
  document.getElementById('gl-rel').textContent = `松开 ≤ ${th.release_max_n} N`;
  document.getElementById('gl-grp').textContent = `夹紧 ≥ ${th.grasp_min_n} N`;

  const an = data.force_analysis[currentArm];
  let adv = an.advice;
  if(an.max_idle_force_n != null || an.min_grasp_force_n != null){
    adv += `（空载最大 ${an.max_idle_force_n ?? '—'} N · 夹紧最小 ${an.min_grasp_force_n ?? '—'} N）`;
  }
  document.getElementById('force-advice').textContent = adv;
  document.getElementById('btn-apply-rec').disabled = an.recommended_release_max_n == null;

  const samples = data.force_calibration.arms[currentArm].samples || [];
  const ftbody = document.getElementById('force-tbody');
  if(!samples.length){
    ftbody.innerHTML = '<tr><td colspan="6" class="sub">暂无样本，请点击左侧按钮记录空载松开、刚性块夹紧与网球夹紧。</td></tr>';
  }else{
    ftbody.innerHTML = samples.slice().reverse().map(s=>{
      const cmdTxt = s.cmd_width_mm != null ? `${s.cmd_width_mm}mm / ${s.cmd_force_n}N` : '—';
      return `<tr><td>${KIND_LABELS[s.kind] || s.kind}</td><td>${s.label || '—'}</td><td>${s.actual_width_mm.toFixed(1)} mm</td><td><strong>${s.abs_force_n.toFixed(3)}</strong></td><td>${cmdTxt}</td><td><button style="padding:3px 8px;font-size:11px" onclick="deleteSample('${s.id}')">删</button></td></tr>`;
    }).join('');
  }
}

async function pollOnce(){
  try{
    const res = await fetch('/api/status', {cache:'no-store'});
    if(res.ok) render(await res.json());
  }catch(_){}
}

setInterval(pollOnce, 250);
pollOnce();
</script>
</body>
</html>
"""


class WorkbenchState:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.config = json.loads(config_file(self.root, "config.json").read_text())
        self.feedback = Feedback(self.root, self.config)
        self.lock = threading.RLock()
        self.last_range_mm = {}

    def close(self):
        self.feedback.close()

    def status(self):
        snap = self.feedback.snapshot()
        width_cal = load_width_calibration(self.root / WIDTH_CAL_PATH.name)
        force_cal = load_force_calibration(self.root / "records/gripper-force-calibration.json")
        arms_out = {}
        force_analysis = {}
        for arm in ARMS:
            row = snap[arm]
            grip = dict(row.get("gripper", {}))
            points = width_cal[arm].get("points_mm")
            thresholds = force_cal["arms"][arm]["thresholds"]
            if grip.get("ok"):
                raw_mm = float(grip["raw_width_mm"])
                actual_mm = interpolate_width_mm(raw_mm, points)
                force_n = float(grip["effort_raw"]) / 1000.0
                abs_force_n = abs(force_n)
                status_byte = int(grip.get("status", 0))
                grip.update(
                    actual_width_mm=round(actual_mm, 3),
                    force_n=round(force_n, 4),
                    abs_force_n=round(abs_force_n, 4),
                    enabled=bool(status_byte & 0x40),
                    homing=bool(status_byte & 0x80),
                )
                grip_state = classify_grip_state(abs_force_n, actual_mm, thresholds)
            else:
                grip_state = {"code": "offline", "label": "离线", "holding": False}
            with self.lock:
                last_range = self.last_range_mm.get(arm) or width_cal[arm].get("max_range_mm")
            arms_out[arm] = {
                "interface": row.get("interface"),
                "controller_state": row.get("controller_state"),
                "gripper": grip,
                "grip_state": grip_state,
                "last_range_mm": last_range,
            }
            force_analysis[arm] = analyze_force_samples(force_cal["arms"][arm]["samples"], thresholds)
        return {
            "timestamp": time.time(),
            "arms": arms_out,
            "width_calibration": width_cal,
            "force_calibration": force_cal,
            "force_analysis": force_analysis,
        }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _reply(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, code, payload):
        self._reply(code, json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            self._reply(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/status":
            self._json(200, self.server.state.status())
        else:
            self._json(404, {"error": "未找到资源"})

    def do_POST(self):
        allowed_hosts = {f"{h}:{self.server.server_port}" for h in ("127.0.0.1", "localhost")}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") not in allowed_hosts or (origin and urlsplit(origin).netloc not in allowed_hosts):
            self._json(403, {"error": "仅限本机访问"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= 65536:
                raise GripperError("请求体过长")
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise GripperError("请求格式无效")
            path = urlsplit(self.path).path
            state = self.server.state
            arm = body.get("arm")
            if arm not in ARMS:
                raise GripperError("请选择 PiPER 或 NERO")

            if path == "/api/gripper/query_range":
                res = run_locked_gripper_action(arm, state.config, lambda s: s.query_range())
                with state.lock:
                    state.last_range_mm[arm] = res["max_range_mm"]
                self._json(200, {"ok": True, "result": res, "message": f"{arm.upper()} 固件行程上限：{res['max_range_mm']} mm"})
            elif path == "/api/gripper/set_range":
                mm = body.get("max_range_mm")
                res = run_locked_gripper_action(arm, state.config, lambda s: s.set_range(mm))
                with state.lock:
                    state.last_range_mm[arm] = res["max_range_mm"]
                self._json(200, {"ok": True, "result": res, "message": f"{arm.upper()} 已写入最大行程 {res['max_range_mm']} mm"})
            elif path == "/api/gripper/disable":
                res = run_locked_gripper_action(arm, state.config, lambda s: s.disable())
                self._json(200, {"ok": True, "result": res, "message": f"{arm.upper()} 夹爪已失能，现在可手动捏紧闭合"})
            elif path == "/api/gripper/zero":
                res = run_locked_gripper_action(arm, state.config, lambda s: s.calibrate_zero())
                self._json(200, {"ok": True, "result": res, "message": f"{arm.upper()} 夹爪硬件零点写入成功 (ACK OK)"})
            elif path == "/api/gripper/move":
                w = body.get("width_mm")
                f = body.get("force_n", 0.8)
                spd = body.get("speed_mm_s", 35.0)
                live_g = state.status()["arms"][arm]["gripper"]
                start_w = live_g["raw_width_mm"] if live_g.get("ok") else None
                res = run_locked_gripper_action(
                    arm, state.config, lambda s: s.move(w, f, speed_mm_s=spd, start_width_mm=start_w)
                )
                self._json(200, {"ok": True, "result": res, "message": f"{arm.upper()} 缓速开合完成：{res['width_mm']} mm @ {res['force_n']} N（{res['speed_mm_s']} mm/s，{res['steps']} 步）"})
            elif path == "/api/width/save":
                with state.lock:
                    rng = state.last_range_mm.get(arm)
                saved = save_width_calibration(arm, body.get("points_mm"), max_range_mm=rng, path=state.root / WIDTH_CAL_PATH.name)
                self._json(200, {"ok": True, "width_calibration": saved, "message": f"{arm.upper()} 开度标定已保存（8770 将自动热更新）"})
            elif path == "/api/force/sample":
                live = state.status()["arms"][arm]["gripper"]
                if not live.get("ok"):
                    raise GripperError(f"{arm.upper()} 夹爪反馈离线，无法采样")
                saved = record_force_sample(
                    arm,
                    {
                        "kind": body.get("kind"),
                        "label": body.get("label"),
                        "cmd_width_mm": body.get("cmd_width_mm"),
                        "cmd_force_n": body.get("cmd_force_n"),
                        "raw_width_mm": live["raw_width_mm"],
                        "actual_width_mm": live["actual_width_mm"],
                        "force_n": live["force_n"],
                    },
                    path=state.root / "records/gripper-force-calibration.json",
                )
                self._json(200, {"ok": True, "force_calibration": saved, "message": f"已记录 {arm.upper()} 样本（|F|={live['abs_force_n']:.3f} N，内距 {live['actual_width_mm']:.1f} mm）"})
            elif path == "/api/force/delete":
                saved = delete_force_sample(arm, body.get("id"), path=state.root / "records/gripper-force-calibration.json")
                self._json(200, {"ok": True, "force_calibration": saved, "message": "已删除该力矩样本"})
            elif path == "/api/force/thresholds":
                saved = save_force_thresholds(arm, body.get("thresholds", {}), path=state.root / "records/gripper-force-calibration.json")
                self._json(200, {"ok": True, "force_calibration": saved, "message": f"{arm.upper()} 夹紧/松开判定阈值已保存"})
            else:
                self._json(404, {"error": "未知操作"})
        except (GripperError, ValueError, KeyError, TypeError, OSError) as exc:
            self._json(400, {"error": str(exc)})


def main():
    parser = argparse.ArgumentParser(description="VRSER dual-arm gripper calibration workbench")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8772)
    args = parser.parse_args()
    state = WorkbenchState(ROOT)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.state = state
    stop_event = threading.Event()

    def _stop(*_):
        stop_event.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    print(f"http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        state.close()


if __name__ == "__main__":
    main()
