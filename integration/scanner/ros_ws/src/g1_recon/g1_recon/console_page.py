"""V4.2: operator console page — orthographic top-down selection.

Replaces the inline PAGE of operator_ui.py (same serving contract: the
handler returns this string on GET /). Design goals:

- the top-down ORTHOGRAPHIC map is the primary selection tool: real scene
  geometry (GET /environment/map), map-frame rectangle with draggable
  borders/corners, scale bar, robot pose and camera footprint;
- feasibility is visible BEFORE launch: every selection change triggers a
  debounced POST /zone/validate (pure planner reuse) and the
  proposed lanes are drawn on both views;
- the axonometric view and the camera stream stay secondary and
  synchronized with the same selection state;
- technical parameters move to a collapsed advanced panel; the workflow
  follows A-Environment, B-Target, C-Review, D-Results.

All backend features are preserved: /click object scan (pixel or map point),
/zone (rect or polygon_map), /zone_preview, /extract, /scan, /stop, /drive,
scene selector cards, mesh + extraction downloads, ZQSD manual driving.
"""
PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<link rel="icon" href="data:,">
<title>G1 Scanner — operator console</title>
<style>
:root{
  --bg:#eceef1; --panel:#ffffff; --ink:#1a222d; --muted:#6b7480;
  --line:#dde1e6; --accent:#0b5cad; --accent-ink:#fff; --ok:#177a3d;
  --ok-bg:#e8f5ee; --danger:#c0392b; --warn:#b26a00; --warn-bg:#fdf3e0;
  --radius:8px; --shadow:0 1px 3px rgba(16,24,40,.10);
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;background:var(--bg);color:var(--ink);
  font:14px/1.45 "Segoe UI",system-ui,-apple-system,sans-serif}
header{display:flex;align-items:center;gap:12px;background:#16202c;
  color:#fff;padding:8px 16px}
header h1{font-size:16px;margin:0;font-weight:600;letter-spacing:.2px}
header .sub{color:#9fb0c0;font-size:12px}
.spacer{flex:1}
.chip{display:inline-flex;align-items:center;gap:6px;background:#243447;
  border-radius:999px;padding:3px 10px;font-size:12px;color:#dbe5ee}
.chip .dot{width:8px;height:8px;border-radius:50%;background:#7a8896}
.chip.ok .dot{background:#2ecc71}
.chip.run .dot{background:#f39c12;animation:pulse 1s infinite}
.chip.bad .dot{background:#e74c3c}
@keyframes pulse{50%{opacity:.4}}
button{font:inherit;border:1px solid var(--line);background:var(--panel);
  border-radius:var(--radius);padding:7px 14px;cursor:pointer}
button:hover{border-color:#b9c2cc}
button.primary{background:var(--accent);border-color:var(--accent);
  color:var(--accent-ink);font-weight:600}
button.primary:disabled{opacity:.45;cursor:not-allowed}
button.danger{background:#fff;border-color:#e3b3ad;color:var(--danger);
  font-weight:600}
button.go{background:var(--ok);border-color:var(--ok);color:#fff;
  font-weight:600;font-size:15px;padding:10px 18px;width:100%}
button.go:disabled{opacity:.4;cursor:not-allowed}
main{display:flex;gap:12px;padding:12px;height:calc(100vh - 46px)}
.workspace{flex:1;display:flex;flex-direction:column;gap:10px;min-width:0}
.stepper{display:flex;gap:6px;background:var(--panel);border:1px solid
  var(--line);border-radius:var(--radius);padding:6px 10px;box-shadow:var(--shadow)}
.step{display:flex;align-items:center;gap:7px;padding:4px 10px;border-radius:6px;
  font-size:13px;color:var(--muted)}
.step .n{width:20px;height:20px;border-radius:50%;background:#eef0f3;
  display:inline-flex;align-items:center;justify-content:center;font-size:11px;
  font-weight:700;color:var(--muted)}
.step.active{background:#e8f1f9;color:var(--accent);font-weight:600}
.step.active .n{background:var(--accent);color:#fff}
.step.done .n{background:var(--ok);color:#fff}
.step.done{color:var(--ink)}
/* V4.3: la grille .views (bascule caméra/dessus) est définie plus bas */
.mapwrap{flex:1;position:relative;background:#f7f8f9;border:1px solid
  var(--line);border-radius:var(--radius);overflow:hidden;min-height:0;
  box-shadow:var(--shadow)}
#map{position:absolute;inset:0;width:100%;height:100%;display:block;
  cursor:crosshair}
/* V4.3 pan : cursor grab quand le déplacement est disponible, grabbing
   pendant le glisser (distingue pan et sélection sans ambiguïté) */
#map.pannable{cursor:grab}
#map.panning{cursor:grabbing !important}
.maplegend{position:absolute;top:8px;right:8px;background:rgba(255,255,255,.92);
  border:1px solid var(--line);border-radius:6px;padding:6px 10px;
  font-size:11px;color:var(--ink);pointer-events:none}
.maplegend .li{display:flex;align-items:center;gap:6px;margin:2px 0}
.maplegend .sw{width:10px;height:10px;border-radius:2px}
.minirow{display:flex;gap:10px;height:230px}
/* --- V4.3 : bascule de vues (caméra par défaut) ----------------------- */
.views{flex:1;display:grid;gap:10px;min-height:0;
  grid-template-columns:1fr 1fr;grid-template-rows:1fr 230px}
#paneMap{grid-column:1/3;grid-row:1;min-height:0}
#paneCam{grid-column:1;grid-row:2;min-height:0}
#paneAxo{grid-column:2;grid-row:2;min-height:0}
body[data-view=cam] .views{grid-template-rows:1fr minmax(200px,34%) 0}
body[data-view=cam] #paneCam{grid-column:1/3;grid-row:1}
body[data-view=cam] #paneMap{grid-column:1/3;grid-row:2}
body[data-view=cam] #paneAxo{display:none}
body[data-view=both] .views{grid-template-rows:1fr 0;
  grid-template-columns:1.15fr 1fr}
body[data-view=both] #paneCam{grid-column:1;grid-row:1}
body[data-view=both] #paneMap{grid-column:2;grid-row:1}
body[data-view=both] #paneAxo{display:none}
.viewtoggle{display:flex;background:#243447;border-radius:8px;padding:2px;gap:2px}
.viewtoggle button{background:transparent;border:none;color:#9fb0c0;
  padding:5px 12px;border-radius:6px;font-size:12.5px}
.viewtoggle button.on{background:#0b5cad;color:#fff;font-weight:600}
.maplayer{position:absolute;left:8px;top:8px;display:flex;gap:4px;
  align-items:center;background:rgba(255,255,255,.92);border:1px solid
  var(--line);border-radius:6px;padding:3px 6px}
.maplayer button{padding:3px 8px;font-size:11px;border-radius:4px}
.maplayer button.on{background:#e8f1f9;border-color:var(--accent);
  color:var(--accent);font-weight:600}
.maplayer .reflabel{font-size:11px;color:var(--muted);display:flex;
  align-items:center;gap:4px;margin-left:4px}
.mapchip{position:absolute;left:8px;bottom:8px;background:rgba(22,32,44,.85);
  color:#dbe5ee;border-radius:6px;padding:3px 10px;font-size:11px;
  pointer-events:none;max-width:70%}
.camstate{margin-left:auto;font-size:10.5px;font-weight:600;padding:1px 8px;
  border-radius:999px;background:#eef0f3;color:var(--muted)}
.camstate.ok{background:#e8f5ee;color:var(--ok)}
.camstate.warn{background:var(--warn-bg);color:var(--warn)}
.camstate.bad{background:#fdecea;color:var(--danger)}
#paneCam .body img{cursor:crosshair}
.minicard{background:var(--panel);border:1px solid var(--line);
  border-radius:var(--radius);box-shadow:var(--shadow);overflow:hidden;
  display:flex;flex-direction:column}
.minicard h3{margin:0;padding:6px 10px;font-size:12px;font-weight:600;
  color:var(--muted);border-bottom:1px solid var(--line);background:#fafbfc}
.minicard .body{flex:1;min-height:0;position:relative}
#video{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;
  background:#111}
#axo{position:absolute;inset:0;width:100%;height:100%}
.panel{width:390px;flex:none;display:flex;flex-direction:column;gap:10px;
  overflow-y:auto}
.card{background:var(--panel);border:1px solid var(--line);
  border-radius:var(--radius);box-shadow:var(--shadow);padding:12px 14px}
.card h2{font-size:13px;margin:0 0 8px;display:flex;align-items:center;gap:8px;
  text-transform:uppercase;letter-spacing:.4px;color:#3c4650}
.card h2 .n{width:20px;height:20px;border-radius:50%;background:#eef0f3;
  display:inline-flex;align-items:center;justify-content:center;font-size:11px;
  font-weight:700;color:var(--muted)}
.card.active{border-color:var(--accent);box-shadow:0 0 0 2px #d6e6f5}
.scenegrid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.scenecard{border:1px solid var(--line);border-radius:6px;overflow:hidden;
  cursor:pointer;position:relative;background:#fff}
.scenecard img{width:100%;height:52px;object-fit:cover;display:block}
.scenecard .nm{font-size:11px;padding:4px 6px 5px;font-weight:600}
.scenecard.sel{border-color:var(--accent);box-shadow:0 0 0 2px #d6e6f5}
.scenecard.dis{opacity:.5;pointer-events:none}
.scenecard .lvl{position:absolute;top:3px;left:3px;background:rgba(22,32,44,.8);
  color:#fff;font-size:9px;border-radius:3px;padding:1px 4px}
.scenecard .busy{position:absolute;inset:0;background:rgba(255,255,255,.85);
  display:flex;align-items:center;justify-content:center;font-size:11px}
.modes{display:flex;gap:6px;margin-bottom:10px}
.modes button{flex:1;padding:7px 4px;font-size:12px}
.modes button.on{background:#e8f1f9;border-color:var(--accent);color:var(--accent);
  font-weight:600}
.hint{font-size:12px;color:var(--muted);margin:6px 0 0}
.selinfo{margin-top:8px;font-size:13px}
.selinfo .dim{font-size:15px;font-weight:600}
.propbtn{margin-top:8px;width:100%}
table.feas{width:100%;border-collapse:collapse;font-size:12.5px;margin-top:6px}
table.feas td{padding:3px 2px}
table.feas td:last-child{text-align:right;font-weight:600;font-family:var(--mono)}
.verdict{border-radius:6px;padding:8px 10px;font-size:12.5px;margin-top:8px}
.verdict.ok{background:var(--ok-bg);color:var(--ok)}
.verdict.bad{background:#fbeae8;color:var(--danger)}
.verdict.check{background:#eef2f6;color:var(--muted)}
.notice{border-radius:6px;padding:8px 10px;font-size:12.5px;margin-top:8px}
.notice.ok{background:var(--ok-bg);color:var(--ok)}
.notice.bad{background:#fbeae8;color:var(--danger)}
.scan-outcome{border-radius:6px;padding:8px 10px;font-size:12.5px;margin-top:8px}
.scan-outcome.running{background:#fff4d6;color:#745500}
.scan-outcome.success{background:var(--ok-bg);color:var(--ok)}
.scan-outcome.abandoned{background:#fbeae8;color:var(--danger)}
.zonestate{font-size:12.5px;color:var(--warn);margin:6px 0 0}
details.adv{margin-top:6px;border-top:1px dashed var(--line);padding-top:8px}
details.adv summary{cursor:pointer;font-size:12px;color:var(--muted)}
label{display:block;font-size:12.5px;margin-top:8px;color:#3c4650}
input[type=range]{width:100%}
select,input[type=number]{font:inherit;padding:4px 6px;border:1px solid
  var(--line);border-radius:5px;width:100%}
.dl{display:block;margin-top:8px}
.dl button{width:100%}
pre.status{background:#16202c;color:#c7d5e2;font-size:11px;padding:8px;
  border-radius:6px;overflow:auto;max-height:200px;margin:6px 0 0}
.warnbanner{background:var(--warn-bg);border:1px solid #ecd9b0;color:var(--warn);
  border-radius:6px;padding:8px 10px;font-size:12.5px;margin-bottom:8px}
</style></head><body>
<header>
  <h1>G1 Scanner</h1><span class="sub">operator console</span>
  <span class="spacer"></span>
  <div class="viewtoggle" id="viewToggle" title="Main view selection">
    <button id="vCam" onclick="setViewMode('cam')">Camera</button>
    <button id="vMap" onclick="setViewMode('map')">Top-down view</button>
    <button id="vBoth" onclick="setViewMode('both')">Both</button>
  </div>
  <span class="chip" id="mapChip"><span class="dot"></span><span
    id="mapChipText">mapping…</span></span>
  <span class="chip" id="sceneChip"><span class="dot"></span><span
    id="sceneChipText">scene…</span></span>
  <span class="chip" id="robotChip"><span class="dot"></span><span
    id="robotChipText">connecting…</span></span>
  <button id="precBtn" onclick="togglePrecision()"
    title="Precision teleop: reduced speed scale (0.3x, provisional). Does not change normal manual driving.">Precision: off</button>
  <button class="danger" onclick="doStop()">Stop</button>
</header>
<main>
  <section class="workspace">
    <div class="stepper" id="stepper">
      <span class="step" id="stepA"><span class="n">A</span>Environment</span>
      <span class="step" id="stepB"><span class="n">B</span>Target</span>
      <span class="step" id="stepC"><span class="n">C</span>Review</span>
      <span class="step" id="stepD"><span class="n">D</span>Results</span>
    </div>
    <div class="views">
      <div class="mapwrap" id="paneMap">
        <canvas id="map"></canvas>
        <div class="maplegend">
          <div class="li"><span class="sw" style="background:#fafcf9;border:1px solid #9fb5a5"></span>free (observed)</div>
          <div class="li"><span class="sw" style="background:#d65c1a"></span>occupied (observed)</div>
          <div class="li"><span class="sw" style="background:#dfe3e8;border:1px solid #b9c2cc"></span>unknown / insufficient evidence</div>
          <div class="li"><span class="sw" style="background:#0b5cad;opacity:.25"></span>selected area</div>
          <div class="li"><span class="sw" style="background:#0e8a72"></span>planned route</div>
          <div class="li"><span class="sw" style="background:#16202c"></span>robot</div>
        </div>
        <div class="maplayer">
          <button id="lOcc" class="on" onclick="setMapLayer('occ')">Occupancy</button>
          <button id="lBev" onclick="setMapLayer('bev')"
            title="RGB-D 3D points projected onto the map XY plane">RGB-D BEV</button>
          <button id="panBtn" onclick="setPanMode(!S.panMode)" title="Pan the view: enable then drag (or Space + drag, or middle button). Zoom: mouse wheel.">✥ Pan</button>
          <label class="reflabel" title="MuJoCo geometry — diagnostics only, never the operational map">
            <input type="checkbox" id="refToggle" onchange="setReference(this.checked)">
            GT reference</label>
        </div>
        <div class="mapchip" id="mapState"></div>
      </div>
      <div class="minicard" id="paneCam">
        <h3><span>Camera view</span><span class="camstate" id="camState">…</span></h3>
        <div class="body"><img src="/stream.mjpeg" id="video"
          alt="robot camera stream"></div>
      </div>
      <div class="minicard" id="paneAxo">
        <h3>3D view — MuJoCo reference (diagnostics)</h3>
        <div class="body"><canvas id="axo"></canvas></div>
      </div>
    </div>
  </section>
  <aside class="panel">
    <div id="geoWarn"></div>
    <div class="card" id="cardA">
      <h2><span class="n">A</span>Environment</h2>
      <div class="scenegrid" id="sceneGrid"></div>
      <p class="hint">Switching reloads the simulation (robot back at its start);
        not possible during a scan.</p>
    </div>
    <div class="card" id="cardB">
      <h2><span class="n">B</span>Target</h2>
      <div class="modes">
        <button id="mObj" onclick="setMode('object')">Object</button>
        <button id="mZone" class="on" onclick="setMode('zone')">Zone</button>
        <button id="mExt" onclick="setMode('extract')">Extract</button>
      </div>
      <div id="modeHelp" class="hint">Drag on the map to draw the zone
        to scan. Handles to adjust; drag inside to
        move it. Feasibility is reviewed continuously.</div>
      <div class="selinfo" id="selInfo"></div>
      <button class="propbtn" id="proposeBtn" onclick="doPropose()"
        hidden>Suggest a suitable zone</button>
    </div>
    <div class="card" id="cardC">
      <h2><span class="n">C</span>Review</h2>
      <div id="feasBox"><p class="hint">Draw or adjust the selection:
        the review appears here.</p></div>
      <div id="scanActions" hidden style="margin-top:10px">
        <button class="go" id="goBtn" onclick="doLaunch()">Start scan</button>
      </div>
    </div>
    <div class="card" id="cardD">
      <h2><span class="n">D</span>Results</h2>
      <p class="zonestate" id="zonestate"></p>
      <div class="row" style="margin-top:6px">
        <select id="meshFormat" onchange="updateMeshLink()">
          <option value="geometry">Geometry (PLY)</option>
          <option value="vertex_color">Color (PLY, vertex colors)</option>
          <option value="texture_obj">Textured (OBJ + PNG texture)</option>
          <option value="zip">Full package (ZIP)</option>
        </select>
      </div>
      <a id="meshlink" class="dl" download hidden><button
          onclick="downloadMesh()">Download mesh</button></a>
      <a id="extractlink" class="dl" download hidden><button
          onclick="downloadExtract()">Download extract</button></a>
      <div class="notice" id="notice" hidden></div>
      <div class="scan-outcome" id="scanOutcome" aria-live="polite"
        hidden></div>
      <details class="adv">
        <summary>Advanced settings</summary>
        <label>Analysis radius (object scan)
          <input id="radius" type="range" min="0.08" max="0.30" step="0.01"
                 value="0.15" oninput="advChanged()">
          <span id="radiusout">0.15</span> m</label>
        <label><input id="useHeight" type="checkbox" checked
          onchange="advChanged()"> scan at 0.6 m height</label>
        <label>Context margin (extract)
          <input id="extractMargin" type="number" min="0" max="0.5"
                 step="0.01" value="0.05" onchange="advChanged()"> m</label>
        <label><input id="partialOk" type="checkbox" checked
          onchange="advChanged()"> partial scan allowed (the system scans
          the accessible part when the whole zone is not feasible)</label>
        <details class="adv"><summary>Raw technical state</summary>
          <pre class="status" id="status">connecting…</pre></details>
      </details>
    </div>
  </aside>
</main>
<script>
"use strict";
// ============================== état global ==============================
const S = {
  mode: 'zone',                 // object | zone | extract
  viewMode: 'cam',              // V4.3: cam (défaut) | map | both
  mapLayer: 'occ',              // V4.3: occupation | bev couleur
  showReference: false,         // V4.3: GT MuJoCo = diagnostic, off par défaut
  camPoint: null,               // V4.3: dernier point mesuré depuis la caméra
  map: null,                    // GET /environment/map
  scenes: null,
  view: {cx: 0, cy: 0, ppm: 140},   // centre map (m) + px par mètre
  panMode: false,               // V4.3: bouton « Déplacer » actif
  spaceHeld: false,             // V4.3: Espace maintenue = pan temporaire
  sel: null,                    // {x0,y0,x1,y1} en coordonnées map
  drag: null,                   // interaction en cours
  feas: null,                   // résultat /zone/validate
  feasSeq: 0, feasWait: false, feasDirty: false, feasTimer: null,
  proposal: null,
  status: null,
  extraction: null,
};
const STORE_KEY = 'g1_console_v43';

// ============================== persistance ==============================
function saveState(){
  try { localStorage.setItem(STORE_KEY, JSON.stringify({
    mode: S.mode, sel: S.sel, viewMode: S.viewMode,
    mapLayer: S.mapLayer, view: S.view, panMode: S.panMode,
    radius: document.getElementById('radius').value,
    useHeight: document.getElementById('useHeight').checked,
    extractMargin: document.getElementById('extractMargin').value,
  })); } catch(e){}
}
function loadState(){
  try {
    const st = JSON.parse(localStorage.getItem(STORE_KEY) || 'null');
    if (!st) return;
    if (st.mode) S.mode = st.mode;
    if (st.sel && st.sel.length === 4) S.sel = st.sel;
    if (st.viewMode) S.viewMode = st.viewMode;
    if (st.mapLayer) S.mapLayer = st.mapLayer;
    if (st.panMode !== undefined) S.panMode = !!st.panMode;
    // cadrage carte (pan/zoom) conservé entre les vues et après rechargement
    if (st.view && isFinite(st.view.cx) && isFinite(st.view.cy) &&
        st.view.ppm > 0){ S.view = st.view; S.viewRestored = true; }
    if (st.radius) document.getElementById('radius').value = st.radius;
    if (st.useHeight !== undefined)
      document.getElementById('useHeight').checked = st.useHeight;
    if (st.extractMargin !== undefined)
      document.getElementById('extractMargin').value = st.extractMargin;
  } catch(e){}
}
function advChanged(){
  document.getElementById('radiusout').textContent =
    document.getElementById('radius').value;
  saveState(); scheduleValidate();
}

// ============================== bascule de vues (V4.3) ===================
function setViewMode(mode){
  S.viewMode = mode;
  document.body.dataset.view = mode;
  for (const [id, m] of [['vCam','cam'], ['vMap','map'], ['vBoth','both']]){
    document.getElementById(id).classList.toggle('on', m === mode);}
  saveState();
  // le layout change les tailles des canvas : redessiner après reflow
  requestAnimationFrame(() => { drawMap(); drawAxo(); });
}
function setMapLayer(layer){
  S.mapLayer = layer;
  document.getElementById('lOcc').classList.toggle('on', layer === 'occ');
  document.getElementById('lBev').classList.toggle('on', layer === 'bev');
  saveState(); drawMap();
}
function setReference(on){
  S.showReference = !!on; drawMap(); drawAxo();
}

// ============================== notices ==================================
const NOTICE_MIN_MS = 10000;
let noticeShownAt = 0;
function setNotice(text, ok){
  const el = document.getElementById('notice');
  el.textContent = text; el.hidden = false;
  el.className = 'notice ' + (ok ? 'ok' : 'bad');
  noticeShownAt = Date.now();}
function clearNoticeIfStale(){
  if (noticeShownAt && Date.now() - noticeShownAt >= NOTICE_MIN_MS){
    const el = document.getElementById('notice');
    el.hidden = true; el.textContent = ''; noticeShownAt = 0;}}
function renderScanOutcome(result){
  const el = document.getElementById('scanOutcome');
  if (!result){ el.hidden = true; el.textContent = ''; return; }
  const state = ['en cours', 'réussi', 'abandonné'].includes(result.state) ?
    result.state : result.success === true ? 'réussi' :
      result.success === false ? 'abandonné' : 'en cours';
  const style = state === 'réussi' ? 'success' :
    state === 'abandonné' ? 'abandoned' : 'running';
  el.className = 'scan-outcome ' + style;
  el.textContent = 'Object scan ' + state +
    (result.message ? ' — ' + result.message : '');
  el.hidden = false;
}
function scanOutcomeFromResponse(result){
  if (result && ['en cours', 'réussi', 'abandonné'].includes(result.state))
    return result;
  if (result && result.success === true)
    return {state: 'réussi', success: true, message: result.message || ''};
  if (result && result.success === false)
    return {state: 'abandonné', success: false,
      message: result.message || result.error || 'Scan failed.'};
  return {state: 'abandonné', success: false,
    message: result && (result.error || result.message) ||
      'No scan result was returned.'};
}

// ============================== conversion ===============================
function world2scr(x, y){
  const c = document.getElementById('map');
  // Rendering and pointer events use CSS pixels; c.width/height are DPR-scaled.
  return [c.clientWidth/2 + (x - S.view.cx) * S.view.ppm,
          c.clientHeight/2 - (y - S.view.cy) * S.view.ppm];}
function scr2world(px, py){
  const c = document.getElementById('map');
  return [(px - c.clientWidth/2)/S.view.ppm + S.view.cx,
          (c.clientHeight/2 - py)/S.view.ppm + S.view.cy];}

// ============================== rendu carte ==============================
const ROLE_COLOR = {target:'#c0392b', support:'#95a5a6',
                    obstacle:'#e67e22', distractor:'#2e86c1',
                    furniture:'#8e7cc3'};
// V4.3: cache de décodage de la carte capteurs (base64 -> canvas offscreen)
const PCache = {key: null, occCv: null, bevCv: null};
const OCC_COLORS = {0: [223,227,232,255],    // inconnu
                    1: [250,252,249,255],    // libre (observé)
                    2: [214,92,26,255]};     // occupé (observé)
function decodePerception(snap){
  if (!snap) return;
  const contentKey = snap.revision === undefined ?
    snap.codes_b64 + '|' + (snap.bev_b64 || '') :
    `${snap.generation || 0}:${snap.revision}`;
  const key = (S.sceneId || '') + '|' + contentKey;
  if (PCache.key === key) return;
  PCache.key = key;
  PCache.occCv = decodeCodesLayer(snap);
  PCache.bevCv = snap.bev_b64 ? decodeBevLayer(snap) : null;
}
function decodeCodesLayer(snap){
  const n = snap.n;
  const bin = atob(snap.codes_b64);
  const cv = document.createElement('canvas');
  cv.width = n; cv.height = n;
  const c2 = cv.getContext('2d');
  const im = c2.createImageData(n, n);
  for (let r = 0; r < n; r++){
    // ligne r de la grille (y croissant) -> ligne miroir de l'image
    // (drawImage place la ligne 0 en haut = y max)
    const dst = (n - 1 - r) * n * 4, src = r * n;
    for (let c = 0; c < n; c++){
      const col = OCC_COLORS[bin[src + c]] || OCC_COLORS[0];
      const o = dst + c * 4;
      im.data[o] = col[0]; im.data[o+1] = col[1];
      im.data[o+2] = col[2]; im.data[o+3] = col[3];}
  }
  c2.putImageData(im, 0, 0);
  return cv;
}
function decodeBevLayer(snap){
  const n = snap.n;
  const bin = atob(snap.bev_b64);
  const cv = document.createElement('canvas');
  cv.width = n; cv.height = n;
  const c2 = cv.getContext('2d');
  const im = c2.createImageData(n, n);
  for (let r = 0; r < n; r++){
    const dst = (n - 1 - r) * n * 4, src = r * n * 3;
    for (let c = 0; c < n; c++){
      const o = dst + c * 4, s = src + c * 3;
      im.data[o] = bin.charCodeAt(s);
      im.data[o+1] = bin.charCodeAt(s+1);
      im.data[o+2] = bin.charCodeAt(s+2); im.data[o+3] = 255;}
  }
  c2.putImageData(im, 0, 0);
  return cv;
}
function drawPerceptionLayer(ctx){
  const perc = S.map && S.map.perception;
  const snap = perc && perc.map;
  if (!snap || snap.frame_id !== 'map' || !snap.codes_b64) return;
  decodePerception(snap);
  const layer = (S.mapLayer === 'bev' && PCache.bevCv) ?
    PCache.bevCv : PCache.occCv;
  if (!layer) return;
  const ext = snap.extent_m;
  const [sx, sy] = world2scr(snap.origin_xy[0], snap.origin_xy[1] + ext);
  const size = ext * S.view.ppm;
  ctx.imageSmoothingEnabled = false;
  ctx.globalAlpha = S.mapLayer === 'bev' ? 0.95 : 1.0;
  ctx.drawImage(layer, sx, sy, size, size);
  ctx.globalAlpha = 1.0;
}
function drawSensorObstacles(ctx){
  // V4.3: obstacles DÉTECTÉS par les capteurs (carte opérationnelle).
  const perc = S.map && S.map.perception;
  const snap = perc && perc.map;
  if (!snap) return;
  if (S.map.clearance_m == null) return;
  const clearance = Number(S.map.clearance_m);
  if (!Number.isFinite(clearance)) return;
  for (const o of (snap.obstacles || [])){
    const [ox, oy] = world2scr(o[0], o[1]);
    ctx.beginPath();
    ctx.arc(ox, oy, (o[2] + clearance) * S.view.ppm,
      0, Math.PI*2);
    ctx.fillStyle = 'rgba(230,126,34,.13)'; ctx.fill();
    ctx.setLineDash([4,3]); ctx.strokeStyle = 'rgba(230,126,34,.55)';
    ctx.lineWidth = 1; ctx.stroke(); ctx.setLineDash([]);
  }
}
function safetyClearanceSummary(){
  const map = S.map;
  if (!map || map.robot_radius_m == null ||
      map.safety_margin_m == null || map.clearance_m == null ||
      !Number.isFinite(Number(map.robot_radius_m)) ||
      !Number.isFinite(Number(map.safety_margin_m)) ||
      !Number.isFinite(Number(map.clearance_m)))
    return 'robot radius / safety margin unavailable';
  return Number(map.robot_radius_m).toFixed(2) + ' m robot radius + ' +
    Number(map.safety_margin_m).toFixed(2) + ' m extra margin = ' +
    Number(map.clearance_m).toFixed(2) + ' m total clearance';
}
function drawMap(){
  const c = document.getElementById('map');
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight;
  if (c.width !== w*dpr || c.height !== h*dpr){
    c.width = w*dpr; c.height = h*dpr;}
  const ctx = c.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  drawGrid(ctx, w, h);
  const M = S.map;
  if (!M) { drawScaleBar(ctx, w, h); return; }
  // V4.3: carte opérationnelle = observations capteurs (RGB-D) ; la
  // géométrie MuJoCo n'est dessinée que sur demande (toggle référence).
  drawPerceptionLayer(ctx);
  drawSensorObstacles(ctx);
  if (S.showReference){
    for (const o of (M.objects || [])){
      drawObject(ctx, o);
    }
  }
  // point mesuré depuis la vue caméra (croix bleue)
  if (S.camPoint){
    const [px, py] = world2scr(S.camPoint.x, S.camPoint.y);
    ctx.strokeStyle = '#0b5cad'; ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px - 8, py); ctx.lineTo(px + 8, py);
    ctx.moveTo(px, py - 8); ctx.lineTo(px, py + 8);
    ctx.stroke();
  }
  // zone accessible (lanes) puis parcours
  if (S.feas && S.feas.ok) drawLanes(ctx);
  // sélection
  if (S.sel) drawSelection(ctx);
  // robot + empreinte caméra
  drawRobot(ctx, M);
  drawScaleBar(ctx, w, h);
}
function objRadius(o){
  if (o.footprint_xy_m)
    return Math.hypot(o.footprint_xy_m[0], o.footprint_xy_m[1])/2;
  return Math.max(o.radii_xy_m[0], o.radii_xy_m[1]);
}
function objPolygon(o){
  const [x, y] = o.center_xy_m;
  if (o.footprint_xy_m){
    const dx = o.footprint_xy_m[0]/2, dy = o.footprint_xy_m[1]/2;
    return [[x-dx,y-dy],[x+dx,y-dy],[x+dx,y+dy],[x-dx,y+dy]];}
  const r = objRadius(o);
  const pts = [];
  for (let i = 0; i < 20; i++){
    const a = i/20*Math.PI*2;
    pts.push([x + o.radii_xy_m[0]*Math.cos(a), y + o.radii_xy_m[1]*Math.sin(a)]);}
  return pts;}
function drawObject(ctx, o){
  const poly = objPolygon(o).map(p => world2scr(p[0], p[1]));
  ctx.beginPath();
  poly.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
  ctx.closePath();
  const col = ROLE_COLOR[o.role] || '#2e86c1';
  ctx.fillStyle = col + 'cc'; ctx.fill();
  ctx.strokeStyle = col; ctx.lineWidth = o.role === 'target' ? 2 : 1;
  ctx.stroke();
  const [cx, cy] = world2scr(o.center_xy_m[0], o.center_xy_m[1]);
  if (o.role === 'target'){
    ctx.fillStyle = '#fff'; ctx.font = 'bold 10px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('CIBLE', cx, cy + 3);}
}
function drawGrid(ctx, w, h){
  const step = S.view.ppm > 70 ? 0.5 : 1.0;
  const [wx0, wy1] = scr2world(0, 0), [wx1, wy0] = scr2world(w, h);
  ctx.lineWidth = 1;
  for (let x = Math.floor(wx0/step)*step; x <= wx1; x += step){
    const sx = world2scr(x, 0)[0];
    const major = Math.abs(x % 1.0) < 1e-9;
    ctx.strokeStyle = major ? '#d9dde2' : '#eef0f3';
    ctx.beginPath(); ctx.moveTo(sx, 0); ctx.lineTo(sx, h); ctx.stroke();}
  for (let y = Math.floor(wy0/step)*step; y <= wy1; y += step){
    const sy = world2scr(0, y)[1];
    const major = Math.abs(y % 1.0) < 1e-9;
    ctx.strokeStyle = major ? '#d9dde2' : '#eef0f3';
    ctx.beginPath(); ctx.moveTo(0, sy); ctx.lineTo(w, sy); ctx.stroke();}
  // axes map
  const [ax, ay] = world2scr(0, 0);
  if (ax >= 0 && ax <= w){ctx.strokeStyle = '#b8c2cc';
    ctx.beginPath(); ctx.moveTo(ax, 0); ctx.lineTo(ax, h); ctx.stroke();}
  if (ay >= 0 && ay <= h){ctx.strokeStyle = '#b8c2cc';
    ctx.beginPath(); ctx.moveTo(0, ay); ctx.lineTo(w, ay); ctx.stroke();}
  ctx.fillStyle = '#8a939e'; ctx.font = '10px sans-serif'; ctx.textAlign = 'left';
  ctx.fillText('x (m)', Math.min(ax + 4, w - 40), 12);
  ctx.fillText('y (m)', 6, Math.max(ay - 4, 12));
}
function drawSelection(ctx){
  const [x0, y0, x1, y1] = S.sel;
  const [ax, ay] = world2scr(x0, y1), [bx, by] = world2scr(x1, y0);
  ctx.fillStyle = 'rgba(11,92,173,.14)';
  ctx.fillRect(ax, ay, bx-ax, by-ay);
  ctx.strokeStyle = '#0b5cad'; ctx.lineWidth = 2;
  ctx.strokeRect(ax, ay, bx-ax, by-ay);
  // poignées (4 coins + 4 milieux)
  for (const hd of handles()){
    const [hx, hy] = world2scr(hd[0], hd[1]);
    ctx.fillStyle = '#fff'; ctx.strokeStyle = '#0b5cad'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.rect(hx-4, hy-4, 8, 8); ctx.fill(); ctx.stroke();}
  // dimensions
  const wmx = (ax + bx)/2, wmy = (ay + by)/2;
  const w = Math.abs(x1-x0), hgt = Math.abs(y1-y0);
  ctx.font = 'bold 12px sans-serif'; ctx.textAlign = 'center';
  ctx.fillStyle = '#0b5cad';
  ctx.fillText(`${w.toFixed(2)} m`, wmx, ay - 6);
  ctx.save(); ctx.translate(ax - 6, wmy); ctx.rotate(-Math.PI/2);
  ctx.fillText(`${hgt.toFixed(2)} m`, 0, 0); ctx.restore();
  if (S.mode === 'extract' && S.extraction && S.extraction.preview){
    ctx.fillStyle = '#6b7480'; ctx.font = '11px sans-serif';
    ctx.fillText(S.extraction.preview, wmx, by + 14);}
}
function handles(){
  const [x0, y0, x1, y1] = S.sel;
  const xm = (x0+x1)/2, ym = (y0+y1)/2;
  return [[x0,y0],[xm,y0],[x1,y0],[x1,ym],[x1,y1],[xm,y1],[x0,y1],[x0,ym]];
}
function drawLanes(ctx){
  const F = S.feas;
  ctx.lineWidth = 2.5;
  for (const lane of F.lanes){
    ctx.strokeStyle = '#0e8a72';
    ctx.beginPath();
    lane.forEach((wp, i) => {
      const [sx, sy] = world2scr(wp[0], wp[1]);
      i ? ctx.lineTo(sx, sy) : ctx.moveTo(sx, sy);});
    ctx.stroke();
    // flèches de direction
    for (let i = 1; i < lane.length; i++){
      const [ax, ay] = world2scr(lane[i-1][0], lane[i-1][1]);
      const [bx, by] = world2scr(lane[i][0], lane[i][1]);
      const ang = Math.atan2(by-ay, bx-ax);
      ctx.save(); ctx.translate((ax+bx)/2, (ay+by)/2); ctx.rotate(ang);
      ctx.fillStyle = '#0e8a72';
      ctx.beginPath(); ctx.moveTo(5, 0); ctx.lineTo(-3, -3);
      ctx.lineTo(-3, 3); ctx.closePath(); ctx.fill(); ctx.restore();}
  }
  // V4.8 : sortie de sécurité (orange) et retour au départ (bleu)
  const extras = [];
  if (F.reposition && F.reposition.lane)
    extras.push(['#e67e22', F.reposition.lane]);
  if (F.return_lane && F.return_lane.length)
    extras.push(['#2e86c1', F.return_lane]);
  for (const [col, lane] of extras){
    ctx.strokeStyle = col; ctx.setLineDash([6, 4]);
    ctx.beginPath();
    lane.forEach((wp, i) => {
      const [sx, sy] = world2scr(wp[0], wp[1]);
      i ? ctx.lineTo(sx, sy) : ctx.moveTo(sx, sy);});
    ctx.stroke(); ctx.setLineDash([]);}
  if (S.status && S.status.robot_pose){
    const [rx, ry] = world2scr(S.status.robot_pose[0], S.status.robot_pose[1]);
    ctx.fillStyle = '#0e8a72'; ctx.beginPath(); ctx.arc(rx, ry, 4, 0, 7);
    ctx.fill();
    ctx.font = '10px sans-serif'; ctx.fillText('start', rx + 7, ry + 3);}
}
function drawRobot(ctx, M){
  const useStatusPose = S.status && S.status.robot_pose;
  const rp = useStatusPose || (M && M.robot_pose);
  const heading = useStatusPose ?
    S.status.robot_heading_xy : (M && M.robot_heading_xy);
  if (!Array.isArray(rp) || rp.length !== 3 ||
      !rp.every(Number.isFinite)) return;
  const [rx, ry] = world2scr(rp[0], rp[1]);
  let screenHeading = null;
  if (Array.isArray(heading) && heading.length === 2 &&
      heading.every(Number.isFinite)){
    const [hx, hy] = world2scr(heading[0], heading[1]);
    screenHeading = Math.atan2(hy - ry, hx - rx);
  }
  // empreinte sol caméra (d_near -> d_far, demi-largeur) — données réelles
  if (screenHeading !== null && M && M.camera && M.camera.footprint){
    const fp = M.camera.footprint;
    ctx.save(); ctx.translate(rx, ry); ctx.rotate(screenHeading);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(fp.d_near_m*S.view.ppm, -fp.half_width_m*S.view.ppm);
    ctx.lineTo(fp.d_far_m*S.view.ppm, -fp.half_width_m*S.view.ppm);
    ctx.lineTo(fp.d_far_m*S.view.ppm, fp.half_width_m*S.view.ppm);
    ctx.lineTo(fp.d_near_m*S.view.ppm, fp.half_width_m*S.view.ppm);
    ctx.closePath();
    ctx.fillStyle = 'rgba(46,134,193,.15)'; ctx.fill();
    ctx.restore();
  }
  ctx.save(); ctx.translate(rx, ry);
  ctx.fillStyle = '#177a3d';
  if (screenHeading !== null){
    ctx.rotate(screenHeading);
    ctx.beginPath(); ctx.moveTo(9, 0); ctx.lineTo(-7, -6);
    ctx.lineTo(-7, 6); ctx.closePath(); ctx.fill();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1; ctx.stroke();
  } else {
    ctx.beginPath(); ctx.arc(0, 0, 4, 0, Math.PI * 2); ctx.fill();
  }
  ctx.restore();
}
function drawScaleBar(ctx, w, h){
  const m = S.view.ppm > 160 ? 0.5 : S.view.ppm > 80 ? 1 : 2;
  const px = m * S.view.ppm;
  const x0 = 14, y0 = h - 16;
  ctx.strokeStyle = '#3c4650'; ctx.fillStyle = '#3c4650'; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0 + px, y0);
  ctx.moveTo(x0, y0 - 4); ctx.lineTo(x0, y0 + 4);
  ctx.moveTo(x0 + px, y0 - 4); ctx.lineTo(x0 + px, y0 + 4); ctx.stroke();
  ctx.font = '11px sans-serif'; ctx.textAlign = 'left';
  ctx.fillText(m + ' m', x0 + px + 6, y0 + 4);
}

// ============================ rendu axonométrique ========================
function drawAxo(){
  const c = document.getElementById('axo');
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight;
  if (c.width !== w*dpr || c.height !== h*dpr){c.width = w*dpr; c.height = h*dpr;}
  const ctx = c.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const M = S.map;
  if (!M || !(M.objects || []).length){
    ctx.fillStyle = '#9aa4ae'; ctx.font = '12px sans-serif'; ctx.textAlign='center';
    ctx.fillText(S.map && !M.has_ground_truth ?
      'geometry data unavailable' : 'loading…', w/2, h/2);
    return;}
  // projection oblique : X map -> droite, Y map -> profondeur, Z -> hauteur
  const objs = M.objects;
  const xs = [], ys = [];
  for (const o of objs){
    const r = objRadius(o);
    xs.push(o.center_xy_m[0]-r, o.center_xy_m[0]+r);
    ys.push(o.center_xy_m[1]-r, o.center_xy_m[1]+r);}
  const cxw = (Math.min(...xs)+Math.max(...xs))/2;
  const cyw = (Math.min(...ys)+Math.max(...ys))/2;
  const span = Math.max(Math.max(...xs)-Math.min(...xs),
                        Math.max(...ys)-Math.min(...ys)) + 2.5;
  const ppm = Math.min(w, h*1.6) / span;
  const KX = [1, 0.5], KY = [0, -0.35];
  const proj = (x, y, z) => [
    w/2 + ((x-cxw)*KX[0] + (y-cyw)*KX[1]) * ppm,
    h*0.62 + ((x-cxw)*KY[0] + (y-cyw)*KY[1] - z*0.9) * ppm];
  // sol
  ctx.strokeStyle = '#e3e7ea'; ctx.lineWidth = 1;
  const half = span/2;
  for (let g = -half; g <= half; g += 0.5){
    const a = proj(cxw+g, cyw-half, 0), b = proj(cxw+g, cyw+half, 0);
    const c2 = proj(cxw-half, cyw+g, 0), d2 = proj(cxw+half, cyw+g, 0);
    ctx.beginPath(); ctx.moveTo(a[0],a[1]); ctx.lineTo(b[0],b[1]);
    ctx.moveTo(c2[0],c2[1]); ctx.lineTo(d2[0],d2[1]); ctx.stroke();}
  // parcours au sol
  if (S.feas && S.feas.ok){
    ctx.strokeStyle = '#0e8a72'; ctx.lineWidth = 2;
    for (const lane of S.feas.lanes){
      ctx.beginPath();
      lane.forEach((wp, i) => {
        const p = proj(wp[0], wp[1], 0.01);
        i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]);});
      ctx.stroke();}}
  // sélection : pavé translucide
  if (S.sel){
    const zTop = 0.02;
    const corners = [[S.sel[0],S.sel[1]],[S.sel[2],S.sel[1]],
                     [S.sel[2],S.sel[3]],[S.sel[0],S.sel[3]]];
    const top = corners.map(p => proj(p[0], p[1], 0.35));
    const bot = corners.map(p => proj(p[0], p[1], zTop));
    ctx.beginPath();
    top.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
    ctx.closePath();
    ctx.fillStyle = 'rgba(11,92,173,.10)'; ctx.fill();
    ctx.strokeStyle = 'rgba(11,92,173,.8)'; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(top[3][0], top[3][1]); ctx.lineTo(bot[3][0], bot[3][1]);
    ctx.moveTo(top[2][0], top[2][1]); ctx.lineTo(bot[2][0], bot[2][1]);
    ctx.strokeStyle = 'rgba(11,92,173,.4)'; ctx.stroke();}
  // objets triés par profondeur (y croissant = dessiné après)
  const sorted = [...objs].sort((a, b) => a.center_xy_m[1] - b.center_xy_m[1]);
  for (const o of sorted) drawAxoObject(ctx, o, proj);
}
function drawAxoObject(ctx, o, proj){
  const col = ROLE_COLOR[o.role] || '#2e86c1';
  const ht = Math.max(o.height_m || 0.1, 0.05);
  const [x, y] = o.center_xy_m;
  const dx = (o.footprint_xy_m ? o.footprint_xy_m[0]/2 : o.radii_xy_m[0]);
  const dy = (o.footprint_xy_m ? o.footprint_xy_m[1]/2 : o.radii_xy_m[0]);
  const faces = [
    // face avant (y+dy), face droite (x+dx), dessus
    {poly: [[x-dx,y+dy,0],[x+dx,y+dy,0],[x+dx,y+dy,ht],[x-dx,y+dy,ht]], shade: .85},
    {poly: [[x+dx,y-dy,0],[x+dx,y+dy,0],[x+dx,y+dy,ht],[x+dx,y-dy,ht]], shade: .68},
    {poly: [[x-dx,y-dy,ht],[x+dx,y-dy,ht],[x+dx,y+dy,ht],[x-dx,y+dy,ht]], shade: 1.0},
  ];
  for (const f of faces){
    ctx.beginPath();
    f.poly.forEach((p, i) => {
      const s = proj(p[0], p[1], p[2]);
      i ? ctx.lineTo(s[0], s[1]) : ctx.moveTo(s[0], s[1]);});
    ctx.closePath();
    ctx.fillStyle = shadeHex(col, f.shade); ctx.fill();
    ctx.strokeStyle = '#00000022'; ctx.lineWidth = 0.75; ctx.stroke();}
  const lbl = proj(x, y, ht);
  if (o.role === 'target'){
    ctx.fillStyle = '#c0392b'; ctx.font = 'bold 10px sans-serif';
    ctx.textAlign = 'center'; ctx.fillText('TARGET', lbl[0], lbl[1] - 4);}
}
function shadeHex(hex, k){
  const n = parseInt(hex.slice(1), 16);
  const r = Math.round(((n>>16)&255)*k), g = Math.round(((n>>8)&255)*k),
        b = Math.round((n&255)*k);
  return `rgb(${r},${g},${b})`;}

// ============================== sélection assistée V4.3 ==================
function proposePointZone(x, y, depthTxt){
  setNotice('Searching for a suitable zone…', true);
  postJson('/selection/propose', {point_map: [x, y]}).then(p => {
    if (p.polygon_map){
      const poly = p.polygon_map;
      const xs = poly.map(q => q[0]), ys = poly.map(q => q[1]);
      S.sel = [Math.min(...xs), Math.min(...ys),
               Math.max(...xs), Math.max(...ys)];
      saveState(); renderSelInfo(); setMode('zone'); runValidate();
      fitViewToSelection();
      setNotice((p.ok ? 'Suggested zone' : 'Zone preview; route needs review') +
        (depthTxt ? ' (measured point at ' + depthTxt + ' m)' : '') +
        (p.message ? ' — ' + p.message : '') +
        ' — adjust it if needed, then Start scan.', p.ok);
    } else {
      setNotice('No feasible zone at this location: ' +
        (p.message || 'unknown reason') +
        ' You can draw a zone manually (drag on the map).',
        false);}
  }).catch(() => setNotice('Suggestion failed (backend?)', false));
}
function camClick(ev){
  // V4.3: un clic caméra est converti en position spatiale via la
  // profondeur de la frame affichée (jamais un simple pixel).
  const video = document.getElementById('video');
  const iw = video.naturalWidth, ih = video.naturalHeight;
  if (!iw || !ih){ setNotice('Camera stream unavailable.', false); return; }
  const r = video.getBoundingClientRect();
  const scale = Math.min(r.width/iw, r.height/ih);
  const ox = (r.width - iw*scale)/2, oy = (r.height - ih*scale)/2;
  const px = Math.round((ev.clientX - r.left - ox)/scale);
  const py = Math.round((ev.clientY - r.top - oy)/scale);
  if (px < 0 || py < 0 || px >= iw || py >= ih) return;
  if (S.mode === 'extract'){
    setNotice('Extraction works on the map or the mesh: ' +
      'switch to Zone or Object mode to select from the camera.',
      false); return; }
  setNotice('Measuring depth at the clicked point…', true);
  postJson('/click', {x: px, y: py, dry_run: S.mode === 'zone'})
    .then(c => {
      if (c.error){
        setNotice('Selection not possible here: ' + c.error +
          ' — click on a closer or better lit surface.',
          false); return; }
      S.camPoint = {x: c.point_map[0], y: c.point_map[1]};
      const depthTxt = c.depth_m ? c.depth_m.toFixed(2) : null;
      drawMap();
      if (S.mode === 'zone'){
        // aperçu non destructif : le clic ne pose PAS une sélection objet
        return proposePointZone(c.point_map[0], c.point_map[1], depthTxt);
      }
      // mode objet : la sélection est posée côté backend (/scan l'utilise)
      renderSelInfo();
      updateStepper();
      setNotice('Point measured at ' + (depthTxt || '?') + ' m depth' +
        ' — use "Start object scan" or suggest a zone.',
        true);
    })
    .catch(() => setNotice('Selection failed (backend?)', false));
}

// ============================== interaction carte ========================
const HANDLE_EPS = 10;
function hitHandle(mx, my){
  if (!S.sel) return -1;
  const hs = handles();
  for (let i = 0; i < hs.length; i++){
    const [hx, hy] = world2scr(hs[i][0], hs[i][1]);
    if (Math.abs(mx-hx) <= HANDLE_EPS && Math.abs(my-hy) <= HANDLE_EPS)
      return i;}
  return -1;}
function inSel(mx, my){
  if (!S.sel) return false;
  const [x0, y0, x1, y1] = S.sel;
  const [wx, wy] = scr2world(mx, my);
  return wx >= Math.min(x0,x1) && wx <= Math.max(x0,x1) &&
         wy >= Math.min(y0,y1) && wy <= Math.max(y0,y1);}
function hitObject(mx, my){
  if (!S.map) return null;
  const [wx, wy] = scr2world(mx, my);
  for (const o of (S.map.objects || [])){
    const r = objRadius(o) + 0.05;
    if (Math.hypot(wx-o.center_xy_m[0], wy-o.center_xy_m[1]) <= r) return o;}
  return null;}
let panLast = null;
// V4.3 pan : le déplacement de la vue ne touche JAMAIS S.sel ni les
// coordonnées map — seule la transformation monde->écran change.
function mapCursorUpdate(){
  const c = document.getElementById('map');
  c.classList.toggle('pannable', !panLast && (S.panMode || S.spaceHeld));}
function setPanMode(on){
  S.panMode = on;
  document.getElementById('panBtn').classList.toggle('on', on);
  mapCursorUpdate(); saveState();}
let viewSaveTimer = null;
function scheduleViewSave(){
  if (viewSaveTimer) return;
  viewSaveTimer = setTimeout(() => {viewSaveTimer = null; saveState();}, 500);}
function mapDown(ev){
  const c = document.getElementById('map');
  const r = c.getBoundingClientRect();
  const mx = ev.clientX - r.left, my = ev.clientY - r.top;
  clearNoticeIfStale();
  // pan : bouton central, Shift+clic, Espace+clic, ou mode « Déplacer »
  if (ev.button === 1 || ev.shiftKey || ev.button === 0 &&
      (S.spaceHeld || S.panMode)){
    panLast = [mx, my, S.view.cx, S.view.cy];
    c.classList.add('panning'); mapCursorUpdate();
    return; }
  if (S.mode === 'zone'){
    const hi = hitHandle(mx, my);
    if (hi >= 0){ S.drag = {type: 'handle', index: hi}; return; }
    if (S.sel && inSel(mx, my)){
      const [wx, wy] = scr2world(mx, my);
      S.drag = {type: 'move', ox: wx, oy: wy, sel: [...S.sel]}; return; }
    const [wx, wy] = scr2world(mx, my);
    S.sel = [wx, wy, wx, wy];
    S.drag = {type: 'draw'}; return;}
  if (S.mode === 'extract'){
    const [wx, wy] = scr2world(mx, my);
    S.sel = [wx, wy, wx, wy]; S.drag = {type: 'draw'}; return;}
  if (S.mode === 'object'){
    const obj = S.showReference ? hitObject(mx, my) : null;
    if (obj){ selectObject(obj); return; }
    // V4.3: sans référence GT affichée, le clic désigne un POINT de la
    // carte capteurs -> proposition de zone autour de ce point.
    const [wx, wy] = scr2world(mx, my);
    proposePointZone(wx, wy, null);
  }
}
function mapMove(ev){
  const c = document.getElementById('map');
  const r = c.getBoundingClientRect();
  const mx = ev.clientX - r.left, my = ev.clientY - r.top;
  if (panLast){
    S.view.cx = panLast[2] - (mx - panLast[0])/S.view.ppm;
    S.view.cy = panLast[3] + (my - panLast[1])/S.view.ppm;
    drawMap(); drawAxo(); scheduleViewSave(); return;}
  if (!S.drag) { return; }
  const [wx, wy] = scr2world(mx, my);
  const d = S.drag;
  if (d.type === 'draw'){ S.sel[2] = wx; S.sel[3] = wy; }
  else if (d.type === 'handle'){
    const hs = handles(); const old = hs[d.index];
    const s = [...S.sel];
    if (Math.abs(old[0] - s[0]) < 1e-6 || Math.abs(old[0] - s[2]) < 1e-6){
      // ce handle contrôle un bord x
      if (Math.abs(old[0] - s[0]) < 1e-6) s[0] = wx; else s[2] = wx;}
    if (Math.abs(old[1] - s[1]) < 1e-6 || Math.abs(old[1] - s[3]) < 1e-6){
      if (Math.abs(old[1] - s[1]) < 1e-6) s[1] = wy; else s[3] = wy;}
    // normalise (le handle peut franchir le côté opposé)
    S.sel = [Math.min(s[0], s[2]), Math.min(s[1], s[3]),
             Math.max(s[0], s[2]), Math.max(s[1], s[3])];}
  else if (d.type === 'move'){
    const dx = wx - d.ox, dy = wy - d.oy;
    S.sel = [d.sel[0]+dx, d.sel[1]+dy, d.sel[2]+dx, d.sel[3]+dy];}
  drawMap(); drawAxo(); renderSelInfo();
  if (S.mode === 'zone') scheduleValidate();
  else if (S.mode === 'extract') scheduleExtractPreview();
}
function mapUp(ev){
  if (panLast){ panLast = null;
    const c = document.getElementById('map');
    c.classList.remove('panning'); mapCursorUpdate();
    return;}
  if (!S.drag) return;
  const wasDraw = S.drag.type === 'draw';
  S.drag = null;
  const [x0, y0, x1, y1] = S.sel;
  if (Math.abs(x1-x0) < 0.05 && Math.abs(y1-y0) < 0.05){
    if (wasDraw){ S.sel = null; S.feas = null; renderFeas(); }
    drawMap(); return;}
  saveState(); renderSelInfo();
  if (S.mode === 'zone') scheduleValidate();
  else if (S.mode === 'extract') doExtract();
}
document.getElementById('map').addEventListener('mousedown', mapDown);
document.getElementById('map').addEventListener('mousemove', mapMove);
addEventListener('mouseup', mapUp);
document.getElementById('map').addEventListener('wheel', ev => {
  ev.preventDefault();
  const c = document.getElementById('map');
  const r = c.getBoundingClientRect();
  const mx = ev.clientX - r.left, my = ev.clientY - r.top;
  const [wx, wy] = scr2world(mx, my);
  const k = ev.deltaY < 0 ? 1.15 : 1/1.15;
  S.view.ppm = Math.min(400, Math.max(30, S.view.ppm * k));
  // garde le point sous le curseur fixe
  const [wx2, wy2] = scr2world(mx, my);
  S.view.cx += wx - wx2; S.view.cy += wy - wy2;
  drawMap(); drawAxo(); scheduleViewSave();
}, {passive: false});
// V4.3 : Espace maintenue = pan temporaire (curseur grab). Les champs de
// saisie restent exclus (l'espace doit y écrire).
document.addEventListener('keydown', ev => {
  if (ev.code !== 'Space' || S.spaceHeld) return;
  const t = ev.target && ev.target.tagName;
  if (t === 'INPUT' || t === 'TEXTAREA' || t === 'SELECT') return;
  ev.preventDefault();
  S.spaceHeld = true; mapCursorUpdate();
});
document.addEventListener('keyup', ev => {
  if (ev.code !== 'Space') return;
  S.spaceHeld = false; mapCursorUpdate();
});

// ============================== validation ===============================
function scheduleValidate(){
  S.feasDirty = true;
  if (S.feasTimer) return;
  S.feasTimer = setTimeout(() => {S.feasTimer = null;
    if (S.feasDirty) runValidate();}, 250);
}
function runValidate(){
  if (S.mode !== 'zone' || !S.sel) { S.feas = null; renderFeas(); return; }
  const [x0, y0, x1, y1] = S.sel;
  if (Math.abs(x1-x0) < 0.05 || Math.abs(y1-y0) < 0.05) return;
  const polygon = [[x0,y0],[x1,y0],[x1,y1],[x0,y1]];
  // V5.3: transmettre le POI au validate sinon le plan stocké part sans
  // détail (detail_center_source="none") et la reconstruction reste
  // context-only. Priorité : objet nommé > point mesuré caméra.
  const poi = S.selectedObject ? S.selectedObject.center_xy_m :
    (S.camPoint ? [S.camPoint.x, S.camPoint.y] : null);
  const body = {polygon_map: polygon,
    partial: document.getElementById('partialOk').checked};
  if (poi) body.poi_map = [poi[0], poi[1]];
  const seq = ++S.feasSeq;
  S.feasWait = true; renderFeas();
  postJson('/zone/validate', body).then(v => {
    if (seq !== S.feasSeq) return;   // réponse obsolète : ignorée
    S.feasWait = false; S.feasDirty = false;
    S.feas = v.ok ? v : Object.assign({lanes: null}, v);
    S.feas.polygon = polygon;
    renderFeas(); drawMap(); drawAxo(); updateStepper();
  }).catch(() => {
    if (seq !== S.feasSeq) return;
    S.feasWait = false;
    S.feas = {ok: false, code: 'network', lanes: null,
              message: 'Cannot reach the robot. Check the session.'};
    renderFeas();});
}
function renderFeas(){
  const box = document.getElementById('feasBox');
  const F = S.feas;
  document.getElementById('scanActions').hidden =
    !(S.mode === 'zone' && F && F.ok);
  if (S.mode !== 'zone' || !S.sel){
    box.innerHTML = '<p class="hint">Draw or adjust the selection: ' +
      'the review appears here.</p>'; return;}
  if (S.feasWait){
    box.innerHTML = '<div class="verdict check">Reviewing…</div>'; return;}
  if (!F.ok){
    box.innerHTML = '<div class="verdict bad"><b>Route unavailable' +
      (F.code === 'network' ? '' : '') + '</b><br>' +
      esc(F.message || 'unknown reason') + '</div>' +
      '<p class="hint">Orange circles use: ' +
      esc(safetyClearanceSummary()) + '.</p>';
    return;}
  const srcLbl = F.obstacle_source === 'capteurs_rgbd' ?
    'obstacles detected by the camera' :
    (F.obstacle_source === 'ground_truth_fallback' ?
      'GT obstacles (simulation — sensor mapping unavailable)' :
      null);
  const cov = F.coverage || {};
  const ratio = (cov.ratio != null) ? cov.ratio : 1.0;
  const partial = !!F.partial || ratio < 0.999;
  let head = partial ?
    '<div class="verdict ok"><b>Adapted scan available</b> — ' :
    '<div class="verdict ok"><b>Feasible route</b> — ';
  head += 'the robot will keep ' + safetyClearanceSummary() + '.</div>';
  const rows = [['Dimensions', F.size_xy_m[0].toFixed(2) + ' × ' +
      F.size_xy_m[1].toFixed(2) + ' m']];
  rows.push(['Obstacle clearance', safetyClearanceSummary()]);
  if (partial){
    const kept = cov.kept_m2 != null ? cov.kept_m2.toFixed(1) + ' m²' : '—';
    const excl = cov.selected_m2 != null ?
      (cov.selected_m2 - (cov.kept_m2 || 0)).toFixed(1) + ' m²' : '—';
    rows.push(['Accessible coverage (ground)', Math.round(ratio * 100) +
      '% of the selection (' + kept + ')']);
    rows.push(['Excluded area (ground)', Math.round((1 - ratio) * 100) + '% (' +
      excl + ') — inside obstacle clearance circles']);
  }
  rows.push(['Lanes', String(F.lane_count)]);
  rows.push(['Waypoints', String(F.waypoints_total)]);
  // V5.3: cible du scan détaillé — visible honnêtement dans le Review.
  if (F.poi_map){
    const pm = F.poi_map;
    rows.push(['Object detail scan', 'target at (' +
      Number(pm[0]).toFixed(2) + ', ' + Number(pm[1]).toFixed(2) +
      ') m — detailed mesh after the scan']);
  } else {
    rows.push(['Object detail scan',
      'not configured — context-only reconstruction (click the target ' +
      'on the map or camera view to set a detail target)']);
  }
  rows.push(['Estimated length', F.path_length_m.toFixed(1) + ' m']);
  rows.push(['Return to start', F.return_verified === false ?
    'not guaranteed' : 'verified']);
  if (F.reposition)
    rows.push(['Start', 'safe exit from the current pose']);
  rows.push(['Review', srcLbl || '—']);
  box.innerHTML = head + (partial && F.message ?
    '<p class="hint">' + esc(F.message) + '</p>' : '') + tableFeas(rows) +
    '<p class="hint">Percentages are GROUND areas ' +
    '(geometric estimate) — they do not prejudge the 3D coverage ' +
    'of the object, measured after reconstruction.</p>' +
    (F.ring_dropped ? '<p class="hint">' + esc(F.ring_dropped) + '</p>' : '');
}
function tableFeas(rows){
  return '<table class="feas">' + rows.map(r =>
    '<tr><td>' + r[0] + '</td><td>' + r[1] + '</td></tr>').join('') +
    '</table>';}
function esc(t){
  const d = document.createElement('div'); d.textContent = String(t); return d.innerHTML;}

// ============================== sélection objet ==========================
function selectObject(obj){
  S.selectedObject = obj;
  document.getElementById('selInfo').innerHTML =
    '<span class="dim">' + esc(obj.name) + '</span>' +
    (obj.role === 'target' ? ' <span style="color:#c0392b">(target)</span>' : '') +
    '<br><span class="hint">' +
    (obj.footprint_xy_m ?
      obj.footprint_xy_m[0].toFixed(2) + ' × ' + obj.footprint_xy_m[1].toFixed(2) +
      ' m, height ' + (obj.height_m || 0).toFixed(2) + ' m' :
      'radius ' + objRadius(obj).toFixed(2) + ' m') +
    (obj.unobservable ? '<br><b>bottom face not observable</b> (on its support)'
                      : '') + '</span>';
  document.getElementById('proposeBtn').hidden = false;
  updateStepper();
}
function doPropose(){
  const obj = S.selectedObject;
  if (!obj) return;
  setNotice('Searching for a suitable zone…', true);
  postJson('/selection/propose', {object_name: obj.name}).then(p => {
    if (p.ok && p.polygon_map){
      const poly = p.polygon_map;
      const xs = poly.map(q => q[0]), ys = poly.map(q => q[1]);
      S.sel = [Math.min(...xs), Math.min(...ys),
               Math.max(...xs), Math.max(...ys)];
      setNotice('Suggested zone: fitted to "' + obj.name +
        '". Adjust it if needed, then Start scan.', true);
      saveState(); renderSelInfo(); setMode('zone'); runValidate();
      fitViewToSelection();
    } else {
      setNotice('No feasible zone around "' + obj.name + '": ' +
        (p.message || 'unknown reason') +
        ' You can draw a zone manually (Zone mode).', false);}
  }).catch(() => setNotice('Suggestion failed (backend?)', false));
}
function fitViewToContent(){
  const M = S.map;
  if (!M) return;
  let xs = [], ys = [];
  const snap = M.perception && M.perception.map;
  const bounds = snap && snap.observed_bounds_xy;
  const hasBounds = Array.isArray(bounds) && bounds.length === 4 &&
      bounds.every(Number.isFinite);
  if (hasBounds){
    xs.push(bounds[0], bounds[2]);
    ys.push(bounds[1], bounds[3]);
  }
  const pose = M.robot_pose ||
    (S.status && S.status.robot_pose);
  const hasPose = Array.isArray(pose) && pose.length === 3 &&
      pose.every(Number.isFinite);
  if (hasBounds && hasPose){
    xs.push(pose[0]); ys.push(pose[1]);
  }
  if (!hasBounds && hasPose){
    xs = [pose[0] - 3, pose[0] + 3];
    ys = [pose[1] - 3, pose[1] + 3];
  }
  if (!xs.length){
    for (const o of (M.objects || [])){
      const r = objRadius(o) + 1.0;
      xs.push(o.center_xy_m[0]-r, o.center_xy_m[0]+r);
      ys.push(o.center_xy_m[1]-r, o.center_xy_m[1]+r);}
  }
  if (!xs.length){xs = [-3, 3]; ys = [-3, 3];}
  const pad = Math.max(0.75,
    Math.max(Math.max(...xs) - Math.min(...xs),
             Math.max(...ys) - Math.min(...ys)) * 0.08);
  xs = [Math.min(...xs) - pad, Math.max(...xs) + pad];
  ys = [Math.min(...ys) - pad, Math.max(...ys) + pad];
  S.view.cx = (Math.min(...xs) + Math.max(...xs))/2;
  S.view.cy = (Math.min(...ys) + Math.max(...ys))/2;
  const c = document.getElementById('map');
  S.view.ppm = Math.min(c.clientWidth/(Math.max(...xs)-Math.min(...xs)),
                        c.clientHeight/(Math.max(...ys)-Math.min(...ys))) * 0.9;
  drawMap(); drawAxo();
}
function fitViewToSelection(){
  if (!S.sel) return;
  const cx = (S.sel[0]+S.sel[2])/2, cy = (S.sel[1]+S.sel[3])/2;
  S.view.cx = cx; S.view.cy = cy;
  const c = document.getElementById('map');
  S.view.ppm = Math.min(c.clientWidth/Math.max(Math.abs(S.sel[2]-S.sel[0]), .5),
                        c.clientHeight/Math.max(Math.abs(S.sel[3]-S.sel[1]), .5))*0.5;
  S.view.ppm = Math.min(400, Math.max(30, S.view.ppm));
  drawMap(); drawAxo();
}

// ============================== extraction ===============================
let extractTimer = null;
function scheduleExtractPreview(){
  if (extractTimer) clearTimeout(extractTimer);
  extractTimer = setTimeout(doExtract, 400);
}
function doExtract(){
  if (S.mode !== 'extract' || !S.sel) return;
  const [x0, y0, x1, y1] = S.sel;
  if (Math.abs(x1-x0) < 0.05 || Math.abs(y1-y0) < 0.05) return;
  const polygon = [[x0,y0],[x1,y0],[x1,y1],[x0,y1]];
  const margin = parseFloat(
    document.getElementById('extractMargin').value || '0');
  postJson('/extract', {polygon: polygon, margin_m: margin}).then(j => {
    if (j.error){
      setNotice('Extract refused: ' + j.error, false);
      S.extraction = null;}
    else {
      const s = j.stats_after;
      const warn = j.coverage && j.coverage.warning ?
        ' — WARNING: ' + j.coverage.warning : '';
      setNotice('Extract: ' + s.triangles + ' triangles, ' +
        (j.mode === 'strict' ? 'strict cut (open edges at boundaries)' :
        'boundary triangles kept (slight overflow possible)') + warn,
        !warn);
      S.extraction = {id: j.selection_id, triangles: s.triangles};
      const link = document.getElementById('extractlink');
      link.href = j.download; link.hidden = false;}
    drawMap();
  }).catch(() => setNotice('Extract failed (backend?)', false));
}

// ============================== lancement ================================
function doLaunch(){
  if (S.mode === 'zone'){
    if (!S.feas || !S.feas.ok){ setNotice('Review the feasibility first.',
      false); return;}
    // V4.8 lot 7 : la solution PRÉPARÉE est celle qui sera exécutée —
    // /zone reprend le plan validé par plan_id (aucun recalcul pouvant
    // diverger de la prévisualisation).
    const body = S.feas.plan_id ?
      {plan_id: S.feas.plan_id} :
      {polygon_map: [[S.sel[0],S.sel[1]],[S.sel[2],S.sel[1]],
                     [S.sel[2],S.sel[3]],[S.sel[0],S.sel[3]]],
       poi_map: [(S.sel[0]+S.sel[2])/2, (S.sel[1]+S.sel[3])/2]};
    postJson('/zone', body).then(j => {
      if (j.error){ setNotice('Zone refused: ' + j.error, false); }
      else {
        const size = j.size_xy_m[0] + ' × ' + j.size_xy_m[1] + ' m';
        const cov = j.coverage && j.coverage.ratio != null &&
          j.coverage.ratio < 0.999 ?
          ' — partial scan: ' + Math.round(j.coverage.ratio * 100) +
          '% of the selection' : '';
        const follow = j.follow ? ' — route started (' + j.follow.lanes +
          ' lanes, ' + j.follow.waypoints + ' waypoints)' : '';
        setNotice('Scan started: ' + size + cov + follow, true);}
    }).catch(() => setNotice('Launch failed (backend?)', false));
  }
}
function doScanObject(){
  const radius = parseFloat(document.getElementById('radius').value || '0.15');
  // V4.3: objet nommé (référence GT) OU point déjà mesuré depuis la caméra
  // (la sélection est alors déjà posée côté backend par /click).
  const nom = S.selectedObject ? S.selectedObject.name : 'measured point';
  const launch = S.selectedObject ?
    postJson('/click', {point_map: [S.selectedObject.center_xy_m[0],
                                    S.selectedObject.center_xy_m[1], 0.05],
                        radius: radius}).then(c => {
      if (c.error){ setNotice('Selection refused: ' + c.error, false);
                    renderScanOutcome(scanOutcomeFromResponse(c));
                    return null; }
      return postJson('/scan', {});
    }) :
    (S.camPoint ? postJson('/scan', {}) :
      Promise.resolve({error: 'Select an object first ' +
        '(camera view or map).'}));
  launch.then(j => {
    if (!j) return;
    renderScanOutcome(scanOutcomeFromResponse(j));
  }).catch(error => renderScanOutcome({
    state: 'abandonné', success: false,
    message: 'Launch failed: ' + (error && error.message || 'backend error'),
  }));
}
function doStop(){
  clearNoticeIfStale();
  fetch('/stop', {method: 'POST'}).catch(()=>{});
}

// ============================== precision teleop =========================
function togglePrecision(){
  const on = !(S.precision || false);
  fetch('/precision', {method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({enabled: on})})
    .then(r => r.json()).then(p => setPrecisionUI(p.precision))
    .catch(()=>{});
}
function setPrecisionUI(on){
  S.precision = !!on;
  const btn = document.getElementById('precBtn');
  if (btn){ btn.textContent = 'Precision: ' + (on ? 'ON (0.3x)' : 'off');
    btn.style.borderColor = on ? 'var(--accent)' : '';
    btn.style.color = on ? 'var(--accent)' : '';}
}

// ============================== modes / steps ============================
function setMode(mode){
  S.mode = mode;
  for (const [id, m] of [['mObj','object'],['mZone','zone'],['mExt','extract']])
    document.getElementById(id).className = (m === mode ? 'on' : '');
  const help = {
    object: 'Click an object in the camera view (depth measurement) ' +
      'or on the map. With the GT reference shown, the click identifies ' +
      'the named object; otherwise it designates a point on the sensor map.',
    zone: 'Click the object in the camera view (a zone is suggested ' +
      'automatically) or drag on the map. Handles to adjust. ' +
      'Feasibility reviewed continuously.',
    extract: 'Drag on the map to select a sub-area of the ' +
      'LAST completed mesh. No scan, no motion.',
  };
  document.getElementById('modeHelp').textContent = help[mode];
  document.getElementById('proposeBtn').hidden =
    !(mode === 'object' && S.selectedObject);
  document.getElementById('scanActions').hidden = true;
  document.getElementById('goBtn').textContent = mode === 'zone' ?
    'Start zone scan' : 'Start';
  document.getElementById('goBtn').onclick =
    mode === 'zone' ? doLaunch : doScanObject;
  document.getElementById('scanActions').hidden =
    !(mode === 'zone' && S.feas && S.feas.ok) &&
    !(mode === 'object' && (S.selectedObject || S.camPoint));
  if (mode !== 'zone'){ S.feas = null; renderFeas(); drawMap(); drawAxo(); }
  else scheduleValidate();
  saveState(); updateStepper();
}
function updateStepper(){
  const A = document.getElementById('stepA'),
        B = document.getElementById('stepB'),
        C = document.getElementById('stepC'),
        D = document.getElementById('stepD');
  A.className = 'step done';
  const hasSel = S.sel || S.selectedObject || S.camPoint;
  B.className = 'step ' + (hasSel ? 'done' : 'active');
  const feasOk = S.mode === 'zone' ? (S.feas && S.feas.ok)
               : (S.mode === 'object' ?
                  (!!S.selectedObject || !!S.camPoint) : !!S.extraction);
  C.className = 'step ' + (feasOk ? 'done' : (hasSel ? 'active' : ''));
  const meshAvail = S.status && S.status.mesh_available;
  D.className = 'step ' + (meshAvail ? 'done' : '');
  // bouton principal selon le mode
  document.getElementById('scanActions').hidden = !feasOk ||
    (S.mode === 'zone' && S.feasWait);
}

// ============================== réseau ===================================
function postJson(path, body){
  return fetch(path, {method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body || {})}).then(r => r.json());
}
function renderSelInfo(){
  const el = document.getElementById('selInfo');
  if (S.mode === 'object'){
    if (S.selectedObject) return;   // déjà rendu par selectObject
    if (S.camPoint){
      el.innerHTML = '<span class="dim">Measured point (camera)</span>' +
        '<br><span class="hint">map (' + S.camPoint.x.toFixed(2) + ', ' +
        S.camPoint.y.toFixed(2) + ') m — ready for the object scan.</span>';
    } else el.innerHTML = '';
    return; }
  if (!S.sel){ el.innerHTML = ''; return; }
  const w = Math.abs(S.sel[2]-S.sel[0]), h = Math.abs(S.sel[3]-S.sel[1]);
  el.innerHTML = '<span class="dim">' + w.toFixed(2) + ' × ' + h.toFixed(2) +
    ' m</span><br><span class="hint">' +
    (w*h).toFixed(2) + ' m² on the ground, map coordinates</span>';
}

// ============================== scènes ===================================
const LVL_LABEL = {1: 'easy', 2: 'medium', 3: 'complex'};
function renderScenes(){
  const grid = document.getElementById('sceneGrid');
  if (!S.scenes){ grid.innerHTML = ''; return; }
  grid.innerHTML = '';
  const busy = (S.scenes.action || 'idle') !== 'idle';
  for (const sc of S.scenes.scenes){
    const card = document.createElement('div');
    card.className = 'scenecard' +
      (sc.id === S.scenes.current_id ? ' sel' : '') +
      ((busy || S.scenes.locked) ? ' dis' : '');
    const lvl = document.createElement('span');
    lvl.className = 'lvl';
    lvl.textContent = LVL_LABEL[sc.difficulty] || '';
    if (sc.preview){
      const img = document.createElement('img');
      img.src = '/scene/preview?scene_id=' + encodeURIComponent(sc.id);
      img.alt = sc.name; img.loading = 'lazy';
      card.appendChild(img);}
    const nm = document.createElement('div'); nm.className = 'nm';
    nm.textContent = sc.name;
    card.append(lvl, nm);
    card.title = sc.description +
      ((sc.elements || []).length ? ' — ' + sc.elements.join(', ') : '');
    card.onclick = () => selectScene(sc.id, card);
    grid.appendChild(card);}
}
function selectScene(sceneId, card){
  const lockedNotice = S.scenes && S.scenes.locked
    ? 'Session locked by G1_SCENE_XML: restart the session without ' +
      'this variable to change scene from the UI.' : null;
  if (lockedNotice || (S.scenes.action && S.scenes.action !== 'idle')){
    setNotice(lockedNotice ||
      'Scan or reconstruction in progress: scene change refused.', false);
    return;}
  const busyMark = document.createElement('div');
  busyMark.className = 'busy'; busyMark.textContent = 'loading…';
  card.appendChild(busyMark);
  postJson('/scene/select', {scene_id: sceneId}).then(j => {
    if (j && j.error && !j.scene) setNotice('Scene refused: ' + j.error, false);
    else if (j.unchanged) setNotice('Scene already loaded.', true);
    else setNotice('Environment loaded: ' +
      (j.scene && j.scene.name || sceneId) + '. Previous selection '
      + 'reset.', true);
    return loadScenes();
  }).then(() => loadEnvironmentMap(false))
  .catch(() => setNotice('Scene change failed (backend?)', false));
}
// fetch with timeout: a hung request must never leave a chip pending
function fetchT(url, ms){
  const ctl = new AbortController();
  const t = setTimeout(() => ctl.abort(), ms || 6000);
  return fetch(url, {signal: ctl.signal})
    .then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r; })
    .finally(() => clearTimeout(t));
}
// component states: initializing -> ready / degraded / error (never a
// permanently spinning chip); failures are counted, retries keep running.
function setChip(id, cls, text){
  const chip = document.getElementById(id);
  if (!chip) return;
  chip.className = 'chip' + (cls ? ' ' + cls : '');
  const t = document.getElementById(id + 'Text');
  if (t) t.textContent = text;}
let statusFails = 0, statusSeq = 0, scenesFails = 0, mapFails = 0;
function loadScenes(){
  return fetchT('/scenes').then(r => r.json()).then(j => {
    scenesFails = 0;
    S.scenes = j; renderScenes();
  }).catch(() => {
    scenesFails++;
    const grid = document.getElementById('sceneGrid');
    if (grid) grid.innerHTML = '<div class="card warnbanner">Scene list ' +
      'unavailable (backend error). Retrying automatically…</div>';
    setTimeout(loadScenes, Math.min(10000, 1000 * scenesFails));
  });
}
function loadEnvironmentMap(keepView){
  return fetchT('/environment/map').then(r => r.json()).then(m => {
    // a scene switch invalidates in-flight responses for the old scene
    S.sceneId = (m.scene && m.scene.id) || null;
    mapFails = 0;
    S.map = m;
    S.selectedObject = null;
    S.camPoint = null;
    S.feas = null; S.sel = null;
    document.getElementById('proposeBtn').hidden = true;
    document.getElementById('geoWarn').innerHTML = m.has_ground_truth ? '' :
      '<div class="card warnbanner">No known geometry for this ' +
      'scene: the map does not show the objects. You can still ' +
      'draw a zone; obstacles known to the planner ' +
      'will be applied to the review.</div>';
    // vue initiale centrée sur le contenu réel — sauf si l'opérateur a un
    // cadrage persisté (pan/zoom conservés au rechargement, V4.3) ; un
    // changement de scène recadre toujours (nouveau contenu).
    if (!keepView || !S.viewRestored) fitViewToContent();
    renderFeas(); renderSelInfo(); updateStepper();
  }).catch(() => {
    mapFails++;
    document.getElementById('geoWarn').innerHTML =
      '<div class="card warnbanner">Map unavailable (backend error) — ' +
      'retrying automatically…</div>';
  });
}

// ============================== boucles ==================================
function chipFor(action){
  if (action === undefined || action === null) return ['', 'connecting…'];
  if (action === 'terminé') return ['ok', 'Done'];
  if (action === 'scanning') return ['run', 'Scan in progress'];
  if (action === 'reconstruction') return ['run', 'Reconstructing…'];
  if (action === 'refused') return ['bad', 'Refused'];
  if (action === 'idle') return ['', 'Robot ready'];
  if (String(action).indexOf('échec') === 0) return ['bad', 'Failed: ' + action.slice(5)];
  return ['run', action];}
function meshHref(fmt){
  if (fmt === 'vertex_color') return '/mesh/artifact?role=vertex_color';
  if (fmt === 'texture_obj') return '/mesh/artifact?role=texture_obj';
  if (fmt === 'zip') return '/mesh/package.zip';
  return '/mesh/latest.ply';}
function updateMeshLink(){
  document.getElementById('meshlink').href = meshHref(
    document.getElementById('meshFormat').value);}
function downloadMesh(){updateMeshLink();
  document.getElementById('meshlink').click();}
function downloadExtract(){
  document.getElementById('extractlink').click();}
function refreshMesh(){
  fetch('/mesh').then(r => r.json()).then(m => {
    if (S.status) S.status.mesh_available = !!m.available;
    const link = document.getElementById('meshlink');
    const fmt = document.getElementById('meshFormat');
    link.hidden = !m.available;
    fmt.hidden = !m.available;
    // Export-format contract (A2): 'geometry' (primary mesh) and 'zip'
    // (built on the fly by /mesh/package.zip) are ALWAYS available for a
    // successful reconstruction — they are delivery formats, not artifact
    // roles, so they must never be disabled for lacking a role entry.
    // Only artifact-backed options follow the roles list.
    const ALWAYS = new Set(['geometry', 'zip']);
    for (const opt of fmt.options){
      if (ALWAYS.has(opt.value)) continue;
      opt.disabled = !(m.artifacts && m.artifacts.includes(opt.value));}
    if (fmt.selectedOptions[0] && fmt.selectedOptions[0].disabled)
      fmt.value = 'geometry';
    updateMeshLink(); updateStepper();}).catch(()=>{});}
function pollStatus(){
  const seq = ++statusSeq;
  fetchT('/status').then(r => r.json()).then(s => {
    if (seq !== statusSeq) return;   // stale response: ignored
    statusFails = 0;
    S.status = s;
    if (typeof s.precision === 'boolean' && s.precision !== S.precision)
      setPrecisionUI(s.precision);
    document.getElementById('status').textContent = JSON.stringify({
      coverage: s.coverage, action: s.action,
      last_scan_result: s.last_scan_result,
      robot_pose: s.robot_pose}, null, 1);
    renderScanOutcome(s.last_scan_result);
    const z = s.zone || {state: 'idle', detail: ''};
    // internal contract values (FR) translated for display only
    const ZSTATE = {marche: 'running', planification: 'planning',
      'échec': 'failed', 'terminé': 'done', 'anneau POI': 'POI ring',
      retour: 'returning', reconstruction: 'reconstructing'};
    document.getElementById('zonestate').textContent =
      z.state === 'idle' ? '' : 'Zone route: ' +
        (ZSTATE[z.state] || z.state) +
        (z.detail ? ' — ' + z.detail : '');
    const chip = document.getElementById('robotChip');
    const ct = chipFor(s.action);
    chip.className = 'chip' + (ct[0] ? ' ' + ct[0] : '');
    document.getElementById('robotChipText').textContent = ct[1];
    if (S.scenes && S.scenes.action !== s.action){
      S.scenes.action = s.action; renderScenes();}
    if (s.scene){
      document.getElementById('sceneChipText').textContent = s.scene.name +
        (s.scene.locked ? ' (forced)' : '');
      const sc = document.getElementById('sceneChip');
      sc.className = 'chip' + (s.scene.locked ? ' bad' : ' ok');}
    // V4.3: état du flux caméra (direct / figé / indisponible)
    const cam = s.camera || {};
    const cs = document.getElementById('camState');
    if (cam.state === 'direct'){
      cs.textContent = 'direct'; cs.className = 'camstate ok';}
    else if (cam.state === 'figé'){
      cs.textContent = 'frozen'; cs.className = 'camstate warn';}
    else {
      cs.textContent = 'unavailable'; cs.className = 'camstate bad';}
    drawMap(); drawAxo(); updateStepper();
  }).catch(() => {
    statusFails++;
    if (statusFails >= 2)
      setChip('robotChip', 'bad',
              'Backend unreachable (retrying, ' + statusFails + ' fails)');
  });}
// V4.3: la carte capteurs évolue avec les observations -> polling dédié
// qui NE réinitialise PAS la sélection (contrairement au changement de
// scène) ; les réponses obsolètes ne réécrasent rien (dernière réponse gagne).
function pollMap(){
  fetchT('/environment/map').then(r => r.json()).then(m => {
    // anti-stale guard: never apply a map from another scene than the
    // one currently displayed (scene switch during an in-flight request)
    if (S.sceneId && m.scene && m.scene.id && m.scene.id !== S.sceneId)
      return;
    mapFails = 0;
    S.map = m;
    if (m.scene && m.scene.id) S.sceneId = m.scene.id;
    updateMapChip(); drawMap();
    const warn = document.getElementById('geoWarn');
    if (warn && warn.textContent.indexOf('Map unavailable') === 0)
      warn.innerHTML = '';
  }).catch(() => {
    mapFails++;
    if (mapFails >= 3)
      setChip('mapChip', 'bad', 'Mapping: unavailable (backend error)');
  });}
function updateMapChip(){
  const chip = document.getElementById('mapChip');
  const txt = document.getElementById('mapChipText');
  const p = S.map && S.map.perception;
  const inMap = document.getElementById('mapState');
  let label, cls;
  if (!p || p.source === 'indisponible' || !p.frames_ingested){
    label = 'Mapping: unavailable'; cls = 'chip bad';
    inMap.textContent = 'Waiting for synchronized RGB-D, CameraInfo and ' +
      'map→camera TF; cells remain unknown.';}
  else if (p.source === 'lidar'){
    label = 'Mapping: LiDAR'; cls = 'chip ok';
    inMap.textContent = 'Source: LiDAR';}
  else {
    const g = p.map || {};
    if (g.frame_id !== 'map'){
      label = 'Mapping: unavailable'; cls = 'chip bad';
      inMap.textContent = 'BEV unavailable: the projection is not in map ' +
        'coordinates.';
    } else if (!g.cells_known){
      label = 'Mapping: RGB-D · no cells'; cls = 'chip warn';
      inMap.textContent = 'No cells classified inside the configured map ' +
        'and height bands; the BEV remains unknown.';
    } else {
      label = 'Mapping: RGB-D' + (p.fresh ? ' · live' : ' · stale');
      cls = 'chip' + (p.fresh ? ' ok' : '');
      inMap.textContent = 'Source: RGB-D — ' + g.cells_known +
        ' cells observed' +
        (p.frames_rejected_move ?
          ' · ' + p.frames_rejected_move + ' static frames ignored' : '');
    }}
  if (S.map && !S.map.robot_pose)
    inMap.textContent += ' · robot pose unavailable (map→pelvis TF missing)';
  if (p && p.last_error)
    inMap.textContent += ' · perception error: ' + p.last_error;
  chip.className = cls; txt.textContent = label;
  // avertissement honnête si les obstacles du plan viennent de la GT
  if (S.feas && S.feas.obstacle_source === 'ground_truth_fallback'){
    inMap.textContent += ' — review obstacles: GT (simulation)';
  }}

// ============================== pilotage clavier =========================
const keys = new Set();
const keys_speed = 0.3, keys_turn = 0.5;
function sendDrive(){
  const vz = (keys.has('z')||keys.has('arrowup')) ? keys_speed : 0;
  const vs = (keys.has('s')||keys.has('arrowdown')) ? -keys_speed : 0;
  const vt = (keys.has('q')||keys.has('arrowleft')) ? keys_turn : 0;
  const vd = (keys.has('d')||keys.has('arrowright')) ? -keys_turn : 0;
  const vx = (vz || vs) ? vz + vs : 0;
  const wz = (vt || vd) ? vt + vd : 0;
  if (vx === 0 && wz === 0) return;
  postJson('/drive', {vx: vx, wz: wz});}
addEventListener('keydown', ev => {
  if (ev.target.tagName === 'INPUT' || ev.target.tagName === 'SELECT') return;
  const k = ev.key.toLowerCase();
  if (['z','q','s','d','arrowup','arrowdown','arrowleft','arrowright']
      .includes(k)) {
    keys.add(k); ev.preventDefault(); clearNoticeIfStale();
    if (!keys.timer){ sendDrive(); keys.timer = setInterval(sendDrive, 100);}}
});
addEventListener('keyup', ev => {
  const k = ev.key.toLowerCase();
  if (keys.delete(k) && keys.size === 0){
    clearInterval(keys.timer); keys.timer = null;
    postJson('/drive', {vx: 0, wz: 0});}
});
window.addEventListener('blur', () => {
  if (keys.size){ keys.clear();
    if (keys.timer){clearInterval(keys.timer); keys.timer = null;}
    postJson('/drive', {vx: 0, wz: 0});}});
addEventListener('resize', () => {drawMap(); drawAxo();});

// ============================== démarrage ================================
loadState();
document.getElementById('radiusout').textContent =
  document.getElementById('radius').value;
document.body.dataset.view = S.viewMode;
for (const [id, m] of [['vCam','cam'], ['vMap','map'], ['vBoth','both']])
  document.getElementById(id).classList.toggle('on', m === S.viewMode);
document.getElementById('lOcc').classList.toggle('on', S.mapLayer === 'occ');
document.getElementById('lBev').classList.toggle('on', S.mapLayer === 'bev');
document.getElementById('panBtn').classList.toggle('on', S.panMode);
mapCursorUpdate();
setMode(S.mode);
document.getElementById('video').addEventListener('click', camClick);
loadScenes();
loadEnvironmentMap(true);
pollStatus(); pollMap();
setInterval(pollStatus, 1000);
setInterval(pollMap, 2000);
setInterval(refreshMesh, 5000); refreshMesh();
</script></body></html>
"""
