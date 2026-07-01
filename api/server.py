"""OPTIONAL FastAPI dashboard.

    pip install fastapi uvicorn
    uvicorn api.server:app --reload
    open http://127.0.0.1:8000

POST /build {"request": "need 500 plate images", "noise": 0.2} starts a run in a
background thread; the page polls /status and renders the report + stats when done.
"""
from __future__ import annotations
import os, glob, threading, traceback
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from pydantic import BaseModel

from dataset_builder.config import Config
from dataset_builder.orchestrator import build_dataset
from dataset_builder.run import parse_target

app = FastAPI(title="CV Dataset Builder")
STATE = {"running": False, "log": [], "summary": None, "error": None, "request": None}


class BuildReq(BaseModel):
    request: str = "need 500 plate images"
    out: str = "output"
    noise: float = 0.0


def _run(req: BuildReq):
    STATE.update(running=True, log=[], summary=None, error=None, request=req.request)
    try:
        cfg = Config.load("config.yaml", out_dir=req.out,
                          simulate_detector_noise=req.noise)
        target = parse_target(req.request)
        STATE["log"].append(f"target = {target}")
        STATE["summary"] = build_dataset(target, cfg)
        STATE["log"].append("done")
    except Exception as e:
        STATE["error"] = f"{e}\n{traceback.format_exc()}"
    finally:
        STATE["running"] = False


@app.post("/build")
def build(req: BuildReq):
    if STATE["running"]:
        return JSONResponse({"error": "a build is already running"}, status_code=409)
    threading.Thread(target=_run, args=(req,), daemon=True).start()
    return {"started": True, "request": req.request}


@app.get("/status")
def status():
    s = STATE["summary"]
    return {
        "running": STATE["running"],
        "error": STATE["error"],
        "request": STATE["request"],
        "log": STATE["log"],
        "stats": s["stats"] if s else None,
        "needs_review": s["needs_review"] if s else None,
        "totals": s["totals"] if s else None,
        "split_counts": s["split_counts"] if s else None,
        "dataset_dir": s["dataset_dir"] if s else None,
    }


@app.get("/report.png")
def report(out: str = "output"):
    return FileResponse(f"{out}/dataset/report.png")


@app.get("/samples")
def samples(out: str = "output", n: int = 12):
    """A few generated images so you can eyeball the data, not just the numbers."""
    root = os.path.join(out, "dataset", "images")
    files = sorted(glob.glob(os.path.join(root, "*", "*.jpg")))
    if not files:  # fall back to the raw acquisition folder
        files = sorted(glob.glob(os.path.join(out, "raw", "*.jpg")))
    names = [os.path.relpath(p, out).replace("\\", "/") for p in files[:n]]
    return {"images": names}


@app.get("/sample")
def sample(out: str = "output", path: str = ""):
    """Serve one image, guarded against path traversal outside `out`."""
    base = os.path.abspath(out)
    full = os.path.abspath(os.path.join(base, path))
    if not full.startswith(base + os.sep) or not os.path.isfile(full):
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(full)


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CV Dataset Builder</title>
<style>
  :root{
    --bg:#0e1117; --panel:#161b22; --panel2:#1c232d; --line:#2a323d;
    --fg:#e6edf3; --muted:#8b949e; --accent:#1D9E75; --accent2:#378ADD;
    --warn:#BA7517; --danger:#D85A30;
  }
  *{box-sizing:border-box}
  body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
       background:var(--bg);color:var(--fg);line-height:1.5}
  header{padding:22px 28px;border-bottom:1px solid var(--line);
         display:flex;align-items:baseline;gap:14px;flex-wrap:wrap}
  header h1{font-size:19px;margin:0;font-weight:650}
  header .sub{color:var(--muted);font-size:13px}
  main{max-width:1080px;margin:0 auto;padding:24px 28px 60px}
  .controls{display:flex;gap:10px;flex-wrap:wrap;align-items:center;
            background:var(--panel);border:1px solid var(--line);
            border-radius:12px;padding:16px}
  .controls input[type=text]{flex:1;min-width:240px}
  input,button{font:inherit;color:var(--fg)}
  input{background:var(--panel2);border:1px solid var(--line);border-radius:8px;
        padding:9px 11px}
  input[type=number]{width:88px}
  label.field{display:flex;align-items:center;gap:7px;color:var(--muted);font-size:13px}
  button{background:var(--accent);border:none;border-radius:8px;padding:10px 20px;
         font-weight:600;cursor:pointer;color:#04140c}
  button:hover{filter:brightness(1.08)}
  button:disabled{opacity:.5;cursor:default}
  .status{display:flex;align-items:center;gap:9px;margin:20px 0 6px;font-size:14px}
  .dot{width:9px;height:9px;border-radius:50%;background:var(--muted)}
  .dot.run{background:var(--accent2);animation:pulse 1s infinite}
  .dot.ok{background:var(--accent)} .dot.err{background:var(--danger)}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.35}}
  .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
         gap:12px;margin:16px 0}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:12px;
        padding:16px}
  .card .k{color:var(--muted);font-size:12px;text-transform:uppercase;
           letter-spacing:.04em}
  .card .v{font-size:26px;font-weight:700;margin-top:4px}
  .card .v small{font-size:13px;color:var(--muted);font-weight:500}
  .grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
  @media(max-width:720px){.grid2{grid-template-columns:1fr}}
  .panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;
         padding:18px;margin-top:16px}
  .panel h3{margin:0 0 12px;font-size:14px;font-weight:600;color:var(--fg)}
  .bar-row{display:flex;align-items:center;gap:10px;margin:7px 0;font-size:13px}
  .bar-row .lbl{width:110px;color:var(--muted);text-align:right;
                white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .bar-row .track{flex:1;background:var(--panel2);border-radius:6px;height:16px;
                  overflow:hidden}
  .bar-row .fill{height:100%;border-radius:6px}
  .bar-row .num{width:52px;text-align:right;font-variant-numeric:tabular-nums}
  .review{border-color:var(--warn)}
  .review .v{color:var(--warn)}
  img.report{width:100%;border-radius:12px;border:1px solid var(--line);
             margin-top:6px;background:#fff}
  .gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(120px,1fr));
           gap:8px}
  .gallery img{width:100%;height:90px;object-fit:cover;border-radius:8px;
               border:1px solid var(--line)}
  pre#err{white-space:pre-wrap;color:var(--danger);background:var(--panel2);
          border:1px solid var(--line);border-radius:10px;padding:14px;
          font-size:12px;overflow:auto;max-height:260px}
  .hidden{display:none}
</style>
</head>
<body>
<header>
  <h1>Autonomous CV Dataset Builder</h1>
  <span class="sub">acquire → dedupe → label → validate → split → report</span>
</header>
<main>
  <div class="controls">
    <input id="q" type="text" value="need 500 plate images"
           placeholder='e.g. "need 20k license plate images"'>
    <label class="field">noise
      <input id="n" type="number" value="0.2" step="0.05" min="0" max="1">
    </label>
    <button id="go" onclick="go()">Build dataset</button>
  </div>

  <div class="status">
    <span id="dot" class="dot"></span>
    <span id="statusText">Idle — enter a request and hit Build.</span>
  </div>

  <pre id="err" class="hidden"></pre>

  <section id="results" class="hidden">
    <div class="cards" id="cards"></div>

    <div class="grid2">
      <div class="panel"><h3>Images per split</h3><div id="splits"></div></div>
      <div class="panel"><h3>Validation status</h3><div id="statuses"></div></div>
    </div>

    <div class="grid2">
      <div class="panel"><h3>Label sources</h3><div id="sources"></div></div>
      <div class="panel"><h3>Pipeline yield</h3><div id="totals"></div></div>
    </div>

    <div class="panel"><h3>Wilaya distribution</h3><div id="wilayas"></div></div>

    <div class="panel"><h3>Sample images</h3><div class="gallery" id="gallery"></div></div>

    <div class="panel"><h3>Full statistics report</h3>
      <img id="rep" class="report" alt="report">
    </div>
  </section>
</main>

<script>
const $ = id => document.getElementById(id);
const COLORS = ['#1D9E75','#378ADD','#BA7517','#534AB7','#D85A30','#5F5E5A'];

function setStatus(cls, text){
  $('dot').className = 'dot' + (cls ? ' ' + cls : '');
  $('statusText').textContent = text;
}

async function go(){
  const request = $('q').value, noise = parseFloat($('n').value) || 0;
  $('go').disabled = true;
  $('err').classList.add('hidden');
  setStatus('run', 'Starting build…');
  const r = await fetch('/build', {method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({request, noise})});
  if(r.status === 409){
    setStatus('run', 'A build is already running — watching it…');
  }
  poll();
}

async function poll(){
  let s;
  try { s = await (await fetch('/status')).json(); }
  catch(e){ setStatus('err', 'Lost connection to server.'); $('go').disabled=false; return; }

  if(s.error){
    setStatus('err', 'Build failed.');
    $('err').textContent = s.error;
    $('err').classList.remove('hidden');
    $('go').disabled = false;
    return;
  }
  if(s.running){
    setStatus('run', 'Building "' + (s.request||'') + '"… acquiring, labeling, validating.');
    setTimeout(poll, 1000);
    return;
  }
  if(s.stats){
    setStatus('ok', 'Done — "' + (s.request||'') + '" → ' + s.dataset_dir);
    render(s);
  } else {
    setStatus('', 'Idle — enter a request and hit Build.');
  }
  $('go').disabled = false;
}

function bars(elId, obj, colorFn){
  const el = $(elId); el.innerHTML = '';
  const entries = Object.entries(obj || {});
  const max = Math.max(1, ...entries.map(([,v]) => v));
  entries.forEach(([k,v], i) => {
    const row = document.createElement('div'); row.className = 'bar-row';
    row.innerHTML =
      '<span class="lbl">' + k + '</span>' +
      '<span class="track"><span class="fill" style="width:' +
        (100*v/max) + '%;background:' + colorFn(k,i) + '"></span></span>' +
      '<span class="num">' + v + '</span>';
    el.appendChild(row);
  });
  if(!entries.length) el.innerHTML = '<span style="color:var(--muted)">—</span>';
}

const STATUS_COLOR = {accepted:'#1D9E75', needs_review:'#BA7517', rejected:'#D85A30'};

function render(s){
  $('results').classList.remove('hidden');
  const st = s.stats;

  const cards = [
    ['Images', st.total_images],
    ['Labels', st.total_labels],
    ['Wilaya codes', Object.keys(st.wilaya_distribution||{}).length],
    ['Needs review', s.needs_review ?? 0, s.needs_review ? 'review' : ''],
  ];
  $('cards').innerHTML = cards.map(([k,v,cls]) =>
    '<div class="card ' + (cls||'') + '"><div class="k">' + k +
    '</div><div class="v">' + v + '</div></div>').join('');

  bars('splits',   st.splits,        (k,i) => COLORS[i % COLORS.length]);
  bars('statuses', st.statuses,      k => STATUS_COLOR[k] || '#534AB7');
  bars('sources',  st.label_sources, (k,i) => COLORS[i % COLORS.length]);
  bars('totals',   s.totals,         (k,i) => COLORS[i % COLORS.length]);
  bars('wilayas',  st.wilaya_distribution, () => '#534AB7');

  $('rep').src = '/report.png?' + Date.now();

  fetch('/samples').then(r => r.json()).then(d => {
    $('gallery').innerHTML = (d.images||[]).map(p =>
      '<img loading="lazy" src="/sample?path=' + encodeURIComponent(p) + '">').join('')
      || '<span style="color:var(--muted)">no images</span>';
  });
}

// If a build is already running when the page loads, attach to it.
poll();
</script>
</body>
</html>"""
