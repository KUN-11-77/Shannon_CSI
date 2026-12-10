#!/usr/bin/env python3
"""Local browser dashboard: teacher-style green high/low CSI presence page.

Open http://127.0.0.1:8765 .  The page polls /state and draws a green step
line at 0.8 (PERSON) / 0.2 (EMPTY), with the last 300 detections.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "src"))
from src.live_compare import FrozenModel, MultiDetector  # noqa: E402
from stage1_teacher_baseline import parse_csi_line  # noqa: E402

STATE = {"states": [], "value": 0.0, "state": 0, "frames": 0}
LOCK = threading.Lock()

HTML = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>基于Wifi的人员存在感知检测</title>
<style>
html,body{margin:0;background:#fff;font-family:-apple-system,"PingFang SC",sans-serif;color:#111}
.wrap{max-width:1220px;margin:18px auto;padding:0 10px}
h1{font-size:26px;font-weight:500;text-align:center;margin:4px 0 2px}
.meta{text-align:center;color:#666;font-size:13px;margin-bottom:8px}
canvas{display:block;width:100%;height:520px;background:#fff;border:1px solid #999}
.row{display:flex;gap:30px;justify-content:center;margin-top:10px;font-size:16px}
.big{font-size:26px;font-weight:700}
</style></head><body><div class="wrap">
<h1>基于Wifi的人员存在感知检测</h1>
<div class="meta">老师同款绿色高低电平 · 82 维 varspan · 实时 CSI</div>
<canvas id="c" width="1200" height="520"></canvas>
<div class="row"><div>状态：<span id="s" class="big" style="color:#18a558">EMPTY</span></div>
<div>value：<span id="v" class="big">0.0</span></div>
<div>窗口：<span id="n" class="big">0</span></div></div>
</div><script>
const c=document.getElementById('c'),ctx=c.getContext('2d');
function draw(data){
  const W=c.width,H=c.height,L=78,R=30,T=26,B=56;
  ctx.fillStyle='#fff';ctx.fillRect(0,0,W,H);
  ctx.strokeStyle='#ddd';ctx.lineWidth=1;
  for(let i=0;i<=5;i++){const y=T+(H-T-B)*i/5;ctx.beginPath();ctx.moveTo(L,y);ctx.lineTo(W-R,y);ctx.stroke();}
  ctx.fillStyle='#222';ctx.font='18px -apple-system,"PingFang SC"';
  ctx.fillText('PERSON',8,T+10);ctx.fillText('EMPTY',8,H-B+8);
  ctx.save();ctx.translate(22,(T+H-B)/2);ctx.rotate(-Math.PI/2);ctx.textAlign='center';ctx.fillText('检测结果',0,0);ctx.restore();
  ctx.textAlign='center';ctx.fillText('时间',(L+W-R)/2,H-12);ctx.textAlign='left';
  const st=data.states||[];if(!st.length)return;
  const n=Math.max(300,st.length);
  const x0=W-R-st.length*(W-L-R)/n;
  const x1=W-R;
  ctx.strokeStyle='#18a558';ctx.lineWidth=6;ctx.lineJoin='round';ctx.lineCap='round';
  ctx.beginPath();
  st.forEach((s,i)=>{const x=x0+i*(x1-x0)/Math.max(1,st.length-1);const y=T+(H-T-B)*(s?0.2:0.8);if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);});
  ctx.stroke();
  document.getElementById('s').textContent=data.state?'PERSON':'EMPTY';
  document.getElementById('s').style.color=data.state?'#18a558':'#8a9a92';
  document.getElementById('v').textContent=(data.value||0).toFixed(1);
  document.getElementById('n').textContent=data.frames||0;
}
async function tick(){try{const r=await fetch('/state',{cache:'no-store'});draw(await r.json());}catch(e){}}
setInterval(tick,200);tick();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/state":
            with LOCK:
                body = json.dumps(STATE, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def log_message(self, *args):
        pass


def reader(port: str, baud: int, bundle: Path):
    import serial
    model = FrozenModel("model", bundle)
    detector = MultiDetector([model], gate=False)
    src = serial.Serial(port, baud, timeout=0.5, dsrdtr=False, rtscts=False)
    try:
        while True:
            line = src.readline()
            if not line:
                continue
            parsed = parse_csi_line(line.decode("utf-8", errors="replace"))
            if parsed is None:
                continue
            result = detector.push_frame(parsed[0], parsed[1])
            if result is None:
                continue
            _, _, val, state = result[0]
            with LOCK:
                STATE["states"].append(1 if state else 0)
                STATE["states"] = STATE["states"][-300:]
                STATE["value"] = float(val)
                STATE["state"] = int(state)
                STATE["frames"] += 1
    finally:
        src.close()
        detector.close()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", required=True)
    p.add_argument("--baudrate", type=int, default=921600)
    p.add_argument("--bundle", type=Path,
                   default=BASE / "results/final/model_varspan_linear.joblib")
    p.add_argument("--http-port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    thread = threading.Thread(target=reader, args=(args.port, args.baudrate, args.bundle),
                              daemon=True)
    thread.start()
    server = ThreadingHTTPServer(("127.0.0.1", args.http_port), Handler)
    url = f"http://127.0.0.1:{args.http_port}"
    print(f"dashboard: {url}", flush=True)
    if not args.no_browser:
        import subprocess
        subprocess.Popen(["open", url])
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
