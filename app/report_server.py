# -*- coding: utf-8 -*-
"""报告前端：标准库 HTTP 服务器 + 内嵌 HTML 仪表盘，直接访问所有报告。

无需 Flask/前端构建，纯 Python 标准库 + 原生 HTML/JS（无 CDN 依赖，离线可用）。

用法：
    python report_server.py --port 8000 --report-dir data/reports --events-dir events --dri data/dri/history.csv

访问 http://localhost:8000 查看仪表盘。
"""

from __future__ import annotations

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parents[1]
VALID_REPORT_KINDS = {
    "alert",
    "alert_video",
    "environment",
    "fall_risk",
    "behavior",
    "dri",
    "mental",
    "timeline",
}
MODULE_REPORT_KIND = {
    "fall-detect": "alert",
    "fall-risk": "fall_risk",
    "environment": "environment",
}
# 模块额外的可读报告（动作名 → kind），用于暴露异步事件流等非默认报告。
# fall-detect：timeline=时间轴事件（含"回看视频已就绪"通知）、videos=回看视频生成状态。
MODULE_EXTRA_KIND = {
    "fall-detect": {"timeline": "timeline", "videos": "alert_video"},
}
DEFAULT_REPORT_LIMIT = 50
MAX_REPORT_LIMIT = 500


def read_jsonl(path: Path, limit: int = 200) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8").strip().splitlines()
    except Exception:  # noqa: BLE001
        return []
    items = []
    for line in reversed(lines[-limit:]):
        line = line.strip()
        if not line:
            continue
        try:
            items.append(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
    return items


def read_dri_history(path: Path, days: int = 14) -> list[dict[str, Any]]:
    """读 DRI 历史 CSV → [{date, score, level, level_name}]（按日期去重）。"""
    if not path.exists():
        return []
    import csv

    rows = []
    try:
        with path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append(r)
    except Exception:  # noqa: BLE001
        return []
    # 按 date 去重取最后
    seen = {}
    for r in rows:
        seen[r.get("date", "")] = r
    out = []
    for date, r in sorted(seen.items())[-days:]:
        try:
            out.append({
                "date": date,
                "score": float(r.get("dri_score", 0)),
                "level": int(r.get("level", 0)),
                "level_name": r.get("level_name", ""),
            })
        except Exception:  # noqa: BLE001
            continue
    return out


HTML = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Prefall 监控报告中心</title>
<style>
:root{--bg:#f5f6f8;--card:#fff;--border:#e5e7eb;--text:#1f2937;--muted:#6b7280;--accent:#2563eb;
--l1:#22c55e;--l2:#eab308;--l3:#f97316;--l4:#ef4444;}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;background:var(--bg);color:var(--text);padding:20px;line-height:1.5}
h1{font-size:22px;margin-bottom:4px}h1 small{font-size:13px;color:var(--muted);font-weight:normal}
.container{max-width:1100px;margin:0 auto}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:16px 0}
.card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:16px}
.card .num{font-size:28px;font-weight:700}.card .label{font-size:13px;color:var(--muted);margin-top:2px}
.badge{display:inline-block;padding:2px 10px;border-radius:20px;font-size:13px;font-weight:600;color:#fff}
.l1{background:var(--l1)}.l2{background:var(--l2)}.l3{background:var(--l3)}.l4{background:var(--l4)}
section{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:18px;margin:16px 0}
section h2{font-size:16px;margin-bottom:12px;border-left:3px solid var(--accent);padding-left:10px}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--border)}
th{color:var(--muted);font-weight:500}
.empty{color:var(--muted);font-size:13px;padding:10px 0}
.trend{display:flex;align-items:flex-end;gap:6px;height:140px;padding:10px 0}
.trend .bar{flex:1;display:flex;flex-direction:column;justify-content:flex-end;align-items:center;gap:4px}
.trend .bar .col{width:100%;border-radius:4px 4px 0 0;min-height:4px}
.trend .bar .date{font-size:10px;color:var(--muted)}
.trend .bar .score{font-size:11px;font-weight:600}
img.thumb{max-width:220px;border-radius:8px;border:1px solid var(--border);cursor:pointer}
.row{display:flex;flex-wrap:wrap;gap:12px}
.dim{display:inline-block;margin:2px 4px 2px 0;padding:2px 8px;border-radius:6px;background:#f1f5f9;font-size:12px}
.dim .v{font-weight:600}
.muted{color:var(--muted);font-size:12px}
</style>
</head>
<body>
<div class="container">
  <h1>Prefall 监控报告中心 <small>老年人跌倒防护 · 实时检测 + 行为风险报告</small></h1>

  <div class="cards" id="summary"></div>

  <section>
    <h2>每日风险指数 DRI（近 14 天趋势）</h2>
    <div id="dri-trend"></div>
  </section>

  <section>
    <h2>跌倒告警事件</h2>
    <div id="alerts"></div>
  </section>

  <section>
    <h2>行为日报告</h2>
    <div id="behavior"></div>
  </section>

  <section>
    <h2>环境报告</h2>
    <div id="environment"></div>
  </section>

  <section>
    <h2>心理风险评分</h2>
    <div id="mental"></div>
  </section>
</div>

<script>
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const lvlBadge=l=>{const m={1:['低风险','l1'],2:['关注','l2'],3:['较高风险','l3'],4:['高风险','l4']};const [n,c]=m[l]||['未知','l1'];return `<span class="badge ${c}">${n}</span>`;};
const lvlColor=l=>{const m={1:'#22c55e',2:'#eab308',3:'#f97316',4:'#ef4444'};return m[l]||'#9ca3af';};
async function get(url){const r=await fetch(url);return r.json();}

async function render(){
  const s=await get('/api/summary');
  document.getElementById('summary').innerHTML=`
    <div class="card"><div class="num">${s.dri?.level?lvlBadge(s.dri.level):'—'}</div><div class="label">最新 DRI 等级</div></div>
    <div class="card"><div class="num">${s.dri?.score??'—'}</div><div class="label">DRI 分数 (0-100)</div></div>
    <div class="card"><div class="num">${s.alert_count}</div><div class="label">跌倒告警次数</div></div>
    <div class="card"><div class="num">${s.mental_count}</div><div class="label">心理评估次数</div></div>`;

  // DRI 趋势
  const dri=await get('/api/dri');
  if(dri.length){
    document.getElementById('dri-trend').innerHTML=`<div class="trend">`+dri.map(d=>`
      <div class="bar" title="${esc(d.date)} 分数${d.score}">
        <div class="score">${d.score}</div>
        <div class="col" style="height:${Math.max(4,d.score)}px;background:${lvlColor(d.level)}"></div>
        <div class="date">${esc((d.date||'').slice(5))}</div>
      </div>`).join('')+`</div>`;
  }else{document.getElementById('dri-trend').innerHTML='<div class="empty">暂无 DRI 历史（系统运行跨天后生成每日报告）</div>';}

  // 跌倒告警
  const alerts=await get('/api/reports?kind=alert&limit=50');
  if(alerts.length){
    document.getElementById('alerts').innerHTML='<table><tr><th>时间</th><th>人</th><th>置信度</th><th>区间</th><th>截图</th></tr>'
      +alerts.map(a=>`<tr><td>${esc(a.timestamp)}</td><td>人${esc(a.person_id??0)}</td><td>${(a.confidence??0).toFixed(3)}</td><td>${a.segment_start_sec??''}s-${a.segment_end_sec??''}s</td>
        <td>${a.snapshot?`<img class="thumb" src="/events/${encodeURIComponent(String(a.snapshot).split(/[\\/\\\\]/).pop())}" onclick="window.open(this.src)">`:''}</td></tr>`).join('')+'</table>';
  }else{document.getElementById('alerts').innerHTML='<div class="empty">暂无跌倒告警</div>';}

  // 行为日报告
  const bh=await get('/api/reports?kind=behavior&limit=10');
  if(bh.length){
    document.getElementById('behavior').innerHTML='<table><tr><th>日期</th><th>活跃(h)</th><th>静止(h)</th><th>无人(h)</th><th>平均步频</th><th>风险</th></tr>'
      +bh.map(b=>`<tr><td>${esc(b.date)}</td><td>${b.active_hours??'—'}</td><td>${b.static_hours??'—'}</td><td>${b.no_person_hours??'—'}</td><td>${b.avg_cadence??'—'}</td><td>${b.risk_score??'—'} ${b.risk_level?lvlBadge(b.risk_level==='中'?2:b.risk_level==='高'?4:1):''}</td></tr>`).join('')+'</table>';
  }else{document.getElementById('behavior').innerHTML='<div class="empty">暂无行为日报告（跨天后生成）</div>';}

  // 环境报告
  const env=await get('/api/reports?kind=environment&limit=10');
  if(env.length){
    document.getElementById('environment').innerHTML='<table><tr><th>时间</th><th>画面质量</th><th>是否适合检测</th><th>居家风险</th></tr>'
      +env.map(e=>{const q=e.quality||{};const h=e.home_safety||{};return `<tr><td>${esc(e.timestamp)}</td><td>${q.quality_score??'—'} ${q.status?'('+esc(q.status)+')':''}</td><td>${q.can_run_fall_detection?'是':'否'}</td><td>${h.risk_score??'—'} ${h.risk_level?'('+esc(h.risk_level)+')':''}</td></tr>`}).join('')+'</table>';
  }else{document.getElementById('environment').innerHTML='<div class="empty">暂无环境报告</div>';}

  // 心理评分
  const mt=await get('/api/reports?kind=mental&limit=20');
  if(mt.length){
    document.getElementById('mental').innerHTML='<table><tr><th>时间</th><th>判定</th><th>异常概率</th><th>音频</th><th>F0_std</th></tr>'
      +mt.map(m=>`<tr><td>${esc(m.timestamp)}</td><td>${esc(m.label_text)}</td><td>${(m.score??0).toFixed(3)}</td><td>${m.audio_used?'是':'否'}</td><td>${m.f0_std??'—'}</td></tr>`).join('')+'</table>';
  }else{document.getElementById('mental').innerHTML='<div class="empty">暂无心理评估（需挂载心理模型）</div>';}
}
render();
</script>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    report_dir: Path = BASE_DIR / "data" / "reports"
    events_dir: Path = BASE_DIR / "events"
    dri_path: Path = BASE_DIR / "data" / "dri" / "history.csv"
    module: str | None = None  # 单模块模式：fall-detect / fall-risk / environment；None=完整模式

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _html(self, html: str):
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path, ctype: str):
        if not path.exists():
            self.send_error(404)
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _module_data(self, module: str, action: str, query_string: str) -> None:
        """返回指定模块的 latest / history / 额外动作（timeline、videos）数据。"""
        from urllib.parse import urlparse, parse_qs

        extra = MODULE_EXTRA_KIND.get(module, {})
        if action in extra:
            kind = extra[action]
        elif action in {"latest", "history"}:
            kind = MODULE_REPORT_KIND.get(module)
        else:
            self._json({
                "error": "invalid module endpoint",
                "module": module,
                "allowed_actions": ["latest", "history"] + list(extra),
            }, 400)
            return
        if kind is None:
            self._json({"error": "invalid module", "module": module}, 400)
            return
        q = parse_qs(query_string)
        try:
            limit = int(q.get("limit", [str(DEFAULT_REPORT_LIMIT)])[0])
        except ValueError:
            limit = DEFAULT_REPORT_LIMIT
        limit = max(1, min(limit, MAX_REPORT_LIMIT))
        items = read_jsonl(self.report_dir / f"{kind}.jsonl", limit)
        if action == "latest":
            self._json({"module": module, "kind": kind, "data": items[0] if items else None})
        else:
            self._json({"module": module, "kind": kind, "items": items})

    def do_GET(self):
        path = self.path.split("?")[0]
        # 单模块模式：顶层 /latest /history /health 直接对应本模块
        if self.module is not None:
            if path == "/latest":
                self._module_data(self.module, "latest", self.path)
                return
            if path == "/history":
                self._module_data(self.module, "history", self.path)
                return
            if path == "/health":
                self._json({"ok": True, "module": self.module, "kind": MODULE_REPORT_KIND.get(self.module)})
                return
            if path == "/timeline":
                self._module_data(self.module, "timeline", self.path)
                return
            if path == "/videos":
                self._module_data(self.module, "videos", self.path)
                return
        if path == "/":
            self._html(HTML)
            return
        if path == "/api/summary":
            dri = read_dri_history(self.dri_path, 1)
            self._json({
                "dri": dri[-1] if dri else None,
                "alert_count": len(read_jsonl(self.report_dir / "alert.jsonl")),
                "mental_count": len(read_jsonl(self.report_dir / "mental.jsonl")),
            })
            return
        if path == "/api/dri":
            self._json(read_dri_history(self.dri_path, 14))
            return
        if path == "/api/reports":
            from urllib.parse import urlparse, parse_qs

            q = parse_qs(urlparse(self.path).query)
            kind = q.get("kind", ["alert"])[0]
            if not re.fullmatch(r"[a-z_]+", kind) or kind not in VALID_REPORT_KINDS:
                self._json({
                    "error": "invalid kind",
                    "allowed": sorted(VALID_REPORT_KINDS),
                }, 400)
                return
            try:
                limit = int(q.get("limit", [str(DEFAULT_REPORT_LIMIT)])[0])
            except ValueError:
                self._json({"error": "invalid limit"}, 400)
                return
            limit = max(1, min(limit, MAX_REPORT_LIMIT))
            self._json(read_jsonl(self.report_dir / f"{kind}.jsonl", limit))
            return
        if path.startswith("/api/modules/"):
            parts = path.strip("/").split("/")
            if len(parts) != 4 or parts[0] != "api" or parts[1] != "modules":
                self.send_error(404)
                return
            self._module_data(parts[2], parts[3], self.path)
            return
        if path.startswith("/events/"):
            name = Path(path).name
            fp = self.events_dir / name
            if name.endswith(".jpg") or name.endswith(".png"):
                self._file(fp, "image/jpeg")
            elif name.endswith(".mp4"):
                self._file(fp, "video/mp4")
            else:
                self.send_error(404)
            return
        self.send_error(404)

    def do_POST(self):
        path = self.path.split("?")[0]
        if path == "/api/modules/environment/trigger" or (
            self.module == "environment" and path == "/trigger"
        ):
            trigger = Path(self.report_dir) / "_env_trigger.flag"
            try:
                trigger.write_text("1", encoding="utf-8")
                self._json({"code": "200", "message": "环境检测已触发", "triggered": True})
            except Exception as exc:  # noqa: BLE001
                self._json({"code": "500", "message": f"触发失败: {exc}"}, 500)
            return
        self._json({"error": "not found"}, 404)

    def log_message(self, *args):
        pass  # 静默日志


def main():
    ap = argparse.ArgumentParser(description="Prefall 报告前端")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--module", default=None,
                    help="单模块模式：fall-detect / fall-risk / environment；不传=完整模式")
    ap.add_argument("--report-dir", default=str(BASE_DIR / "data" / "reports"))
    ap.add_argument("--events-dir", default=str(BASE_DIR / "events"))
    ap.add_argument("--dri", default=str(BASE_DIR / "data" / "dri" / "history.csv"))
    args = ap.parse_args()

    if args.module is not None and args.module not in MODULE_REPORT_KIND:
        raise SystemExit(f"无效模块: {args.module}，可选: {sorted(MODULE_REPORT_KIND)}")

    Handler.report_dir = Path(args.report_dir)
    Handler.events_dir = Path(args.events_dir)
    Handler.dri_path = Path(args.dri)
    Handler.module = args.module

    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    module_txt = f"（模块: {args.module}）" if args.module else ""
    print(f"[REPORT] 报告前端已启动: http://localhost:{args.port} {module_txt}")
    print(f"[REPORT] 报告目录: {Handler.report_dir}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
