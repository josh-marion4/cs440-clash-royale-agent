"""Write real_cutouts/review.html: every real cutout, click to reject / un-reject, export cutout_rejects.json.

    .venv/bin/python -I vision/review_cutouts.py      then open real_cutouts/review.html in a browser

Current rejects (cutout_rejects.json) start marked. "Download cutout_rejects.json" saves the full list;
put it in the project folder (replacing the old one) and generate_synth.py --real will skip those cutouts.
Choices are also kept in the browser's localStorage, so closing the tab doesn't lose them.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "real_cutouts"


def main():
    index = json.loads((OUT / "index.json").read_text())
    rej_f = ROOT / "cutout_rejects.json"
    rej = json.loads(rej_f.read_text()) if rej_f.exists() else {}
    items = [dict(f=r["file"], c=r["cls"], id=int(Path(r["file"]).stem[-5:]), conf=r["conf"], t=r["team"] or "",
                  b=r["has_badge"]) for r in index]
    note = rej.get("_note", "Bad real cutouts by 5-digit id. Applied by generate_synth.py --real.")
    init = {c: v for c, v in rej.items() if not c.startswith("_")}
    html = PAGE.replace("__ITEMS__", json.dumps(items)).replace("__REJ__", json.dumps(init)).replace(
        "__NOTE__", json.dumps(note))
    (OUT / "review.html").write_text(html)
    print(f"{len(items)} cutouts -> {OUT / 'review.html'}")


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Cutout review</title>
<style>
body{font:14px system-ui,sans-serif;margin:0;background:#1d1f23;color:#eee}
header{position:sticky;top:0;background:#2a2d33;padding:10px 14px;z-index:2;display:flex;gap:10px;flex-wrap:wrap;align-items:center}
button{font:inherit;padding:5px 10px;border-radius:6px;border:1px solid #555;background:#3a3e46;color:#eee;cursor:pointer}
button.on{background:#e8e8e8;color:#111}
#grid{display:flex;flex-wrap:wrap;gap:8px;padding:14px}
.t{width:170px;cursor:pointer;border-radius:6px;overflow:hidden;border:3px solid transparent;background:#2a2d33}
.t .im{height:150px;display:flex;align-items:center;justify-content:center;
 background:repeating-conic-gradient(#cfcfcf 0 25%,#a9a9a9 0 50%) 0 0/20px 20px}
.t img{max-width:164px;max-height:146px}
.t .l{font-size:12px;padding:3px 6px;display:flex;justify-content:space-between}
.t.red .l{background:#b33}.t.blue .l{background:#2a6fc0}
.t.x{border-color:#ff3b3b}.t.x .im{opacity:.25}
.t.x .l::after{content:"REJECT";font-weight:700}
.hint{color:#aaa;font-size:13px}
</style></head><body>
<header><span id="tabs"></span>
<button id="dl">Download cutout_rejects.json</button><span class="hint" id="cnt"></span>
<span class="hint">Click a tile to reject / keep it. Strip colour = team from badge.</span></header>
<div id="grid"></div>
<script>
const ITEMS=__ITEMS__, NOTE=__NOTE__, KEY="cutout_rejects_v1";
let rej=JSON.parse(localStorage.getItem(KEY)||"null")||__REJ__;
const classes=[...new Set(ITEMS.map(i=>i.c))].sort();
let cur=classes[0];
const has=(c,id)=>(rej[c]||[]).includes(id);
function save(){localStorage.setItem(KEY,JSON.stringify(rej));count();}
function count(){const n=ITEMS.filter(i=>i.c===cur).length,r=(rej[cur]||[]).length;
 document.getElementById("cnt").textContent=`${cur}: ${n-r} kept, ${r} rejected · all classes: ${Object.values(rej).flat().length} rejected`;}
function tabs(){const el=document.getElementById("tabs");el.innerHTML="";
 for(const c of classes){const b=document.createElement("button");const n=ITEMS.filter(i=>i.c===c).length;
  b.textContent=`${c} (${n-(rej[c]||[]).length}/${n})`;b.className=c===cur?"on":"";b.onclick=()=>{cur=c;draw();};el.appendChild(b);}}
function draw(){tabs();const g=document.getElementById("grid");g.innerHTML="";
 for(const it of ITEMS.filter(i=>i.c===cur)){const d=document.createElement("div");
  d.className=`t ${it.t} ${has(it.c,it.id)?"x":""}`;
  d.innerHTML=`<div class="im"><img loading="lazy" src="${it.f}"></div><div class="l"><span>${String(it.id).padStart(5,"0")} · ${it.conf.toFixed(2)}</span></div>`;
  d.onclick=()=>{const a=rej[it.c]||(rej[it.c]=[]);const k=a.indexOf(it.id);k>=0?a.splice(k,1):a.push(it.id);a.sort((x,y)=>x-y);
   d.classList.toggle("x");save();tabs();};g.appendChild(d);}
 count();}
document.getElementById("dl").onclick=()=>{const out={_note:NOTE};for(const c of Object.keys(rej).sort())if(rej[c].length)out[c]=rej[c];
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:"application/json"}));
 a.download="cutout_rejects.json";a.click();};
draw();
</script></body></html>"""

if __name__ == "__main__":
    main()
