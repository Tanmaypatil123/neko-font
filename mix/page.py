"""Build the player, the script-free proof and the browser check pages, each with the font inside."""
import base64, json, os
import numpy as np
from fontTools.ttLib import TTFont
import words
from fontrun import text, NAMES
from model import noise, Model
D = Model().D
f = TTFont("out/NekoMix.ttf"); f.flavor = "woff2"; f.save("out/NekoMix.woff2")
b64 = base64.b64encode(open("out/NekoMix.woff2", "rb").read()).decode()
CSS = """@font-face{font-family:Neko;src:url(data:font/woff2;base64,%s)}
.clip{font:normal 400 64px/.75 Neko;white-space:pre;width:1em;height:.75em;overflow:hidden;font-variation-settings:"FRAM" 0,"STEP" 8}
@keyframes play{from{font-variation-settings:"FRAM" 0,"STEP" 8}to{font-variation-settings:"FRAM" 8,"STEP" 8}}
""" % b64
LOOK = """*{box-sizing:border-box}body{margin:0;background:#f4efe6;color:#2b2330;font:16px/1.5 system-ui,sans-serif}
main{--w:720px;max-width:var(--w);margin-left:max(0px,round(down,(100vw - var(--w))/2,1px));padding:32px 20px}h1{font-size:28px;margin:0 0 4px}p{margin:0 0 20px}
.big{font-size:round(down,min(640px,100vw - 40px),64px);border-radius:8px;background:#ddd4c4}
"""
first = lambda t: [w[0][0] if isinstance(w[0], tuple) else w[0] for w in t]
rows = [("Colour", first(words.COLOURS)), ("Animal", first(words.SUBJECTS)), ("Action", first(words.MOTIONS)), ("Scene", first(words.SCENES))]
every = [[w for x in t for w in (x[0] if isinstance(x[0], tuple) else x)] for t in (words.COLOURS, words.SUBJECTS, words.MOTIONS, words.SCENES)]
hc = Model().has_colour
miss = [f'{c[0][0]} {n}' for d, n in enumerate(NAMES) for i, c in enumerate(words.COLOURS) if not hc[d, i]]
print('no clips for:', miss)
opts = "".join(f'<fieldset><legend>{n}</legend>' + "".join(
    f'<label><input type="radio" name="{n}" value="{v}"{" checked" if i == 0 else ""}><span>{v or "none"}</span></label>'
    for i, v in enumerate(([""] if n in ("Colour", "Scene") else []) + vs)) + "</fieldset>" for n, vs in rows)
open("neko-mix.html", "w", encoding="utf-8").write(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Neko Mix: a video model in a font</title><style>{CSS}{LOOK}
.run{{animation:play .8s steps(8,end) infinite}}
form{{display:flex;gap:8px;margin:16px 0 4px;flex-wrap:wrap}}input[type=text]{{flex:1 1 200px;font:inherit;padding:10px 12px;border:1px solid #2b2330;border-radius:6px;background:#fff}}
button{{font:inherit;padding:10px 16px;border:1px solid #2b2330;border-radius:6px;background:#2b2330;color:#fff;cursor:pointer}}button.alt{{background:none;color:inherit}}
#msg{{min-height:1.5em;margin-bottom:8px;color:#a33a12}}
#words{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:8px 24px;margin-bottom:20px}}
fieldset{{border:0;padding:0;margin:0;display:flex;flex-wrap:wrap;gap:6px;align-items:center}}legend{{float:left;width:64px;padding:0}}
fieldset label{{cursor:pointer}}fieldset input{{position:absolute;opacity:0}}fieldset span{{display:block;padding:4px 10px;border:1px solid #b9ad9b;border-radius:6px}}
fieldset input:checked+span{{border-color:#2b2330;background:#fff}}fieldset input:focus-visible+span{{outline:2px solid #2b2330;outline-offset:2px}}
.row{{display:flex;gap:12px;align-items:center}}.row input{{flex:1}}#tape{{font:14px/1.6 ui-monospace,Consolas,monospace;overflow-wrap:anywhere;margin-top:16px}}</style>
<main><h1>Neko Mix</h1><p>A font that mixes animals learned from AI video into short clips. This page only supplies your words and random characters.</p>
<div id="clip" class="clip big run" role="img" aria-label="Generated clip"></div>
<form id="f"><input id="q" type="text" value="cat walk" aria-label="Prompt" autocomplete="off" spellcheck="false"><button>New clip</button><button type="button" class="alt" id="den">Show denoising</button></form>
<div id="msg" role="status"></div><div id="words">{opts}</div>
<label class="row">Denoising step <input id="step" type="range" min="0" max="8" value="8"><output id="sv">8</output></label>
<div id="tape" aria-label="The exact text being drawn"></div></main>
<script>
const $=i=>document.getElementById(i),clip=$('clip'),V={json.dumps(every)},MISS={json.dumps(miss)};let noise='',timer;
const roll=()=>{{noise=[...crypto.getRandomValues(new Uint8Array(50))].map(v=>String.fromCharCode(256+(v&127))).join('')}};
function draw(){{const q=$('q').value.toLowerCase().replace(/[^a-z ]/g,'');const t=q+'|'+noise;clip.textContent=t;$('tape').textContent=t;
const has=k=>V[k].some(w=>q.includes(w));const w=k=>(V[k].map((x,i)=>[q.indexOf(x),x]).filter(x=>x[0]>=0).sort((a,b)=>a[0]-b[0])[0]||[])[1],al={{kitten:'cat',puppy:'dog',golden:'orange',ginger:'orange',gray:'grey'}},n=k=>al[w(k)]||w(k),m=[n(0),n(1),n(2)].join(' ');['Colour','Animal','Action','Scene'].forEach((g,k)=>{{const e=document.querySelector(`input[name="${{g}}"][value="${{n(k)||''}}"]`);if(e)e.checked=true}});$('msg').textContent=!(has(1)&&has(2))?'Needs an animal and an action, such as "dog walk".':MISS.includes(m)?`It never learned a ${{m}}, so this shows another colour.`:''}}
function step(n){{$('step').value=n;$('sv').value=n;clip.style.animation=n<8?'none':'';clip.style.fontVariationSettings=`"FRAM" 0,"STEP" ${{n}}`}}
function stop(){{clearInterval(timer)}}
$('f').onsubmit=e=>{{e.preventDefault();stop();roll();step(8);draw()}};$('q').oninput=draw;
$('words').onchange=()=>{{stop();step(8);$('q').value=[...document.querySelectorAll('#words input:checked')].map(i=>i.value).filter(Boolean).join(' ');draw()}};
$('step').oninput=e=>{{stop();step(+e.target.value)}};
$('den').onclick=()=>{{stop();let n=0;step(0);timer=setInterval(()=>{{step(++n);if(n>=8)stop()}},300)}};
roll();draw();</script></html>""")
u = noise(24, 2024)
from page_style import sty
cells = "".join(f'<div class="clip">{text(i % D, u[i], *sty(i))}</div>' for i in range(24))
open("neko-mix-nojs.html", "w", encoding="utf-8").write(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Neko Mix without JavaScript</title><style>{CSS}{LOOK}main{{--w:1130px}}.grid{{display:grid;grid-template-columns:repeat(auto-fill,256px);gap:16px}}
.grid .clip{{font-size:256px;animation:play .8s steps(8,end) infinite}}</style><main><h1>24 clips, no JavaScript</h1>
<p>Each clip is one line of text in the Neko Mix font. CSS moves the font's frame setting.</p><div class="grid">{cells}</div></main></html>""")
html = ""
for r in range(24):
    d = r % D
    for k in range(8):
        fr, st, s = (k, 8, sty(r)) if r < 12 else ((r + k) % 8, k, sty(r))
        html += f'<div class="clip" style=\'font-variation-settings:"FRAM" {fr},"STEP" {st}\'>{text(d, u[r], *s)}</div>'
open("out/check.html", "w", encoding="utf-8").write(f'<!doctype html><meta charset="utf-8"><style>{CSS}body{{margin:0;display:grid;grid-template-columns:repeat(8,128px)}}.clip{{font-size:128px}}</style>{html}')
open("out/perf.html", "w", encoding="utf-8").write(f"""<!doctype html><meta charset="utf-8"><style>{CSS}.clip{{font-size:512px}}</style><div class="clip" id="c">{text(1, u[0])}</div><pre id="o"></pre>
<script>document.fonts.load('64px Neko').then(()=>{{const c=document.getElementById('c'),d=[];for(let i=0;i<300;i++){{const t=performance.now();c.style.fontVariationSettings=`"FRAM" ${{i%8}},"STEP" 8`;c.getBoundingClientRect();c.offsetHeight;d.push(performance.now()-t)}}
d.sort((a,b)=>a-b);document.getElementById('o').textContent='RE'+'SULT median '+d[150].toFixed(2)+' ms, p95 '+d[285].toFixed(2)+' ms, max '+d[299].toFixed(2)+' ms'}})</script>""")
print(f"woff2 {os.path.getsize('out/NekoMix.woff2') / 1e6:.2f} MB, player page {os.path.getsize('neko-mix.html') / 1e6:.2f} MB")
