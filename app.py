# -*- coding: utf-8 -*-
"""API + página demo del scoring crediticio (DATOS SIMULADOS, solo demostración)."""
import io, contextlib
from flask import Flask, jsonify, request, Response

# Al importar, el script entrena el modelo (~3 s). Se silencia su salida de consola.
with contextlib.redirect_stdout(io.StringIO()):
    import scoring_crediticio as modelo

app = Flask(__name__)

PAGINA = """<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Demo Scoring</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;padding:16px;max-width:560px;margin:auto;background:#fafafa;color:#222}
.aviso{background:#fff3cd;border:1px solid #e0c36a;padding:8px 10px;border-radius:8px;font-size:13px}
label{display:block;font-size:13px;margin-top:8px;color:#555}
input,select{width:100%;padding:9px;font-size:16px;border:1px solid #bbb;border-radius:8px;box-sizing:border-box}
button{padding:11px 14px;font-size:15px;border:0;border-radius:8px;background:#2f6fed;color:#fff;margin:8px 6px 0 0}
button.sec{background:#666}
#res{margin-top:14px;padding:12px;border-radius:10px;background:#fff;border:1px solid #ddd}
.score{font-size:42px;font-weight:700}.Aprobado{color:#1a8f3c}.Rechazado{color:#c62828}.Revision{color:#b26a00}
table{width:100%;border-collapse:collapse;font-size:14px}td{padding:3px 0;border-bottom:1px solid #eee}
.pos{color:#1a8f3c}.neg{color:#c62828}
</style></head><body>
<h2>Demo de Scoring Crediticio</h2>
<div class="aviso">Demo con <b>datos simulados</b>. No usar para decisiones reales de crédito.</div>
<div style="margin-top:8px"><button class="sec" onclick="cargar('BUENO')">Bueno</button>
<button class="sec" onclick="cargar('MEDIO')">Medio</button>
<button class="sec" onclick="cargar('MALO')">Malo</button></div>
<div id="form"></div>
<button onclick="evaluar()">Evaluar aplicante</button>
<div id="res" style="display:none"></div>
<script>
let CAMPOS={}, EJ={};
async function init(){
  const r=await (await fetch('/ejemplos')).json(); CAMPOS=r.campos; EJ=r.ejemplos;
  let h=''; for(const [k,v] of Object.entries(CAMPOS)){
    h+=`<label>${k.replaceAll('_',' ')}</label>`;
    if(v.tipo==='cat'){h+=`<select id="${k}">`+v.opciones.map(o=>`<option>${o}</option>`).join('')+`</select>`}
    else{h+=`<input id="${k}" type="number" step="any" inputmode="decimal">`}
  } document.getElementById('form').innerHTML=h; cargar('BUENO');
}
function cargar(n){for(const [k,v] of Object.entries(EJ[n])) document.getElementById(k).value=v;}
async function evaluar(){
  const d={}; for(const [k,v] of Object.entries(CAMPOS)){
    const x=document.getElementById(k).value; d[k]= v.tipo==='cat'? x : (x===''? null : Number(x));}
  const r=await fetch('/evaluar',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(d)});
  const j=await r.json(); const box=document.getElementById('res'); box.style.display='block';
  if(!r.ok){box.innerHTML='<b>Error:</b> '+j.error; return;}
  const cls=j.decision==='Aprobado'?'Aprobado':(j.decision==='Rechazado'?'Rechazado':'Revision');
  let t=`<tr><td>Puntos base</td><td align=right>${j.puntos_base}</td></tr>`;
  for(const [k,v] of Object.entries(j.puntos_por_variable)) t+=`<tr><td>${k.replaceAll('_',' ')}</td><td align=right class="${v>=0?'pos':'neg'}">${v>0?'+':''}${v}</td></tr>`;
  box.innerHTML=`<div class="score">${j.score}</div><div>Banda <b>${j.banda}</b> · <b class="${cls}">${j.decision}</b></div><br><table>${t}</table>`;
}
init();
</script></body></html>"""


@app.get("/")
def inicio():
    return Response(PAGINA, mimetype="text/html")


@app.get("/health")
def salud():
    return {"status": "ok"}


@app.get("/ejemplos")
def ejemplos():
    campos = {k: ({"tipo": "cat", "opciones": r[1]} if r[0] == "cat" else {"tipo": "num"})
              for k, r in modelo.CAMPOS.items()}
    return jsonify({"campos": campos, "ejemplos": modelo.ejemplos})


@app.post("/evaluar")
def evaluar():
    datos = request.get_json(silent=True)
    if not isinstance(datos, dict):
        return jsonify({"error": "Se espera un JSON con los datos del aplicante"}), 400
    try:
        return jsonify(modelo.evaluar_aplicante(datos))
    except (ValueError, TypeError) as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
