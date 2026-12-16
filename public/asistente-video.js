/* =====================================================================
   Asistente "Crear jugada desde vídeo"
   ---------------------------------------------------------------------
   1. El entrenador elige un vídeo y marca el momento inicial y el final.
   2. Marca 4 puntos del campo en el vídeo y los mismos 4 en la pizarra
      (calibración). Con eso se calcula una homografía: la fórmula que
      convierte un punto de la imagen en metros del campo (105 x 68).
   3. Un modelo de visión (YOLOv8n, en formato ONNX) detecta personas y
      balón dentro del navegador, dividiendo cada fotograma en trozos para
      ver a los jugadores pequeños de un plano de televisión.
   4. Los jugadores se separan en dos equipos por el color de la camiseta
      (k-medias) y se emparejan entre el inicio y el final para crear las
      flechas de movimiento. El balón da la flecha de pase o de tiro.
   5. El resultado es un borrador de la pizarra que el entrenador retoca.
   Todo se ejecuta en el navegador: no se envía nada a ningún servidor.
   ===================================================================== */
(function(){
  const ORT_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js';
  const MODEL_URL = '/models/yolov8n.onnx';
  const PERSONA = 0, BALON = 32;           // clases del conjunto COCO
  let sesion = null;

  /* ---------- utilidades ---------- */
  const $ = (s, r=document) => r.querySelector(s);
  const h = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const cargar = src => new Promise((ok, ko) => { if(document.querySelector(`script[src="${src}"]`)) return ok();
    const sc = document.createElement('script'); sc.src = src; sc.onload = ok; sc.onerror = () => ko(new Error('No se pudo cargar ' + src)); document.head.appendChild(sc); });
  const espera = ms => new Promise(r => setTimeout(r, ms));
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const r1 = v => Math.round(v * 10) / 10;

  /* ---------- homografía (4 pares de puntos) ---------- */
  function homografia(src, dst){            // src: imagen [x,y], dst: campo [x,y]
    const A = [], b = [];
    for(let i=0;i<4;i++){ const [x,y] = src[i], [u,v] = dst[i];
      A.push([x,y,1,0,0,0,-u*x,-u*y]); b.push(u);
      A.push([0,0,0,x,y,1,-v*x,-v*y]); b.push(v); }
    const n = 8;                               // eliminación de Gauss con pivote
    for(let c=0;c<n;c++){
      let p = c; for(let r=c+1;r<n;r++) if(Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
      if(Math.abs(A[p][c]) < 1e-9) return null;
      [A[c],A[p]] = [A[p],A[c]]; [b[c],b[p]] = [b[p],b[c]];
      for(let r=0;r<n;r++){ if(r===c) continue; const f = A[r][c]/A[c][c];
        for(let k=c;k<n;k++) A[r][k] -= f*A[c][k]; b[r] -= f*b[c]; }
    }
    const x = b.map((v,i) => v/A[i][i]);
    return [[x[0],x[1],x[2]],[x[3],x[4],x[5]],[x[6],x[7],1]];
  }
  const aplicar = (H, [x,y]) => { const w = H[2][0]*x + H[2][1]*y + H[2][2];
    return [(H[0][0]*x + H[0][1]*y + H[0][2])/w, (H[1][0]*x + H[1][1]*y + H[1][2])/w]; };

  /* ---------- detección con YOLOv8n ---------- */
  async function prepararModelo(info){
    if(sesion) return sesion;
    info('Cargando el motor de visión…');
    await cargar(ORT_URL);
    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
    ort.env.wasm.numThreads = 1;
    info('Descargando el modelo de detección (12 MB, solo la primera vez)…');
    sesion = await ort.InferenceSession.create(MODEL_URL, { executionProviders: ['wasm'] });
    return sesion;
  }
  async function detectarTrozo(img, sx, sy, sw, sh){   // img: canvas del fotograma
    const S = 640, esc = S / Math.max(sw, sh);
    const c = document.createElement('canvas'); c.width = S; c.height = S;
    const g = c.getContext('2d'); g.fillStyle = 'rgb(114,114,114)'; g.fillRect(0,0,S,S);
    g.drawImage(img, sx, sy, sw, sh, 0, 0, sw*esc, sh*esc);
    const px = g.getImageData(0,0,S,S).data, t = new Float32Array(3*S*S);
    for(let i=0, j=0; i<S*S; i++, j+=4){ t[i] = px[j]/255; t[i+S*S] = px[j+1]/255; t[i+2*S*S] = px[j+2]/255; }
    const out = await sesion.run({ [sesion.inputNames[0]]: new ort.Tensor('float32', t, [1,3,S,S]) });
    const o = out[sesion.outputNames[0]].data, N = 8400, res = [];
    for(let k=0;k<N;k++){
      const pp = o[(4+PERSONA)*N + k], pb = o[(4+BALON)*N + k];
      const cls = pp >= 0.30 ? PERSONA : pb >= 0.12 ? BALON : -1; if(cls < 0) continue;
      const cx = o[k], cy = o[N+k], w = o[2*N+k], hh = o[3*N+k];
      res.push({ cls, p: cls===PERSONA ? pp : pb, x: sx + (cx - w/2)/esc, y: sy + (cy - hh/2)/esc, w: w/esc, h: hh/esc });
    }
    return res;
  }
  function nms(ds){
    ds.sort((a,b) => b.p - a.p); const keep = [];
    const iou = (a,b) => { const iw = Math.max(0, Math.min(a.x+a.w, b.x+b.w) - Math.max(a.x, b.x));
      const ih = Math.max(0, Math.min(a.y+a.h, b.y+b.h) - Math.max(a.y, b.y)); const i = iw*ih;
      return Math.max(i/(a.w*a.h + b.w*b.h - i), i/Math.min(a.w*a.h, b.w*b.h)*0.75); };
    for(const d of ds) if(!keep.some(k => k.cls===d.cls && iou(k,d) > 0.45)) keep.push(d);
    return keep;
  }
  async function detectar(img){                 // fotograma entero + trozos solapados
    const W = img.width, H = img.height, T = Math.round(Math.min(W, H) * 0.75);
    const xs = [], ys = [];
    for(let x=0; ; x += Math.round(T*0.7)){ xs.push(Math.min(x, W-T)); if(x + T >= W) break; }
    for(let y=0; ; y += Math.round(T*0.7)){ ys.push(Math.min(y, H-T)); if(y + T >= H) break; }
    let ds = await detectarTrozo(img, 0, 0, W, H);
    for(const y of [...new Set(ys)]) for(const x of [...new Set(xs)]){ ds = ds.concat(await detectarTrozo(img, x, y, T, T)); await espera(0); }
    return nms(ds);
  }

  /* ---------- color de camiseta y equipos ---------- */
  function colorCamiseta(img, d){
    const g = img.getContext('2d'), x = Math.round(d.x + d.w*0.3), y = Math.round(d.y + d.h*0.2);
    const w = Math.max(1, Math.round(d.w*0.4)), hh = Math.max(1, Math.round(d.h*0.3));
    const px = g.getImageData(x, y, w, hh).data; let r=0, gg=0, b=0, n=0;
    for(let i=0;i<px.length;i+=4){ const R=px[i], G=px[i+1], B=px[i+2];
      if(G > R + 12 && G > B + 12) continue;           // césped
      r += R; gg += G; b += B; n++; }
    return n ? [r/n, gg/n, b/n] : [128,128,128];
  }
  function kmedias(vs, k){
    if(vs.length <= k) return vs.map((_,i) => i);
    const d2 = (a,b) => (a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2;
    const cs = [vs[0].slice()];
    while(cs.length < k){ let mejor = vs[0], md = -1; for(const v of vs){ const m = Math.min(...cs.map(c => d2(v,c))); if(m > md){ md = m; mejor = v; } } cs.push(mejor.slice()); }
    let asig = [];
    for(let it=0; it<20; it++){
      asig = vs.map(v => { let b=0; for(let c=1;c<k;c++) if(d2(v,cs[c]) < d2(v,cs[b])) b = c; return b; });
      for(let c=0;c<k;c++){ const m = vs.filter((_,i) => asig[i]===c); if(m.length) cs[c] = [0,1,2].map(j => m.reduce((s,v) => s+v[j], 0)/m.length); }
    }
    return { asig, cs };
  }

  /* ---------- emparejar jugadores entre inicio y final ---------- */
  function emparejar(A, B, max){
    const pares = [], usadosB = new Set(), cand = [];
    A.forEach((a,i) => B.forEach((b,j) => cand.push([Math.hypot(a.x-b.x, a.y-b.y), i, j])));
    cand.sort((p,q) => p[0]-q[0]); const usadosA = new Set();
    for(const [d,i,j] of cand){ if(d > max || usadosA.has(i) || usadosB.has(j)) continue; usadosA.add(i); usadosB.add(j); pares.push([i,j,d]); }
    return pares;
  }

  /* ---------- interfaz ---------- */
  const CSS = `
  .av-bg{position:fixed;inset:0;background:rgba(10,20,15,.55);z-index:200;display:flex;align-items:flex-start;justify-content:center;overflow:auto;padding:18px}
  .av{background:var(--surface,#fff);color:var(--ink,#14221B);border-radius:14px;max-width:1100px;width:100%;padding:18px 20px;display:grid;gap:14px;box-shadow:0 10px 40px rgba(0,0,0,.3)}
  .av header{display:flex;justify-content:space-between;align-items:center;gap:10px}.av header h2{margin:0;font-size:1.3rem}
  .av-pasos{display:flex;gap:6px;flex-wrap:wrap}.av-pasos span{font-size:.78rem;padding:4px 10px;border-radius:999px;background:var(--surface-2,#F6F8F4);color:var(--muted,#5A6A61)}
  .av-pasos span.on{background:var(--accent,#1D6A46);color:#fff}
  .av video,.av canvas.av-frame{width:100%;max-height:52vh;background:#000;border-radius:10px;display:block;object-fit:contain}
  .av-dos{display:grid;grid-template-columns:1.4fr 1fr;gap:14px;align-items:start}@media (max-width:760px){.av-dos{grid-template-columns:1fr}}
  .av-dos .pitch{width:100%;border-radius:10px;cursor:crosshair}.av-frame.clic{cursor:crosshair}
  .av .nota{font-size:.88rem;color:var(--muted,#5A6A61);margin:0}.av .fila{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
  .av .estado{font-weight:600}.av .error{color:var(--bad,#B3392A);font-weight:600}
  .av-sw{display:inline-flex;align-items:center;gap:8px;padding:6px 12px;border-radius:999px;border:2px solid var(--line,#D5DDD6);background:none;cursor:pointer;font:inherit}
  .av-sw.on{border-color:var(--accent,#1D6A46);font-weight:700}.av-sw i{width:16px;height:16px;border-radius:50%;display:inline-block;border:1px solid #0003}
  .av label.chk{display:flex;gap:6px;align-items:center;font-size:.9rem}`;

  window.abrirAsistenteVideo = function({ videoUrl, ejecutaPropio, onDone, subirVideo }){
    if(!document.getElementById('av-css')){ const st = document.createElement('style'); st.id = 'av-css'; st.textContent = CSS; document.head.appendChild(st); }
    const bg = document.createElement('div'); bg.className = 'av-bg';
    bg.innerHTML = `<div class="av" role="dialog" aria-label="Crear jugada desde vídeo"><header><h2>Crear jugada desde vídeo</h2><button class="btn" data-av="cerrar">Cerrar</button></header>
      <div class="av-pasos">${['1 · Vídeo','2 · Inicio','3 · Final','4 · Calibrar','5 · Resultado'].map((t,i)=>`<span data-p="${i}">${t}</span>`).join('')}</div><div class="av-cuerpo"></div></div>`;
    document.body.appendChild(bg);
    const cuerpo = $('.av-cuerpo', bg);
    const st = { paso:0, url:null, archivo:null, tA:null, tB:null, fA:null, fB:null, img:{A:[],B:[]}, campo:[], esperaCampo:false, cal:'A', res:null, ejecuta:0, opc:{movA:true, movD:false, balon:true, otros:false} };
    const video = document.createElement('video'); video.controls = true; video.playsInline = true; video.muted = true; video.crossOrigin = 'anonymous'; video.preload = 'auto';
    const cerrar = () => { if(st.url && st.archivo) URL.revokeObjectURL(st.url); bg.remove(); };
    bg.addEventListener('click', e => { const a = e.target.closest('[data-av]')?.dataset.av; if(a && acciones[a]) acciones[a](e); });
    const marcarPaso = () => bg.querySelectorAll('.av-pasos span').forEach(s => s.classList.toggle('on', +s.dataset.p === st.paso));
    const capturar = () => { const c = document.createElement('canvas'); c.width = video.videoWidth; c.height = video.videoHeight; c.getContext('2d').drawImage(video, 0, 0); return c; };
    const usarVideo = (url, archivo) => { st.url = url; st.archivo = archivo || null; video.src = url; st.paso = 1; pintar(); };

    function pintar(){
      marcarPaso();
      if(st.paso === 0){
        cuerpo.innerHTML = `<p class="nota">Elige el vídeo de la jugada. Funciona mejor con un plano amplio donde se vean los jugadores enteros y las líneas del campo. El vídeo se analiza en tu navegador.</p>
          <div class="fila">${videoUrl ? `<button class="btn primary" data-av="usar-actual">Usar el vídeo de esta jugada</button>` : ''}
          <label class="btn ${videoUrl ? '' : 'primary'}">Elegir un vídeo…<input type="file" accept="video/*" hidden data-av-file></label></div>
          ${subirVideo ? `<label class="chk"><input type="checkbox" id="av-subir" checked> Guardar también el vídeo en la jugada (si eliges uno nuevo)</label>` : ''}`;
        $('[data-av-file]', cuerpo).addEventListener('change', e => { const f = e.target.files[0]; if(!f) return;
          st.subir = $('#av-subir')?.checked ? f : null; usarVideo(URL.createObjectURL(f), f); });
      }
      else if(st.paso === 1 || st.paso === 2){
        const fin = st.paso === 2;
        cuerpo.innerHTML = `<p class="nota">${fin ? 'Avanza el vídeo hasta el <b>final</b> de la jugada (por ejemplo, el remate) y pulsa el botón.' : 'Avanza el vídeo hasta el <b>inicio</b> de la jugada (por ejemplo, cuando se saca el córner) y pulsa el botón.'}</p>
          <div id="av-vid"></div><div class="fila"><button class="btn primary" data-av="${fin ? 'fin' : 'inicio'}">${fin ? 'Este es el final' : 'Este es el inicio'}</button>
          ${fin ? `<button class="btn" data-av="sin-fin">Solo quiero el inicio (sin flechas de movimiento)</button>` : ''}<span class="nota" id="av-t"></span></div>`;
        $('#av-vid', cuerpo).appendChild(video);
        const t = () => { const e = $('#av-t', cuerpo); if(e) e.textContent = `Momento: ${video.currentTime.toFixed(1)} s`; };
        video.ontimeupdate = t; video.onseeked = t; t();
      }
      else if(st.paso === 3){
        const k = st.cal, pts = st.img[k], fr = k === 'A' ? st.fA : st.fB;
        const necesitaCampo = k === 'A';
        const siguiente = pts.length < 4 ? (necesitaCampo && st.esperaCampo ? `Ahora toca el <b>mismo punto ${pts.length}</b> en la pizarra de la derecha.` : `Toca el <b>punto ${pts.length + 1}</b> en el vídeo.`) : 'Calibración lista.';
        cuerpo.innerHTML = `<p class="nota">${k === 'A'
            ? 'Marca 4 puntos que reconozcas en el vídeo y el mismo punto en la pizarra: esquinas de las áreas, el punto de penalti, donde la línea del medio corta la banda… Elige puntos separados entre sí. En la pizarra, <b>el equipo que ejecuta ataca hacia la derecha</b>.'
            : 'Como la cámara se mueve, marca en el fotograma <b>final</b> los mismos 4 puntos, en el mismo orden (están numerados en la pizarra).'}</p>
          <div class="av-dos"><div><canvas class="av-frame clic" id="av-fr"></canvas></div><div>${pitchSVG({items:[],arrows:[]}, true, st.campo.map((p,i)=>`<circle cx="${p[0]}" cy="${p[1]}" r="2.3" style="fill:#FFD84A;stroke:#111;stroke-width:.3"/><text x="${p[0]}" y="${p[1]+1.1}" style="font-size:3px;font-weight:700;text-anchor:middle;fill:#111">${i+1}</text>`).join('')).replace('class="pitch"', 'class="pitch" id="av-campo"')}</div></div>
          <div class="fila"><span class="estado">${siguiente}</span><button class="btn" data-av="deshacer-punto">Deshacer punto</button>
          ${k === 'B' ? `<button class="btn" data-av="misma-cal">La cámara no se ha movido</button>` : ''}
          ${pts.length === 4 ? `<button class="btn primary" data-av="cal-ok">${k === 'A' && st.fB ? 'Siguiente: fotograma final' : 'Analizar la jugada'}</button>` : ''}</div>`;
        const cv = $('#av-fr', cuerpo); cv.width = fr.width; cv.height = fr.height; const g = cv.getContext('2d'); g.drawImage(fr, 0, 0);
        const rad = Math.max(8, fr.width/120);
        pts.forEach((p,i) => { g.fillStyle = '#FFD84A'; g.strokeStyle = '#111'; g.lineWidth = rad/4; g.beginPath(); g.arc(p[0], p[1], rad, 0, 7); g.fill(); g.stroke();
          g.fillStyle = '#111'; g.font = `bold ${rad*1.3}px sans-serif`; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(i+1, p[0], p[1]); });
        cv.onclick = e => { if(pts.length >= 4 || (necesitaCampo && st.esperaCampo)) return;
          const r = cv.getBoundingClientRect(), sc = Math.min(r.width/fr.width, r.height/fr.height);
          const ox = (r.width - fr.width*sc)/2, oy = (r.height - fr.height*sc)/2;
          const x = (e.clientX - r.left - ox)/sc, y = (e.clientY - r.top - oy)/sc; if(x<0||y<0||x>fr.width||y>fr.height) return;
          pts.push([x,y]); st.esperaCampo = necesitaCampo; pintar(); };
        $('#av-campo', cuerpo).onclick = e => { if(!necesitaCampo || !st.esperaCampo) return;
          const r = e.currentTarget.getBoundingClientRect();
          st.campo.push([r1((e.clientX-r.left)/r.width*109-2), r1((e.clientY-r.top)/r.height*72-2)]); st.esperaCampo = false; pintar(); };
      }
      else if(st.paso === 4){
        cuerpo.innerHTML = `<p class="estado" id="av-info">Analizando…</p><p class="nota">La primera vez tarda un poco más porque descarga el modelo.</p>`;
      }
      else if(st.paso === 5) pintarResultado();
    }

    async function analizar(){
      st.paso = 4; pintar(); const info = t => { const e = $('#av-info', cuerpo); if(e) e.textContent = t; };
      try{
        const HA = homografia(st.img.A, st.campo), HB = st.fB ? homografia(st.img.B, st.campo) : null;
        if(!HA || (st.fB && !HB)) throw new Error('Los 4 puntos están demasiado alineados. Vuelve a calibrar con puntos más separados.');
        await prepararModelo(info);
        info('Buscando jugadores y balón en el fotograma inicial…'); const dA = await detectar(st.fA);
        let dB = []; if(st.fB){ info('Buscando jugadores y balón en el fotograma final…'); dB = await detectar(st.fB); }
        const enCampo = p => p[0] > -3 && p[0] < 108 && p[1] > -3 && p[1] < 71;
        const pasar = (ds, H, fr, k) => ds.map(d => { const pie = d.cls === PERSONA ? [d.x + d.w/2, d.y + d.h*0.97] : [d.x + d.w/2, d.y + d.h/2];
          const [x,y] = aplicar(H, pie); return { ...d, k, fx:x, fy:y, col: d.cls === PERSONA ? colorCamiseta(fr, d) : null }; }).filter(d => enCampo([d.fx, d.fy]));
        const A = pasar(dA, HA, st.fA, 'A'), B = st.fB ? pasar(dB, HB, st.fB, 'B') : [];
        const jug = [...A, ...B].filter(d => d.cls === PERSONA);
        if(jug.length < 2) throw new Error('No se han encontrado jugadores. Prueba con un momento donde se vean más grandes o revisa la calibración.');
        // se compara el TONO del color (no lo claro u oscuro), para que la luz y la sombra no separen a un mismo equipo
        const tono = c => { const s = c[0] + c[1] + c[2] + 1; return [c[0]/s, c[1]/s, c[2]/s]; };
        const fs = jug.map(d => tono(d.col));
        const { asig, cs } = kmedias(fs, 2);
        const dist = fs.map((f,i) => Math.hypot(f[0]-cs[asig[i]][0], f[1]-cs[asig[i]][1], f[2]-cs[asig[i]][2]));
        const mediana = c => { const v = dist.filter((_,i) => asig[i] === c).sort((a,b) => a-b); return v.length ? v[Math.floor(v.length/2)] : 0; };
        const lim = [0,1].map(c => Math.max(0.07, 3*mediana(c)));
        jug.forEach((d,i) => { d.eq = dist[i] > lim[asig[i]] ? 2 : asig[i]; });   // 2 = otro color (árbitro, porteros)
        const colorMedio = e => { const m = jug.filter(d => d.eq === e); return m.length ? [0,1,2].map(j => m.reduce((s,d) => s + d.col[j], 0)/m.length) : [150,150,150]; };
        const balon = k => [...A, ...B].filter(d => d.cls === BALON && d.k === k).sort((a,b) => b.p - a.p)[0] || null;
        st.res = { HA, HB, A, B, jug, colores: [colorMedio(0), colorMedio(1), colorMedio(2)], otros: jug.filter(d => d.k === 'A' && d.eq === 2).length, balonA: balon('A'), balonB: balon('B') };
        st.ejecuta = equipoQueEjecuta();
        st.ejecutaElegido = false;
        st.paso = 5; pintar();
      }catch(e){ console.error(e); cuerpo.innerHTML = `<p class="error">${h(e.message || 'No se pudo analizar el vídeo.')}</p><div class="fila"><button class="btn" data-av="recalibrar">Volver a calibrar</button></div>`; }
    }

    /* Equipo que ejecuta: el del jugador más cercano al balón al inicio (en un córner, el que lo saca).
       Si no hay balón, el que tiene más jugadores en la mitad derecha. */
    function equipoQueEjecuta(){
      const R = st.res, bA = R.balonA, ini = R.jug.filter(d => d.k === 'A' && d.eq !== 2);
      if(bA && ini.length){ const cerca = ini.reduce((m, d) => Math.hypot(d.fx-bA.fx, d.fy-bA.fy) < Math.hypot(m.fx-bA.fx, m.fy-bA.fy) ? d : m); return cerca.eq; }
      const der = e => ini.filter(d => d.eq === e && d.fx > 52.5).length;
      return der(0) >= der(1) ? 0 : 1;
    }

    function construir(){
      const R = st.res, ej = st.ejecuta, rv = 1 - ej, o = st.opc, items = [], arrows = [];
      const lado = d => d.eq === ej ? 'a' : d.eq === rv ? 'd' : (o.otros ? 'd' : null);
      const pos = d => [r1(clamp(d.fx, 0, 105)), r1(clamp(d.fy, 0, 68))];
      const A = R.jug.filter(d => d.k === 'A' && lado(d)), B = R.jug.filter(d => d.k === 'B' && lado(d));
      A.forEach(d => { const [x,y] = pos(d); items.push({ t: lado(d), x, y }); });
      for(const t of ['a','d']){
        if((t === 'a' && !o.movA) || (t === 'd' && !o.movD) || !B.length) continue;
        const a = A.filter(d => lado(d) === t), b = B.filter(d => lado(d) === t);
        emparejar(a.map(d => ({x:d.fx, y:d.fy})), b.map(d => ({x:d.fx, y:d.fy})), 22).forEach(([i,j,dist]) => {
          if(dist < 2) return; const [x1,y1] = pos(a[i]), [x2,y2] = pos(b[j]); arrows.push({ t:'mov', x1, y1, x2, y2 }); });
      }
      if(o.balon && R.balonA){ const [x,y] = pos(R.balonA); items.push({ t:'b', x, y });
        if(R.balonB){ const [x2,y2] = pos(R.balonB); if(Math.hypot(x2-x, y2-y) > 3)
          arrows.push({ t: (x2 >= 99 && y2 > 22 && y2 < 46) ? 'tiro' : 'pase', x1:x, y1:y, x2, y2 }); } }
      return { items, arrows };
    }

    function pintarResultado(){
      const R = st.res, esq = construir(), rgb = c => `rgb(${c.map(Math.round).join(',')})`;
      const nA = R.jug.filter(d => d.k === 'A').length;
      const k = st.ver || 'A', marcando = !!st.marcaBalon;
      const fB = !!st.fB;
      const avisoBalon = `Balón: ${R.balonA ? 'encontrado al inicio' : '<b>no encontrado al inicio</b>'}${fB ? (R.balonB ? ', encontrado al final' : ', <b>no encontrado al final</b>') : ''}.`;
      cuerpo.innerHTML = `<div class="av-dos"><div>${fB ? `<div class="fila" style="margin-bottom:6px"><button class="av-sw ${k==='A'?'on':''}" data-av="ver" data-k="A">Inicio</button><button class="av-sw ${k==='B'?'on':''}" data-av="ver" data-k="B">Final</button></div>` : ''}
          <canvas class="av-frame ${marcando ? 'clic' : ''}" id="av-fr"></canvas>
          <p class="nota">${marcando ? `<b>Toca el balón en el fotograma ${k === 'A' ? 'inicial' : 'final'}.</b>` : `Detectados en el inicio: ${nA} jugadores. ${avisoBalon} Los recuadros muestran cada equipo.`}</p>
          <div class="fila"><button class="btn sm" data-av="marcar-balon">${marcando ? 'Cancelar' : `Marcar el balón en el ${k === 'A' ? 'inicio' : 'final'}`}</button></div></div>
        <div>${pitchSVG(esq, !!ejecutaPropio)}<p class="nota">${esq.items.length} fichas y ${esq.arrows.length} flechas. Podrás moverlas y corregirlas después en la pizarra.</p></div></div>
        <div class="fila"><b>¿Qué equipo ejecuta la jugada?</b>${[0,1].map(e => `<button class="av-sw ${st.ejecuta===e?'on':''}" data-av="ejecuta" data-e="${e}"><i style="background:${rgb(R.colores[e])}"></i>Equipo ${e+1}</button>`).join('')}</div>
        <div class="fila"><label class="chk"><input type="checkbox" data-opc="movA" ${st.opc.movA?'checked':''}> Flechas de movimiento del que ejecuta</label>
          <label class="chk"><input type="checkbox" data-opc="movD" ${st.opc.movD?'checked':''}> Flechas de movimiento de los rivales</label>
          <label class="chk"><input type="checkbox" data-opc="balon" ${st.opc.balon?'checked':''}> Balón y su trayectoria</label>
          ${R.otros ? `<label class="chk"><input type="checkbox" data-opc="otros" ${st.opc.otros?'checked':''}> Incluir ${R.otros} de otro color (árbitro o porteros) como rivales</label>` : ''}</div>
        <div class="fila"><button class="btn" data-av="recalibrar">Volver a calibrar</button><button class="btn primary" data-av="usar">Usar en la pizarra</button></div>`;
      cuerpo.querySelectorAll('[data-opc]').forEach(c => c.onchange = () => { st.opc[c.dataset.opc] = c.checked; pintarResultado(); });
      const cv = $('#av-fr', cuerpo), fr = k === 'A' ? st.fA : st.fB; cv.width = fr.width; cv.height = fr.height; const g = cv.getContext('2d'); g.drawImage(fr, 0, 0);
      g.lineWidth = Math.max(2, fr.width/400);
      R.jug.filter(d => d.k === k).forEach(d => { g.strokeStyle = d.eq === 2 ? '#bbbbbb' : d.eq === st.ejecuta ? '#FF3B30' : '#2F7BFF'; g.strokeRect(d.x, d.y, d.w, d.h); });
      const bl = k === 'A' ? R.balonA : R.balonB;
      if(bl){ g.strokeStyle = '#FFD84A'; g.lineWidth *= 1.5; g.strokeRect(bl.x-4, bl.y-4, bl.w+8, bl.h+8); }
      cv.onclick = e => { if(!st.marcaBalon) return;
        const r = cv.getBoundingClientRect(), sc = Math.min(r.width/fr.width, r.height/fr.height);
        const x = (e.clientX - r.left - (r.width - fr.width*sc)/2)/sc, y = (e.clientY - r.top - (r.height - fr.height*sc)/2)/sc;
        const [fx, fy] = aplicar(k === 'A' ? R.HA : R.HB, [x, y]);
        const b = { cls: BALON, p: 1, k, x: x-6, y: y-6, w: 12, h: 12, fx, fy };
        if(k === 'A'){ R.balonA = b; if(!st.ejecutaElegido) st.ejecuta = equipoQueEjecuta(); } else R.balonB = b; st.marcaBalon = false; st.opc.balon = true; pintarResultado(); };
    }

    const acciones = {
      cerrar, 'usar-actual': () => usarVideo(videoUrl),
      inicio: () => { if(!video.videoWidth) return; st.tA = video.currentTime; st.fA = capturar(); st.paso = 2; pintar(); },
      fin: () => { if(video.currentTime <= st.tA) { (window.toast||alert)('El final tiene que ser después del inicio.'); return; } st.tB = video.currentTime; st.fB = capturar(); video.pause(); st.paso = 3; st.cal = 'A'; pintar(); },
      'sin-fin': () => { st.fB = null; video.pause(); st.paso = 3; st.cal = 'A'; pintar(); },
      'deshacer-punto': () => { const pts = st.img[st.cal];
        if(st.cal === 'A' && st.campo.length === pts.length && pts.length){ st.campo.pop(); st.esperaCampo = true; }
        else if(pts.length){ pts.pop(); st.esperaCampo = false; } pintar(); },
      'misma-cal': () => { st.img.B = st.img.A.map(p => p.slice()); pintar(); },
      'cal-ok': () => { if(st.cal === 'A' && st.fB){ st.cal = 'B'; pintar(); } else analizar(); },
      recalibrar: () => { st.img = {A:[],B:[]}; st.campo = []; st.esperaCampo = false; st.cal = 'A'; st.paso = 3; pintar(); },
      ver: e => { st.ver = e.target.closest('[data-k]').dataset.k; st.marcaBalon = false; pintarResultado(); },
      'marcar-balon': () => { st.marcaBalon = !st.marcaBalon; pintarResultado(); },
      ejecuta: e => { st.ejecuta = +e.target.closest('[data-e]').dataset.e; st.ejecutaElegido = true; pintarResultado(); },
      usar: async () => { const esq = construir(); onDone && onDone(esq, st.subir || null); cerrar(); }
    };
    window.__avUltimo = st;              // para depurar desde la consola
    pintar();
    return { estado: st, acciones, analizar };   // usado por las pruebas
  };
})();
