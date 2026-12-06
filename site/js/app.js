// MammoLume : analysis page. The analysis is told as a short sequence:
// scan line while the server works -> outline of the mass draws itself -> steps tick -> orientation appears.
const API = (window.MAMMOLUME_API || "").replace(/\/$/, "");
const MAX = 8 * 1024 * 1024;
const $ = id => document.getElementById(id);
const drop = $("drop"), file = $("file"), preview = $("preview"), dropText = $("dropText"), stage = $("stage"),
  result = $("result"), go = $("go"), progress = $("progress"), examples = $("examples"), exList = $("exList");
const rose = MammoRose.mount(document.querySelector("[data-rose]"));
MammoRose.bindToggle($("voiceToggle"));
const wait = ms => new Promise(r => setTimeout(r, ms));
const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const T = calm ? () => 0 : ms => ms;               // no waiting when the user asked for reduced motion

let current = null;      // the image to analyse (File)
let currentCase = null;  // set when an example case is used: {diagnostic}

const MSG = {
  400: "Ce fichier n'est pas une image lisible. Utilisez une image JPG ou PNG.",
  413: "L'image dépasse 8 Mo. Réduisez sa taille puis déposez-la à nouveau.",
  422: "Aucune masse n'a pu être délimitée sur cette image. Recadrez plus près de la masse, en gardant un peu de tissu autour."
};

function setResult(cls, html, reveal = false) {
  result.hidden = false;
  result.className = "result " + cls + (reveal ? " reveal" : "");
  result.innerHTML = html;
}

function resetProgress(show) {
  progress.hidden = !show;
  progress.querySelectorAll("li").forEach(li => li.className = "");
}
function step(i, state) { progress.querySelector(`[data-step="${i}"]`).className = state; }

function choose(f, caseInfo = null) {
  if (!f) return;
  if (!/^image\/(png|jpeg)$/.test(f.type)) {
    rose.say("Je ne peux lire que des images JPG ou PNG.");
    return setResult("err", "<h3>Format non pris en charge</h3><p>Utilisez une image JPG ou PNG.</p>");
  }
  if (f.size > MAX) {
    rose.say("Cette image est trop lourde pour moi : huit mégaoctets au maximum.");
    return setResult("err", `<h3>Image trop lourde</h3><p>${MSG[413]}</p>`);
  }
  current = f;
  currentCase = caseInfo;
  if (preview.src.startsWith("blob:")) URL.revokeObjectURL(preview.src);
  preview.src = URL.createObjectURL(f);
  preview.hidden = false;
  preview.style.opacity = 1;
  stage.hidden = true;
  stage.innerHTML = "";
  dropText.hidden = true;
  drop.classList.add("has");
  drop.classList.remove("done");
  go.disabled = false;
  go.textContent = "Lancer l'analyse";
  resetProgress(false);
  result.hidden = true;
  rose.mood("happy");
  rose.say("Merci ! Lancez l'analyse quand vous êtes prêt.");
  exList.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.file === caseInfo?.fichier)));
}

file.addEventListener("change", () => { choose(file.files[0]); file.value = ""; });
["dragenter", "dragover"].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", ev => choose(ev.dataTransfer.files[0]));
drop.addEventListener("keydown", ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); file.click(); } });

go.addEventListener("click", analyse);

async function analyse() {
  if (!current) return;
  go.disabled = true;
  go.textContent = "Analyse en cours…";
  result.hidden = true;
  rose.mood("happy");
  rose.say("Je regarde votre image, un instant.");
  resetProgress(true);
  drop.classList.add("scanning");
  step(0, "active");

  const fd = new FormData();
  fd.append("file", current);
  const request = fetch(API + "/predict", { method: "POST", body: fd })
    .then(async r => r.ok ? { data: await r.json() } : { status: r.status })
    .catch(() => ({ status: 0 }));

  await wait(T(700));
  step(0, "ok");
  step(1, "active");
  rose.say("Je délimite la masse…", { speak: false });
  const [res] = await Promise.all([request, wait(T(900))]);   // the scan is shown at least briefly
  drop.classList.remove("scanning");

  if (!res.data) {
    resetProgress(false);
    go.disabled = false;
    go.textContent = "Relancer l'analyse";
    const msg = res.status === 0
      ? "Le serveur d'analyse ne répond pas. Vérifiez qu'il est démarré (start.bat), puis relancez."
      : (MSG[res.status] || "Le serveur a renvoyé une erreur. Relancez l'analyse.");
    rose.say(msg);
    return setResult("err", `<h3>Analyse impossible</h3><p>${msg}</p>`, true);
  }

  const d = res.data;
  drawOutline(d);
  await wait(T(1500));                 // the outline draws itself
  step(1, "ok");
  step(2, "active");
  rose.say("J'étudie sa forme et sa texture…", { speak: false });
  await wait(T(800));
  step(2, "ok");
  step(3, "active");
  await wait(T(500));
  step(3, "ok");
  showResult(d);
  go.disabled = false;
  go.textContent = "Relancer l'analyse";
}

// The analysed image with the outline of the mass, drawn as an SVG path (animated in CSS).
function drawOutline(d) {
  if (d.contour && d.image) {
    const n = d.size || 128;
    stage.innerHTML = `<svg viewBox="0 0 ${n} ${n}" preserveAspectRatio="xMidYMid meet" role="img"
        aria-label="Image analysée avec le contour de la masse">
        <image href="${d.image}" width="${n}" height="${n}"/>
        <path class="outline" pathLength="1" d="${d.contour}"/></svg>`;
  } else {   // older server: show the image with the outline already drawn
    stage.innerHTML = `<img src="${d.overlay}" alt="Image analysée avec le contour de la masse" style="width:100%;height:100%;object-fit:contain">`;
  }
  stage.hidden = false;
  preview.style.opacity = 0;
  drop.classList.add("done");
}

// Confidence of the result: how far the probability is from the decision threshold.
function confidence(p, t) {
  const gap = Math.abs(p - t);
  return gap >= 0.25 ? "élevée" : gap >= 0.10 ? "modérée" : "faible";
}

function showResult(d) {
  const bad = d.label === "malignant";
  const p = d.probability_malignant, t = d.threshold;
  const pct = Math.round(p * 100), thr = Math.round(t * 100);
  const conf = confidence(p, t);
  const word = bad ? "Maligne" : "Bénigne";
  const todo = bad ? "Biopsie à discuter" : "Surveillance habituelle";
  let caseChip = "";
  if (currentCase) {
    const ok = /malig/i.test(currentCase.diagnostic) === bad;
    caseChip = `<span class="chip ${ok ? "good" : "warn"}">Diagnostic réel : ${currentCase.diagnostic} ${ok ? "✓" : "✗"}</span>`;
  }
  const R = MammoRose.ribbonPath;
  setResult(bad ? "bad" : "ok", `
    <div class="verdict-row">
      <svg class="ribbon-gauge" viewBox="0 0 200 262" aria-hidden="true">
        <defs><linearGradient id="gaugeFill" x1="0" y1="0" x2="1" y2="1">
          ${bad ? '<stop offset="0" stop-color="#FF8DB8"/><stop offset="1" stop-color="#B8236A"/>'
                : '<stop offset="0" stop-color="#8fd3b6"/><stop offset="1" stop-color="#2E8B6A"/>'}
        </linearGradient></defs>
        <path d="${R}" fill="none" stroke="#f3e3ea" stroke-width="26"/>
        <path id="gauge" d="${R}" pathLength="100" fill="none" stroke="url(#gaugeFill)" stroke-width="26" stroke-dasharray="0 100"/>
      </svg>
      <div class="verdict-text">
        <span class="res-tag">Masse</span>
        <h3>${word}</h3>
        <div class="big-pct"><b id="pct">0</b><span>%</span></div>
        <span class="pct-label">probabilité de malignité</span>
      </div>
    </div>
    <div class="chips">
      <span class="chip">Seuil ${thr} %</span>
      <span class="chip ${conf === "faible" ? "warn" : ""}">Confiance ${conf}</span>
      <span class="chip strong">${todo}</span>
      ${conf === "faible" ? '<span class="chip warn">Second avis conseillé</span>' : ""}
      ${caseChip}
    </div>
    <p class="check">Vérifiez le contour sur l'image.</p>`, true);
  rose.say(`Masse ${word.toLowerCase()}. ${pct} pour cent. ${todo}.`
    + (conf === "faible" ? " Résultat proche du seuil : un second avis est conseillé." : ""));
  rose.mood(bad ? "concerned" : "happy");
  // the ribbon fills up to the probability, the number counts up
  const gauge = $("gauge"), num = $("pct");
  if (calm) { gauge.setAttribute("stroke-dasharray", `${pct} 100`); num.textContent = pct; return; }
  const t0 = performance.now(), D = 1600;
  (function tick(now) {
    const u = Math.min(1, (now - t0) / D), e = 1 - Math.pow(1 - u, 3), v = pct * e;
    gauge.setAttribute("stroke-dasharray", `${v.toFixed(2)} 100`);
    num.textContent = Math.round(v);
    if (u < 1) requestAnimationFrame(tick);
  })(t0);
}

// Example cases (optional): site/assets/exemples/liste.json = [{"fichier": "cas1.png", "diagnostic": "bénigne"}, ...]
fetch("assets/exemples/liste.json")
  .then(r => r.ok ? r.json() : [])
  .then(list => {
    if (!list.length) return;
    list.forEach((c, k) => {
      const b = document.createElement("button");
      b.type = "button";
      b.dataset.file = c.fichier;
      b.setAttribute("aria-pressed", "false");
      b.setAttribute("aria-label", `Cas d'exemple ${k + 1}`);
      b.innerHTML = `<img src="assets/exemples/${c.fichier}" alt="">`;
      b.addEventListener("click", async () => {
        const blob = await (await fetch(`assets/exemples/${c.fichier}`)).blob();
        choose(new File([blob], c.fichier, { type: blob.type || "image/png" }), c);
      });
      exList.appendChild(b);
    });
    examples.hidden = false;
  })
  .catch(() => {});
