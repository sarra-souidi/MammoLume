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

// Position of the marker on the scale. The decision threshold sits in the middle, so the left half
// reads "plutôt bénigne" and the right half "à explorer", whatever the threshold value is.
function scalePosition(p, t) {
  const x = p < t ? 50 * p / t : 50 + 50 * (p - t) / (1 - t);
  return Math.max(3, Math.min(97, x));
}

function showResult(d) {
  const bad = d.label === "malignant";
  const near = Math.abs(d.probability_malignant - d.threshold) < 0.08;
  const caseLine = currentCase
    ? `<p class="case">Cas d'exemple : cette masse a été confirmée <strong>${currentCase.diagnostic}</strong>.</p>`
    : "";
  setResult(bad ? "bad" : "ok", `
    <h3>${bad ? "À explorer" : "Plutôt bénigne"}</h3>
    <p>${bad
      ? "L'aspect de la masse fait évoquer une lésion maligne."
      : "L'aspect de la masse est plutôt en faveur d'une lésion bénigne."}</p>
    <div class="scale" role="img" aria-label="${bad ? "Repère du côté à explorer" : "Repère du côté plutôt bénigne"}">
      <div class="scale-track"><span class="scale-mid"></span><span class="scale-mark" id="mark"></span></div>
      <div class="scale-labels"><span>Plutôt bénigne</span><span>À explorer</span></div>
    </div>
    ${near ? '<p><span class="near">Résultat proche de la limite : un avis complémentaire est conseillé.</span></p>' : ""}
    <p class="todo">${bad
      ? "Conduite suggérée : compléter le bilan, une biopsie peut être discutée."
      : "Conduite suggérée : poursuivre la surveillance habituelle, en confrontant à l'examen clinique."}</p>
    <p class="small">Vérifiez que le contour tracé par Rose entoure bien la masse. Si ce n'est pas le cas, ne tenez pas compte de ce résultat et recadrez l'image.</p>
    ${caseLine}`, true);
  rose.say((bad
      ? "À explorer. L'aspect de la masse fait évoquer une lésion maligne. Je vous suggère de compléter le bilan : une biopsie peut être discutée."
      : "Plutôt bénigne. L'aspect de la masse est plutôt en faveur d'une lésion bénigne. Vous pouvez poursuivre la surveillance habituelle.")
    + (near ? " Attention, le résultat est proche de la limite : un avis complémentaire est conseillé." : "")
    + " Vérifiez que mon contour entoure bien la masse.");
  rose.mood(bad ? "concerned" : "happy");
  const mark = $("mark");
  requestAnimationFrame(() => requestAnimationFrame(() => {
    mark.style.left = scalePosition(d.probability_malignant, d.threshold) + "%";
  }));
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
