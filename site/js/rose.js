// Rose : the MammoLume guide. An original character shaped like the pink ribbon.
// It blinks, floats, and speaks French with the browser's built-in voice (Web Speech API, no server needed).
(function () {
  const RIBBON = "M152 252 C128 206 70 180 56 126 C40 58 70 14 100 14 C130 14 160 58 144 126 C130 180 72 206 48 252";
  const SVG = `
  <svg class="rose-svg" viewBox="0 0 200 262" aria-hidden="true">
    <defs>
      <linearGradient id="satin" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0" stop-color="#FF8DB8"/><stop offset=".45" stop-color="#E94C89"/><stop offset="1" stop-color="#B8236A"/>
      </linearGradient>
      <linearGradient id="sheen" x1="0" y1="0" x2="1" y2="0">
        <stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset=".5" stop-color="#fff" stop-opacity=".55"/><stop offset="1" stop-color="#fff" stop-opacity="0"/>
      </linearGradient>
    </defs>
    <ellipse class="rose-shadow" cx="100" cy="256" rx="46" ry="5"/>
    <g class="rose-body">
      <path class="rose-ribbon" pathLength="1" d="${RIBBON}" fill="none" stroke="url(#satin)" stroke-width="24" stroke-linecap="butt"/>
      <path d="M74 40 C84 22 104 20 116 24" fill="none" stroke="url(#sheen)" stroke-width="6" stroke-linecap="round"/>
      <g class="rose-face">
        <ellipse class="rose-cheek" cx="76" cy="90" rx="8" ry="5"/>
        <ellipse class="rose-cheek" cx="124" cy="90" rx="8" ry="5"/>
        <g class="rose-eyes">
          <ellipse cx="85" cy="74" rx="5.2" ry="7"/><ellipse cx="115" cy="74" rx="5.2" ry="7"/>
          <circle class="rose-glint" cx="87" cy="71" r="1.7"/><circle class="rose-glint" cx="117" cy="71" r="1.7"/>
        </g>
        <path class="rose-smile" d="M90 92 Q100 101 110 92" fill="none" stroke-width="3.2" stroke-linecap="round"/>
        <ellipse class="rose-mouth" cx="100" cy="95" rx="7" ry="5"/>
      </g>
    </g>
  </svg>`;

  const KEY = "mammolume-voice";
  const store = {
    get() { try { return localStorage.getItem(KEY); } catch (e) { return null; } },
    set(v) { try { localStorage.setItem(KEY, v); } catch (e) {} }
  };
  const canSpeak = "speechSynthesis" in window;
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let voiceOn = store.get() !== "off";
  let frVoice = null;

  function pickVoice() {
    const fr = speechSynthesis.getVoices().filter(v => /^fr/i.test(v.lang));
    frVoice = fr.find(v => /hortense|denise|julie|am[eé]lie|audrey|virginie|marie|google fran/i.test(v.name))
      || fr.find(v => /fr-FR/i.test(v.lang)) || fr[0] || null;
  }
  if (canSpeak) { pickVoice(); speechSynthesis.onvoiceschanged = pickVoice; }

  function mount(root) {
    root.insertAdjacentHTML("afterbegin", `<button class="rose-figure" type="button" aria-label="Écouter Rose">${SVG}</button>`);
    const figure = root.querySelector(".rose-figure");
    const bubble = root.querySelector(".rose-bubble");
    let typing = null, lastText = bubble ? bubble.textContent.trim() : "";

    function talk(on) { root.classList.toggle("talking", on); }

    function type(text) {
      if (!bubble) return;
      clearInterval(typing);
      if (calm) { bubble.textContent = text; return; }
      const words = text.split(" ");
      let i = 0;
      bubble.textContent = "";
      typing = setInterval(() => {
        bubble.textContent = words.slice(0, ++i).join(" ");
        if (i >= words.length) clearInterval(typing);
      }, 70);
    }

    let queue = [];   // keep references: Chrome may stop an utterance that is garbage-collected

    function say(text, { speak = true } = {}) {
      lastText = text;
      type(text);
      if (!speak || !voiceOn || !canSpeak) {
        // bubble only: never interrupt a sentence that Rose is already saying
        if (!(canSpeak && speechSynthesis.speaking)) {
          talk(true);
          setTimeout(() => { if (!(canSpeak && speechSynthesis.speaking)) talk(false); },
            calm ? 0 : Math.min(text.split(" ").length * 70 + 300, 6000));
        }
        return;
      }
      speechSynthesis.cancel();
      // one utterance per sentence: Chrome cuts long utterances after about 15 seconds
      const parts = text.match(/[^.!?…:]+[.!?…:]*/g).map(s => s.trim()).filter(Boolean);
      queue = parts.map((s, i) => {
        const u = new SpeechSynthesisUtterance(s);
        u.lang = "fr-FR";
        if (frVoice) u.voice = frVoice;
        u.rate = 1.0;
        u.pitch = 1.1;
        u.onstart = () => talk(true);
        if (i === parts.length - 1) u.onend = u.onerror = () => talk(false);
        return u;
      });
      setTimeout(() => queue.forEach(u => speechSynthesis.speak(u)), 60);   // small gap after cancel(), avoids a Chrome glitch
    }

    function mood(name) { root.classList.toggle("concerned", name === "concerned"); }

    figure.addEventListener("click", () => say(lastText));
    return { say, mood, el: root };
  }

  // Voice on/off button (in the header of every page)
  function bindToggle(btn) {
    if (!btn) return;
    const render = () => {
      btn.setAttribute("aria-pressed", String(voiceOn));
      btn.querySelector("span").textContent = voiceOn ? "Voix de Rose activée" : "Voix de Rose coupée";
      btn.classList.toggle("off", !voiceOn);
    };
    if (!canSpeak) { btn.hidden = true; return; }
    btn.addEventListener("click", () => {
      voiceOn = !voiceOn;
      store.set(voiceOn ? "on" : "off");
      if (!voiceOn) speechSynthesis.cancel();
      render();
    });
    render();
  }

  window.MammoRose = { mount, bindToggle, ribbonPath: RIBBON };
})();
