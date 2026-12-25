// Un model de limbaj în miniatură: numără ce literă urmează după ultimele 4 litere.
(() => {
  const CORPUS = `astăzi în parc copiii se joacă lângă fântână, iar bunicii stau pe bancă și povestesc. astăzi în oraș este liniște și miroase a pâine caldă. dimineața beau un ceai și mă uit pe fereastră cum trece tramvaiul. în fiecare seară citesc câteva pagini și apoi adorm. mâine mergem la munte, dacă vremea este bună. la școală am învățat despre râuri, despre câmpii și despre orașele din țara noastră. profesorul ne-a spus că întrebările bune sunt mai importante decât răspunsurile grăbite. când plouă, străzile strălucesc și oamenii merg repede pe lângă vitrine. iarna în bucurești poate fi frumoasă, mai ales când ninge încet peste acoperișuri. prietenul meu vrea să învețe să programeze și să facă un joc cu dragoni. mama gătește o ciorbă de legume, iar mirosul umple toată casa. în parc sunt castani bătrâni, alei înguste și un lac pe care plutesc rațele. seara, luminile se aprind una câte una și orașul pare mai cald. dacă ai o întrebare, scrie-o și încearcă să găsești singur primul pas. apoi cere ajutor și verifică răspunsul. o carte bună te duce departe fără să pleci din cameră. vara mergem la mare, stăm pe plajă și ascultăm valurile. toamna frunzele cad în curte și bunicul le strânge cu grebla. primăvara înfloresc teii și toată strada miroase frumos. astăzi în clasă am făcut un experiment cu apă și lumină și am văzut un curcubeu mic pe perete. tramvaiul oprește în stație, oamenii coboară și se grăbesc spre casă. în weekend facem curat, spălăm vasele și apoi ne uităm la un film.`;
  const ORDER = 4;
  const tables = Array.from({ length: ORDER + 1 }, () => new Map());
  for (let i = 0; i < CORPUS.length; i++)
    for (let n = 0; n <= ORDER && i >= n; n++) {
      const context = CORPUS.slice(i - n, i);
      if (!tables[n].has(context)) tables[n].set(context, new Map());
      const row = tables[n].get(context);
      row.set(CORPUS[i], (row.get(CORPUS[i]) || 0) + 1);
    }

  const box = document.getElementById("toy-text"), list = document.getElementById("toy-guess");
  const write = document.getElementById("toy-write"), temp = document.getElementById("toy-temp");
  const START = box.value;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let timer = 0;

  // amestecă predicțiile de la contextul cel mai lung cu cele mai scurte
  function guesses() {
    const text = box.value.toLowerCase(), scores = new Map();
    let weight = 1;
    for (let n = Math.min(ORDER, text.length); n >= 0; n--) {
      const row = tables[n].get(text.slice(text.length - n));
      if (!row) continue;
      let total = 0;
      for (const c of row.values()) total += c;
      for (const [ch, c] of row) scores.set(ch, (scores.get(ch) || 0) + weight * 0.85 * (c / total));
      weight *= 0.15;
    }
    const t = Number(temp.value);
    let sum = 0;
    const out = [...scores].map(([ch, p]) => { const q = p ** (1 / t); sum += q; return [ch, q]; });
    return out.map(([ch, q]) => [ch, q / sum]).sort((a, b) => b[1] - a[1]);
  }

  const rows = Array.from({ length: 5 }, () => {
    const li = document.createElement("li"), button = document.createElement("button");
    const key = document.createElement("b"), track = document.createElement("div"), bar = document.createElement("i"), value = document.createElement("span");
    button.type = "button";
    track.append(bar);
    button.append(key, track, value);
    li.append(button);
    list.append(li);
    button.onclick = () => { stop(); box.value += button.dataset.ch; update(); };
    return { li, button, key, bar, value };
  });

  function update() {
    const top = guesses();
    rows.forEach((row, i) => {
      const item = top[i];
      row.li.hidden = !item;
      if (!item) return;
      const [ch, p] = item, shown = ch === " " ? "␣" : ch;
      row.button.dataset.ch = ch;
      row.button.setAttribute("aria-label", `Adaugă ${ch === " " ? "spațiu" : ch}`);
      row.key.textContent = shown;
      row.bar.style.setProperty("--p", `${(p * 100).toFixed(1)}%`);
      row.value.textContent = `${Math.round(p * 100)}%`;
    });
    const t = Number(temp.value);
    document.getElementById("toy-temp-out").textContent = t < 0.6 ? "cuminte" : t < 1.1 ? "normală" : "mare";
    box.scrollTop = box.scrollHeight;
  }

  function sample() {
    const top = guesses();
    let r = Math.random();
    for (const [ch, p] of top) if ((r -= p) <= 0) return ch;
    return top[0][0];
  }

  function stop() {
    clearInterval(timer);
    timer = 0;
    write.textContent = "Lasă-l să scrie";
  }

  write.onclick = () => {
    if (timer) { stop(); return; }
    let left = 90;
    if (reduced) { while (left--) box.value += sample(); update(); return; }
    write.textContent = "Oprește";
    timer = setInterval(() => {
      box.value += sample();
      update();
      if (--left <= 0) stop();
    }, 70);
  };
  document.getElementById("toy-reset").onclick = () => { stop(); box.value = START; update(); };
  box.addEventListener("input", () => { stop(); update(); });
  temp.addEventListener("input", update);
  update();
})();
