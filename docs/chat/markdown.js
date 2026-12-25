// Markdown mic și sigur: construiește noduri DOM, nu folosește niciodată innerHTML cu textul modelului.
(() => {
  const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; };

  function inline(parent, text) {
    const re = /(`[^`\n]+`)|(\*\*[^\n]+?\*\*)|(\*[^*\s](?:[^*\n]*[^*\s])?\*)|(\[[^\]\n]+\]\(https?:\/\/[^\s)]+\))/g;
    let last = 0, m;
    while ((m = re.exec(text))) {
      parent.append(text.slice(last, m.index));
      if (m[1]) parent.append(el("code", "", m[1].slice(1, -1)));
      else if (m[2]) { const b = el("strong"); inline(b, m[2].slice(2, -2)); parent.append(b); }
      else if (m[3]) parent.append(el("em", "", m[3].slice(1, -1)));
      else {
        const [, label, url] = m[4].match(/\[([^\]]+)\]\(([^)]+)\)/);
        const a = el("a", "", label); a.href = url; a.target = "_blank"; a.rel = "noopener noreferrer";
        parent.append(a);
      }
      last = re.lastIndex;
    }
    parent.append(text.slice(last));
  }

  function codeBlock(lang, code) {
    const box = el("div", "code"), top = el("div", "code-top"), copy = el("button", "", "Copiază");
    copy.type = "button";
    copy.addEventListener("click", () => {
      navigator.clipboard.writeText(code).then(() => { copy.textContent = "Copiat"; }, () => { copy.textContent = "Nu s-a putut copia"; });
      setTimeout(() => { copy.textContent = "Copiază"; }, 1600);
    });
    top.append(el("span", "", lang || "cod"), copy);
    const pre = el("pre"); pre.append(el("code", "", code));
    box.append(top, pre);
    return box;
  }

  const BLOCK = /^(```|#{1,6}\s|\s*[-*]\s+|\s*\d+[.)]\s+|>\s?|\|)/;

  window.renderMarkdown = (root, source) => {
    const lines = source.replace(/\r/g, "").split("\n"), out = document.createDocumentFragment();
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) { i++; continue; }
      if (line.trimStart().startsWith("```")) {
        const lang = line.trim().slice(3).trim(), code = [];
        for (i++; i < lines.length && !lines[i].trimStart().startsWith("```"); i++) code.push(lines[i]);
        i++;
        out.append(codeBlock(lang, code.join("\n")));
      } else if (/^#{1,6}\s/.test(line)) {
        const level = Math.min(4, line.match(/^#+/)[0].length + 1), h = el(`h${level}`);
        inline(h, line.replace(/^#+\s+/, "")); out.append(h); i++;
      } else if (/^\s*([-*]|\d+[.)])\s+/.test(line)) {
        const ordered = /^\s*\d/.test(line), list = el(ordered ? "ol" : "ul");
        if (ordered) list.start = parseInt(line, 10);
        const item = ordered ? /^\s*\d+[.)]\s+/ : /^\s*[-*]\s+/;
        for (; i < lines.length && item.test(lines[i]); i++) { const li = el("li"); inline(li, lines[i].replace(item, "")); list.append(li); }
        out.append(list);
      } else if (line.startsWith(">")) {
        const quote = [];
        for (; i < lines.length && lines[i].startsWith(">"); i++) quote.push(lines[i].replace(/^>\s?/, ""));
        const q = el("blockquote"); inline(q, quote.join(" ")); out.append(q);
      } else if (line.startsWith("|") && /^\|[\s:|-]+\|?\s*$/.test(lines[i + 1] || "")) {
        const cells = (row) => row.replace(/^\||\|\s*$/g, "").split("|").map((c) => c.trim());
        const wrap = el("div", "table"), table = el("table"), head = el("tr");
        cells(line).forEach((c) => { const th = el("th"); inline(th, c); head.append(th); });
        table.append(head);
        for (i += 2; i < lines.length && lines[i].startsWith("|"); i++) {
          const tr = el("tr");
          cells(lines[i]).forEach((c) => { const td = el("td"); inline(td, c); tr.append(td); });
          table.append(tr);
        }
        wrap.append(table); out.append(wrap);
      } else {
        const text = [line];
        for (i++; i < lines.length && lines[i].trim() && !BLOCK.test(lines[i]); i++) text.push(lines[i]);
        const p = el("p");
        text.forEach((t, n) => { if (n) p.append(el("br")); inline(p, t); });
        out.append(p);
      }
    }
    root.replaceChildren(out);
  };
})();
