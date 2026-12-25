"use strict"
// Pure helpers for the Chat tab (no DOM). Loaded by the page before app.js and by the node tests
// (chatlib.test.js) through module.exports.

const ChatLib = (() => {
  const MAX_TEXT_BYTES = 512 * 1024 // one text attachment
  const MAX_IMAGE_BYTES = 20 * 1024 * 1024 // one image, before scaling
  const MAX_IMAGE_SIDE = 2048 // longer side after scaling in the browser
  const IMAGE_TYPES = { png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", webp: "image/webp", gif: "image/gif" }

  // A fence longer than any backtick run in text (at least 3), so the file cannot close it.
  function fenceFor(text) {
    let longest = 0
    for (const m of text.matchAll(/`+/g)) longest = Math.max(longest, m[0].length)
    return "`".repeat(Math.max(3, longest + 1))
  }

  // Info string for the fence from the file extension ("main.go" -> "go"), "" when unsure.
  function langFor(name) {
    const m = /\.([A-Za-z0-9+]{1,10})$/.exec(name)
    return m ? m[1].toLowerCase() : ""
  }

  // attachText(name, bytes) -> {attachment} or {error}. Text = UTF-8 without NUL bytes, at most
  // MAX_TEXT_BYTES; a UTF-8 BOM is dropped.
  function attachText(name, bytes, type = "") {
    if (bytes.length > MAX_TEXT_BYTES) return { error: `${name}: too large (${kib(bytes.length)}; text files up to ${kib(MAX_TEXT_BYTES)})` }
    const notText = { error: `${name}: not a text file` }
    if (bytes.includes(0)) return notText
    let text
    try {
      text = new TextDecoder("utf-8", { fatal: true }).decode(bytes)
    } catch {
      return notText
    }
    if (text.charCodeAt(0) === 0xfeff) text = text.slice(1)
    return { attachment: { kind: "text", name, size: bytes.length, text } }
  }

  // The text a text attachment adds to the message.
  function formatText(a) {
    const fence = fenceFor(a.text)
    const body = a.text.endsWith("\n") ? a.text : a.text + "\n"
    return `File: ${a.name}\n${fence}${langFor(a.name)}\n${body}${fence}`
  }

  // Image MIME type of a file from its type, else its extension; "" when it is not an image.
  // Unsupported image types (BMP, SVG, ...) give "image/other".
  function imageType(name, type = "") {
    const t = type.toLowerCase()
    if (Object.values(IMAGE_TYPES).includes(t)) return t
    if (t.startsWith("image/")) return "image/other"
    const m = /\.([A-Za-z]+)$/.exec(name)
    return (!t && m && IMAGE_TYPES[m[1].toLowerCase()]) || ""
  }

  // checkImage(name, size, type) -> "" when the image can be attached, else the error text.
  function checkImage(name, size, type) {
    if (imageType(name, type) === "image/other") return `${name}: unsupported image type (PNG, JPEG, WebP, GIF)`
    if (size > MAX_IMAGE_BYTES) return `${name}: too large (${kib(size)}; images up to ${kib(MAX_IMAGE_BYTES)})`
    return ""
  }

  // Size an image is sent at: the longer side at most max, aspect kept, whole pixels (>= 1).
  function scaleSize(width, height, max = MAX_IMAGE_SIDE) {
    const long = Math.max(width, height)
    if (long <= max) return { width, height, scaled: false }
    const f = max / long
    return { width: Math.max(1, Math.round(width * f)), height: Math.max(1, Math.round(height * f)), scaled: true }
  }

  // Type to re-encode the image to with a canvas, or "" to send the file as it is. PNG and JPEG
  // are kept (re-encoded only when scaled); WebP and GIF (first frame) always become PNG.
  function encodeType(type, scaled) {
    if (type === "image/png" || type === "image/jpeg") return scaled ? type : ""
    return "image/png"
  }

  // Message content from the typed text and attachments: a string when there are no images,
  // else OpenAI content parts (text first, then one image_url part per image). urlOf gives an
  // image's data: URL; an image without one (lost store, image input off) is sent as a note.
  function buildContent(text, attachments = [], urlOf = (a) => a.dataUrl) {
    const notes = []
    const images = []
    for (const a of attachments.filter((a) => a.kind === "image")) {
      const url = urlOf(a)
      if (url) images.push(url)
      else notes.push(`[image ${a.name} not available]`)
    }
    const texts = [text, ...attachments.filter((a) => a.kind === "text").map(formatText), ...notes].filter((t) => t && t.trim())
    const joined = texts.join("\n\n")
    if (!images.length) return joined
    const parts = joined ? [{ type: "text", text: joined }] : []
    for (const url of images) parts.push({ type: "image_url", image_url: { url } })
    return parts
  }

  // Ids of the stored images the conversations still use (the rest can be deleted).
  function imageIds(convs) {
    const ids = new Set()
    for (const c of convs || []) for (const m of c.msgs || []) for (const a of m.attachments || []) if (a.kind === "image" && a.id) ids.add(a.id)
    return ids
  }

  // Vision residency profile options run with: "" when vision is off, else vision-residency or
  // ninfer's default "cpu" (SPEC §5.5).
  function visionResidency(options) {
    const o = options || {}
    if (String(o.vision) !== "true") return ""
    const r = o["vision-residency"]
    return r == null || r === "" ? "cpu" : String(r)
  }

  // Hint when the measured result was taken with other vision options than the profile has now
  // ("" = no mismatch). cpu uses no GPU memory, so cpu and off count as the same (§5.5).
  function visionMismatch(options, measured) {
    if (!measured) return ""
    const gpu = (r) => (r === "cpu" ? "" : r || "")
    const now = gpu(visionResidency(options))
    const then = gpu(measured.vision)
    if (now === then) return ""
    const tail = "; run Find max context again for the context that fits."
    if (then === "") return `Measured without image input${tail}`
    if (now === "") return `Measured with image input (${then})${tail}`
    return `Measured with image input (${then}), not ${now}${tail}`
  }

  function kib(n) {
    if (n < 1024) return `${n} B`
    if (n < 1024 * 1024) return `${Math.round(n / 1024)} KiB`
    return `${Math.round((n / 1024 / 1024) * 10) / 10} MiB`
  }

  // ---- Markdown block parser (SPEC §5.6) ----
  // parseMarkdown(text) -> array of blocks. Inline text is left raw (strings) for the inline
  // parser. Blocks:
  //   {type:"heading", level:1..6, text}
  //   {type:"paragraph", text}                       single newlines kept in text
  //   {type:"code", lang, text, closed}             closed=false: fence not closed (yet)
  //   {type:"list", ordered, start, loose, items:[{task:null|true|false, children:[blocks]}]}
  //   {type:"blockquote", children:[blocks]}
  //   {type:"table", align:["left"|"center"|"right"|""], header:[text], rows:[[text]]}
  //   {type:"hr"}
  // Lenient where models are sloppy: any indentation starts a block (there are no indented
  // code blocks), a list marker indented past its parent's marker nests under it. Never throws
  // on a prefix of a reply (streaming).
  const TAB = 4
  const HEADING = /^[ \t]*(#{1,6})(?:[ \t]+(.*))?$/
  const HR = /^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$/
  const QUOTE = /^[ \t]*>/
  const ITEM = /^([ \t]*)([-*+]|\d{1,9}[.)])(?:([ \t]+)(.*))?$/
  const TABLE_SEP = /^[ \t]*\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*$/
  const TASK = /^\[([ xX])\](?:[ \t]+(.*))?$/

  const isBlank = (l) => /^[ \t]*$/.test(l)

  // Column width of the leading whitespace (tabs to the next multiple of 4).
  function indentOf(line, col = 0) {
    const start = col
    for (const ch of line) {
      if (ch === " ") col++
      else if (ch === "\t") col += TAB - (col % TAB)
      else break
    }
    return col - start
  }

  // line without n columns of leading whitespace; a tab removed only in part leaves spaces.
  function dropIndent(line, n) {
    let col = 0
    let i = 0
    while (i < line.length && col < n) {
      if (line[i] === " ") col++
      else if (line[i] === "\t") {
        const w = TAB - (col % TAB)
        if (col + w > n) return " ".repeat(col + w - n) + line.slice(i + 1)
        col += w
      } else break
      i++
    }
    return line.slice(i)
  }

  function fenceOpen(line) {
    const m = /^([ \t]*)(`{3,}|~{3,})(.*)$/.exec(line)
    if (!m || (m[2][0] === "`" && m[3].includes("`"))) return null
    return { indent: indentOf(m[1]), ch: m[2][0], len: m[2].length, info: m[3].trim() }
  }

  function listItem(line) {
    const m = ITEM.exec(line)
    if (!m) return null
    const indent = indentOf(m[1])
    const marker = m[2]
    const ordered = /\d/.test(marker[0])
    const text = m[4] || ""
    let content = indent + marker.length
    const gap = m[3] ? indentOf(m[3], content) : 0
    content += text && gap <= 4 ? gap : 1
    return { indent, content, ordered, bullet: marker.at(-1), start: ordered ? parseInt(marker, 10) : null, text, empty: !text }
  }

  // Cells of a table row; outer pipes dropped, "\|" is a literal pipe.
  function splitRow(line) {
    let s = line.trim()
    if (s.startsWith("|")) s = s.slice(1)
    if (s.endsWith("|") && !s.endsWith("\\|")) s = s.slice(0, -1)
    const cells = []
    let cur = ""
    for (let i = 0; i < s.length; i++) {
      if (s[i] === "\\" && s[i + 1] === "|") {
        cur += "|"
        i++
      } else if (s[i] === "|") {
        cells.push(cur.trim())
        cur = ""
      } else cur += s[i]
    }
    cells.push(cur.trim())
    return cells
  }

  // Table starting at lines[i] (header + separator row), or null.
  function tableAt(lines, i) {
    const head = lines[i]
    const sep = lines[i + 1]
    if (sep === undefined || !head.includes("|") || !sep.includes("|") || !TABLE_SEP.test(sep)) return null
    const header = splitRow(head)
    const align = splitRow(sep).map((c) => (c.startsWith(":") ? (c.endsWith(":") ? "center" : "left") : c.endsWith(":") ? "right" : ""))
    return header.length === align.length ? { header, align } : null
  }

  // Does lines[i] start a block (so it ends a paragraph / table)? In a paragraph an ordered
  // list must start at 1 and an empty list item does not count (CommonMark).
  function startsBlock(lines, i, inPara) {
    const l = lines[i]
    if (isBlank(l) || fenceOpen(l) || HEADING.test(l) || HR.test(l) || QUOTE.test(l)) return true
    const it = listItem(l)
    if (it && (!inPara || (!it.empty && (!it.ordered || it.start === 1)))) return true
    return inPara && !!tableAt(lines, i)
  }

  function headingText(s) {
    s = s.replace(/[ \t]+#+[ \t]*$/, "")
    return /^#+[ \t]*$/.test(s) ? "" : s.trim()
  }

  function parseFence(lines, i, f, out) {
    const body = []
    let j = i + 1
    let closed = false
    for (; j < lines.length; j++) {
      const t = lines[j].trim()
      if (t.length >= f.len && [...t].every((c) => c === f.ch)) {
        closed = true
        j++
        break
      }
      body.push(dropIndent(lines[j], f.indent))
    }
    out.push({ type: "code", lang: f.info.split(/\s+/)[0], text: body.join("\n"), closed })
    return j
  }

  function parseQuote(lines, i, out) {
    const inner = []
    let j = i
    for (; j < lines.length; j++) {
      const l = lines[j]
      if (QUOTE.test(l)) {
        inner.push(l.replace(/^[ \t]*> ?/, ""))
        continue
      }
      // Lazy continuation of a paragraph inside the quote.
      const prev = inner[inner.length - 1]
      if (!isBlank(l) && !isBlank(prev) && !HEADING.test(prev) && !HR.test(prev) && !fenceOpen(prev) && !startsBlock(lines, j, true)) {
        inner.push(l)
        continue
      }
      break
    }
    out.push({ type: "blockquote", children: parseBlocks(inner) })
    return j
  }

  function parseList(lines, i, first, out) {
    const list = { type: "list", ordered: first.ordered, start: first.start, loose: false, items: [] }
    let j = i
    let it = first
    while (it) {
      const body = [it.text]
      let blanks = 0
      for (j++; j < lines.length; j++) {
        const l = lines[j]
        if (isBlank(l)) {
          body.push("")
          blanks++
          continue
        }
        const ind = indentOf(l)
        const sub = listItem(l)
        if (ind >= it.content || (sub && ind > it.indent)) {
          body.push(dropIndent(l, Math.min(ind, it.content)))
          blanks = 0
          continue
        }
        if (sub || blanks || startsBlock(lines, j, true)) break
        body.push(l) // lazy paragraph continuation
      }
      body.length -= blanks
      const item = { task: null, children: [] }
      const t = TASK.exec(body[0])
      if (t) {
        item.task = t[1] !== " "
        body[0] = t[2] || ""
      }
      item.children = parseBlocks(body)
      if (body.includes("") && item.children.length > 1) list.loose = true
      list.items.push(item)
      const next = j < lines.length ? listItem(lines[j]) : null
      it = next && next.ordered === first.ordered && next.bullet === first.bullet ? next : null
      if (it && blanks) list.loose = true
    }
    out.push(list)
    return j
  }

  function parseTable(lines, i, t, out) {
    const n = t.header.length
    const rows = []
    let j = i + 2
    for (; j < lines.length && !startsBlock(lines, j, false); j++) {
      const cells = splitRow(lines[j]).slice(0, n)
      while (cells.length < n) cells.push("")
      rows.push(cells)
    }
    out.push({ type: "table", align: t.align, header: t.header, rows })
    return j
  }

  function parsePara(lines, i, out) {
    const text = [lines[i].trim()]
    let j = i + 1
    for (; j < lines.length && !startsBlock(lines, j, true); j++) text.push(lines[j].trim())
    out.push({ type: "paragraph", text: text.join("\n") })
    return j
  }

  function parseBlocks(lines) {
    const out = []
    let i = 0
    while (i < lines.length) {
      const line = lines[i]
      let m, f, it, t
      if (isBlank(line)) i++
      else if ((f = fenceOpen(line))) i = parseFence(lines, i, f, out)
      else if ((m = HEADING.exec(line))) {
        out.push({ type: "heading", level: m[1].length, text: headingText(m[2] || "") })
        i++
      } else if (HR.test(line)) {
        out.push({ type: "hr" })
        i++
      } else if (QUOTE.test(line)) i = parseQuote(lines, i, out)
      else if ((it = listItem(line))) i = parseList(lines, i, it, out)
      else if ((t = tableAt(lines, i))) i = parseTable(lines, i, t, out)
      else i = parsePara(lines, i, out)
    }
    return out
  }

  function parseMarkdown(text) {
    return parseBlocks(String(text ?? "").replace(/\r\n?/g, "\n").split("\n"))
  }

  // ---- Markdown inline parser (SPEC §5.6) ----
  // parseInline(text) -> array of nodes:
  //   {type:"text", text}  {type:"code", text}  {type:"br"}
  //   {type:"strong"|"em"|"del", children}
  //   {type:"link", href, image?:true, children}   href is always http(s): or mailto:
  // Raw HTML stays text (the renderer only uses textContent). A link or image whose URL has
  // another scheme keeps only its text. Emphasis follows CommonMark's delimiter-run rules
  // (so no "_" emphasis inside words); strikethrough needs exactly "~~".
  const PUNCT = /[\p{P}\p{S}]/u
  const ASCII_PUNCT = /[!-\/:-@[-`{-~]/
  const SAFE_URL = /^(?:https?:\/\/|mailto:)/i
  const BARE_URL = /^https?:\/\/[^\s<>]+/i

  const safeHref = (url) => (SAFE_URL.test(url) && !/[\s\x00-\x1f]/.test(url) ? url : "")
  const unescape = (s) => s.replace(/\\([!-\/:-@[-`{-~])/g, "$1")

  // End index of the code span whose opening run of n backticks starts at i, or -1.
  function codeEnd(s, i, n) {
    for (let j = i + n; j < s.length; ) {
      if (s[j] !== "`") {
        j++
        continue
      }
      let k = j
      while (s[k] === "`") k++
      if (k - j === n) return j
      j = k
    }
    return -1
  }

  // Index of the "]" closing the "[" at i (escapes and code spans skipped), or -1.
  function labelEnd(s, i) {
    let depth = 0
    for (let j = i; j < s.length; j++) {
      const ch = s[j]
      if (ch === "\\") j++
      else if (ch === "`") {
        let k = j
        while (s[k] === "`") k++
        const e = codeEnd(s, j, k - j)
        j = e < 0 ? k - 1 : e + (k - j) - 1
      } else if (ch === "[") depth++
      else if (ch === "]" && --depth === 0) return j
    }
    return -1
  }

  // "[label](dest "title")" starting at i -> {label, href, end} (end = index after ")"), or null.
  function linkAt(s, i) {
    const close = labelEnd(s, i)
    if (close < 0 || s[close + 1] !== "(") return null
    let j = close + 2
    while (s[j] === " " || s[j] === "\t" || s[j] === "\n") j++
    let dest = ""
    if (s[j] === "<") {
      const e = s.indexOf(">", j)
      if (e < 0 || s.slice(j, e).includes("\n")) return null
      dest = s.slice(j + 1, e)
      j = e + 1
    } else {
      let depth = 0
      const start = j
      for (; j < s.length && !/\s/.test(s[j]); j++) {
        if (s[j] === "\\") j++
        else if (s[j] === "(") depth++
        else if (s[j] === ")" && depth-- === 0) break
      }
      dest = s.slice(start, j)
    }
    while (s[j] === " " || s[j] === "\t" || s[j] === "\n") j++
    const q = { '"': '"', "'": "'", "(": ")" }[s[j]]
    if (q && j > close + 2) {
      const e = s.indexOf(q, j + 1)
      if (e < 0) return null
      j = e + 1
      while (s[j] === " " || s[j] === "\t" || s[j] === "\n") j++
    }
    if (s[j] !== ")") return null
    return { label: s.slice(i + 1, close), href: unescape(dest), end: j + 1 }
  }

  // Bare URL starting at i, with GFM's trailing punctuation / unbalanced ")" trimmed.
  function bareUrlAt(s, i) {
    const m = BARE_URL.exec(s.slice(i))
    if (!m) return ""
    let url = m[0]
    for (;;) {
      const last = url.at(-1)
      if (/[?!.,:*_~'";]/.test(last)) url = url.slice(0, -1)
      else if (last === ")" && (url.match(/\(/g) || []).length < (url.match(/\)/g) || []).length) url = url.slice(0, -1)
      else break
    }
    return /^https?:\/\/[^/?#]/i.test(url) ? url : ""
  }

  const plain = (nodes) => nodes.map((n) => (n.type === "text" || n.type === "code" ? n.text : n.type === "br" ? " " : plain(n.children || []))).join("")

  function delimRun(s, i) {
    const ch = s[i]
    let j = i
    while (s[j] === ch) j++
    const before = s[i - 1] ?? " "
    const after = s[j] ?? " "
    const ws = (c) => /\s/.test(c)
    const left = !ws(after) && (!PUNCT.test(after) || ws(before) || PUNCT.test(before))
    const right = !ws(before) && (!PUNCT.test(before) || ws(after) || PUNCT.test(after))
    let canOpen = left
    let canClose = right
    if (ch === "_") {
      canOpen = left && (!right || PUNCT.test(before))
      canClose = right && (!left || PUNCT.test(after))
    }
    if (ch === "~" && j - i !== 2) canOpen = canClose = false
    return { delim: true, ch, n: j - i, orig: j - i, canOpen, canClose }
  }

  const toNode = (it) => (it.delim ? { type: "text", text: it.ch.repeat(it.n) } : it)

  function mergeText(nodes) {
    const out = []
    for (const n of nodes) {
      const last = out[out.length - 1]
      if (n.type === "text" && last && last.type === "text") last.text += n.text
      else if (n.type !== "text" || n.text) out.push(n)
    }
    return out
  }

  // CommonMark "process emphasis" over a flat list of nodes and delimiter runs.
  function processEmphasis(items) {
    let c = 0
    while (c < items.length) {
      const cl = items[c]
      if (!cl.delim || !cl.canClose || !cl.n) {
        c++
        continue
      }
      let o = c - 1
      for (; o >= 0; o--) {
        const op = items[o]
        if (!op.delim || op.ch !== cl.ch || !op.canOpen || !op.n) continue
        if (cl.ch === "~") {
          if (op.n === cl.n) break
          continue
        }
        if ((op.canClose || cl.canOpen) && (op.orig + cl.orig) % 3 === 0 && !(op.orig % 3 === 0 && cl.orig % 3 === 0)) continue
        break
      }
      if (o < 0) {
        c++
        continue
      }
      const op = items[o]
      const use = cl.ch === "~" ? 2 : op.n >= 2 && cl.n >= 2 ? 2 : 1
      const node = { type: cl.ch === "~" ? "del" : use === 2 ? "strong" : "em", children: mergeText(items.slice(o + 1, c).map(toNode)) }
      op.n -= use
      cl.n -= use
      const repl = [...(op.n ? [op] : []), node, ...(cl.n ? [cl] : [])]
      items.splice(o, c - o + 1, ...repl)
      c = o + repl.length - (cl.n ? 1 : 0)
    }
    return mergeText(items.map(toNode))
  }

  function parseInline(text, noLinks = false) {
    const s = String(text ?? "")
    const items = []
    let buf = ""
    const flush = () => {
      if (buf) items.push({ type: "text", text: buf })
      buf = ""
    }
    const push = (n) => {
      flush()
      items.push(n)
    }
    let i = 0
    while (i < s.length) {
      const ch = s[i]
      if (ch === "\\") {
        const next = s[i + 1]
        if (next === "\n") {
          push({ type: "br" })
          i += 2
        } else if (next && ASCII_PUNCT.test(next)) {
          buf += next
          i += 2
        } else {
          buf += ch
          i++
        }
      } else if (ch === "\n") {
        buf = buf.replace(/[ \t]+$/, "")
        push({ type: "br" })
        i++
        while (s[i] === " " || s[i] === "\t") i++
      } else if (ch === "`") {
        let k = i
        while (s[k] === "`") k++
        const n = k - i
        const e = codeEnd(s, i, n)
        if (e < 0) {
          buf += s.slice(i, k)
          i = k
          continue
        }
        let code = s.slice(k, e).replace(/\n/g, " ")
        if (code.length > 2 && code[0] === " " && code.at(-1) === " " && code.trim()) code = code.slice(1, -1)
        push({ type: "code", text: code })
        i = e + n
      } else if (!noLinks && (ch === "[" || (ch === "!" && s[i + 1] === "["))) {
        const image = ch === "!"
        const l = linkAt(s, image ? i + 1 : i)
        if (!l) {
          buf += image ? "![" : "["
          i += image ? 2 : 1
          continue
        }
        const href = safeHref(l.href)
        const label = parseInline(l.label, true)
        if (image) {
          const alt = plain(label)
          push(href ? { type: "link", href, image: true, children: [{ type: "text", text: alt || href }] } : { type: "text", text: alt })
        } else if (href) push({ type: "link", href, children: label })
        else {
          flush()
          items.push(...label.map((n) => (n.type === "text" ? { ...n } : n)))
        }
        i = l.end
      } else if (!noLinks && ch === "<" && /^<(?:https?:\/\/|mailto:)[^\s<>]*>/i.test(s.slice(i))) {
        const e = s.indexOf(">", i)
        const href = safeHref(s.slice(i + 1, e))
        if (href) push({ type: "link", href, children: [{ type: "text", text: href }] })
        else buf += s.slice(i, e + 1)
        i = e + 1
      } else if (!noLinks && (ch === "h" || ch === "H") && !/[\p{L}\p{N}]/u.test(s[i - 1] ?? "") && bareUrlAt(s, i)) {
        const url = bareUrlAt(s, i)
        push({ type: "link", href: url, children: [{ type: "text", text: url }] })
        i += url.length
      } else if (ch === "*" || ch === "_" || ch === "~") {
        const d = delimRun(s, i)
        push(d)
        i += d.n
      } else {
        buf += ch
        i++
      }
    }
    flush()
    return processEmphasis(items)
  }

  // sortProfiles(profiles, query) -> new array for the profile list (§5.1): favorites first, then
  // within each group profiles with a model file before those without, then by name. query
  // (case-insensitive) keeps profiles whose name, model file or id contains it; "" keeps all.
  function sortProfiles(profiles, query = "") {
    const q = query.trim().toLowerCase()
    const has = (s) => (s || "").toLowerCase().includes(q)
    return profiles
      .filter((p) => !q || has(p.name) || has(p.model) || has(p.id))
      .sort((a, b) => (b.favorite ? 1 : 0) - (a.favorite ? 1 : 0) || (a.modelExists ? 0 : 1) - (b.modelExists ? 0 : 1) || (a.name || "").localeCompare(b.name || ""))
  }

  // ---------- token usage (§3.2, §5.1, §5.2) ----------

  // fmtCount(12345) -> "12,345"; null / undefined -> "0".
  function fmtCount(n) {
    return Math.round(Number(n) || 0).toLocaleString("en-US")
  }

  // compactTokens(n): 950, 12.3k, 1.23M (for the Monitor tile).
  function compactTokens(n) {
    n = Math.max(0, Number(n) || 0)
    if (n < 1000) return String(Math.round(n))
    if (n < 1e6) return `${trim(n / 1e3, n < 1e4 ? 2 : 1)}k`
    if (n < 1e9) return `${trim(n / 1e6, n < 1e7 ? 2 : 1)}M`
    return `${trim(n / 1e9, 2)}B`
  }
  const trim = (v, digits) => String(Number(v.toFixed(digits)))

  // fmtCost(usd): "" when there is no estimate (null / undefined), "< $0.01" below a cent (but not
  // for 0), else dollars with 2 decimals and thousands separators.
  function fmtCost(usd) {
    if (usd == null || Number.isNaN(Number(usd))) return ""
    const v = Number(usd)
    if (v > 0 && v < 0.005) return "< $0.01"
    return `$${v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
  }

  // parsePrice("0,25") -> {value: 0.25}; "" -> {value: null}; bad or negative -> {error}.
  // A comma is accepted as the decimal separator.
  function parsePrice(text) {
    const t = String(text ?? "").trim().replace(",", ".")
    if (t === "") return { value: null }
    if (!/^\d*\.?\d+$|^\d+\.$/.test(t)) return { error: "a price must be a number ≥ 0" }
    return { value: Number(t) }
  }

  // pricingFrom(in, cachedIn, out) -> {pricing} (null when all three are empty) or {error}. An empty
  // input or output price counts as 0; an empty cached price is left out (= input price).
  function pricingFrom(inText, cachedText, outText) {
    const i = parsePrice(inText), c = parsePrice(cachedText), o = parsePrice(outText)
    const bad = [["Input", i], ["Cached input", c], ["Output", o]].find(([, r]) => r.error)
    if (bad) return { error: `${bad[0]} price: ${bad[1].error}` }
    if (i.value == null && c.value == null && o.value == null) return { pricing: null }
    const p = { inPerMTok: i.value ?? 0, outPerMTok: o.value ?? 0 }
    if (c.value != null) p.cachedInPerMTok = c.value
    return { pricing: p }
  }

  // approxCost(usd): "≈ $1.24", "< $0.01" (already a bound, no "≈"), "" without an estimate.
  function approxCost(usd) {
    const s = fmtCost(usd)
    return s === "" || s.startsWith("<") ? s : `≈ ${s}`
  }

  // usageCost(counters, pricing) -> USD or null without pricing; same formula as usage.Cost in Go.
  function usageCost(c, p) {
    if (!p) return null
    c = c || {}
    const prompt = c.promptTokens || 0, cached = c.cachedTokens || 0
    const cachedPrice = p.cachedInPerMTok ?? p.inPerMTok ?? 0
    return ((prompt - cached) * (p.inPerMTok || 0) + cached * cachedPrice + (c.outputTokens || 0) * (p.outPerMTok || 0)) / 1e6
  }

  // Options with a fixed place among the basic fields of the editor (names without --, SPEC §5.1).
  // Every other field comes from the model's catalog: an entry's section and group say where it is
  // shown, its place in the list the order (Stage 40).
  const commonKeys = (engine) => (engine === "basalt" ? ["max-context"] : engine === "llamacpp" ? ["ctx-size"] : ["max-context", "vision"])

  // sectionEntries(entries, section) -> the catalog entries of an editor section: "server" (Server
  // options), "behavior" (Model behavior), "sampling".
  const sectionEntries = (entries, section) => (entries || []).filter((e) => e.section === section)

  // fieldGroups(entries) -> [{ group, entries }]: a section's entries by group, both in the
  // catalog's order; a group without entries is not there.
  function fieldGroups(entries) {
    const out = []
    for (const e of entries || []) {
      const group = e.group || ""
      let g = out.find((x) => x.group === group)
      if (!g) out.push((g = { group, entries: [] }))
      g.entries.push(e)
    }
    return out
  }

  // kindNote(entry, moe) -> the note on a field that only one kind of model can use, for a model
  // whose kind is not known (moe null); a known model's catalog has only what it can use.
  const kindNote = (e, moe) => (moe != null || !e.needs ? "" : e.needs === "moe" ? "MoE only" : "dense only")

  // Vision residencies a model family accepts when it does not take all of them (ninfer rejects
  // the others, §3.1): the first is what the Image input switch picks.
  const FAMILY_VISION = { inkling2: ["overlay", "resident"], flashnext: ["resident"], museglimmer: ["overlay", "resident"] }

  // Residency the Image input switch writes for a family (SPEC §5.5): cpu unless the family
  // runs its vision tower on the GPU only.
  const defaultVisionResidency = (family) => (FAMILY_VISION[family] || ["cpu"])[0]

  // Residency to switch to when the model changes to family with image input on and residency
  // res: "" = keep it.
  function visionResidencyFix(family, res) {
    const ok = FAMILY_VISION[family]
    return ok && !ok.includes(res) ? ok[0] : ""
  }

  // Drafter the spec "On" switch writes for a family: MTP on Qwen3.5-core and Flash-Next (no
  // DSpark drafter there), DFlash2 on Muse Glimmer, DSpark elsewhere (same as the tuner).
  const defaultSpec = (family) => ({ qwen35core: "mtp", flashnext: "mtp", museglimmer: "dflash2" })[family] || "dspark"

  // draft-tokens the spec "On" switch adds to mtp: 1 on Flash-Next (fastest in the speed check,
  // SPEC §8 Stage 20.5), else ninfer's own 3.
  const defaultDraftTokens = (family) => (family === "flashnext" ? 1 : 3)

  // Banner of a strict-retry event: tool = the only tool that lost strict (once per server run),
  // "" = the whole request went out without strict.
  const strictRetryText = (d) => (d.tool
    ? `The server does not take the tool ${d.tool} as strict; it is sent without strict until the next server start. The other tools stay strict.`
    : "The server rejected strict tool arguments; the request was resent without strict.") + `\n${d.message || ""}`

  // Engine of a model file: the extension decides (§3.4, §3.8); anything else is ninfer.
  function engineOf(model) {
    const m = String(model || "")
    if (/\.basalt$/i.test(m)) return "basalt"
    if (/\.gguf$/i.test(m)) return "llamacpp"
    return "ninfer"
  }
  // tunerForm(profile) -> what the parameter assistant shows for a profile of /api/profiles (its
  // `tune`, Stage 41): why ("" = the form, else the reason there is none), the targets and a note.
  // Without a model file there is nothing to tell: the form, which cannot start.
  function tunerForm(profile) {
    const t = (profile && profile.tune) || { drafter: true }
    if (t.why) return { why: `The parameter assistant does not work with this model: ${t.why}. Set Context directly.`, targets: [], note: "" }
    const targets = [
      { value: "max-context", label: "max context (speculative decoding off)" },
      { value: "", label: "keep the profile's speculative decoding" },
    ]
    if (t.drafter) targets.unshift({ value: "fast", label: "fast (speculative decoding on)" })
    return { why: "", targets, note: t.note || "" }
  }

  // The assistant's line of one try.
  function tunerProbeText(p, fmt) {
    const c = fmt(p.context).padStart(9)
    const secs = `${(p.ms / 1000).toFixed(1)} s`
    if (p.ok) return `${c} tokens  fits  (${p.freeMiB == null ? "?" : fmt(p.freeMiB)} MiB free, ${secs})`
    const why = p.atRequest ? " (it starts, but the first prompt runs out of memory)" : p.shortMiB ? ` (${fmt(p.shortMiB)} MiB short)` : ""
    return `${c} tokens  too big${why} (${secs})`
  }

  // Speculative decoding is off in a tuner result: ninfer and llama.cpp "none", Basalt "0" / "1".
  const tunerSpecOff = (spec) => ["none", "0", "1"].includes(String(spec))

  // samplingChanged(text, model) -> does a sampling field holding text differ from the model's
  // value (undefined = the model has none)? Only such a field is stored; empty = the model's.
  function samplingChanged(text, model) {
    const t = String(text ?? "").trim()
    return t !== "" && (model == null || typedNumber(t) !== model)
  }

  // samplingSummary([{ key, text, model }]) -> the changed values for the section's header.
  const samplingSummary = (fields) => fields.filter((f) => samplingChanged(f.text, f.model)).map((f) => `${f.key} ${String(f.text).trim()}`).join(", ")

  // rangeText(entry) -> the values a catalog number takes, for a placeholder: "0..1", "> 0".
  function rangeText(e) {
    const words = [...(e.words || []), ...(e.auto ? ["auto"] : [])]
    const min = e.min == null ? "" : `${e.exclMin ? ">" : ">="} ${e.min}`
    const num = e.min != null && e.max != null ? (e.exclMin ? `${min}, <= ${e.max}` : `${e.min}..${e.max}`) : min
    return [num, ...words].filter(Boolean).join(" or ")
  }

  // The option holding the context size.
  const contextKey = (engine) => (engine === "llamacpp" ? "ctx-size" : "max-context")

  // sidecarChoices(sidecars, key, current) -> [{ value, label }] for the mmproj / model-draft
  // picker: "" (none), the model folder's files of that kind (catalog.sidecars), and a current
  // value that is not among them, marked (SPEC §3.8).
  function sidecarChoices(sidecars, key, current) {
    const files = ((sidecars || {})[key === "mmproj" ? "vision" : "drafters"] || []).slice()
    const out = [{ value: "", label: "none" }, ...files.map((f) => ({ value: f, label: f.replace(/^.*[\\/]/, "") }))]
    if (current != null && current !== "" && !files.includes(String(current))) out.push({ value: String(current), label: `${current} (not in the model's folder)` })
    return out
  }

  // spec-type a drafter file gets: the API's (catalog.sidecars.specTypes, by name or by its dflash
  // architecture), else by its name (the default profile's rule, §3.8); "" = unknown.
  function drafterSpecType(file, sidecars) {
    const known = sidecars && sidecars.specTypes && sidecars.specTypes[file]
    if (known) return known
    const n = String(file || "").replace(/^.*[\\/]/, "").toLowerCase()
    for (const [p, t] of [["dflash2", "draft-dflash2"], ["dflash", "draft-dflash"], ["dspark", "draft-dspark"], ["eagle3", "draft-eagle3"], ["mtp", "draft-mtp"]])
      if (n.startsWith(p)) return t
    return ""
  }

  // fieldKeys(entries, engine) -> the options the editor shows as fields for a model with these
  // catalog entries: the engine's basic ones and every entry with a section.
  const fieldKeys = (entries, engine = "ninfer") => [...commonKeys(engine), ...(entries || []).filter((e) => e.section).map((e) => e.key)]

  // Family labels: ninfer's families (§3.1); Basalt's family is the pack's architecture id,
  // shown with a name where the runner knows it (§3.4).
  const FAMILY_LABELS = { inkling2: "Inkling 2", qwen35core: "Qwen3.5-core", flashnext: "Qwen4 / Flash-Next", museglimmer: "Muse Glimmer" }
  const BASALT_FAMILY_NAMES = { qwen4exp: "Qwen4", inkling2: "Inkling 2", gemma4: "Gemma 4" }
  // llama.cpp: the GGUF's general.architecture (§3.8)
  const LLAMA_FAMILY_NAMES = { "muse-glimmer": "Muse Glimmer" }
  function familyLabel(engine, family) {
    if (!family) return ""
    if (engine === "basalt") return BASALT_FAMILY_NAMES[family] ? `${BASALT_FAMILY_NAMES[family]} (${family})` : family
    if (engine === "llamacpp") return LLAMA_FAMILY_NAMES[family] ? `${LLAMA_FAMILY_NAMES[family]} (${family})` : family
    return FAMILY_LABELS[family] || ""
  }

  // Engine badge text.
  const engineLabel = (engine) => (engine === "basalt" ? "basalt" : engine === "llamacpp" ? "llama.cpp" : "ninfer")

  // Options of a new (empty) profile for a model of this engine: Basalt has no "spec none"
  // (spec is a token count there) and starts with the default profile's context.
  function newProfileOptions(engine) {
    if (engine === "basalt") return { "max-context": 32768 }
    if (engine === "llamacpp") return { "ctx-size": 32768 }
    return { "max-context": 16384, spec: "none" }
  }

  // splitOptions(options, fieldKeys) -> { fields: {key: value}, free: [{k, v}] }: the profile
  // editor shows fieldKeys as fields and every other option as a Custom options row (sorted), so
  // options of older profiles whose field was removed are kept (SPEC §5.1, Stage 18).
  function splitOptions(options, fieldKeys) {
    const fields = {}
    const free = []
    for (const k of Object.keys(options || {}).sort()) {
      if (fieldKeys.includes(k)) fields[k] = options[k]
      else free.push({ k, v: String(options[k]) })
    }
    return { fields, free }
  }

  // Value of an option typed in a text field: "true"/"false" -> bool, numeric -> number, else the
  // string (trimmed).
  function typedOption(raw) {
    const t = String(raw).trim()
    if (t === "true") return true
    if (t === "false") return false
    if (/^-?\d+(\.\d+)?$/.test(t)) return Number(t)
    return t
  }

  // typedNumber(raw) -> typedOption for a number field: also takes .5, 5. and 1e-3 (a Custom
  // options row keeps those as text: its type is not known).
  function typedNumber(raw) {
    const t = String(raw).trim()
    if (/^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(t) && Number.isFinite(Number(t))) return Number(t)
    return typedOption(t)
  }

  // keepStored(stored, raw, conv) -> the value of a field or row holding the text raw: the stored
  // value while the text still shows it (a string "8" stays a string, true stays a boolean in a
  // list field), else conv(text) (SPEC §3.6: an option comes back unchanged).
  const keepStored = (stored, raw, conv = typedOption) => {
    const t = String(raw).trim()
    return stored != null && String(stored).trim() === t ? stored : conv(t)
  }

  // mergeRows(options, rows, stored) -> { options, error, left }: the Custom options rows on top of the
  // fields' options. A row without a name is skipped; a name that a field or another row already
  // has is an error (one of the two would be lost). Other spellings of one name (`KV_DTYPE`) are
  // found by the server. left: the rows with content that are not in options, to show again when the
  // form is redrawn from the options.
  function mergeRows(options, rows, stored) {
    const out = { ...options }
    const left = []
    let error = ""
    for (const { k, v } of rows) {
      const name = k.trim().replace(/^--/, "")
      if (!name) {
        if (v.trim()) left.push({ k, v })
        continue
      }
      if (Object.hasOwn(out, name)) {
        error = error || `option "${name}" is set twice`
        left.push({ k, v })
      } else out[name] = keepStored((stored || {})[name], v)
    }
    return { options: out, error, left }
  }

  // fieldLocked(met, value, focused) -> is a field whose catalog requirement is not met disabled?
  // Only when empty, and never while the user is in it: clearing a stored value to type another
  // must not lock the field (SPEC §3.6).
  const fieldLocked = (met, value, focused) => !met && value === "" && !focused

  // firstOf(messages) -> the first one and how many more there are (the line beside Save / Start).
  const firstOf = (l) => (l && l.length ? l[0] + (l.length > 1 ? ` (+${l.length - 1} more)` : "") : "")

  // liveDecode() -> tracker of streamed requests for the Decode speed tile (Stage 24.5). Feed
  // decode-live event data with add(d, now); value(now) -> null or { tokS, n }: the sum of the
  // active requests' tok/s and their count. An entry is dropped on done and when it had no
  // update for LIVE_STALE_MS (lost final event); entries without a positive tok/s are kept but
  // not counted. now is the page's clock in ms (not the event's time: the server's may differ).
  // Stage 24.8: a final event (done) with tok/s > 0 is held: held(now, requestCount) returns its
  // tok/s until the request count grows past the one given to add (the server's "done" line
  // arrived), LIVE_STALE_MS pass or a new live value comes, so the tile does not flash the
  // previous request's figure in between.
  const LIVE_STALE_MS = 3000
  function liveDecode() {
    const active = new Map() // id -> { tokS, at }
    let hold = null // { tokS, at, count } of the last final event
    const prune = (now) => {
      for (const [id, r] of active) if (now - r.at > LIVE_STALE_MS) active.delete(id)
    }
    return {
      add(d, now, requestCount) {
        if (!d || d.id == null) return
        const v = Number(d.tokS)
        const tokS = Number.isFinite(v) && v > 0 ? v : 0
        if (d.done) {
          active.delete(d.id)
          if (tokS > 0) hold = { tokS, at: now, count: Number(requestCount) || 0 }
          return
        }
        if (tokS > 0) hold = null
        active.set(d.id, { tokS, at: now })
      },
      held(now, requestCount) {
        if (hold && (Number(requestCount) || 0) <= hold.count && now - hold.at <= LIVE_STALE_MS) return hold.tokS
        hold = null
        return null
      },
      value(now) {
        prune(now)
        let tokS = 0
        let n = 0
        for (const r of active.values()) {
          if (r.tokS > 0) {
            tokS += r.tokS
            n++
          }
        }
        return n ? { tokS, n } : null
      },
      reset() {
        active.clear()
        hold = null
      },
    }
  }

  // decodeTile(live, lastTok) -> { value, unit } of the Decode speed tile (Stage 24.6): the live
  // value of liveDecode().value() while it is not null, else the last request's tok/s.
  function decodeTile(live, lastTok) {
    const r = (v) => String(Math.round(v * 10) / 10)
    if (live && live.tokS > 0) return { value: r(live.tokS), unit: live.n > 1 ? `tok/s · live ×${live.n}` : "tok/s · live" }
    return lastTok > 0 ? { value: r(lastTok), unit: "tok/s" } : { value: "–", unit: "" }
  }

  // memTile(usedMiB, totalMiB, serverMiB) -> { value, unit, sub, bad } of the Memory tile
  // (Stage 25.5): used / total GiB with one decimal; sub = lines below: free, then the server's
  // share (only with a value), bad when free < MEM_LOW_FRAC of total. No total -> "–".
  const MEM_LOW_FRAC = 0.05
  function memTile(usedMiB, totalMiB, serverMiB) {
    if (!(totalMiB > 0) || usedMiB == null) return { value: "–", unit: "", sub: "", bad: false }
    const g = (mib) => (mib / 1024).toFixed(1)
    const free = Math.max(0, totalMiB - usedMiB)
    const sub = [`${g(free)} GiB free`, ...(serverMiB != null ? [`${g(serverMiB)} GiB server`] : [])]
    return { value: g(usedMiB), unit: `/ ${g(totalMiB)} GiB`, sub, bad: free < MEM_LOW_FRAC * totalMiB }
  }

  // fmtEnergy(wh): "12.4 Wh" below 1000 Wh, then "1.23 kWh" (Stage 38.5).
  function fmtEnergy(wh) {
    const v = Math.max(0, Number(wh) || 0)
    return v < 999.95 ? `${v.toFixed(1)} Wh` : `${(v / 1000).toFixed(2)} kWh`
  }

  // energyLine(counters) -> "31.0 Wh total", or "" when the counters have no energy (the GPU
  // reports no power: no trace of it, Stage 38).
  function energyLine(c) {
    if (!c || c.energyWh == null) return ""
    return `${fmtEnergy(c.energyWh)} total`
  }

  // powerTile(vramSamples, { busy, gpu }) -> null when the GPU reports no power (no tile, Stage
  // 38.5), else { value, unit, sub, samples, max }: the last sample's W, limit and mean of the
  // run below, samples with power for the chart (scale 0..limit). While a server runs the run's
  // samples decide (the GPU list until the first one); stopped, the GPU list (/api/gpu).
  function powerTile(vs, { busy = false, gpu = null } = {}) {
    const has = (x) => x && x.powerW != null
    const last = busy ? (vs || []).at(-1) : null
    if (last ? !has(last) : !has(gpu)) return null
    if (!last) return { value: "–", unit: "", sub: busy ? "" : "sampled while a server runs", samples: [], max: 0 }
    const ps = vs.filter(has)
    const mean = ps.reduce((a, x) => a + x.powerW, 0) / ps.length
    const limit = last.powerLimitW
    const sub = [limit != null && `limit ${Math.round(limit)} W`, `mean ${Math.round(mean)} W`].filter(Boolean)
    return { value: String(Math.round(last.powerW)), unit: "W", sub, samples: ps, max: limit || Math.max(...ps.map((x) => x.powerW)) * 1.1 }
  }

  // runGpu(gpus, profile, run) -> the GPU (from /api/gpu) the `device` option selects, as
  // gpu.Device in Go: an integer (number or text), else 0; null when nvidia-smi lists no such
  // index. The options are the run's, as started (Stage 39.8), else the profile's; with neither
  // (no run yet), device 0.
  function runGpu(gpus, profile, run) {
    const opts = (run && run.options) || (profile && profile.options)
    const d = opts ? opts.device : undefined
    const n = typeof d === "number" ? d : typeof d === "string" && /^[+-]?\d+$/.test(d) ? Number(d) : 0
    const idx = Number.isInteger(n) ? n : 0
    return (gpus || []).find((g) => g.index === idx) || null
  }

  // hostTiles(metrics, { busy, host, freeMiB, gpu }) -> { vram, mem, power }, the Host group's tiles (Stage
  // 27.3): { value, unit, sub, samples, max } each, mem also bad; power null without power
  // (powerTile). The samples belong to a run, so
  // they count only while a server runs (busy); otherwise VRAM is "–" and Memory is
  // status.host. freeMiB = the run's free VRAM after start, shown until the first sample.
  function hostTiles(metrics, { busy = false, host = null, freeMiB = null, gpu = null } = {}) {
    const samples = (k) => (busy && metrics && metrics[k]) || []
    const vs = samples("vram")
    const v = vs.at(-1)
    const g = (mib) => (mib / 1024).toFixed(1)
    const vram = v
      ? { value: g(v.usedMiB), unit: `/ ${g(v.totalMiB)} GiB`, sub: `${fmtCount(v.totalMiB - v.usedMiB)} MiB free`, max: v.totalMiB }
      : { value: "–", unit: "", sub: !busy ? "sampled while a server runs" : freeMiB == null ? "" : `${fmtCount(freeMiB)} MiB free after start`, max: 0 }
    const ms = samples("mem")
    const m = ms.at(-1)
    const mem = m ? memTile(m.usedMiB, m.totalMiB, m.serverMiB) : host ? memTile(host.totalMiB - host.availMiB, host.totalMiB) : memTile()
    return {
      vram: { ...vram, samples: vs },
      mem: { ...mem, max: m ? m.totalMiB : 0, samples: ms },
      power: powerTile(vs, { busy, gpu }),
    }
  }

  // prefillStats(requests) -> null or { last, mean, promptTokens, firstMs } for the
  // Prefill tile (Stage 26.2). Only samples with at least MIN_PREFILL_TOKENS uncached prompt
  // tokens and a rate > 0 count: on short or mostly cached prompts overhead dominates.
  // promptTokens (cached included) and firstMs belong to the last one. firstMs is the prefill time, else the TTFT, else null: Basalt logs both and its
  // ttft can be shorter than the prefill; ninfer logs only the TTFT.
  const MIN_PREFILL_TOKENS = 512
  const uncached = (r) => (r.promptTokens || 0) - (r.cachedTokens || 0)
  const prefillCounts = (r) => r.prefillTokS > 0 && uncached(r) >= MIN_PREFILL_TOKENS
  function prefillStats(requests) {
    const ok = (requests || []).filter(prefillCounts)
    if (!ok.length) return null
    const r = ok[ok.length - 1]
    return {
      last: r.prefillTokS,
      mean: ok.reduce((a, x) => a + x.prefillTokS, 0) / ok.length,
      promptTokens: r.promptTokens,
      firstMs: r.prefillMs || r.ttftMs || null,
    }
  }

  // prefillTile(requests) -> { value, unit, sub } of the Prefill tile (Stage 26.3): sub is two lines
  // below the last rate, "mean N tok/s" and "32K / 1.2 s" (prompt size / firstMs), "32K prompt" without
  // a time; a string when nothing qualifies.
  function prefillTile(requests) {
    const p = prefillStats(requests)
    if (!p) return { value: "–", unit: "", sub: `needs a prompt ≥ ${MIN_PREFILL_TOKENS} new tokens` }
    const n = p.promptTokens
    const size = n < 1000 ? String(n) : `${trim(n / 1000, n < 1e4 ? 1 : 0)}K`
    const last = p.firstMs ? `${size} / ${(p.firstMs / 1000).toFixed(1)} s` : `${size} prompt`
    return { value: fmtCount(p.last), unit: "tok/s", sub: [`mean ${fmtCount(p.mean)} tok/s`, last] }
  }

  // ---- tile charts (Stage 29, 30): lines over a fixed time window ----

  const CHART_MS = 300000
  const TREND_MS = 20000 // sigma of the averaging over requests
  const RATE_MS = 45000 // sigma for requests per minute; wider, one request would be a spike
  const GRID_MS = 5000

  // One request as [amount, weight], null = no data; an average is Σ amount / Σ weight. Rates are
  // tokens over seconds, so a short reply counts little.
  const rateParts = (rate, tokens) => [tokens || 1, (tokens || 1) / rate]
  const REQUEST_PARTS = {
    decode: (s) => (s.decodeTokS > 0 ? rateParts(s.decodeTokS, s.outputTokens) : null),
    prefill: (s) => (prefillCounts(s) ? rateParts(s.prefillTokS, uncached(s)) : null),
    // ninfer logs token counts, Basalt only a percentage
    accept: (s) => (s.specDrafted > 0 ? [100 * (s.specAccepted || 0), s.specDrafted] : null),
    acceptBasalt: (s) => (s.acceptPct != null ? [s.acceptPct, 1] : null),
    expertHit: (s) => (s.expertHitPct != null ? [s.expertHitPct, 1] : null),
  }

  const gauss = (d, sigma) => Math.exp(-(d * d) / (2 * sigma * sigma))

  // timeLine(samples, { windowMs, value }) -> [{ x, v }], x 0..100 by sample time with the newest
  // at 100; older samples than the window are dropped. null below two points (no chart).
  function timeLine(samples, { windowMs = CHART_MS, value }) {
    if (!samples || samples.length < 2) return null
    const end = Date.parse(samples.at(-1).at)
    const pts = samples.map((s) => ({ x: 100 - ((end - Date.parse(s.at)) / windowMs) * 100, v: value(s) })).filter((p) => p.x >= 0 && p.x <= 100)
    return pts.length < 2 ? null : pts
  }

  // gridLine(first, end, windowMs, f) -> points as timeLine, f(t) from first (or the window's left
  // edge) to end on a fixed clock grid, so the line only shifts as time passes.
  function gridLine(first, end, windowMs, f) {
    const start = end - windowMs
    const from = Math.max(first, start)
    if (from >= end) return null
    const times = [from]
    for (let t = (Math.floor(from / GRID_MS) + 1) * GRID_MS; t < end; t += GRID_MS) times.push(t)
    times.push(end)
    return times.map((t) => ({ x: ((t - start) / windowMs) * 100, v: f(t) }))
  }

  // trendLine(samples, { end, windowMs, parts }) -> points as timeLine: the average of the requests
  // around each time (REQUEST_PARTS). From the first request to end; after the last request its
  // average is held, so the line always reaches the right edge.
  function trendLine(samples, { end, windowMs = CHART_MS, parts }) {
    let req = (samples || []).map((s) => ({ t: Date.parse(s.at), p: parts(s) })).filter((r) => r.p && r.t <= end)
    if (!req.length) return null
    const first = req[0].t
    // only requests that can change the visible part: those near the last one before it, and later
    const before = req.findLast((r) => r.t <= end - windowMs)
    if (before) req = req.filter((r) => r.t >= before.t - 4 * TREND_MS)
    const avg = req.map(({ t }) => {
      let n = 0
      let d = 0
      for (const r of req) {
        const w = gauss(r.t - t, TREND_MS)
        n += w * r.p[0]
        d += w * r.p[1]
      }
      return { t, v: n / d }
    })
    // straight between the requests, held outside
    const at = (t) => {
      const i = avg.findIndex((a) => a.t >= t)
      if (i < 0) return avg.at(-1).v
      if (i === 0) return avg[0].v
      const [a, b] = [avg[i - 1], avg[i]]
      return a.v + ((b.v - a.v) * (t - a.t)) / (b.t - a.t)
    }
    // a narrow second average rounds the corners
    const near = [-4, -3, -2, -1, 0, 1, 2, 3, 4].map((k) => [k * GRID_MS, gauss(k, 2)])
    const sum = near.reduce((a, [, w]) => a + w, 0)
    return gridLine(first, end, windowMs, (t) => near.reduce((a, [dt, w]) => a + w * at(t + dt), 0) / sum)
  }

  // rateLine(samples, { end, windowMs }) -> points as timeLine: smoothed requests per minute from
  // the first request to end. Near end only the past half of the average exists, so it is scaled up
  // by the missing share (logistic approximation of the normal distribution).
  function rateLine(samples, { end, windowMs = CHART_MS }) {
    const times = (samples || []).map((s) => Date.parse(s.at)).filter((t) => t <= end)
    if (!times.length) return null
    const recent = times.filter((t) => t >= end - windowMs - 4 * RATE_MS)
    const perMin = 60000 / (RATE_MS * Math.sqrt(2 * Math.PI))
    return gridLine(times[0], end, windowMs, (t) => {
      const known = 1 / (1 + Math.exp((-1.702 * (end - t)) / RATE_MS))
      return (perMin * recent.reduce((a, x) => a + gauss(x - t, RATE_MS), 0)) / known
    })
  }

  // upTime(ms) -> "12s", "38m", "1h 12m" for the Engine group's head.
  function upTime(ms) {
    const t = Math.max(0, Math.floor(ms / 1000))
    const h = Math.floor(t / 3600)
    const m = Math.floor((t % 3600) / 60)
    return h ? `${h}h ${m}m` : m ? `${m}m` : `${t}s`
  }

  // specLabel(engine, options) -> drafter badge text; "" when drafting is off or the profile
  // leaves it to the engine.
  const SPEC_LABELS = { mtp: "MTP", dflash: "DFlash", dflash2: "DFlash 2", dspark: "DSpark", dspine: "DSpine" }
  const LLAMA_SPEC_LABELS = { "draft-mtp": "MTP", "draft-dflash": "DFlash", "draft-dflash2": "DFlash 2", "draft-dspark": "DSpark", "draft-eagle3": "EAGLE-3", "draft-simple": "draft model" }
  // llama.cpp drafts only with a spec-type (§3.8): no spec-type is off
  function specOff(engine, options) {
    if (engine === "llamacpp") return !options["spec-type"] || String(options["spec-type"]) === "none"
    return options.spec === (engine === "basalt" ? 0 : "none")
  }
  function specLabel(engine, options) {
    if (engine === "llamacpp") {
      const t = String(options["spec-type"] || "none")
      if (t === "none") return ""
      return t.split(",").map((x) => LLAMA_SPEC_LABELS[x.trim()] || (x.trim().startsWith("ngram") ? "n-gram" : x.trim())).join(" + ")
    }
    if (specOff(engine, options)) return ""
    const v = engine === "basalt" ? options.drafter : options.spec
    if (v) return SPEC_LABELS[v] || String(v)
    return options.spec != null ? `spec ${options.spec}` : "" // Basalt: drafted tokens only
  }

  // proxyOff(status): the proxy is switched off in Settings (not: it failed to listen).
  const proxyOff = (status) => !!(status && status.settings && status.settings.autostartProxy === false && !(status.proxy && status.proxy.listening))

  // startWithWindowsHint(GET /api/settings) -> the hint under "Start with Windows": set only when
  // the Run value starts another exe (SPEC §5 Startup)
  function startWithWindowsHint(r) {
    if (!r || !r.startWithWindows || !r.startWithWindowsOther) return ""
    if (!r.startWithWindowsCommand) return "The Run entry is not a command line. Save to start this copy instead."
    return `Now starts another copy: ${r.startWithWindowsCommand}. Save to start this one instead.`
  }

  // startupField() keeps whether the "Start with Windows" checkbox shows the real Run value:
  // begin() starts a load and returns its number, loaded(n) accepts only the latest load and not
  // after a click, touched() records a click (the user's choice is then known), patch(checked)
  // gives the Save field only when the state is known
  function startupField() {
    let seq = 0
    let known = false
    return {
      begin() { known = false; return ++seq },
      loaded(n) { if (n !== seq) return false; known = true; return true },
      touched() { seq++; known = true },
      patch(checked) { return known ? { startWithWindows: !!checked } : {} },
    }
  }

  // invalidSettings(values) -> [{ key, message }] for the number fields of Settings > Advanced
  // (the texts of the inputs), with the limits of config.Settings.Validate.
  function invalidSettings(v) {
    const out = []
    const int = (key) => (/^\d+$/.test(String(v[key]).trim()) ? Number(v[key]) : NaN)
    const seen = new Map()
    for (const [key, label] of [["proxyPort", "Proxy port"], ["serverPort", "Server port"], ["uiPort", "UI port"]]) {
      const p = int(key)
      if (!(p >= 1 && p <= 65535)) out.push({ key, message: `${label} must be 1 to 65535` })
      else if (seen.has(p)) out.push({ key, message: `${label} must differ from ${seen.get(p)}` })
      else seen.set(p, label)
    }
    if (!(int("startupTimeoutSec") >= 1)) out.push({ key: "startupTimeoutSec", message: "Startup timeout must be 1 or more" })
    if (!(int("failuresKeep") >= 0)) out.push({ key: "failuresKeep", message: "Failed calls to keep must be 0 or more" })
    return out
  }

  // monitorGroups(status, { profiles, gpus, now, power }) -> the Monitor's tile groups in page order
  // (Stage 27.1, §5.2): [{ id, title, head, tiles }], tiles = element ids; power adds the Host's
  // Power tile (Stage 38.5). status is /api/status;
  // profiles (/api/profiles) give the run's name (and model and options when the run has none:
  // the run's own, as started, come first; Stage 39.5, 39.7), gpus (/api/gpu) the GPU name.
  // Text fields without data are "". Heads:
  //   engine:  { state, bad, engine, profile, model, moe, spec, status, details, lastRun }; engine
  //            .. spec only while a server runs, model = the run's model file (the profile's
  //            when the run has none), moe = "MoE" / "dense" from the run's model file
  //            ("" when unknown, Stage 39), details = "not running" or the failure text,
  //            lastRun = profile name when stopped
  // Expert cache hit (Stage 39.3): only on an engine that reports it (Basalt): a MoE model always,
  // a dense one never, an unknown one from the run's first value on.
  //   host:    { details }
  //   clients: { url, listening, off, run }
  // Header text: the engine and its version, only while a server runs (starting, ready, stopping).
  // engine is the run's engine ("ninfer" or "basalt").
  function engineVersion(st, engine) {
    const s = st && st.server
    if (!s || !s.run || !["starting", "ready", "stopping"].includes(s.state)) return ""
    if (engine === "basalt") {
      const v = st.setup.basalt && st.setup.basalt.version
      return v ? `Basalt ${v}` : "Basalt"
    }
    if (engine === "llamacpp") {
      const v = st.setup.llama && st.setup.llama.version
      return v ? `llama.cpp ${v}` : "llama.cpp"
    }
    const v = st.setup.ninferServe && st.setup.ninferServe.version
    return v ? `ninfer-serve ${v}` : "ninfer-serve"
  }

  // moeLabel(moe) -> the MoE / dense badge text (Stage 39): "MoE" for true, "dense" for false,
  // "" when unknown (absent).
  function moeLabel(moe) {
    return moe === true ? "MoE" : moe === false ? "dense" : ""
  }

  function monitorGroups(status, { profiles = [], gpus = [], now = Date.now(), power = false } = {}) {
    const st = status || {}
    const s = st.server || {}
    const r = s.run || {}
    const proxy = st.proxy || {}
    const prof = (profiles || []).find((x) => x.id === r.profileId) || {}
    const options = r.options || prof.options || {} // as started (Stage 39.7), else the profile's
    const engine = r.engine || prof.engine || engineOf(prof.model)
    const name = prof.name || r.profileId || ""
    const busy = ["starting", "ready", "stopping"].includes(s.state)

    const head = { state: s.state || "", bad: s.state === "failed", engine: "", profile: "", model: "", moe: "", spec: "", status: "", details: "", lastRun: "" }
    if (busy) {
      const since = r.readyAt || r.startedAt
      const up = since ? upTime(now - Date.parse(since)) : ""
      const label = s.state.charAt(0).toUpperCase() + s.state.slice(1)
      const parts = s.state === "ready" ? [label, up && `up ${up}`] : s.state === "starting" ? [label, r.step, up] : [label]
      Object.assign(head, { engine, profile: name, model: r.model || prof.model || "", moe: moeLabel(r.moe), spec: specLabel(engine, options), status: parts.filter(Boolean).join(" · ") })
    } else if (s.state === "failed") {
      const e = s.lastError
      Object.assign(head, { status: "Failed", details: e ? [e.kind, e.message].filter(Boolean).join(": ") : "" })
    } else if (s.state === "stopped") {
      Object.assign(head, { details: "not running", lastRun: name })
    }

    const basalt = engine === "basalt"
    const hit = basalt && (r.moe === true || (r.moe == null && r.lastExpertHitPct != null))
    const gpu = gpus && gpus[0] ? String(gpus[0].name || "").replace(/^NVIDIA (GeForce )?/i, "") : ""
    const ram = st.host && st.host.totalMiB > 0 ? `${(st.host.totalMiB / 1024).toFixed(1)} GiB RAM` : ""
    return [
      {
        id: "engine",
        title: "Engine",
        head,
        tiles: ["t-tok", "t-prefill", !specOff(engine, options) && "t-acc", hit && "t-hit", "t-ctx", basalt && "t-warn"].filter(Boolean),
      },
      { id: "host", title: "Host", head: { details: [gpu, ram].filter(Boolean).join(" · ") }, tiles: ["t-vram", "t-mem", power && "t-power"].filter(Boolean) },
      {
        id: "clients",
        title: "Clients",
        head: { url: proxy.url || "", listening: !!proxy.listening, off: proxyOff(st), run: busy ? "this run" : s.run ? "last run" : "" },
        tiles: ["t-req", "t-tokens", "t-tools", "t-fails", "t-upstream"],
      },
    ]
  }

  // pythonMethod(method) -> how a runner environment for Basalt is made (§3.5): its requirements
  // file and installer; "" and unknown methods are the requirements.txt one (older markers).
  function pythonMethod(method) {
    switch (method) {
      case "uv":
        return "uv.lock · uv"
      case "pip-pyproject":
        return "pyproject.toml · pip"
    }
    return "requirements.txt · pip"
  }

  // pythonRequirementsTitle(check) -> the tooltip of the Basalt check line: the full path of the
  // file a runner environment is made from, "" for other Python sources.
  function pythonRequirementsTitle(c) {
    return c && c.pythonSource === "runner" && c.pythonRequirements ? `Python environment made from ${c.pythonRequirements}` : ""
  }

  // rescanMessage(rescan result) -> the Rescan banner text, or null when new models were found:
  // those are reported by the new-models banner, built from the profile list (§3.1).
  function rescanMessage(r) {
    if (r.created && r.created.length) return null
    return `${(r.models || []).length} model file(s), nothing new.`
  }

  return { strictRetryText, MAX_TEXT_BYTES, contextKey, sidecarChoices, drafterSpecType, specLabel, engineOf, commonKeys, sectionEntries, fieldGroups, kindNote, samplingChanged, samplingSummary, rangeText, familyLabel, engineLabel, newProfileOptions, fieldKeys, defaultVisionResidency, visionResidencyFix, defaultSpec, defaultDraftTokens, tunerForm, tunerProbeText, tunerSpecOff, splitOptions, typedOption, typedNumber, keepStored, mergeRows, fieldLocked, firstOf, MAX_IMAGE_BYTES, MAX_IMAGE_SIDE, fenceFor, langFor, attachText, formatText, imageType, checkImage, scaleSize, encodeType, buildContent, imageIds, visionResidency, visionMismatch, kib, parseMarkdown, parseInline, sortProfiles, fmtCount, compactTokens, fmtCost, approxCost, parsePrice, pricingFrom, usageCost, LIVE_STALE_MS, liveDecode, decodeTile, MEM_LOW_FRAC, memTile, runGpu, fmtEnergy, energyLine, powerTile, hostTiles, MIN_PREFILL_TOKENS, prefillStats, prefillTile, REQUEST_PARTS, timeLine, trendLine, rateLine, proxyOff, invalidSettings, startWithWindowsHint, startupField, engineVersion, moeLabel, monitorGroups, rescanMessage, pythonMethod, pythonRequirementsTitle }
})()

if (typeof module !== "undefined") module.exports = ChatLib
