"use strict"
// node --test internal/ui/web/chatlib.test.js (run by TestChatLibNode in ui_test.go)
const test = require("node:test")
const assert = require("node:assert/strict")
const L = require("./chatlib.js")

const enc = (s) => new TextEncoder().encode(s)

test("fenceFor is longer than any backtick run", () => {
  assert.equal(L.fenceFor("plain"), "```")
  assert.equal(L.fenceFor("a ``` b"), "````")
  assert.equal(L.fenceFor("x `````` y ` z"), "```````")
})

test("langFor takes the extension", () => {
  assert.equal(L.langFor("main.go"), "go")
  assert.equal(L.langFor("App.TSX"), "tsx")
  assert.equal(L.langFor("Makefile"), "")
  assert.equal(L.langFor("weird.ext-with-dash"), "")
})

test("attachText accepts UTF-8 text and drops the BOM", () => {
  const r = L.attachText("a.txt", enc("﻿zażółć\n"))
  assert.equal(r.error, undefined)
  assert.deepEqual(r.attachment, { kind: "text", name: "a.txt", size: 14, text: "zażółć\n" })
})

test("attachText rejects binary, invalid UTF-8 and large files", () => {
  assert.match(L.attachText("b.bin", new Uint8Array([65, 0, 66])).error, /b\.bin: not a text file/)
  assert.match(L.attachText("c.txt", new Uint8Array([0xff, 0xfe, 0x41])).error, /not a text file/)
  assert.match(L.attachText("p.png", new Uint8Array([0x89, 0x50, 0, 0]), "image/png").error, /p\.png: not a text file/)
  const big = new Uint8Array(L.MAX_TEXT_BYTES + 1).fill(65)
  assert.match(L.attachText("big.log", big).error, /big\.log: too large \(512 KiB; text files up to 512 KiB\)/)
  assert.ok(L.attachText("max.log", new Uint8Array(L.MAX_TEXT_BYTES).fill(65)).attachment)
})

test("formatText fences the file with its name", () => {
  assert.equal(L.formatText({ name: "x.go", text: "package x" }), "File: x.go\n```go\npackage x\n```")
  assert.equal(L.formatText({ name: "r.md", text: "a\n```\nb\n" }), "File: r.md\n````md\na\n```\nb\n````")
})

test("buildContent is a string without images", () => {
  assert.equal(L.buildContent("hi"), "hi")
  assert.equal(L.buildContent("look", [{ kind: "text", name: "a", text: "x" }]), "look\n\nFile: a\n```\nx\n```")
  assert.equal(L.buildContent("  ", [{ kind: "text", name: "a", text: "x" }]), "File: a\n```\nx\n```")
  assert.equal(L.buildContent("", []), "")
})

test("buildContent uses content parts with images", () => {
  const img = { kind: "image", name: "p.png", dataUrl: "data:image/png;base64,AAAA" }
  assert.deepEqual(L.buildContent("what is this", [img]), [
    { type: "text", text: "what is this" },
    { type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } },
  ])
  assert.deepEqual(L.buildContent("", [img]), [{ type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } }])
})

test("buildContent sends images without a URL as a note", () => {
  const ims = [
    { kind: "image", name: "a.png", id: "i1" },
    { kind: "image", name: "b.jpg", id: "i2" },
  ]
  const urls = { i1: "data:image/png;base64,AA" }
  assert.deepEqual(L.buildContent("see", ims, (a) => urls[a.id]), [
    { type: "text", text: "see\n\n[image b.jpg not available]" },
    { type: "image_url", image_url: { url: "data:image/png;base64,AA" } },
  ])
  assert.equal(L.buildContent("see", ims, () => null), "see\n\n[image a.png not available]\n\n[image b.jpg not available]")
  const t = { kind: "text", name: "n.txt", text: "x" }
  assert.deepEqual(L.buildContent("", [ims[0], t], (a) => urls[a.id]), [
    { type: "text", text: "File: n.txt\n```txt\nx\n```" },
    { type: "image_url", image_url: { url: "data:image/png;base64,AA" } },
  ])
})

test("imageType and checkImage", () => {
  assert.equal(L.imageType("a.png", "image/png"), "image/png")
  assert.equal(L.imageType("a", "image/JPEG"), "image/jpeg")
  assert.equal(L.imageType("photo.JPG", ""), "image/jpeg")
  assert.equal(L.imageType("anim.gif"), "image/gif")
  assert.equal(L.imageType("x.webp", ""), "image/webp")
  assert.equal(L.imageType("x.bmp", "image/bmp"), "image/other")
  assert.equal(L.imageType("notes.txt", "text/plain"), "")
  assert.equal(L.imageType("x.png", "text/plain"), "") // the browser's type wins
  assert.equal(L.checkImage("a.png", 1000, "image/png"), "")
  assert.equal(L.checkImage("a.png", L.MAX_IMAGE_BYTES, "image/png"), "")
  assert.equal(L.checkImage("big.png", L.MAX_IMAGE_BYTES + 1, "image/png"), "big.png: too large (20 MiB; images up to 20 MiB)")
  assert.equal(L.checkImage("x.bmp", 10, "image/bmp"), "x.bmp: unsupported image type (PNG, JPEG, WebP, GIF)")
})

test("scaleSize keeps the aspect with the long side at most 2048", () => {
  assert.deepEqual(L.scaleSize(1600, 1200), { width: 1600, height: 1200, scaled: false })
  assert.deepEqual(L.scaleSize(2048, 100), { width: 2048, height: 100, scaled: false })
  assert.deepEqual(L.scaleSize(4096, 3072), { width: 2048, height: 1536, scaled: true })
  assert.deepEqual(L.scaleSize(3000, 4000), { width: 1536, height: 2048, scaled: true })
  assert.deepEqual(L.scaleSize(4001, 3), { width: 2048, height: 2, scaled: true })
  assert.deepEqual(L.scaleSize(100000, 1), { width: 2048, height: 1, scaled: true })
  assert.deepEqual(L.scaleSize(800, 600, 400), { width: 400, height: 300, scaled: true })
})

test("encodeType keeps PNG / JPEG and converts WebP / GIF", () => {
  assert.equal(L.encodeType("image/png", false), "")
  assert.equal(L.encodeType("image/jpeg", false), "")
  assert.equal(L.encodeType("image/png", true), "image/png")
  assert.equal(L.encodeType("image/jpeg", true), "image/jpeg")
  assert.equal(L.encodeType("image/webp", false), "image/png")
  assert.equal(L.encodeType("image/gif", true), "image/png")
})

test("imageIds lists the images still in use", () => {
  const convs = [
    { msgs: [{ role: "user", content: "a", attachments: [{ kind: "image", id: "i1" }, { kind: "text", name: "t" }] }, { role: "assistant", content: "b" }] },
    { msgs: [{ role: "user", content: "c", attachments: [{ kind: "image", id: "i2" }, { kind: "image" }] }] },
    { msgs: [] },
  ]
  assert.deepEqual([...L.imageIds(convs)].sort(), ["i1", "i2"])
  assert.equal(L.imageIds(null).size, 0)
})

test("kib switches to MiB", () => {
  assert.equal(L.kib(100), "100 B")
  assert.equal(L.kib(2048), "2 KiB")
  assert.equal(L.kib(1536 * 1024), "1.5 MiB")
})

test("visionResidency: off, explicit, ninfer default cpu", () => {
  assert.equal(L.visionResidency(undefined), "")
  assert.equal(L.visionResidency({}), "")
  assert.equal(L.visionResidency({ vision: false, "vision-residency": "overlay" }), "")
  assert.equal(L.visionResidency({ vision: true }), "cpu")
  assert.equal(L.visionResidency({ vision: "true", "vision-residency": "" }), "cpu")
  assert.equal(L.visionResidency({ vision: true, "vision-residency": "overlay" }), "overlay")
})

test("visionMismatch: cpu counts as off, other mismatches hinted", () => {
  const tail = "; run Find max context again for the context that fits."
  const ov = { vision: true, "vision-residency": "overlay" }
  assert.equal(L.visionMismatch(ov, null), "")
  assert.equal(L.visionMismatch({}, {}), "")
  assert.equal(L.visionMismatch({ vision: true }, {}), "")
  assert.equal(L.visionMismatch({ vision: true, "vision-residency": "cpu" }, { vision: "" }), "")
  assert.equal(L.visionMismatch({}, { vision: "cpu" }), "")
  assert.equal(L.visionMismatch(ov, { vision: "overlay" }), "")
  assert.equal(L.visionMismatch(ov, {}), `Measured without image input${tail}`)
  assert.equal(L.visionMismatch(ov, { vision: "cpu" }), `Measured without image input${tail}`)
  assert.equal(L.visionMismatch({}, { vision: "overlay" }), `Measured with image input (overlay)${tail}`)
  assert.equal(L.visionMismatch({ vision: true }, { vision: "resident" }), `Measured with image input (resident)${tail}`)
  assert.equal(L.visionMismatch({ vision: true, "vision-residency": "resident" }, { vision: "overlay" }),
    `Measured with image input (overlay), not resident${tail}`)
})

// ---- parseMarkdown (SPEC §5.6, Stage 14.1) ----
const md = L.parseMarkdown
const P = (text) => ({ type: "paragraph", text })
const item = (children, task = null) => ({ task, children })

test("parseMarkdown: empty input", () => {
  assert.deepEqual(md(""), [])
  assert.deepEqual(md(undefined), [])
  assert.deepEqual(md("\n  \n\t\n"), [])
})

test("parseMarkdown: ATX headings", () => {
  assert.deepEqual(md("# One\n## Two ##\n###### Six\n####### seven\n#nospace\n#"), [
    { type: "heading", level: 1, text: "One" },
    { type: "heading", level: 2, text: "Two" },
    { type: "heading", level: 6, text: "Six" },
    P("####### seven\n#nospace"),
    { type: "heading", level: 1, text: "" },
  ])
  assert.deepEqual(md("# C# #"), [{ type: "heading", level: 1, text: "C#" }])
  assert.deepEqual(md("\\# not"), [P("\\# not")])
})

test("parseMarkdown: paragraphs keep single newlines, split on blank lines", () => {
  assert.deepEqual(md("a\n  b  \nc\n\n\nd"), [P("a\nb\nc"), P("d")])
  assert.deepEqual(md("a\r\nb\r\n\r\nc"), [P("a\nb"), P("c")])
})

test("parseMarkdown: fenced code", () => {
  assert.deepEqual(md("```js\nlet a = 1\n\n  b()\n```\nafter"), [
    { type: "code", lang: "js", text: "let a = 1\n\n  b()", closed: true },
    P("after"),
  ])
  // Longer fence, shorter inner fence is content; ~~~ fences; info string -> first word.
  assert.deepEqual(md("````md\n```\nx\n```\n````"), [{ type: "code", lang: "md", text: "```\nx\n```", closed: true }])
  assert.deepEqual(md("~~~ python title=x\nprint()\n~~~~"), [{ type: "code", lang: "python", text: "print()", closed: true }])
  assert.deepEqual(md("~~~\na\n```\n~~~"), [{ type: "code", lang: "", text: "a\n```", closed: true }])
  // Interrupts a paragraph; markup inside is not parsed.
  assert.deepEqual(md("text\n```\n# no\n- no\n```"), [P("text"), { type: "code", lang: "", text: "# no\n- no", closed: true }])
  // Indented fence: content loses the fence indent.
  assert.deepEqual(md("  ```\n  a\n    b\n  ```"), [{ type: "code", lang: "", text: "a\n  b", closed: true }])
  // Backticks in the info string: not a fence.
  assert.deepEqual(md("```a`b```"), [P("```a`b```")])
})

test("parseMarkdown: unclosed fence runs to the end", () => {
  assert.deepEqual(md("x\n```go\nfunc f() {\n\n}"), [P("x"), { type: "code", lang: "go", text: "func f() {\n\n}", closed: false }])
  assert.deepEqual(md("```"), [{ type: "code", lang: "", text: "", closed: false }])
  assert.deepEqual(md("````\n```"), [{ type: "code", lang: "", text: "```", closed: false }])
})

test("parseMarkdown: thematic breaks", () => {
  assert.deepEqual(md("---\n***\n___\n- - -\n * * * \nnot --"), [
    { type: "hr" }, { type: "hr" }, { type: "hr" }, { type: "hr" }, { type: "hr" }, P("not --"),
  ])
  // No setext headings: --- under text is a break.
  assert.deepEqual(md("Title\n---"), [P("Title"), { type: "hr" }])
})

test("parseMarkdown: bullet lists", () => {
  assert.deepEqual(md("- a\n* b\n+ c"), [
    { type: "list", ordered: false, start: null, loose: false, items: [item([P("a")])] },
    { type: "list", ordered: false, start: null, loose: false, items: [item([P("b")])] },
    { type: "list", ordered: false, start: null, loose: false, items: [item([P("c")])] },
  ])
  assert.deepEqual(md("Intro:\n- a\n  more\nlazy\n- b"), [
    P("Intro:"),
    { type: "list", ordered: false, start: null, loose: false, items: [item([P("a\nmore\nlazy")]), item([P("b")])] },
  ])
})

test("parseMarkdown: ordered lists keep the start number and delimiter", () => {
  assert.deepEqual(md("3. a\n4. b\n\n1) c"), [
    { type: "list", ordered: true, start: 3, loose: false, items: [item([P("a")]), item([P("b")])] },
    { type: "list", ordered: true, start: 1, loose: false, items: [item([P("c")])] },
  ])
  // Only 1. interrupts a paragraph; 2. stays text.
  assert.deepEqual(md("in\n2. x"), [P("in\n2. x")])
  assert.deepEqual(md("in\n1. x"), [P("in"), { type: "list", ordered: true, start: 1, loose: false, items: [item([P("x")])] }])
})

test("parseMarkdown: nested lists", () => {
  const ul = (...items) => ({ type: "list", ordered: false, start: null, loose: false, items })
  const ol = (start, ...items) => ({ type: "list", ordered: true, start, loose: false, items })
  assert.deepEqual(md("- a\n  - b\n    - c\n- d"), [ul(item([P("a"), ul(item([P("b"), ul(item([P("c")]))]))]), item([P("d")]))])
  // Models often indent sub-items by 2 under "1. " (content at 3) or by 4: both nest.
  assert.deepEqual(md("1. a\n  - b\n  - c\n2. d\n    - e"), [
    ol(1, item([P("a"), ul(item([P("b")]), item([P("c")]))]), item([P("d"), ul(item([P("e")]))])),
  ])
  // Tab indentation.
  assert.deepEqual(md("- a\n\t- b"), [ul(item([P("a"), ul(item([P("b")]))]))])
})

test("parseMarkdown: loose lists and multi-block items", () => {
  assert.deepEqual(md("- a\n\n- b"), [{ type: "list", ordered: false, start: null, loose: true, items: [item([P("a")]), item([P("b")])] }])
  assert.deepEqual(md("1. step\n\n   ```sh\n   run\n   ```\n2. next\n\nafter"), [
    {
      type: "list", ordered: true, start: 1, loose: true,
      items: [item([P("step"), { type: "code", lang: "sh", text: "run", closed: true }]), item([P("next")])],
    },
    P("after"),
  ])
  // A non-indented line after a blank ends the list.
  assert.deepEqual(md("- a\n\nb"), [{ type: "list", ordered: false, start: null, loose: false, items: [item([P("a")])] }, P("b")])
})

test("parseMarkdown: task items", () => {
  assert.deepEqual(md("- [ ] todo\n- [x] done\n- [X] Done\n- [y] no\n- []"), [{
    type: "list", ordered: false, start: null, loose: false,
    items: [item([P("todo")], false), item([P("done")], true), item([P("Done")], true), item([P("[y] no")]), item([P("[]")])],
  }])
})

test("parseMarkdown: blockquotes nest and hold other blocks", () => {
  assert.deepEqual(md("> # T\n> a\nlazy\n>\n> - x\n>> deep\n\nout"), [
    {
      type: "blockquote",
      children: [
        { type: "heading", level: 1, text: "T" },
        P("a\nlazy"),
        { type: "list", ordered: false, start: null, loose: false, items: [item([P("x")])] },
        { type: "blockquote", children: [P("deep")] },
      ],
    },
    P("out"),
  ])
  assert.deepEqual(md("> # h\nnot lazy"), [{ type: "blockquote", children: [{ type: "heading", level: 1, text: "h" }] }, P("not lazy")])
  assert.deepEqual(md(">"), [{ type: "blockquote", children: [] }])
})

test("parseMarkdown: tables with alignment and escapes", () => {
  assert.deepEqual(md("| A | B | C | D |\n|:--|:-:|--:|---|\n| 1 | `a\\|b` | 3 |\n| x | y | z | w | extra |\nafter"), [{
    type: "table",
    align: ["left", "center", "right", ""],
    header: ["A", "B", "C", "D"],
    // GFM: a line right after the table is a row even without pipes.
    rows: [["1", "`a|b`", "3", ""], ["x", "y", "z", "w"], ["after", "", "", ""]],
  }])
  // No outer pipes; ends at a blank line; interrupts a paragraph.
  assert.deepEqual(md("Text\na | b\n--- | ---\n1 | 2\n\nnext"), [
    P("Text"),
    { type: "table", align: ["", ""], header: ["a", "b"], rows: [["1", "2"]] },
    P("next"),
  ])
  // Cell count mismatch or no separator: plain text.
  assert.deepEqual(md("| a | b |\n|---|"), [P("| a | b |\n|---|")])
  assert.deepEqual(md("| a | b |\n| 1 | 2 |"), [P("| a | b |\n| 1 | 2 |")])
  // Ends at another block.
  assert.deepEqual(md("|a|\n|-|\n|1|\n# H"), [{ type: "table", align: [""], header: ["a"], rows: [["1"]] }, { type: "heading", level: 1, text: "H" }])
})

const SAMPLE = `# Setting up the project

Here is a short guide. It uses **bold**, \`code\` and a [link](https://example.com).

## Steps

1. Install the tools:
   - Go 1.27
   - Node \`>= 20\`
2. Build it:

   \`\`\`powershell
   ./scripts/build.ps1
   \`\`\`

3. Run the tests.

> **Note:** the build needs the GPU driver.
> - [x] driver
> - [ ] model

| Option | Default | Meaning |
|:-------|:-------:|--------:|
| ctx | 16384 | context \\| tokens |
| spec | none | speculative |

---

~~~text
done
~~~`

test("parseMarkdown: mixed document", () => {
  const ul = (...items) => ({ type: "list", ordered: false, start: null, loose: false, items })
  assert.deepEqual(md(SAMPLE), [
    { type: "heading", level: 1, text: "Setting up the project" },
    P("Here is a short guide. It uses **bold**, `code` and a [link](https://example.com)."),
    { type: "heading", level: 2, text: "Steps" },
    {
      type: "list", ordered: true, start: 1, loose: true,
      items: [
        item([P("Install the tools:"), ul(item([P("Go 1.27")]), item([P("Node `>= 20`")]))]),
        item([P("Build it:"), { type: "code", lang: "powershell", text: "./scripts/build.ps1", closed: true }]),
        item([P("Run the tests.")]),
      ],
    },
    { type: "blockquote", children: [P("**Note:** the build needs the GPU driver."), ul(item([P("driver")], true), item([P("model")], false))] },
    { type: "table", align: ["left", "center", "right"], header: ["Option", "Default", "Meaning"], rows: [["ctx", "16384", "context | tokens"], ["spec", "none", "speculative"]] },
    { type: "hr" },
    { type: "code", lang: "text", text: "done", closed: true },
  ])
})

test("parseMarkdown: every streaming prefix parses", () => {
  const docs = [SAMPLE, "- a\n  - b\n\t- c\n> > x\n```\n|a|b|\n|-|-|\n", "1)\n-\n>\n#\n|\n~~~"]
  for (const doc of docs) {
    for (let n = 0; n <= doc.length; n++) {
      const blocks = md(doc.slice(0, n))
      assert.ok(Array.isArray(blocks), `prefix ${n}`)
    }
  }
  // Mid-stream: open fence is code, table appears once its separator row is complete.
  assert.deepEqual(md("Run:\n```sh\nmake"), [P("Run:"), { type: "code", lang: "sh", text: "make", closed: false }])
  assert.deepEqual(md("| a | b |\n|--"), [P("| a | b |\n|--")])
  assert.equal(md("| a | b |\n|--|--")[0].type, "table")
})

// ---- parseInline ----
const TX = (text) => ({ type: "text", text })
const PI = L.parseInline

test("parseInline: plain text and raw HTML stay text", () => {
  assert.deepEqual(PI(""), [])
  assert.deepEqual(PI("hello"), [TX("hello")])
  assert.deepEqual(PI("<b>x</b> <script>alert(1)</script>"), [TX("<b>x</b> <script>alert(1)</script>")])
  assert.deepEqual(PI("a < b > c & d"), [TX("a < b > c & d")])
})

test("parseInline: code spans of any backtick length", () => {
  assert.deepEqual(PI("use `go test` now"), [TX("use "), { type: "code", text: "go test" }, TX(" now")])
  assert.deepEqual(PI("``a ` b``"), [{ type: "code", text: "a ` b" }])
  assert.deepEqual(PI("`` `x` ``"), [{ type: "code", text: "`x`" }])
  assert.deepEqual(PI("`*not em*` and `<b>`"), [{ type: "code", text: "*not em*" }, TX(" and "), { type: "code", text: "<b>" }])
  assert.deepEqual(PI("unclosed `tick"), [TX("unclosed `tick")])
  assert.deepEqual(PI("``a`"), [TX("``a`")])
  assert.deepEqual(PI("`a\nb`"), [{ type: "code", text: "a b" }])
})

test("parseInline: bold, italic, strike", () => {
  assert.deepEqual(PI("**b** __b__"), [{ type: "strong", children: [TX("b")] }, TX(" "), { type: "strong", children: [TX("b")] }])
  assert.deepEqual(PI("*i* _i_"), [{ type: "em", children: [TX("i")] }, TX(" "), { type: "em", children: [TX("i")] }])
  assert.deepEqual(PI("~~s~~"), [{ type: "del", children: [TX("s")] }])
  assert.deepEqual(PI("***x***"), [{ type: "em", children: [{ type: "strong", children: [TX("x")] }] }])
  assert.deepEqual(PI("**bold *it* bold**"), [{ type: "strong", children: [TX("bold "), { type: "em", children: [TX("it")] }, TX(" bold")] }])
  assert.deepEqual(PI("*a **b** c*"), [{ type: "em", children: [TX("a "), { type: "strong", children: [TX("b")] }, TX(" c")] }])
  assert.deepEqual(PI("**a `c` b**"), [{ type: "strong", children: [TX("a "), { type: "code", text: "c" }, TX(" b")] }])
})

test("parseInline: non-emphasis delimiters stay text", () => {
  assert.deepEqual(PI("snake_case_name and __init__.py"), [TX("snake_case_name and "), { type: "strong", children: [TX("init")] }, TX(".py")])
  assert.deepEqual(PI("a_b_c"), [TX("a_b_c")])
  assert.deepEqual(PI("2 * 3 * 4"), [TX("2 * 3 * 4")])
  assert.deepEqual(PI("**unclosed"), [TX("**unclosed")])
  assert.deepEqual(PI("~5 GB and ~6 GB"), [TX("~5 GB and ~6 GB")])
  assert.deepEqual(PI("~~~x~~~"), [TX("~~~x~~~")])
  assert.deepEqual(PI("in*word*emph"), [TX("in"), { type: "em", children: [TX("word")] }, TX("emph")])
  assert.deepEqual(PI("**a*"), [TX("*"), { type: "em", children: [TX("a")] }])
})

test("parseInline: links with the scheme allow-list", () => {
  assert.deepEqual(PI("see [docs](https://x.dev/a?b=1) now"), [TX("see "), { type: "link", href: "https://x.dev/a?b=1", children: [TX("docs")] }, TX(" now")])
  assert.deepEqual(PI("[**b**](http://x)"), [{ type: "link", href: "http://x", children: [{ type: "strong", children: [TX("b")] }] }])
  assert.deepEqual(PI("[mail](mailto:a@b.c)"), [{ type: "link", href: "mailto:a@b.c", children: [TX("mail")] }])
  assert.deepEqual(PI('[t](https://x/(a)b "title")'), [{ type: "link", href: "https://x/(a)b", children: [TX("t")] }])
  assert.deepEqual(PI("[t](<https://x/a b>)"), [TX("t")]) // a space in the URL is refused
  assert.deepEqual(PI("[a [b] c](https://x)"), [{ type: "link", href: "https://x", children: [TX("a [b] c")] }])
  assert.deepEqual(PI("[x](https://a) and [y](https://b)").filter((n) => n.type === "link").length, 2)
  assert.deepEqual(PI("[not a link] (https://x)")[0], TX("[not a link] ("))
  assert.deepEqual(PI("[open](https://x"), [TX("[open]("), { type: "link", href: "https://x", children: [TX("https://x")] }])
})

test("parseInline: javascript: and other schemes are not links", () => {
  for (const url of ["javascript:alert(1)", "JaVaScRiPt:alert(1)", " javascript:alert(1)", "data:text/html,x", "vbscript:x", "file:///c:/x", "/api/stop", "//evil.com", "#x"]) {
    const nodes = PI(`[click](${url})`)
    assert.ok(!JSON.stringify(nodes).includes('"link"'), url)
    assert.equal(nodes.map((n) => n.text).join(""), "click", url)
  }
  assert.deepEqual(PI("<javascript:alert(1)>"), [TX("<javascript:alert(1)>")])
  assert.deepEqual(PI("javascript:alert(1)"), [TX("javascript:alert(1)")])
  assert.deepEqual(PI("![x](javascript:alert(1))"), [TX("x")])
})

test("parseInline: images are shown as links", () => {
  assert.deepEqual(PI("![a *cat*](https://x/c.png)"), [{ type: "link", href: "https://x/c.png", image: true, children: [TX("a cat")] }])
  assert.deepEqual(PI("![](https://x/c.png)"), [{ type: "link", href: "https://x/c.png", image: true, children: [TX("https://x/c.png")] }])
})

test("parseInline: bare and angle URLs", () => {
  const link = (u) => ({ type: "link", href: u, children: [TX(u)] })
  assert.deepEqual(PI("go to https://x.dev/a_b_c."), [TX("go to "), link("https://x.dev/a_b_c"), TX(".")])
  assert.deepEqual(PI("(see http://x.dev/wiki/A_(b))"), [TX("(see "), link("http://x.dev/wiki/A_(b)"), TX(")")])
  assert.deepEqual(PI("<https://x.dev>"), [link("https://x.dev")])
  assert.deepEqual(PI("**https://x.dev**"), [{ type: "strong", children: [link("https://x.dev")] }])
  assert.deepEqual(PI("xhttps://x.dev"), [TX("xhttps://x.dev")])
  assert.deepEqual(PI("https:// nothing"), [TX("https:// nothing")])
  assert.deepEqual(PI("[https://a](https://b)"), [{ type: "link", href: "https://b", children: [TX("https://a")] }])
})

test("parseInline: backslash escapes and line breaks", () => {
  assert.deepEqual(PI("\\*not em\\* \\`x\\` \\[a](https://x) \\\\"), [TX("*not em* `x` [a]("), { type: "link", href: "https://x", children: [TX("https://x")] }, TX(") \\")])
  assert.deepEqual(PI("C:\\Users\\a"), [TX("C:\\Users\\a")])
  assert.deepEqual(PI("a  \nb\\\nc"), [TX("a"), { type: "br" }, TX("b"), { type: "br" }, TX("c")])
})

test("parseInline: every streaming prefix parses", () => {
  const s = "**Bold** _it_ ~~s~~ `code` [link](https://x.dev/a_(b)) ![i](https://x/i.png) <https://y> https://z.dev/q?a=1. \\* x_y_z ***e***"
  for (let i = 0; i <= s.length; i++) assert.doesNotThrow(() => PI(s.slice(0, i)), s.slice(0, i))
  assert.ok(JSON.stringify(PI(s)).includes('"del"'))
})

test("app.js renders without HTML parsing (no innerHTML etc.)", () => {
  const src = require("node:fs").readFileSync(require("node:path").join(__dirname, "app.js"), "utf8")
  for (const bad of ["innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "DOMParser", "createContextualFragment"]) {
    assert.ok(!src.includes(bad), `app.js uses ${bad}`)
  }
  assert.match(src, /function renderMarkdown\(text\)/)
  assert.ok(!src.includes("mdLite"), "mdLite replaced by renderMarkdown")
})

test("sortProfiles puts favorites first, keeps the old order inside groups", () => {
  const p = (id, name, fav, exists = true, model = `${id}.ninfer`) => ({ id, name, model, favorite: fav, modelExists: exists })
  const list = [p("c", "Charlie", false), p("x", "Missing fav", true, false), p("b", "bravo", true), p("a", "Alpha", false), p("m", "Missing", false, false), p("d", "Delta", true)]
  const ids = (ps) => ps.map((x) => x.id).join(",")
  assert.equal(ids(L.sortProfiles(list)), "b,d,x,a,c,m")
  assert.equal(ids(list), "c,x,b,a,m,d", "input not modified")
  // absent favorite = not a favorite
  assert.equal(ids(L.sortProfiles([{ id: "a", name: "A", modelExists: true }, p("z", "Z", true)])), "z,a")
})

test("sortProfiles filters by name, model and id in both groups", () => {
  const list = [
    { id: "qwen-fast", name: "Qwen fast", model: "Qwen3.8-27B.ninfer", modelExists: true, favorite: true },
    { id: "ink", name: "Inkling", model: "Inkling-2-Mini.ninfer", modelExists: true },
    { id: "qwen-max", name: "Big one", model: "Qwen3.8-27B.ninfer", modelExists: true },
    { id: "other", name: "Other", model: "x.ninfer", modelExists: true, favorite: true },
  ]
  const ids = (q) => L.sortProfiles(list, q).map((x) => x.id).join(",")
  assert.equal(ids("  QWEN "), "qwen-fast,qwen-max")
  assert.equal(ids("mini"), "ink")
  assert.equal(ids("other"), "other")
  assert.equal(ids("nothing"), "")
  assert.equal(ids(""), "other,qwen-fast,qwen-max,ink")
})

test("fmtCount and compactTokens", () => {
  assert.equal(L.fmtCount(1234567), "1,234,567")
  assert.equal(L.fmtCount(undefined), "0")
  assert.equal(L.fmtCount(0), "0")
  const cases = [[0, "0"], [950, "950"], [999, "999"], [1000, "1k"], [1234, "1.23k"], [12345, "12.3k"], [999949, "999.9k"],
    [1e6, "1M"], [1234567, "1.23M"], [45678901, "45.7M"], [2.5e9, "2.5B"], [-5, "0"], [null, "0"]]
  for (const [n, want] of cases) assert.equal(L.compactTokens(n), want, String(n))
})

test("fmtCost", () => {
  assert.equal(L.fmtCost(null), "")
  assert.equal(L.fmtCost(undefined), "")
  assert.equal(L.fmtCost(0), "$0.00")
  assert.equal(L.fmtCost(0.0001), "< $0.01")
  assert.equal(L.fmtCost(0.004), "< $0.01")
  assert.equal(L.fmtCost(0.005), "$0.01")
  assert.equal(L.fmtCost(1.236), "$1.24")
  assert.equal(L.fmtCost(12345.6), "$12,345.60")
})

test("parsePrice accepts numbers >= 0 with dot or comma", () => {
  assert.deepEqual(L.parsePrice(""), { value: null })
  assert.deepEqual(L.parsePrice("  "), { value: null })
  assert.deepEqual(L.parsePrice("0.25"), { value: 0.25 })
  assert.deepEqual(L.parsePrice("0,25"), { value: 0.25 })
  assert.deepEqual(L.parsePrice(".5"), { value: 0.5 })
  assert.deepEqual(L.parsePrice("3."), { value: 3 })
  assert.deepEqual(L.parsePrice("15"), { value: 15 })
  for (const bad of ["-1", "abc", "1e3", "1.2.3", "$2", "1,000.5", "Infinity"]) assert.ok(L.parsePrice(bad).error, bad)
})

test("pricingFrom builds the profile's pricing", () => {
  assert.deepEqual(L.pricingFrom("", "", ""), { pricing: null })
  assert.deepEqual(L.pricingFrom("0.25", "", "2"), { pricing: { inPerMTok: 0.25, outPerMTok: 2 } })
  assert.deepEqual(L.pricingFrom("0,25", "0,025", "2"), { pricing: { inPerMTok: 0.25, cachedInPerMTok: 0.025, outPerMTok: 2 } })
  assert.deepEqual(L.pricingFrom("", "", "2"), { pricing: { inPerMTok: 0, outPerMTok: 2 } })
  assert.deepEqual(L.pricingFrom("", "0", ""), { pricing: { inPerMTok: 0, cachedInPerMTok: 0, outPerMTok: 0 } })
  assert.match(L.pricingFrom("1", "x", "2").error, /^Cached input price: /)
  assert.match(L.pricingFrom("-1", "", "2").error, /^Input price: /)
})

test("usageCost matches the Go formula", () => {
  const c = { promptTokens: 2_000_000, cachedTokens: 1_500_000, outputTokens: 400_000 }
  assert.equal(L.usageCost(c, null), null)
  const near = (a, b) => Math.abs(a - b) < 1e-9
  assert.ok(near(L.usageCost(c, { inPerMTok: 0.25, outPerMTok: 2 }), 2 * 0.25 + 0.4 * 2))
  assert.ok(near(L.usageCost(c, { inPerMTok: 0.25, cachedInPerMTok: 0.025, outPerMTok: 2 }), 0.5 * 0.25 + 1.5 * 0.025 + 0.4 * 2))
  assert.ok(near(L.usageCost(c, { inPerMTok: 1, cachedInPerMTok: 0, outPerMTok: 0 }), 0.5))
  assert.equal(L.usageCost(undefined, { inPerMTok: 3, outPerMTok: 15 }), 0)
})

test("approxCost", () => {
  assert.equal(L.approxCost(null), "")
  assert.equal(L.approxCost(0.001), "< $0.01")
  assert.equal(L.approxCost(1.236), "≈ $1.24")
  assert.equal(L.approxCost(0), "≈ $0.00")
})

test("splitOptions: fixed keys to fields, the rest to sorted Custom rows", () => {
  const fieldKeys = ["model-id", "max-context", "spec", "vision", "vision-residency", "kv-dtype", "expert-residency", "expert-host-mib"]
  const o = { "max-context": 131072, "kv-dtype": "rk4v4", "max-concurrency": 4, "lm-head-q6": true, "prefill-chunk": 2048, "expert-residency": "host", temp: 0.7, foo: "bar" }
  const { fields, free } = L.splitOptions(o, fieldKeys)
  assert.deepEqual(fields, { "max-context": 131072, "kv-dtype": "rk4v4", "expert-residency": "host" })
  assert.deepEqual(free.map((r) => r.k), ["foo", "lm-head-q6", "max-concurrency", "prefill-chunk", "temp"])
  assert.deepEqual(free.find((r) => r.k === "lm-head-q6").v, "true")
  // round trip as the editor does it: fields as they are, rows typed back
  const back = { ...fields }
  for (const { k, v } of free) back[k] = L.typedOption(v)
  assert.deepEqual(back, o)
  assert.deepEqual(L.splitOptions(undefined, fieldKeys), { fields: {}, free: [] })
})

test("splitOptions with the Stage 20 keys: flashnext fields, other families keep them as rows", () => {
  const o = { "ngram-table": "Qwen4-ngram-table.ninfer", "ngram-residency": "disk", "ngram-ram-mib": 4096, "kv-resident": "all", "expert-cache-mib": "auto", "draft-tokens": 3, "cuda-graph": true, spec: "mtp", vision: true, "vision-residency": "resident", "max-concurrency": 2 }
  const flash = ["kv-dtype", "expert-residency", "ngram-table", "ngram-residency", "ngram-ram-mib", "kv-resident", "expert-cache-mib", "draft-tokens", "cuda-graph", "gdn-state-fp16"]
  const keys = L.fieldKeys(flash)
  assert.deepEqual(keys, [...L.COMMON, "ngram-table", "ngram-residency", "ngram-ram-mib", "kv-resident", "kv-dtype", "expert-residency", "expert-cache-mib", "draft-tokens", "cuda-graph"])
  const { fields, free } = L.splitOptions(o, keys)
  assert.deepEqual(Object.keys(fields).sort(), ["cuda-graph", "draft-tokens", "expert-cache-mib", "kv-resident", "ngram-ram-mib", "ngram-residency", "ngram-table", "spec", "vision", "vision-residency"])
  assert.deepEqual(free, [{ k: "max-concurrency", v: "2" }])
  // a model of another family has no ngram / kv-resident entries: those options stay as rows
  const other = L.splitOptions(o, L.fieldKeys(["kv-dtype", "expert-cache-mib", "draft-tokens", "cuda-graph"]))
  assert.deepEqual(other.free.map((r) => r.k), ["kv-resident", "max-concurrency", "ngram-ram-mib", "ngram-residency", "ngram-table"])
  assert.equal(other.fields["draft-tokens"], 3)
  assert.deepEqual(L.fieldKeys(undefined), L.COMMON)
})

// Stage 21.9: the option split per engine (§3.4).
test("engineOf: the model file's extension picks the engine", () => {
  assert.equal(L.engineOf("Qwen4-35B-A3B.basalt"), "basalt")
  assert.equal(L.engineOf("pack\Qwen4.BASALT"), "basalt")
  assert.equal(L.engineOf("Qwen4-ninfer-v3.ninfer"), "ninfer")
  assert.equal(L.engineOf("model.basalt.bak"), "ninfer")
  assert.equal(L.engineOf(""), "ninfer")
  assert.equal(L.engineOf(undefined), "ninfer")
})

test("fieldKeys per engine: Basalt has max-context basic and its catalog as Server options", () => {
  const basaltCatalog = ["max-context", "kv", "max-running", "ram-reserve-mib", "checkpoint-pool-mib", "resident-budget-gib", "vram-reserve-mib", "spec", "drafter", "vision"]
  const keys = L.fieldKeys(basaltCatalog, "basalt")
  assert.deepEqual(keys, ["max-context", "kv", "max-running", "spec", "drafter", "vision", "ram-reserve-mib", "checkpoint-pool-mib", "resident-budget-gib", "vram-reserve-mib"])
  // a family without drafter (only qwen4exp has it)
  assert.ok(!L.fieldKeys(basaltCatalog.filter((k) => k !== "drafter"), "basalt").includes("drafter"))
  // ninfer keys are not Basalt fields, even when named in the catalog
  assert.deepEqual(L.fieldKeys(["kv-dtype", "kv"], "basalt"), ["max-context", "kv"])
  assert.deepEqual(L.fieldKeys(["kv-dtype", "kv"], "ninfer"), [...L.COMMON, "kv-dtype"])
  assert.deepEqual(L.fieldKeys(["kv-dtype"]), [...L.COMMON, "kv-dtype"]) // ninfer is the default
  assert.deepEqual(L.commonKeys("basalt"), ["max-context"])
  assert.deepEqual(L.serverKeys("ninfer"), L.SERVER_KEYS)
})

test("splitOptions per engine: a Basalt profile's options; ninfer options left over become rows", () => {
  const o = { "max-context": 32768, kv: "int8", "max-running": 1, "ram-reserve-mib": 3072, "checkpoint-pool-mib": 1024, spec: 3, drafter: "mtp", "suffix-draft": true }
  const cat = ["max-context", "kv", "max-running", "ram-reserve-mib", "checkpoint-pool-mib", "resident-budget-gib", "vram-reserve-mib", "spec", "drafter", "vision"]
  const { fields, free } = L.splitOptions(o, L.fieldKeys(cat, "basalt"))
  assert.deepEqual(Object.keys(fields).sort(), ["checkpoint-pool-mib", "drafter", "kv", "max-context", "max-running", "ram-reserve-mib", "spec"])
  assert.deepEqual(free, [{ k: "suffix-draft", v: "true" }])
  // a ninfer profile switched to a .basalt model: model-id, vision-residency, kv-dtype are rows
  const n = { "model-id": "m", "max-context": 16384, spec: "none", "vision-residency": "cpu", "kv-dtype": "fp8" }
  const b = L.splitOptions(n, L.fieldKeys(cat, "basalt"))
  assert.deepEqual(Object.keys(b.fields).sort(), ["max-context", "spec"])
  assert.deepEqual(b.free.map((r) => r.k), ["kv-dtype", "model-id", "vision-residency"])
  // and back: Basalt's kv / max-running are rows for ninfer
  const back = L.splitOptions(o, L.fieldKeys(["kv-dtype"], "ninfer"))
  assert.deepEqual(back.free.map((r) => r.k), ["checkpoint-pool-mib", "drafter", "kv", "max-running", "ram-reserve-mib", "suffix-draft"])
})

test("family and engine labels, new profile options per engine", () => {
  assert.equal(L.familyLabel("basalt", "qwen4exp"), "Qwen4 (qwen4exp)")
  assert.equal(L.familyLabel("basalt", "newarch"), "newarch")
  assert.equal(L.familyLabel("basalt", ""), "")
  assert.equal(L.familyLabel("ninfer", "flashnext"), "Qwen4 / Flash-Next")
  assert.equal(L.familyLabel("ninfer", "none"), "")
  assert.equal(L.engineLabel("basalt"), "Basalt")
  assert.equal(L.engineLabel("ninfer"), "ninfer")
  assert.equal(L.engineLabel(undefined), "ninfer")
  assert.deepEqual(L.newProfileOptions("basalt"), { "max-context": 32768 })
  assert.deepEqual(L.newProfileOptions("ninfer"), { "max-context": 16384, spec: "none" })
})

test("drafter and Image input picks per family", () => {
  assert.equal(L.defaultSpec("flashnext"), "mtp")
  assert.equal(L.defaultSpec("qwen35core"), "mtp")
  assert.equal(L.defaultSpec("inkling2"), "dspark")
  assert.equal(L.defaultSpec(""), "dspark")
  assert.equal(L.defaultDraftTokens("flashnext"), 1)
  assert.equal(L.defaultDraftTokens("qwen35core"), 3)
  assert.equal(L.defaultVisionResidency("flashnext"), "resident")
  assert.equal(L.defaultVisionResidency("inkling2"), "overlay")
  assert.equal(L.defaultVisionResidency("qwen35core"), "cpu")
  assert.equal(L.defaultVisionResidency(""), "cpu")
  // model switched with image input on: move to a residency the family takes
  assert.equal(L.visionResidencyFix("flashnext", ""), "resident")
  assert.equal(L.visionResidencyFix("flashnext", "overlay"), "resident")
  assert.equal(L.visionResidencyFix("flashnext", "resident"), "")
  assert.equal(L.visionResidencyFix("inkling2", "cpu"), "overlay")
  assert.equal(L.visionResidencyFix("inkling2", "resident"), "")
  assert.equal(L.visionResidencyFix("qwen35core", "cpu"), "")
})

test("typedOption types text field values", () => {
  assert.equal(L.typedOption(" true "), true)
  assert.equal(L.typedOption("false"), false)
  assert.equal(L.typedOption("7680"), 7680)
  assert.equal(L.typedOption("0.05"), 0.05)
  assert.equal(L.typedOption("-1"), -1)
  assert.equal(L.typedOption("auto"), "auto")
  assert.equal(L.typedOption("1e5"), "1e5")
})
