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

// Stage 40: the catalog decides which options are fields, where and in what order (SPEC §5.1).
// entries("Weights: a b!moe | KV cache: c", "x!moe", "temp") -> server, behavior and sampling entries.
const entries = (server, behavior = "", sampling = "") => {
  const one = (section, group) => (w) => {
    const [key, needs] = w.split("!")
    return { key, section, ...(group ? { group } : {}), ...(needs ? { needs } : {}) }
  }
  const words = (t) => t.split(" ").filter(Boolean)
  return [
    ...server.split(" | ").filter(Boolean).flatMap((g) => { const [name, keys] = g.split(": "); return words(keys).map(one("server", name)) }),
    ...words(behavior).map(one("behavior")), ...words(sampling).map(one("sampling")),
  ]
}
// what the API sends for a model of a kind: the entries the other kind needs are left out
const forKind = (es, moe) => es.filter((e) => moe == null || !e.needs || (e.needs === "moe") === moe)
const CATALOGS = {
  ninfer: entries("Weights: expert-residency!moe expert-host-mib!moe expert-cache-mib!moe embedding-residency | KV cache: kv-dtype kv-headroom-mib max-concurrency | Drafter: spec draft-tokens | Images: vision-residency | Reserves and caches: host-cache-mib cuda-graph",
    "model-id default-reasoning-effort reasoning-loop expert-route-bias!moe", "temperature top-p"),
  basalt: [{ key: "max-context" }, ...entries("Weights: resident-budget-gib!moe | KV cache: kv max-running | Drafter: spec | Images: vision | Reserves and caches: vram-reserve-mib", "reasoning-effort", "temperature")],
  llamacpp: [{ key: "ctx-size" }, ...entries("Weights: n-gpu-layers n-cpu-moe!moe moe-cache-mib!moe n-cpu-ffn!dense | KV cache: cache-type-k kv-offload | Images: mmproj", "jinja", "temp")],
}
const layout = (es) => L.fieldGroups(L.sectionEntries(es, "server")).map((g) => `${g.group}: ${g.entries.map((e) => e.key).join(" ")}`).join(" | ")

test("fields and groups per engine and kind of model", () => {
  const want = {
    ninfer: {
      true: "Weights: expert-residency expert-host-mib expert-cache-mib embedding-residency | KV cache: kv-dtype kv-headroom-mib max-concurrency | Drafter: spec draft-tokens | Images: vision-residency | Reserves and caches: host-cache-mib cuda-graph",
      false: "Weights: embedding-residency | KV cache: kv-dtype kv-headroom-mib max-concurrency | Drafter: spec draft-tokens | Images: vision-residency | Reserves and caches: host-cache-mib cuda-graph",
    },
    basalt: {
      true: "Weights: resident-budget-gib | KV cache: kv max-running | Drafter: spec | Images: vision | Reserves and caches: vram-reserve-mib",
      false: "KV cache: kv max-running | Drafter: spec | Images: vision | Reserves and caches: vram-reserve-mib", // no empty group
    },
    llamacpp: {
      true: "Weights: n-gpu-layers n-cpu-moe moe-cache-mib | KV cache: cache-type-k kv-offload | Images: mmproj",
      false: "Weights: n-gpu-layers n-cpu-ffn | KV cache: cache-type-k kv-offload | Images: mmproj",
    },
  }
  for (const eng of Object.keys(want)) {
    for (const moe of [true, false]) assert.equal(layout(forKind(CATALOGS[eng], moe)), want[eng][moe], `${eng} ${moe}`)
    // unknown: every field, those of one kind with a note
    const all = CATALOGS[eng]
    assert.equal(L.sectionEntries(all, "server").length, all.filter((e) => e.section === "server").length)
    for (const e of all) {
      assert.equal(L.kindNote(e, null), e.needs === "moe" ? "MoE only" : e.needs === "dense" ? "dense only" : "")
      assert.equal(L.kindNote(e, true), "")
      assert.equal(L.kindNote(e, false), "")
    }
  }
  assert.deepEqual(L.sectionEntries(CATALOGS.ninfer, "behavior").map((e) => e.key), ["model-id", "default-reasoning-effort", "reasoning-loop", "expert-route-bias"])
  assert.deepEqual(L.fieldGroups([]), [])
  assert.deepEqual(L.sectionEntries(undefined, "server"), [])
})

test("an option of the other kind is a Custom row; MoE -> dense -> MoE keeps every value", () => {
  const cases = {
    ninfer: { "max-context": 32768, vision: true, "expert-residency": "host", "expert-host-mib": 4096, "expert-route-bias": 0.25, "kv-dtype": "int8", "model-id": "123", temperature: 0.6, "lm-head-q6": true },
    basalt: { "max-context": 65536, "resident-budget-gib": 6.5, kv: "int8", spec: 0, "suffix-draft": "8" },
    llamacpp: { "ctx-size": 32768, "n-cpu-moe": 12, "moe-cache-mib": 2048, "kv-offload": false, jinja: true },
  }
  const rows = { ninfer: ["expert-host-mib", "expert-residency", "expert-route-bias", "lm-head-q6"], basalt: ["resident-budget-gib", "suffix-draft"], llamacpp: ["moe-cache-mib", "n-cpu-moe"] }
  for (const [eng, options] of Object.entries(cases)) {
    let o = options
    for (const moe of [true, false, true, null]) {
      const { fields, free } = L.splitOptions(o, L.fieldKeys(forKind(CATALOGS[eng], moe), eng))
      if (moe === false) assert.deepEqual(free.map((r) => r.k), rows[eng], eng)
      const merged = L.mergeRows(fields, free, o) // as the editor reads the form back
      assert.equal(merged.error, "")
      assert.deepEqual(merged.options, options, `${eng} ${moe}`)
      o = merged.options
    }
  }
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

test("fieldKeys per engine: the basic options and the entries with a section", () => {
  assert.deepEqual(L.fieldKeys(CATALOGS.basalt, "basalt"), ["max-context", "resident-budget-gib", "kv", "max-running", "spec", "vision", "vram-reserve-mib", "reasoning-effort", "temperature"])
  assert.deepEqual(L.fieldKeys(entries("KV cache: kv-dtype")), ["max-context", "vision", "kv-dtype"]) // ninfer is the default
  assert.deepEqual(L.fieldKeys([{ key: "loop-kv" }], "ninfer"), ["max-context", "vision"]) // no section = no field
  assert.deepEqual(L.fieldKeys(undefined), ["max-context", "vision"])
  assert.deepEqual(L.commonKeys("basalt"), ["max-context"])
  assert.deepEqual(L.commonKeys("llamacpp"), ["ctx-size"])
})

test("splitOptions per engine: options of another engine left over become rows", () => {
  const o = { "max-context": 32768, kv: "int8", "max-running": 1, spec: 3, "suffix-draft": true }
  const { fields, free } = L.splitOptions(o, L.fieldKeys(CATALOGS.basalt, "basalt"))
  assert.deepEqual(Object.keys(fields).sort(), ["kv", "max-context", "max-running", "spec"])
  assert.deepEqual(free, [{ k: "suffix-draft", v: "true" }])
  // a ninfer profile switched to a .basalt model: model-id, vision-residency, kv-dtype are rows
  const n = { "model-id": "m", "max-context": 16384, spec: "none", "vision-residency": "cpu", "kv-dtype": "fp8" }
  const b = L.splitOptions(n, L.fieldKeys(CATALOGS.basalt, "basalt"))
  assert.deepEqual(Object.keys(b.fields).sort(), ["max-context", "spec"])
  assert.deepEqual(b.free.map((r) => r.k), ["kv-dtype", "model-id", "vision-residency"])
  // and back: Basalt's kv / max-running are rows for ninfer
  assert.deepEqual(L.splitOptions(o, L.fieldKeys(CATALOGS.ninfer, "ninfer")).free.map((r) => r.k), ["kv", "max-running", "suffix-draft"])
})

test("family and engine labels, new profile options per engine", () => {
  assert.equal(L.familyLabel("basalt", "qwen4exp"), "Qwen4 (qwen4exp)")
  assert.equal(L.familyLabel("basalt", "newarch"), "newarch")
  assert.equal(L.familyLabel("basalt", ""), "")
  assert.equal(L.familyLabel("ninfer", "flashnext"), "Qwen4 / Flash-Next")
  assert.equal(L.familyLabel("ninfer", "museglimmer"), "Muse Glimmer")
  assert.equal(L.familyLabel("ninfer", "none"), "")
  assert.equal(L.engineLabel("basalt"), "basalt")
  assert.equal(L.engineLabel("ninfer"), "ninfer")
  assert.equal(L.engineLabel(undefined), "ninfer")
  assert.deepEqual(L.newProfileOptions("basalt"), { "max-context": 32768 })
  assert.deepEqual(L.newProfileOptions("ninfer"), { "max-context": 16384, spec: "none" })
})

// Stage 36.7: llama.cpp (§3.8).
test("llama.cpp: engine, labels, option split, new profile, context key", () => {
  assert.equal(L.engineOf("Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf"), "llamacpp")
  assert.equal(L.engineOf("sub\\M.GGUF"), "llamacpp")
  assert.equal(L.engineOf("m.gguf.part"), "ninfer")
  assert.equal(L.engineLabel("llamacpp"), "llama.cpp")
  assert.equal(L.familyLabel("llamacpp", "muse-glimmer"), "Muse Glimmer (muse-glimmer)")
  assert.equal(L.familyLabel("llamacpp", "llama"), "llama")
  assert.deepEqual(L.newProfileOptions("llamacpp"), { "ctx-size": 32768 })
  assert.equal(L.contextKey("llamacpp"), "ctx-size")
  assert.equal(L.contextKey("basalt"), "max-context")
  const cat = [{ key: "ctx-size" }, ...entries("Weights: n-gpu-layers fit | Drafter: model-draft spec-type | Images: mmproj", "", "temp")]
  assert.deepEqual(L.fieldKeys(cat, "llamacpp"), ["ctx-size", "n-gpu-layers", "fit", "model-draft", "spec-type", "mmproj", "temp"])
  const o = { "ctx-size": 32768, fit: "on", mmproj: "mmproj-x.gguf", "spec-type": "draft-dflash", "max-context": 16384, "no-warmup": true }
  const { fields, free } = L.splitOptions(o, L.fieldKeys(cat, "llamacpp"))
  assert.deepEqual(Object.keys(fields).sort(), ["ctx-size", "fit", "mmproj", "spec-type"])
  // ninfer keys and unknown llama-server options are Custom rows
  assert.deepEqual(free.map((r) => r.k), ["max-context", "no-warmup"])
  // and the llama.cpp keys are rows for ninfer
  assert.deepEqual(L.splitOptions(o, L.fieldKeys(entries("KV cache: kv-dtype"), "ninfer")).free.map((r) => r.k), ["ctx-size", "fit", "mmproj", "no-warmup", "spec-type"])
})

test("llama.cpp sidecar pickers: the model folder's files, none, a foreign value kept", () => {
  const sc = { vision: ["M\\mmproj-M-Q4_K_M.gguf"], drafters: ["M\\dflash-M-Q4_K_M.gguf", "M\\mtp-M.gguf"] }
  assert.deepEqual(L.sidecarChoices(sc, "mmproj", ""), [{ value: "", label: "none" }, { value: "M\\mmproj-M-Q4_K_M.gguf", label: "mmproj-M-Q4_K_M.gguf" }])
  assert.deepEqual(L.sidecarChoices(sc, "model-draft", undefined).map((c) => c.label), ["none", "dflash-M-Q4_K_M.gguf", "mtp-M.gguf"])
  const other = L.sidecarChoices(sc, "mmproj", "C:\\x\\mmproj.gguf")
  assert.deepEqual(other.at(-1), { value: "C:\\x\\mmproj.gguf", label: "C:\\x\\mmproj.gguf (not in the model's folder)" })
  assert.deepEqual(L.sidecarChoices(undefined, "mmproj", ""), [{ value: "", label: "none" }])
  assert.equal(L.drafterSpecType("M\\dflash-M.gguf"), "draft-dflash")
  assert.equal(L.drafterSpecType("dflash2-M.gguf"), "draft-dflash2")
  assert.equal(L.drafterSpecType("MTP-M.gguf"), "draft-mtp")
  assert.equal(L.drafterSpecType("eagle3-x.gguf"), "draft-eagle3")
  assert.equal(L.drafterSpecType("other.gguf"), "")
  // the API's type wins: a drafter named without a prefix, known by its dflash architecture
  assert.equal(L.drafterSpecType("M\\assistant.gguf", { specTypes: { "M\\assistant.gguf": "draft-dflash" } }), "draft-dflash")
  assert.equal(L.drafterSpecType("M\\mtp-x.gguf", { specTypes: {} }), "draft-mtp")
})

test("llama.cpp monitor: acceptance tile only when drafting", () => {
  const st = (options) => ({ server: { state: "ready", run: { profileId: "p", engine: "llamacpp" } }, setup: {}, proxy: {}, settings: {} })
  const groups = (options) => L.monitorGroups(st(options), { profiles: [{ id: "p", name: "P", model: "M.gguf", options }], gpus: [], now: 0 })
  const engineTiles = (options) => groups(options).find((g) => g.id === "engine").tiles
  assert.ok(engineTiles({ "spec-type": "draft-dflash", "model-draft": "dflash-M.gguf" }).includes("t-acc"))
  assert.ok(!engineTiles({}).includes("t-acc"))
  assert.ok(!engineTiles({ "spec-type": "none" }).includes("t-acc"))
  assert.ok(!engineTiles({}).includes("t-hit"))
})

test("llama.cpp spec label and engine version", () => {
  assert.equal(L.specLabel("llamacpp", { "spec-type": "draft-dflash" }), "DFlash")
  assert.equal(L.specLabel("llamacpp", { "spec-type": "draft-mtp,ngram-mod" }), "MTP + n-gram")
  assert.equal(L.specLabel("llamacpp", { "spec-type": "none" }), "")
  assert.equal(L.specLabel("llamacpp", {}), "")
  const server = { state: "ready", run: { engine: "llamacpp" } }
  const st = { server, setup: { llama: { version: "13516 (8f3abefc7)" }, ninferServe: { version: "1.0" } } }
  assert.equal(L.engineVersion(st, "llamacpp"), "llama.cpp 13516 (8f3abefc7)")
  assert.equal(L.engineVersion({ server, setup: {} }, "llamacpp"), "llama.cpp")
})

test("strictRetryText: one tool or the whole request (Stage 43)", () => {
  assert.equal(L.strictRetryText({ tool: "mcp__x__open", message: "no pattern" }),
    "The server does not take the tool mcp__x__open as strict; it is sent without strict until the next server start. The other tools stay strict.\nno pattern")
  assert.equal(L.strictRetryText({ message: "strict: bad" }), "The server rejected strict tool arguments; the request was resent without strict.\nstrict: bad")
  assert.equal(L.strictRetryText({}), "The server rejected strict tool arguments; the request was resent without strict.\n")
})

test("drafter and Image input picks per family", () => {
  assert.equal(L.defaultSpec("flashnext"), "mtp")
  assert.equal(L.defaultSpec("qwen35core"), "mtp")
  assert.equal(L.defaultSpec("museglimmer"), "dflash2")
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
  assert.equal(L.visionResidencyFix("museglimmer", "cpu"), "overlay")
  assert.equal(L.visionResidencyFix("museglimmer", "resident"), "")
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

test("liveDecode: one request", () => {
  const l = L.liveDecode()
  assert.equal(l.value(0), null)
  l.add({ type: "decode-live", id: 3, chunks: 10, tokS: 41.5 }, 1000)
  assert.deepEqual(l.value(1000), { tokS: 41.5, n: 1 })
  l.add({ id: 3, chunks: 30, tokS: 40 }, 1500)
  assert.deepEqual(l.value(1600), { tokS: 40, n: 1 })
})

test("liveDecode: two parallel requests are summed", () => {
  const l = L.liveDecode()
  l.add({ id: 1, tokS: 30 }, 0)
  l.add({ id: 2, tokS: 12.5 }, 100)
  assert.deepEqual(l.value(200), { tokS: 42.5, n: 2 })
  l.add({ id: 1, tokS: 28 }, 300)
  assert.deepEqual(l.value(400), { tokS: 40.5, n: 2 })
})

test("liveDecode: done drops the request", () => {
  const l = L.liveDecode()
  l.add({ id: 1, tokS: 30 }, 0)
  l.add({ id: 2, tokS: 20 }, 0)
  l.add({ id: 1, chunks: 99, tokS: 31.2, done: true }, 100)
  assert.deepEqual(l.value(100), { tokS: 20, n: 1 })
  l.add({ id: 2, tokS: 0, done: true }, 200)
  assert.equal(l.value(200), null)
  l.add({ id: 7, done: true }, 300) // unknown id
  assert.equal(l.value(300), null)
})

test("liveDecode: stale entries expire after 3 s without an update", () => {
  const l = L.liveDecode()
  l.add({ id: 1, tokS: 30 }, 0)
  l.add({ id: 2, tokS: 10 }, 2000)
  assert.deepEqual(l.value(L.LIVE_STALE_MS), { tokS: 40, n: 2 })
  assert.deepEqual(l.value(L.LIVE_STALE_MS + 1), { tokS: 10, n: 1 })
  assert.equal(l.value(2000 + L.LIVE_STALE_MS + 1), null)
  l.add({ id: 1, tokS: 25 }, 9000) // a stale id comes back
  assert.deepEqual(l.value(9000), { tokS: 25, n: 1 })
})

test("liveDecode: 0 tok/s entries are not counted", () => {
  const l = L.liveDecode()
  l.add({ id: 1, tokS: 0 }, 0)
  l.add({ id: 2 }, 0)
  l.add({ id: 3, tokS: "x" }, 0)
  l.add({ id: 4, tokS: -5 }, 0)
  assert.equal(l.value(0), null)
  l.add({ id: 5, tokS: 22 }, 0)
  assert.deepEqual(l.value(0), { tokS: 22, n: 1 })
  l.add({ id: 5, tokS: 0 }, 100) // dropped to 0: kept, not counted
  assert.equal(l.value(100), null)
  l.add(null, 0)
  l.add({ tokS: 9 }, 0) // no id
  assert.equal(l.value(100), null)
})

test("liveDecode: reset clears", () => {
  const l = L.liveDecode()
  l.add({ id: 1, tokS: 30 }, 0)
  l.reset()
  assert.equal(l.value(0), null)
})

test("decodeTile: live value, then the last request", () => {
  assert.deepEqual(L.decodeTile(null, undefined), { value: "–", unit: "" })
  assert.deepEqual(L.decodeTile(null, 0), { value: "–", unit: "" })
  assert.deepEqual(L.decodeTile(null, 41.26), { value: "41.3", unit: "tok/s" })
  assert.deepEqual(L.decodeTile({ tokS: 37.04, n: 1 }, 41.26), { value: "37", unit: "tok/s · live" })
  assert.deepEqual(L.decodeTile({ tokS: 80.55, n: 2 }, 41.26), { value: "80.6", unit: "tok/s · live ×2" })
  assert.deepEqual(L.decodeTile({ tokS: 12.3, n: 3 }, undefined), { value: "12.3", unit: "tok/s · live ×3" })
})

test("liveDecode: final value held until the request list grows", () => {
  const l = L.liveDecode()
  assert.equal(l.held(0, 0), null)
  l.add({ id: 1, tokS: 50 }, 0, 4)
  assert.equal(l.held(0, 4), null) // still live: nothing held
  l.add({ id: 1, done: true, tokS: 52.5 }, 100, 4)
  assert.equal(l.value(100), null)
  assert.equal(l.held(150, 4), 52.5)
  assert.equal(l.held(400, 4), 52.5)
  assert.equal(l.held(450, 5), null) // the "done" line arrived
  assert.equal(l.held(460, 4), null) // released for good
})

test("liveDecode: hold expires after 3 s", () => {
  const l = L.liveDecode()
  l.add({ id: 1, done: true, tokS: 30 }, 1000, 2)
  assert.equal(l.held(1000 + L.LIVE_STALE_MS, 2), 30)
  assert.equal(l.held(1001 + L.LIVE_STALE_MS, 2), null)
})

test("liveDecode: a new live request replaces the hold", () => {
  const l = L.liveDecode()
  l.add({ id: 1, done: true, tokS: 30 }, 0, 2)
  l.add({ id: 2, tokS: 0 }, 50, 2) // prefill: no value yet, hold stays
  assert.equal(l.held(60, 2), 30)
  l.add({ id: 2, tokS: 44 }, 100, 2)
  assert.equal(l.held(100, 2), null)
  assert.deepEqual(l.value(100), { tokS: 44, n: 1 })
  l.add({ id: 2, done: true, tokS: 45 }, 200, 2)
  assert.equal(l.held(250, 2), 45)
})

test("liveDecode: done with 0 tok/s holds nothing; reset clears the hold", () => {
  const l = L.liveDecode()
  l.add({ id: 1, tokS: 20 }, 0, 0)
  l.add({ id: 1, done: true, tokS: 0 }, 100, 0)
  assert.equal(l.held(100, 0), null)
  l.add({ id: 2, done: true }, 200, 0)
  assert.equal(l.held(200, 0), null)
  l.add({ id: 3, done: true, tokS: 33 }, 300, 0)
  assert.equal(l.held(300, 0), 33)
  l.reset()
  assert.equal(l.held(300, 0), null)
})

test("decodeTile: held final value shown as the last request", () => {
  const l = L.liveDecode()
  l.add({ id: 7, tokS: 50 }, 0, 1)
  l.add({ id: 7, done: true, tokS: 52 }, 100, 1)
  const last = (now, count, fallback) => l.held(now, count) ?? fallback
  assert.deepEqual(L.decodeTile(l.value(150), last(150, 1, 40)), { value: "52", unit: "tok/s" }) // previous was 40: no flash
  assert.deepEqual(L.decodeTile(l.value(300), last(300, 2, 52.1)), { value: "52.1", unit: "tok/s" })
})

test("decodeTile: from liveDecode, back to the last request when done", () => {
  const l = L.liveDecode()
  l.add({ id: 7, tokS: 50 }, 0)
  assert.deepEqual(L.decodeTile(l.value(0), 40), { value: "50", unit: "tok/s · live" })
  l.add({ id: 7, done: true, tokS: 52 }, 100)
  assert.deepEqual(L.decodeTile(l.value(100), 52), { value: "52", unit: "tok/s" })
})

test("memTile: GiB, free threshold, server part only with a value", () => {
  assert.deepEqual(L.memTile(), { value: "–", unit: "", sub: "", bad: false })
  assert.deepEqual(L.memTile(1024, 0), { value: "–", unit: "", sub: "", bad: false })
  assert.deepEqual(L.memTile(12595, 65459), { value: "12.3", unit: "/ 63.9 GiB", sub: ["51.6 GiB free"], bad: false })
  assert.deepEqual(L.memTile(12595, 65459, 8397), { value: "12.3", unit: "/ 63.9 GiB", sub: ["51.6 GiB free", "8.2 GiB server"], bad: false })
  assert.deepEqual(L.memTile(1000, 1000, 0).sub, ["0.0 GiB free", "0.0 GiB server"]) // 0 is a value
  // red below 5 % free: 10000 MiB total -> threshold 500 MiB
  assert.equal(L.memTile(9500, 10000).bad, false) // exactly 5 % free
  assert.equal(L.memTile(9501, 10000).bad, true)
  assert.deepEqual(L.memTile(10200, 10000).sub, ["0.0 GiB free"]) // used over total: no negative free
  assert.equal(L.MEM_LOW_FRAC, 0.05)
})

test("hostTiles: the run's samples only while a server runs", () => {
  const metrics = {
    vram: [{ usedMiB: 1024, totalMiB: 16384 }, { usedMiB: 14848, totalMiB: 16384 }],
    mem: [{ usedMiB: 10240, totalMiB: 32768 }, { usedMiB: 20480, totalMiB: 32768, serverMiB: 11264 }],
  }
  const host = { totalMiB: 32768, availMiB: 24576 }
  const run = L.hostTiles(metrics, { busy: true, host, freeMiB: 1500 })
  assert.deepEqual(run.vram, { value: "14.5", unit: "/ 16.0 GiB", sub: "1,536 MiB free", max: 16384, samples: metrics.vram })
  assert.deepEqual(run.mem, { value: "20.0", unit: "/ 32.0 GiB", sub: ["12.0 GiB free", "11.0 GiB server"], bad: false, max: 32768, samples: metrics.mem })
  // stopped / failed: nothing of the last run
  const off = L.hostTiles(metrics, { busy: false, host, freeMiB: 1500 })
  assert.deepEqual(off.vram, { value: "–", unit: "", sub: "sampled while a server runs", max: 0, samples: [] })
  assert.deepEqual(off.mem, { value: "8.0", unit: "/ 32.0 GiB", sub: ["24.0 GiB free"], bad: false, max: 0, samples: [] })
})

test("hostTiles: no samples yet, no data", () => {
  const none = { vram: [], mem: [] }
  assert.equal(L.hostTiles(none, { busy: true, freeMiB: 1234.6 }).vram.sub, "1,235 MiB free after start")
  assert.equal(L.hostTiles(none, { busy: true }).vram.sub, "")
  assert.equal(L.hostTiles(none, { busy: true, host: { totalMiB: 2048, availMiB: 1024 } }).mem.value, "1.0")
  assert.equal(L.hostTiles(undefined).mem.value, "–")
})

test("fmtEnergy and energyLine: Wh, then kWh; nothing without energy", () => {
  assert.equal(L.fmtEnergy(0), "0.0 Wh")
  assert.equal(L.fmtEnergy(12.44), "12.4 Wh")
  assert.equal(L.fmtEnergy(999.9), "999.9 Wh")
  assert.equal(L.fmtEnergy(999.96), "1.00 kWh")
  assert.equal(L.fmtEnergy(1234.5), "1.23 kWh")
  assert.equal(L.fmtEnergy(undefined), "0.0 Wh")
  assert.equal(L.energyLine({ energyWh: 31.02, requestEnergyWh: 12.41 }), "31.0 Wh total")
  assert.equal(L.energyLine({ energyWh: 0, requestEnergyWh: 0 }), "0.0 Wh total")
  assert.equal(L.energyLine({ requests: 3, promptTokens: 10 }), "")
  assert.equal(L.energyLine(null), "")
})

test("runGpu: the run's device, as started (Stage 39.8); the profile's without a run", () => {
  const gs = [{ index: 0, name: "A" }, { index: 1, name: "B" }]
  const p = (device) => ({ options: { device } })
  assert.equal(L.runGpu(gs, p(1), { options: { device: 0 } }).name, "A") // profile edited to 1 after the start
  assert.equal(L.runGpu(gs, p(0), { options: { device: 1 } }).name, "B")
  assert.equal(L.runGpu(gs, p(1), { options: {} }).name, "A") // started without device: 0
  assert.equal(L.runGpu(gs, p(1), {}).name, "B") // a run without options: the profile's
  assert.equal(L.runGpu(gs, p(1), undefined).name, "B")
})

test("runGpu: the profile's device, as gpu.Device in Go", () => {
  const gs = [{ index: 0, name: "A" }, { index: 1, name: "B", powerW: 20 }]
  const p = (device) => ({ options: device === undefined ? {} : { device } })
  assert.equal(L.runGpu(gs, null).name, "A")
  assert.equal(L.runGpu(gs, p()).name, "A")
  assert.equal(L.runGpu(gs, p(1)).name, "B")
  assert.equal(L.runGpu(gs, p("1")).name, "B")
  assert.equal(L.runGpu(gs, p("+1")).name, "B")
  assert.equal(L.runGpu(gs, p(" 1")).name, "A") // strconv.Atoi takes no spaces
  assert.equal(L.runGpu(gs, p(1.5)).name, "A") // not an integer: 0
  assert.equal(L.runGpu(gs, p("x")).name, "A")
  assert.equal(L.runGpu(gs, p(2)), null) // no such GPU
  assert.equal(L.runGpu(undefined, p(0)), null)
  // the power tile follows the run's GPU, not GPU 0
  assert.ok(L.powerTile([], { busy: false, gpu: L.runGpu(gs, p(1)) }))
  assert.equal(L.powerTile([], { busy: false, gpu: L.runGpu(gs, p(0)) }), null)
})

test("powerTile: only when the GPU reports power", () => {
  const vs = [
    { usedMiB: 1, totalMiB: 2, powerW: 100, powerLimitW: 300 },
    { usedMiB: 1, totalMiB: 2 }, // a reading without power: left out of the mean and chart
    { usedMiB: 1, totalMiB: 2, powerW: 250.4, powerLimitW: 300 },
  ]
  assert.deepEqual(L.powerTile(vs, { busy: true }), { value: "250", unit: "W", sub: ["limit 300 W", "mean 175 W"], samples: [vs[0], vs[2]], max: 300 })
  // the last sample decides while running; the GPU list until the first sample and when stopped
  assert.equal(L.powerTile([{ usedMiB: 1, totalMiB: 2 }], { busy: true, gpu: { powerW: 10 } }), null)
  assert.deepEqual(L.powerTile([], { busy: true, gpu: { powerW: 10 } }), { value: "–", unit: "", sub: "", samples: [], max: 0 })
  assert.equal(L.powerTile([], { busy: true, gpu: { name: "Laptop" } }), null)
  assert.deepEqual(L.powerTile(vs, { busy: false, gpu: { powerW: 10, powerLimitW: 300 } }), { value: "–", unit: "", sub: "sampled while a server runs", samples: [], max: 0 })
  assert.equal(L.powerTile(vs, { busy: false, gpu: { name: "Laptop" } }), null)
  assert.equal(L.powerTile(vs, { busy: false }), null)
  // no limit: no limit text, the chart scales to the highest point
  const nl = L.powerTile([{ powerW: 50 }, { powerW: 100 }], { busy: true })
  assert.deepEqual(nl.sub, ["mean 75 W"])
  assert.ok(Math.abs(nl.max - 110) < 1e-9)
  // hostTiles carries it
  assert.equal(L.hostTiles({ vram: vs, mem: [] }, { busy: true }).power.value, "250")
  assert.equal(L.hostTiles({ vram: [{ usedMiB: 1, totalMiB: 2 }], mem: [] }, { busy: true }).power, null)
})

test("prefillStats: null without a qualifying request", () => {
  assert.equal(L.MIN_PREFILL_TOKENS, 512)
  assert.equal(L.prefillStats(), null)
  assert.equal(L.prefillStats([]), null)
  assert.equal(L.prefillStats([{ decodeTokS: 50 }]), null) // no prefill fields
  assert.equal(L.prefillStats([{ prefillTokS: 900, promptTokens: 511 }]), null)
  assert.equal(L.prefillStats([{ prefillTokS: 900, promptTokens: 32000, cachedTokens: 31489 }]), null) // 511 uncached
  assert.equal(L.prefillStats([{ prefillTokS: 0, promptTokens: 4096 }, { promptTokens: 4096 }]), null)
})

test("prefillStats: at the threshold, no time field", () => {
  const want = { last: 900, mean: 900, firstMs: null }
  assert.deepEqual(L.prefillStats([{ prefillTokS: 900, promptTokens: 512 }]), { ...want, promptTokens: 512 })
  assert.deepEqual(L.prefillStats([{ prefillTokS: 900, promptTokens: 32000, cachedTokens: 31488 }]), { ...want, promptTokens: 32000 })
})

test("prefillStats: several requests, others skipped", () => {
  const reqs = [
    { prefillTokS: 1000, promptTokens: 1000, ttftMs: 1000 },
    { prefillTokS: 50, promptTokens: 20, ttftMs: 15 },
    { prefillTokS: 2000, promptTokens: 4000, ttftMs: 2000 },
    { prefillTokS: 3000, promptTokens: 9000, cachedTokens: 3000, ttftMs: 2100 },
    { promptTokens: 9000, cachedTokens: 9000, ttftMs: 5 }, // all cached: the previous one stays last
  ]
  assert.deepEqual(L.prefillStats(reqs), { last: 3000, mean: 2000, promptTokens: 9000, firstMs: 2100 })
})

test("prefillStats: firstMs is prefill ms (Basalt), else TTFT (ninfer)", () => {
  const basalt = { prefillTokS: 2615, promptTokens: 2036, ttftMs: 400, prefillMs: 800 }
  const ninfer = { prefillTokS: 1160, promptTokens: 2040, ttftMs: 1750 }
  assert.equal(L.prefillStats([basalt]).firstMs, 800)
  assert.equal(L.prefillStats([ninfer]).firstMs, 1750)
})

test("prefillTile: strings for both engines, parts without data, nothing qualifying", () => {
  const none = { value: "–", unit: "", sub: "needs a prompt ≥ 512 new tokens" }
  assert.deepEqual(L.prefillTile([]), none)
  assert.deepEqual(L.prefillTile([{ prefillTokS: 900, promptTokens: 30, ttftMs: 20 }]), none)
  const ninfer = [{ prefillTokS: 1589.6, promptTokens: 2040, ttftMs: 1300 }, { prefillTokS: 1850.4, promptTokens: 32005, ttftMs: 17300 }]
  assert.deepEqual(L.prefillTile(ninfer), { value: "1,850", unit: "tok/s", sub: ["mean 1,720 tok/s", "32K / 17.3 s"] })
  const basalt = [{ prefillTokS: 2615, promptTokens: 2036, ttftMs: 400, prefillMs: 800 }]
  assert.deepEqual(L.prefillTile(basalt), { value: "2,615", unit: "tok/s", sub: ["mean 2,615 tok/s", "2K / 0.8 s"] })
  const sub = (promptTokens) => L.prefillTile([{ prefillTokS: 900, promptTokens }]).sub
  assert.deepEqual(sub(600), ["mean 900 tok/s", "600 prompt"]) // no time
  assert.deepEqual(sub(1540), ["mean 900 tok/s", "1.5K prompt"])
})

// Stage 29, 30: tile charts over a fixed time window
const C0 = Date.parse("2026-12-07T10:00:00Z")
const at = (ms, s = {}) => ({ at: new Date(C0 + ms).toISOString(), ...s })
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-6, `${a} != ${b}`)
const value = (s) => s.v

test("request parts: rates weigh by tokens, no data is null, 0 % is not", () => {
  const P = L.REQUEST_PARTS
  assert.deepEqual([P.decode({ decodeTokS: 100, outputTokens: 500 }), P.decode({ decodeTokS: 50 }), P.decode({ outputTokens: 5 })], [[500, 5], [1, 1 / 50], null])
  assert.deepEqual(P.prefill({ prefillTokS: 1000, promptTokens: 3000, cachedTokens: 1000 }), [2000, 2])
  assert.equal(P.prefill({ prefillTokS: 900, promptTokens: 3000, cachedTokens: 2900 }), null)
  assert.deepEqual([P.accept({ specDrafted: 200, specAccepted: 50 }), P.accept({})], [[5000, 200], null])
  assert.deepEqual(P.accept({ specDrafted: 10 }), [0, 10]) // the API omits specAccepted 0
  for (const [f, k] of [[P.acceptBasalt, "acceptPct"], [P.expertHit, "expertHitPct"]]) assert.deepEqual([f({ [k]: 40 }), f({ [k]: 0 }), f({})], [[40, 1], [0, 1], null])
})

test("timeLine: x by time, newest at the right edge, 5 min window", () => {
  const s = [at(0, { v: 1 }), at(3000, { v: 2 })]
  assert.deepEqual(L.timeLine(s, { value }), [{ x: 99, v: 1 }, { x: 100, v: 2 }]) // 3 s of 5 min = 1 %
  // one more sample only shifts the older ones
  assert.deepEqual(L.timeLine([...s, at(6000, { v: 3 })], { value }), [{ x: 98, v: 1 }, { x: 99, v: 2 }, { x: 100, v: 3 }])
  const full = L.timeLine(Array.from({ length: 400 }, (_, i) => at(i * 2000, { v: i })), { value })
  assert.equal(full.length, 151) // 5 min in 2 s steps, both ends
  assert.deepEqual([full[0], full.at(-1)], [{ x: 0, v: 249 }, { x: 100, v: 399 }])
  for (const x of [undefined, [], [at(0)], [at(0), at(300001)]]) assert.equal(L.timeLine(x, { value }), null)
})

const dec = (ms, decodeTokS, outputTokens = 500) => at(ms, { decodeTokS, outputTokens })
const trend = (s, end = 0) => L.trendLine(s, { end: C0 + end, parts: L.REQUEST_PARTS.decode })
const maxStep = (p) => Math.max(...p.slice(1).map((q, i) => Math.abs(q.v - p[i].v)))

test("trendLine: reaches the right edge while the next request runs", () => {
  const one = trend([dec(-150000, 80)])
  assert.deepEqual([one[0].x, one.at(-1).x], [50, 100]) // from the first request on
  for (const p of one) near(p.v, 80)
  const idle = trend([dec(-900000, 60), dec(-890000, 60)]) // all older than the window
  assert.deepEqual([idle[0].x, idle.at(-1).x], [0, 100])
  for (const p of idle) near(p.v, 60)
  // held: after the last request the value does not move as time passes
  const s = [dec(-200000, 100), dec(-160000, 50), dec(-120000, 90)]
  near(trend(s).at(-1).v, trend(s, 400000).at(-1).v)
})

test("trendLine: averaged, a short slow reply hardly counts, a slowdown shows", () => {
  const steady = Array.from({ length: 30 }, (_, i) => dec(-i * 10000, i % 2 ? 80 : 120)).reverse()
  for (const p of trend(steady)) assert.ok(Math.abs(p.v - 96) < 4, String(p.v)) // Σ tokens / Σ time
  const short = trend([dec(-200000, 100), dec(-190000, 10, 5), dec(-180000, 100), dec(-60000, 100)])
  for (const p of short) assert.ok(p.v > 93, String(p.v))
  const slower = trend(Array.from({ length: 30 }, (_, i) => dec(-290000 + i * 10000, 150 - i * 3)))
  for (let i = 1; i < slower.length; i++) assert.ok(slower[i].v <= slower[i - 1].v + 1e-9)
  assert.ok(slower[0].v > 130 && slower.at(-1).v < 85)
  // a drop from 120 to 60 is a slope, not an edge
  const drop = trend(Array.from({ length: 30 }, (_, i) => dec(-290000 + i * 10000, i < 15 ? 120 : 60)))
  assert.ok(maxStep(drop) < 6, String(maxStep(drop)))
  // a slow minute (120 -> 60 -> 120) is not averaged away
  const dip = trend(Array.from({ length: 30 }, (_, i) => dec(-290000 + i * 10000, i >= 12 && i < 18 ? 60 : 120)))
  assert.ok(Math.min(...dip.map((p) => p.v)) < 70)
})

test("trendLine: no data, requests without the value or after end", () => {
  for (const s of [undefined, [], [at(-1000)], [dec(1, 50)]]) assert.equal(trend(s), null)
  for (const p of trend([dec(-100000, 70), at(-50000)])) near(p.v, 70)
})

test("rateLine: smooth requests per minute up to now", () => {
  const rate = (s, end = 0) => L.rateLine(s, { end: C0 + end })
  const steady = rate(Array.from({ length: 80 }, (_, i) => at(-790000 + i * 10000))) // 6 per minute
  assert.deepEqual([steady[0].x, steady.at(-1).x], [0, 100])
  for (const p of steady) assert.ok(Math.abs(p.v - 6) < 0.7, String(p.v))
  // bursts with a pause: no steps
  const burst = [-250000, -248000, -240000, -235000, -120000, -118000, -60000, -20000].map((t) => at(t))
  assert.ok(maxStep(rate(burst)) < 0.4, String(maxStep(rate(burst))))
  assert.ok(rate(burst, 600000).every((p) => p.v < 1e-3)) // idle: back to 0
  assert.equal(rate([at(-150000)])[0].x, 50) // nothing before the first request
  for (const s of [undefined, [], [at(1)]]) assert.equal(rate(s), null)
})

// ---------- Monitor tile groups (Stage 27.1) ----------
const T0 = Date.parse("2026-12-06T12:00:00Z")
const groupCtx = {
  now: T0 + 72 * 60000,
  gpus: [{ index: 0, name: "NVIDIA GeForce RTX 5070 Ti", totalMiB: 16303 }],
  profiles: [
    { id: "q", name: "qwen4-dspark", model: "Qwen4-30B.ninfer", options: { spec: "dspark" } },
    { id: "plain", name: "plain", model: "Qwen4-30B.ninfer", options: { spec: "none" } },
    { id: "dflt", name: "dflt", model: "Qwen4-30B.ninfer" },
    { id: "b", name: "inkling-basalt", model: "inkling-2.basalt", options: { drafter: "dflash2" } },
    { id: "b0", name: "b0", model: "inkling-2.basalt", options: { spec: 0, drafter: "mtp" } },
    { id: "b4", name: "b4", model: "inkling-2.basalt", options: { spec: 4 } },
  ],
}
const groupStatus = (state, run, lastError) => ({
  server: { state, ...(run ? { run: { startedAt: "2026-12-06T11:59:00Z", ...run } } : {}), ...(lastError ? { lastError } : {}) },
  proxy: { listening: true, url: "http://127.0.0.1:8080/v1" },
  host: { totalMiB: 65331, availMiB: 40000 },
})
const readyRun = (profileId, engine) => groupStatus("ready", { profileId, engine, readyAt: "2026-12-06T12:00:00Z" })
const noHead = { state: "", bad: false, engine: "", profile: "", model: "", moe: "", spec: "", status: "", details: "", lastRun: "" }

test("monitorGroups: ninfer with spec, all three groups", () => {
  assert.deepEqual(L.monitorGroups(readyRun("q", "ninfer"), groupCtx), [
    {
      id: "engine",
      title: "Engine",
      head: { ...noHead, state: "ready", engine: "ninfer", profile: "qwen4-dspark", model: "Qwen4-30B.ninfer", spec: "DSpark", status: "Ready · up 1h 12m" },
      tiles: ["t-tok", "t-prefill", "t-acc", "t-ctx"],
    },
    { id: "host", title: "Host", head: { details: "RTX 5070 Ti · 63.8 GiB RAM" }, tiles: ["t-vram", "t-mem"] },
    {
      id: "clients",
      title: "Clients",
      head: { url: "http://127.0.0.1:8080/v1", listening: true, off: false, run: "this run" },
      tiles: ["t-req", "t-tokens", "t-tools", "t-fails", "t-upstream"],
    },
  ])
})

test("monitorGroups: Power tile in Host only with power", () => {
  assert.deepEqual(L.monitorGroups(readyRun("q", "ninfer"), { ...groupCtx, power: true })[1].tiles, ["t-vram", "t-mem", "t-power"])
  assert.deepEqual(L.monitorGroups(readyRun("q", "ninfer"), { ...groupCtx, power: false })[1].tiles, ["t-vram", "t-mem"])
})

test("monitorGroups: ninfer with spec off drops Draft acceptance, engine default keeps it", () => {
  const off = L.monitorGroups(readyRun("plain", "ninfer"), groupCtx)[0]
  assert.equal(off.head.spec, "")
  assert.deepEqual(off.tiles, ["t-tok", "t-prefill", "t-ctx"])
  const dflt = L.monitorGroups(readyRun("dflt", "ninfer"), groupCtx)[0]
  assert.equal(dflt.head.spec, "")
  assert.deepEqual(dflt.tiles, ["t-tok", "t-prefill", "t-acc", "t-ctx"])
})

// a ready run with more run fields (moe, lastExpertHitPct)
const readyRunWith = (profileId, engine, more) => groupStatus("ready", { profileId, engine, readyAt: "2026-12-06T12:00:00Z", ...more })

test("monitorGroups: Basalt adds Expert cache hit (MoE) and RAM warnings", () => {
  const g = L.monitorGroups(readyRunWith("b", "basalt", { moe: true }), groupCtx)[0]
  assert.equal(g.head.engine, "basalt")
  assert.equal(g.head.spec, "DFlash 2")
  assert.deepEqual(g.tiles, ["t-tok", "t-prefill", "t-acc", "t-hit", "t-ctx", "t-warn"])
  const off = L.monitorGroups(readyRunWith("b0", undefined, { moe: true }), groupCtx)[0] // engine from the model file
  assert.equal(off.head.engine, "basalt")
  assert.equal(off.head.spec, "")
  assert.deepEqual(off.tiles, ["t-tok", "t-prefill", "t-hit", "t-ctx", "t-warn"])
  assert.equal(L.monitorGroups(readyRun("b4", "basalt"), groupCtx)[0].head.spec, "spec 4")
})

// Stage 39.3: Expert cache hit by engine × MoE / dense / unknown; the badge only while a server runs.
test("monitorGroups: Expert cache hit by engine and MoE / dense / unknown", () => {
  const tiles = (id, engine, more) => L.monitorGroups(readyRunWith(id, engine, more), groupCtx)[0].tiles
  const has = (id, engine, more) => tiles(id, engine, more).includes("t-hit")
  for (const [id, engine] of [["b", "basalt"], ["q", "ninfer"], ["q", "llamacpp"]]) {
    const basalt = engine === "basalt"
    assert.equal(has(id, engine, { moe: true }), basalt, `${engine} MoE`)
    assert.equal(has(id, engine, { moe: false }), false, `${engine} dense`)
    assert.equal(has(id, engine, { moe: false, lastExpertHitPct: 90 }), false, `${engine} dense with a value`)
    assert.equal(has(id, engine, {}), false, `${engine} unknown without a value`)
    assert.equal(has(id, engine, { lastExpertHitPct: 0 }), basalt, `${engine} unknown with a value`)
  }
  // dense Basalt: RAM warnings and Draft acceptance stay
  assert.deepEqual(tiles("b", "basalt", { moe: false }), ["t-tok", "t-prefill", "t-acc", "t-ctx", "t-warn"])
  assert.deepEqual(tiles("b0", "basalt", { moe: false }), ["t-tok", "t-prefill", "t-ctx", "t-warn"])
  // stopped: the last run's model decides, tiles dimmed by the page
  const stopped = (moe) => L.monitorGroups(groupStatus("stopped", { profileId: "b", engine: "basalt", moe }), groupCtx)[0]
  assert.ok(stopped(true).tiles.includes("t-hit"))
  assert.ok(!stopped(false).tiles.includes("t-hit"))
})

test("moeLabel: MoE, dense, none when unknown (Stage 39.6 profile cards, 39.3 head)", () => {
  assert.equal(L.moeLabel(true), "MoE")
  assert.equal(L.moeLabel(false), "dense")
  assert.equal(L.moeLabel(undefined), "")
  assert.equal(L.moeLabel(null), "")
})

test("monitorGroups: the head names the run's model file, the profile's when the run has none", () => {
  const model = (run) => L.monitorGroups(readyRunWith("q", "ninfer", run), groupCtx)[0].head.model
  assert.equal(model({ model: "Old-dense.ninfer", moe: false }), "Old-dense.ninfer") // profile now names Qwen4-30B.ninfer
  assert.equal(model({}), "Qwen4-30B.ninfer")
})

// Stage 39.7: spec badge and Draft acceptance follow the options the run started with.
test("monitorGroups: spec badge and Draft acceptance follow the run's options", () => {
  const g = (id, engine, options) => L.monitorGroups(readyRunWith(id, engine, options ? { options } : {}), groupCtx)[0]
  // profile "q" now has spec dspark; the run started with spec none
  const offRun = g("q", "ninfer", { spec: "none" })
  assert.equal(offRun.head.spec, "")
  assert.ok(!offRun.tiles.includes("t-acc"))
  // profile "plain" now has spec none; the run started with dspark
  const onRun = g("plain", "ninfer", { spec: "dspark" })
  assert.equal(onRun.head.spec, "DSpark")
  assert.ok(onRun.tiles.includes("t-acc"))
  // Basalt: profile "b0" now has spec 0; the run started with drafter dflash2
  const b = g("b0", "basalt", { drafter: "dflash2" })
  assert.equal(b.head.spec, "DFlash 2")
  assert.ok(b.tiles.includes("t-acc"))
  // llama.cpp: started without a drafter
  const l = g("q", "llamacpp", { "ctx-size": 32768 })
  assert.equal(l.head.spec, "")
  assert.ok(!l.tiles.includes("t-acc"))
  // started with no options at all: not the profile's (which now has dspark)
  const none = g("q", "ninfer", {})
  assert.equal(none.head.spec, "")
  assert.ok(none.tiles.includes("t-acc")) // ninfer's default drafting is not "off"
  assert.equal(g("q", "llamacpp", {}).head.spec, "")
  assert.ok(!g("q", "llamacpp", {}).tiles.includes("t-acc"))
  // no run options: the profile's
  assert.equal(g("q", "ninfer").head.spec, "DSpark")
  assert.equal(g("b0", "basalt").head.spec, "")
})

test("monitorGroups: MoE / dense badge in the Engine head, all engines, only while a server runs", () => {
  const moe = (state, engine, m) => L.monitorGroups(groupStatus(state, { profileId: "q", engine, moe: m }), groupCtx)[0].head.moe
  for (const engine of ["ninfer", "basalt", "llamacpp"]) {
    for (const state of ["starting", "ready", "stopping"]) {
      assert.equal(moe(state, engine, true), "MoE")
      assert.equal(moe(state, engine, false), "dense")
      assert.equal(moe(state, engine, undefined), "")
    }
    assert.equal(moe("stopped", engine, true), "")
    assert.equal(moe("failed", engine, false), "")
  }
})

test("monitorGroups: starting and stopping", () => {
  const head = (state, run, now) => L.monitorGroups(groupStatus(state, { profileId: "b", engine: "basalt", ...run }), { ...groupCtx, now })[0].head
  assert.equal(head("starting", { step: "preparing Python" }, T0 - 48000).status, "Starting · preparing Python · 12s")
  assert.equal(head("starting", {}, T0 + 60000).status, "Starting · 2m")
  assert.equal(head("stopping", {}, T0).status, "Stopping")
  assert.equal(head("stopping", {}, T0).profile, "inkling-basalt")
})

test("monitorGroups: stopped, with and without a last run", () => {
  const [e, , c] = L.monitorGroups(groupStatus("stopped", { profileId: "q", engine: "ninfer" }), groupCtx)
  assert.deepEqual(e.head, { ...noHead, state: "stopped", details: "not running", lastRun: "qwen4-dspark" })
  assert.equal(c.head.run, "last run")
  const gone = L.monitorGroups(groupStatus("stopped", { profileId: "deleted", engine: "ninfer" }), groupCtx)
  assert.equal(gone[0].head.lastRun, "deleted") // the id when the profile is gone
  const [e0, , c0] = L.monitorGroups(groupStatus("stopped"), groupCtx)
  assert.deepEqual(e0.head, { ...noHead, state: "stopped", details: "not running" })
  assert.equal(c0.head.run, "")
})

test("monitorGroups: failed shows the failure text", () => {
  const [e, , c] = L.monitorGroups(groupStatus("failed", { profileId: "q", engine: "ninfer" }, { kind: "oom", message: "out of GPU memory" }), groupCtx)
  assert.deepEqual(e.head, { ...noHead, state: "failed", bad: true, status: "Failed", details: "oom: out of GPU memory" })
  assert.equal(c.head.run, "last run")
})

test("monitorGroups: host head without a GPU name or RAM; no status yet", () => {
  const st = readyRun("q", "ninfer")
  const host = (s, gpus) => L.monitorGroups(s, { ...groupCtx, gpus })[1].head.details
  assert.equal(host(st, []), "63.8 GiB RAM")
  assert.equal(host(st, null), "63.8 GiB RAM")
  assert.equal(host({ ...st, host: undefined }, groupCtx.gpus), "RTX 5070 Ti")
  assert.equal(host({ ...st, host: undefined }, []), "")
  const none = L.monitorGroups(null)
  assert.deepEqual(none.map((g) => g.id), ["engine", "host", "clients"])
  assert.deepEqual(none[0].head, noHead)
})

test("proxyOff: switched off, not a listen error", () => {
  const st = (autostartProxy, listening) => ({ settings: { autostartProxy }, proxy: { listening, url: "u" } })
  assert.equal(L.proxyOff(st(false, false)), true)
  assert.equal(L.proxyOff(st(true, false)), false)
  assert.equal(L.proxyOff(st(true, true)), false)
  assert.equal(L.proxyOff(null), false)
  assert.equal(L.monitorGroups({ server: { state: "stopped" }, ...st(false, false) })[2].head.off, true)
})

test("invalidSettings: ranges, duplicates, not a number", () => {
  const ok = { proxyPort: "8080", serverPort: "8081", uiPort: "8090", startupTimeoutSec: "120", failuresKeep: "0" }
  const keys = (patch) => L.invalidSettings({ ...ok, ...patch }).map((x) => x.key)
  assert.deepEqual(keys({}), [])
  assert.deepEqual(keys({ proxyPort: "0" }), ["proxyPort"])
  assert.deepEqual(keys({ uiPort: "65536", serverPort: "" }), ["serverPort", "uiPort"])
  assert.deepEqual(keys({ startupTimeoutSec: "0", failuresKeep: "-1" }), ["startupTimeoutSec", "failuresKeep"])
  assert.deepEqual(keys({ startupTimeoutSec: "1.5", failuresKeep: "" }), ["startupTimeoutSec", "failuresKeep"])
  assert.deepEqual(L.invalidSettings({ ...ok, uiPort: "8080" }), [{ key: "uiPort", message: "UI port must differ from Proxy port" }])
})

test("engineVersion shows only while a server runs", () => {
  const st = (state, run = { profileId: "p" }) => ({
    server: { state, run },
    setup: { ninferServe: { version: "2026-12-10.1" }, basalt: { version: "0.7.1" } },
  })
  assert.equal(L.engineVersion(st("stopped", null), "ninfer"), "")
  assert.equal(L.engineVersion(st("stopped"), "ninfer"), "") // last run kept after a stop
  assert.equal(L.engineVersion(st("failed"), "ninfer"), "")
  assert.equal(L.engineVersion(st("starting"), "ninfer"), "ninfer-serve 2026-12-10.1")
  assert.equal(L.engineVersion(st("ready"), "basalt"), "Basalt 0.7.1")
  assert.equal(L.engineVersion(st("stopping"), "ninfer"), "ninfer-serve 2026-12-10.1")
  const nov = st("ready")
  nov.setup = { ninferServe: {} }
  assert.equal(L.engineVersion(nov, "ninfer"), "ninfer-serve")
  assert.equal(L.engineVersion(nov, "basalt"), "Basalt")
  assert.equal(L.engineVersion(null, "ninfer"), "")
})

test("startWithWindowsHint: only when the Run value starts another exe", () => {
  assert.equal(L.startWithWindowsHint(null), "")
  assert.equal(L.startWithWindowsHint({ startWithWindows: false, startWithWindowsOther: false }), "")
  assert.equal(L.startWithWindowsHint({ startWithWindows: true, startWithWindowsCommand: '"C:\\a\\infer-hub.exe"', startWithWindowsOther: false }), "")
  assert.equal(L.startWithWindowsHint({ startWithWindows: true, startWithWindowsCommand: '"D:\\old\\infer-hub.exe"', startWithWindowsOther: true }),
    'Now starts another copy: "D:\\old\\infer-hub.exe". Save to start this one instead.')
})

test("startWithWindowsHint: a Run entry that is not text", () => {
  assert.equal(L.startWithWindowsHint({ startWithWindows: true, startWithWindowsCommand: "", startWithWindowsOther: true }),
    "The Run entry is not a command line. Save to start this copy instead.")
})

test("startupField: Save sends startWithWindows only when the state is known", () => {
  const f = L.startupField()
  assert.deepEqual(f.patch(false), {}) // never loaded
  const a = f.begin()
  assert.deepEqual(f.patch(false), {}) // load pending: an unchecked box must not delete the entry
  assert.equal(f.loaded(a), true)
  assert.deepEqual(f.patch(true), { startWithWindows: true })
  // failed load: unknown again
  f.begin()
  assert.deepEqual(f.patch(false), {})
  // a click while loading wins over the late answer
  const b = f.begin()
  f.touched()
  assert.deepEqual(f.patch(false), { startWithWindows: false })
  assert.equal(f.loaded(b), false)
  // an older load's answer is dropped
  const c = f.begin()
  const d = f.begin()
  assert.equal(f.loaded(c), false)
  assert.deepEqual(f.patch(true), {})
  assert.equal(f.loaded(d), true)
})

test("rescanMessage leaves new models to the new-models banner", () => {
  assert.equal(L.rescanMessage({ models: [{}, {}], created: ["a-default"] }), null)
  assert.equal(L.rescanMessage({ models: [{}, {}], created: [] }), "2 model file(s), nothing new.")
  assert.equal(L.rescanMessage({ models: [] }), "0 model file(s), nothing new.")
})

test("pythonMethod names the requirements file and installer (Stage 37.6)", () => {
  assert.equal(L.pythonMethod("uv"), "uv.lock · uv")
  assert.equal(L.pythonMethod("pip-pyproject"), "pyproject.toml · pip")
  assert.equal(L.pythonMethod("pip-requirements"), "requirements.txt · pip")
  assert.equal(L.pythonMethod(""), "requirements.txt · pip")
  assert.equal(L.pythonMethod(undefined), "requirements.txt · pip")
})

test("pythonRequirementsTitle names the runner environment's file (Stage 37.6)", () => {
  assert.equal(
    L.pythonRequirementsTitle({ pythonSource: "runner", pythonRequirements: "C:\\b\\uv.lock" }),
    "Python environment made from C:\\b\\uv.lock",
  )
  assert.equal(L.pythonRequirementsTitle({ pythonSource: "install", pythonRequirements: "x" }), "")
  assert.equal(L.pythonRequirementsTitle({ pythonSource: "runner" }), "")
  assert.equal(L.pythonRequirementsTitle(undefined), "")
})

// Stage 33.3: options come back as they were stored; an option set twice is an error.
test("fieldLocked: an unmet requirement locks only an empty field the user is not in", () => {
  assert.equal(L.fieldLocked(false, "", false), true)
  assert.equal(L.fieldLocked(false, "", true), false) // cleared to type a new value
  assert.equal(L.fieldLocked(false, "8", false), false) // a stored value stays editable
  assert.equal(L.fieldLocked(true, "", false), false)
})

test("mergeRows and keepStored: stored values keep their type, a name set twice is an error", () => {
  const stored = { "ple-io": "direct", port_text: "8", vision: true, n: 5 }
  const rows = [{ k: "--ple-io", v: "direct" }, { k: "port_text", v: "8" }, { k: "n", v: "6" }, { k: " ", v: "x" }, { k: "engine.x", v: "true" }]
  assert.deepEqual(L.mergeRows({ kv: "int8" }, rows, stored), { options: { kv: "int8", "ple-io": "direct", port_text: "8", n: 6, "engine.x": true }, error: "", left: [{ k: " ", v: "x" }] })
  assert.equal(L.keepStored(true, "true", (t) => t), true) // a list field: true stored for an enum
  assert.equal(L.keepStored(true, "off", (t) => t), "off")
  assert.equal(L.keepStored(undefined, " 7 "), 7)
  const twice = L.mergeRows({ kv: "int8" }, [{ k: "kv", v: "fp8" }, { k: "a", v: "1" }, { k: "a", v: "2" }], {})
  assert.deepEqual(twice, { options: { kv: "int8", a: 1 }, error: 'option "kv" is set twice', left: [{ k: "kv", v: "fp8" }, { k: "a", v: "2" }] })
})

test("firstOf: the first message and the count of the others", () => {
  assert.equal(L.firstOf([]), "")
  assert.equal(L.firstOf(undefined), "")
  assert.equal(L.firstOf(["a"]), "a")
  assert.equal(L.firstOf(["a", "b", "c"]), "a (+2 more)")
})

// Stage 34: the Sampling section (SPEC §3.7, §5.1).
test("sampling options are fields of their own section", () => {
  for (const [eng, temp] of Object.entries({ ninfer: "temperature", basalt: "temperature", llamacpp: "temp" })) {
    assert.equal(L.sectionEntries(CATALOGS[eng], "sampling")[0].key, temp)
    // options a profile already has (Custom options before) become fields
    const { fields, free } = L.splitOptions({ [temp]: 0.6, foo: 1 }, L.fieldKeys(CATALOGS[eng], eng))
    assert.deepEqual(fields, { [temp]: 0.6 })
    assert.deepEqual(free, [{ k: "foo", v: "1" }])
  }
})

test("samplingChanged: only a value other than the model's counts; empty = the model's", () => {
  for (const [text, model, want] of [
    ["0.95", 0.95, false], ["0.950", 0.95, false], [" 20 ", 20, false], ["", 20, false], ["  ", undefined, false], [undefined, 1, false],
    ["0.9", 0.95, true], ["0", 1, true], ["0", undefined, true], ["0", 0, false], ["hot", 1, true],
  ]) assert.equal(L.samplingChanged(text, model), want, `${text} / ${model}`)
})

test("samplingSummary and rangeText", () => {
  assert.equal(L.samplingSummary([{ key: "temperature", text: "0.6", model: 1 }, { key: "top-p", text: "0.95", model: 0.95 }, { key: "seed", text: " 7", model: undefined }]), "temperature 0.6, seed 7")
  assert.equal(L.samplingSummary([{ key: "top-k", text: "20", model: 20 }]), "")
  assert.equal(L.rangeText({ min: 0, max: 1 }), "0..1")
  assert.equal(L.rangeText({ min: 0, max: 1, exclMin: true }), "> 0, <= 1")
  assert.equal(L.rangeText({ min: 0, exclMin: true }), "> 0")
  assert.equal(L.rangeText({ min: 0, auto: true, words: ["all"] }), ">= 0 or all or auto")
  assert.equal(L.rangeText({}), "")
})

test("typedNumber: number fields take .5 and 1e-3; words and other text stay", () => {
  for (const [raw, want] of [[".5", 0.5], [" -.5 ", -0.5], ["5.", 5], ["1e-3", 0.001], ["1E3", 1000], ["+2", 2], ["0.95", 0.95], ["7", 7],
    ["auto", "auto"], ["all", "all"], ["true", true], ["1e999", "1e999"], [".", "."], ["0x10", "0x10"], ["1,5", "1,5"], ["e3", "e3"]])
    assert.equal(L.typedNumber(raw), want, raw)
  assert.equal(L.typedOption(".5"), ".5") // a Custom options row keeps text as it is
  assert.equal(L.samplingChanged(".95", 0.95), false)
  assert.equal(L.samplingChanged("0x14", 20), true)
})

test("mergeRows: rows the options do not hold are given back", () => {
  const r = L.mergeRows({ kv: "int8" }, [{ k: "kv", v: "fp8" }, { k: "", v: "x" }, { k: "", v: "" }, { k: "a", v: "1" }], {})
  assert.deepEqual(r.options, { kv: "int8", a: 1 })
  assert.deepEqual(r.left, [{ k: "kv", v: "fp8" }, { k: "", v: "x" }])
})

test("tunerForm: by engine, kind and drafter (Stage 41)", () => {
  const values = (p) => L.tunerForm(p).targets.map((t) => t.value)
  assert.deepEqual(values({ engine: "ninfer", tune: { drafter: true } }), ["fast", "max-context", ""])
  assert.deepEqual(values({ engine: "basalt", moe: false, tune: { drafter: true } }), ["fast", "max-context", ""])
  assert.deepEqual(values({ engine: "llamacpp", moe: false, tune: {} }), ["max-context", ""])
  assert.deepEqual(values({ engine: "basalt" }), ["fast", "max-context", ""]) // no model file: the form, which cannot start
  assert.deepEqual(values(undefined), ["fast", "max-context", ""])
  const moe = L.tunerForm({ engine: "basalt", moe: true, tune: { why: "the experts take the VRAM" } })
  assert.deepEqual(moe.targets, [])
  assert.match(moe.why, /does not work with this model: the experts take the VRAM\. Set Context directly/)
  assert.equal(L.tunerForm({ tune: { note: "n" } }).note, "n")
})

test("tunerProbeText and tunerSpecOff", () => {
  const f = String
  assert.equal(L.tunerProbeText({ context: 16384, ok: true, freeMiB: 900, ms: 6500 }, f), "    16384 tokens  fits  (900 MiB free, 6.5 s)")
  assert.equal(L.tunerProbeText({ context: 16384, ok: true, ms: 100 }, f), "    16384 tokens  fits  (? MiB free, 0.1 s)")
  assert.equal(L.tunerProbeText({ context: 131072, shortMiB: 592, ms: 5200 }, f), "   131072 tokens  too big (592 MiB short) (5.2 s)")
  assert.match(L.tunerProbeText({ context: 1, atRequest: true, ms: 1 }, f), /first prompt runs out of memory/)
  assert.deepEqual(["none", "0", 0, "1", "", "8", "dspark"].map(L.tunerSpecOff), [true, true, true, true, false, false, false])
})
