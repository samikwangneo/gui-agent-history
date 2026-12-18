const pptxgen = require("pptxgenjs");
const { applyTheme } = require("C:/Users/samik/.claude/skills/synced/69ab9c64-e65a-481d-9eed-899ae52b11fc_92a8a22d-6aa0-4be7-914d-3c66fb968df0/pptx/scripts/apply_theme.js");

const REPO = "C:/Users/samik/repos/gui-agent-history";
const OUT = REPO + "/paper/slides.pptx";

const INK = "1F2328", MUTED = "5F6368", LIGHT = "F3F4F6", GRID = "E3E5E8", DARK = "1F2328";
const COL = { none: "B5B8BD", actions: "4A4F57", full: "111111", down: "1F77B4", crop: "17BECF",
              diff: "9467BD", summ: "D62728", hyb: "2CA02C" };

const THEME = {
  name: "Pixels or Words", headFontFace: "Calibri", bodyFontFace: "Calibri",
  colors: { dk1: INK, lt1: "FFFFFF", dk2: "2B2F36", lt2: LIGHT, accent1: COL.summ, accent2: COL.down,
            accent3: COL.diff, accent4: COL.hyb, accent5: COL.crop, accent6: COL.actions,
            hlink: COL.down, folHlink: COL.diff },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625
pres.author = "Samik Wangneo";
pres.title = "Pixels or Words?";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 8.8, h: 0.7,
      fontSize: 28, bold: true, color: INK, valign: "middle", align: "left", margin: 0 }, text: "" } }],
  slideNumber: { x: 9.2, y: 5.2, w: 0.5, h: 0.25, fontSize: 9, color: "9AA0A6", align: "right" },
});
pres.defineSlideMaster({ title: "DARK", background: { color: DARK }, objects: [] });

const tb = (o) => Object.assign({ isTextBox: true, margin: 0, color: INK, fontSize: 16, valign: "top" }, o);
const axis = (o) => Object.assign({
  catAxisLabelColor: MUTED, valAxisLabelColor: MUTED, catAxisLabelFontSize: 11, valAxisLabelFontSize: 11,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", valAxisTitleFontFace: "+mn-lt", catAxisTitleFontFace: "+mn-lt",
  valGridLine: { color: GRID, size: 0.75 }, catGridLine: { style: "none" },
  catAxisLineColor: "BDC1C6", valAxisLineShow: false,
}, o);

// 1. Title -----------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("Pixels or Words?", tb({ x: 0.8, y: 1.55, w: 8.4, h: 0.9, fontSize: 44, bold: true, color: "FFFFFF" }));
  s.addText("Compressing screenshot history for GUI agents at matched token budgets",
    tb({ x: 0.8, y: 2.5, w: 8.4, h: 0.5, fontSize: 20, color: "D0D4D9" }));
  s.addText("Samik Wangneo  ·  CMSC848K  ·  Fall 2026", tb({ x: 0.8, y: 3.75, w: 8.4, h: 0.35, fontSize: 14, color: "9AA0A6" }));
  s.addNotes("Hi, I'm Samik. My project asks a simple question about GUI agents: when an agent remembers what it saw on earlier screens, should that memory be pixels or words?");
}

// 2. Problem ---------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Screenshots are expensive memory", { placeholder: "title" });
  const stats = [
    ["1,196", "tokens for one 1280×720 screenshot"],
    ["4.3×", "longer prompt with the last 4 screens\n(6,417 vs. 1,490 tokens)"],
  ];
  stats.forEach(([n, l], i) => {
    const y = 1.45 + i * 1.6;
    s.addText(n, tb({ x: 0.6, y, w: 3.6, h: 0.85, fontSize: 54, bold: true, color: COL.down }));
    s.addText(l, tb({ x: 0.6, y: y + 0.85, w: 3.8, h: 0.6, fontSize: 14, color: MUTED }));
  });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 4.9, y: 1.45, w: 4.5, h: 3.2, fill: { color: LIGHT },
    line: { color: LIGHT }, rectRadius: 0.12 });
  s.addText([
    { text: "Prior work compresses history in different ways — downscaling, dropping patches, text summaries — each with its own model and budget.",
      options: { fontSize: 15, color: MUTED, breakLine: true } },
    { text: " ", options: { fontSize: 10, breakLine: true } },
    { text: "At the same token budget, should an agent remember past screens as pixels, as words, or both?",
      options: { fontSize: 19, bold: true, color: INK } },
  ], tb({ x: 5.2, y: 1.75, w: 3.9, h: 2.7 }));
  s.addNotes("A single screenshot costs about 1,200 visual tokens. With the last four screens in the prompt, the input is over four times longer. Several recent papers compress this history: some shrink old frames, some drop unchanged patches, some replace screens with text summaries. But each uses its own model, benchmark and budget, so they can't be compared. So my question is: at a matched token budget, are pixels or words the better memory?");
}

// 3. Setup -----------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Five ways to remember one screen", { placeholder: "title" });
  s.addImage({ path: REPO + "/paper/figs/representations.png", x: 0.6, y: 1.15, w: 8.8, h: 8.8 * 545 / 1490 });
  const facts = [["Model", "Qwen2.5-VL-3B, frozen"], ["Data", "Mind2Web, 908 steps"],
                 ["Budget", "10 / 25 / 50 / 100% of full"], ["Baseline: actions only", "past actions only, no screens"]];
  s.addText("Every method also gets the past actions as text (e.g. CLICK \"Search\"); they differ only in how the last 4 screens are shown.", tb({ x: 0.6, y: 5.15, w: 8.4, h: 0.3, fontSize: 11, color: MUTED }));
  facts.forEach(([k, v], i) => {
    const x = 0.6 + i * 2.25;
    s.addText(k, tb({ x, y: 4.45, w: 2.1, h: 0.25, fontSize: 11, color: MUTED }));
    s.addText(v, tb({ x, y: 4.7, w: 2.1, h: 0.3, fontSize: 12, bold: true }));
  });
  s.addNotes("Here's one past screen, represented each way. Downscale keeps the whole screen at lower resolution. Click crop keeps a full-resolution window around the element that was clicked. Cross-frame diff keeps only the patches that changed before the next screen; I drop the unchanged tokens inside the model while keeping their original positions. And the summary is a short description written by the same model. Everything else is fixed: a frozen Qwen2.5-VL 3B, 908 steps from Mind2Web, the last four screens, and each method gets the same budget: 10, 25, 50 or 100 percent of full-history tokens.");
}

// 4. Raw screenshots hurt ---------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Raw screenshots made the agent worse", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [{ name: "Step success", labels: ["No history", "Actions only", "Actions + 4 screens"],
      values: [13.0, 17.7, 6.5] }],
    axis({ x: 0.6, y: 1.2, w: 5.4, h: 3.9, barDir: "col", barGapWidthPct: 70,
      chartColors: [COL.none, COL.actions, COL.down], showLegend: false,
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0.0"%"', dataLabelColor: INK, dataLabelFontSize: 14, dataLabelFontBold: true,
      valAxisHidden: true, valGridLine: { style: "none" }, valAxisMinVal: 0, valAxisMaxVal: 20, catAxisLabelFontSize: 12 }));
  s.addText("Step success rate, all 908 steps", tb({ x: 0.6, y: 5.1, w: 5.4, h: 0.3, fontSize: 11, color: MUTED }));
  s.addText([
    { text: "Adding the screenshots cut success by almost two thirds.", options: { breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "Every pixel method also got worse the more tokens it was given.", options: {} },
  ], tb({ x: 6.5, y: 1.7, w: 2.9, h: 2.6, fontSize: 17 }));
  s.addNotes("The first result surprised me. Giving the agent its past actions as text helps: step success goes from 13 to 17.7 percent. But adding the four past screenshots on top of that drops it to 6.5 percent. And as we'll see, every pixel method got worse the more tokens it was allowed to use.");
}

// 5. Matched budgets ---------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("At matched budgets, words beat pixels", { placeholder: "title" });
  const L = ["10%", "25%", "50%", "100%"];
  const series = [
    ["Summaries", [15.5, 15.6, 15.6, 15.6], COL.summ],
    ["Diff", [16.2, 14.5, 12.7, 10.5], COL.diff],
    ["Downscale", [14.4, 12.7, 11.5, 6.5], COL.down],
    ["Crop", [14.4, 11.7, 10.4, 6.5], COL.crop],
    ["Hybrid", [14.9, 12.2, 11.5, 7.5], COL.hyb],
    ["Actions only", [17.7, 17.7, 17.7, 17.7], "A7ABB1"],
  ];
  s.addChart(pres.charts.LINE, series.map(([name, values]) => ({ name, labels: L, values })),
    axis({ x: 0.5, y: 1.15, w: 6.2, h: 4.05, chartColors: series.map((x) => x[2]), lineSize: 2.25,
      lineDataSymbol: "circle", lineDataSymbolSize: 6, showLegend: true, legendPos: "b", legendFontSize: 11,
      legendColor: MUTED, valAxisMinVal: 4, valAxisMaxVal: 19, valAxisMajorUnit: 3,
      valAxisLabelFormatCode: '0"%"', showValAxisTitle: true, valAxisTitle: "Step success",
      valAxisTitleColor: MUTED, valAxisTitleFontSize: 11, showCatAxisTitle: true,
      catAxisTitle: "History budget (share of full-history tokens)", catAxisTitleColor: MUTED, catAxisTitleFontSize: 11 }));
  const pts = [
    ["Summaries: flat 15.6%", "beat downscaling from the 25% budget up", COL.summ],
    ["Diff: best pixels", "keeps only what changed", COL.diff],
    ["Actions only still wins", "summaries are ~2 points behind", COL.actions],
  ];
  pts.forEach(([h, d, c], i) => {
    const y = 1.45 + i * 1.15;
    s.addShape(pres.shapes.OVAL, { x: 7.0, y: y + 0.08, w: 0.16, h: 0.16, fill: { color: c }, line: { color: c } });
    s.addText(h, tb({ x: 7.3, y, w: 2.3, h: 0.35, fontSize: 15, bold: true }));
    s.addText(d, tb({ x: 7.3, y: y + 0.36, w: 2.2, h: 0.55, fontSize: 12, color: MUTED }));
  });
  s.addNotes("Here's the main comparison. The x-axis is the budget, and the gray line at the top is actions only. All the pixel methods slope down: more pixels, worse accuracy. Summaries, in red, stay flat at about 15.6 percent, because a summary only uses about 100 tokens no matter how much budget it has. At 25 percent and above, summaries are significantly better than downscaling. Among the pixel methods, cross-frame diff is best at every budget. Still, nothing beats plain past actions; summaries come closest.");
}

// 6. Why ---------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Old screens act as distractors", { placeholder: "title" });
  const L = ["Step 1", "2–3", "4–5", "6+"];
  const series = [
    ["Actions only", [24.8, 22.6, 15.3, 12.1], COL.actions],
    ["Summaries 25%", [24.8, 19.9, 13.4, 9.4], COL.summ],
    ["No history", [20.3, 18.8, 12.9, 4.9], COL.none],
    ["Full screenshots", [24.8, 6.0, 2.5, 1.6], COL.down],
  ];
  s.addChart(pres.charts.LINE, series.map(([name, values]) => ({ name, labels: L, values })),
    axis({ x: 3.6, y: 1.15, w: 5.9, h: 4.05, chartColors: series.map((x) => x[2]), lineSize: 2.25,
      lineDataSymbol: "circle", lineDataSymbolSize: 6, showLegend: true, legendPos: "b", legendFontSize: 11,
      legendColor: MUTED, valAxisMinVal: 0, valAxisMaxVal: 30, valAxisMajorUnit: 10, valAxisLabelFormatCode: '0"%"',
      showValAxisTitle: true, valAxisTitle: "Step success", valAxisTitleColor: MUTED, valAxisTitleFontSize: 11,
      showCatAxisTitle: true, catAxisTitle: "Position in the task", catAxisTitleColor: MUTED, catAxisTitleFontSize: 11 }));
  s.addText("1.6%", tb({ x: 0.6, y: 1.4, w: 2.8, h: 0.8, fontSize: 48, bold: true, color: COL.down }));
  s.addText("with full screenshots from step 6 on, vs. 12.1% with actions only", tb({ x: 0.6, y: 2.2, w: 2.7, h: 0.7, fontSize: 13, color: MUTED }));
  s.addText("The model clicks elements that only exist on old screens and repeats actions it already took.",
    tb({ x: 0.6, y: 3.25, w: 2.7, h: 1.3, fontSize: 15 }));
  s.addNotes("Why do screenshots hurt? Breaking results down by position in the task, the damage grows with every step. From step six onward, full history gets 1.6 percent versus 12 percent for actions only. Looking at the errors, the model often clicks elements that only exist on an older screen, or repeats an action it already did. Old screens look too much like the current one, so they act as distractors rather than memory. Text summaries don't have that problem.");
}

// 7. Cost --------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Words are also cheap", { placeholder: "title" });
  const labels = ["Actions only", "Summaries", "Downscale 25%", "Diff 25%", "Full screenshots"];
  s.addChart(pres.charts.BAR, [{ name: "Prefill (s)", labels, values: [0.41, 0.46, 0.78, 1.50, 1.91] }],
    axis({ x: 0.5, y: 1.2, w: 5.8, h: 3.7, barDir: "bar", barGapWidthPct: 55,
      chartColors: [COL.actions, COL.summ, COL.down, COL.diff, "8FB8DA"], showLegend: false,
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0.00" s"', dataLabelColor: INK,
      dataLabelFontSize: 12, valAxisHidden: true, valGridLine: { style: "none" }, valAxisMinVal: 0, valAxisMaxVal: 2.3,
      catAxisLabelFontSize: 12, catAxisOrientation: "maxMin" }));
  s.addText("Prefill time per step, RTX A5000, 4-screen window", tb({ x: 0.6, y: 5.0, w: 5.6, h: 0.3, fontSize: 11, color: MUTED }));
  s.addText([
    { text: "3.7 s", options: { fontSize: 36, bold: true, color: COL.summ, breakLine: true } },
    { text: "one-time cost to summarize each screen, reused at every later step", options: { fontSize: 13, color: MUTED } },
  ], tb({ x: 6.8, y: 1.45, w: 2.7, h: 1.6 }));
  s.addText([
    { text: "Diff saves tokens, not time", options: { fontSize: 15, bold: true, breakLine: true } },
    { text: "every frame still goes through the vision encoder", options: { fontSize: 13, color: MUTED } },
  ], tb({ x: 6.8, y: 3.25, w: 2.7, h: 1.2 }));
  s.addNotes("Words are also cheap. Prefill with summaries takes 0.46 seconds, almost the same as actions only, versus 1.9 seconds with full screenshots. Summaries do need a one-time 3.7 seconds per screen to generate, but that's reused at every later step. And interestingly, diff saves LLM tokens but not time, because every frame still has to go through the vision encoder.");
}

// 8. Takeaways ------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("Takeaways", tb({ x: 0.8, y: 0.6, w: 8.4, h: 0.7, fontSize: 32, bold: true, color: "FFFFFF" }));
  const items = [
    ["Keep history as words.", "Summaries beat compressed pixels at matched budgets, at a fraction of the cost."],
    ["If you need pixels, send what changed.", "Cross-frame diff was the best pixel method at every budget."],
    ["Raw screenshots can hurt.", "For a frozen 3B agent they distract more than they help."],
  ];
  items.forEach(([h, d], i) => {
    const y = 1.6 + i * 0.95;
    s.addText(String(i + 1), tb({ x: 0.8, y, w: 0.4, h: 0.4, fontSize: 22, bold: true, color: "F28B82" }));
    s.addText(h, tb({ x: 1.3, y, w: 7.9, h: 0.4, fontSize: 19, bold: true, color: "FFFFFF" }));
    s.addText(d, tb({ x: 1.3, y: y + 0.4, w: 7.9, h: 0.35, fontSize: 14, color: "C4C9CF" }));
  });
  s.addText("Limits: one frozen 3B model, offline evaluation with ground-truth past actions, ~300 steps per split. Agents trained with visual history may behave differently.",
    tb({ x: 0.8, y: 4.55, w: 8.4, h: 0.6, fontSize: 12, color: "9AA0A6" }));
  s.addNotes("To sum up: for frozen VLM agents, keep history as words. If you need pixels, send only what changed. And raw screenshot history can actually hurt. The main limits are that this is one frozen 3B model in offline evaluation, so agents trained with visual history may behave differently. That's the natural next step. Thanks for watching.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  // Google Slides ignores multi-level category labels (shows 1, 2, 3): rewrite them as plain string refs.
  const JSZip = require("jszip");
  const fs = require("fs");
  const zip = await JSZip.loadAsync(fs.readFileSync(OUT));
  for (const name of Object.keys(zip.files).filter((n) => /^ppt\/charts\/chart\d+\.xml$/.test(n))) {
    let x = await zip.file(name).async("string");
    x = x.replace(/<c:multiLvlStrRef>([\s\S]*?)<\/c:multiLvlStrRef>/g, (m, inner) => {
      const f = inner.match(/<c:f>[\s\S]*?<\/c:f>/)[0];
      const cnt = inner.match(/<c:ptCount val="\d+"\/>/)[0];
      const pts = inner.match(/<c:pt idx="\d+">[\s\S]*?<\/c:pt>/g).join("");
      return `<c:strRef>${f}<c:strCache>${cnt}${pts}</c:strCache></c:strRef>`;
    });
    zip.file(name, x);
  }
  const flat = new JSZip(); // no folder entries: cloud importers choke on them
  for (const [n, f] of Object.entries(zip.files)) if (!f.dir) flat.file(n, await f.async("nodebuffer"), { createFolders: false });
  fs.writeFileSync(OUT, await flat.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  console.log("wrote", OUT);
})();
