// Dashboard of the clothes classification project. It reads window.DASHBOARD_DATA (written by
// build_data.py into data.js) and draws everything with plain DOM and SVG: no libraries, no server.
"use strict";

const DATA = window.DASHBOARD_DATA;
const SVG_NAMESPACE = "http://www.w3.org/2000/svg";
const MODEL_NAMES = DATA ? DATA.models.map(model => model.name) : [];
const MODELS_BY_NAME = DATA ? Object.fromEntries(DATA.models.map(model => [model.name, model])) : {};
const TEST_METRICS = {
  macro_f1: "Macro F1",
  accuracy: "Accuracy",
  weighted_f1: "Weighted F1",
  mean_auc: "Mean ROC AUC",
  mean_average_precision: "Mean average precision",
};
const PLOT_NAMES = { confusion_matrix: "Confusion matrix", roc: "ROC curves", pr: "Precision-recall curves" };
const CHOSEN_COLOUR_FEATURES = "ResNet18 + RGB 8x8x8, with background";
// Test metrics that need class probabilities, which KMeans does not give: it only assigns a cluster.
const PROBABILITY_METRICS = new Set(["mean_auc", "mean_average_precision"]);

// ---------- small helpers ----------

function element(tag, attributes = {}, children = []) {
  const node = document.createElement(tag);
  setAttributes(node, attributes);
  for (const child of [].concat(children)) {
    if (child !== null && child !== undefined) node.append(child instanceof Node ? child : String(child));
  }
  return node;
}

function svgElement(tag, attributes = {}) {
  const node = document.createElementNS(SVG_NAMESPACE, tag);
  setAttributes(node, attributes);
  return node;
}

function setAttributes(node, attributes) {
  for (const [name, value] of Object.entries(attributes)) {
    if (value === null || value === undefined) continue;
    if (name === "text") node.textContent = value;
    else if (name === "className") node.setAttribute("class", value);
    else if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else node.setAttribute(name, value);
  }
}

function formatScore(value, digits = 3) {
  return value === null || value === undefined || Number.isNaN(value) ? "–" : Number(value).toFixed(digits);
}

function formatCount(value) {
  return Number(value).toLocaleString("en-US");
}

function cssColour(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function modelColour(modelName) {
  return cssColour(`--series-${MODEL_NAMES.indexOf(modelName) + 1}`);
}

function seriesColour(position) {
  return cssColour(`--series-${(position % 8) + 1}`);
}

function fillSelect(select, options, selected) {
  select.replaceChildren(...options.map(([value, label]) => element("option", { value, text: label })));
  if (selected !== undefined) select.value = selected;
}

function pendingBox(title, reasons = []) {
  const box = element("div", { className: "pending-box" }, element("span", { text: `Pending: ${title}` }));
  if (reasons.length) box.append(element("ul", {}, reasons.map(reason => element("li", { text: reason }))));
  return box;
}

function tile(label, value, detail, isPending = false) {
  return element("div", { className: `tile${isPending ? " is-pending" : ""}` }, [
    element("p", { className: "tile-label", text: label }),
    element("p", { className: "tile-value", text: value }),
    detail ? element("p", { className: "tile-detail", text: detail }) : null,
  ]);
}

function isReady(model) {
  return model.status === "ready";
}

function hasValidation(model) {
  return Boolean(model.validation_macro_f1);
}

// ---------- tooltip and lightbox ----------

const tooltip = document.getElementById("tooltip");

function showTooltip(event, title, lines) {
  tooltip.replaceChildren(element("strong", { text: title }), ...lines.map(line => element("div", { text: line })));
  tooltip.hidden = false;
  const margin = 14;
  const x = Math.min(event.clientX + margin, window.innerWidth - tooltip.offsetWidth - margin);
  const y = Math.min(event.clientY + margin, window.innerHeight - tooltip.offsetHeight - margin);
  tooltip.style.left = `${x}px`;
  tooltip.style.top = `${y}px`;
}

function hideTooltip() {
  tooltip.hidden = true;
}

function attachTooltip(node, title, lines) {
  node.addEventListener("mousemove", event => showTooltip(event, title, lines));
  node.addEventListener("mouseleave", hideTooltip);
}

const lightbox = document.getElementById("lightbox");
lightbox.addEventListener("click", () => { lightbox.hidden = true; });
document.addEventListener("keydown", event => { if (event.key === "Escape") lightbox.hidden = true; });

function openLightbox(source, caption) {
  lightbox.querySelector("img").src = source;
  lightbox.querySelector("p").textContent = caption;
  lightbox.hidden = false;
}

function plotFigure(source, caption) {
  if (!source) return element("figure", { className: "plot is-missing" }, `Pending: ${caption}`);
  const image = element("img", { src: source, alt: caption, loading: "lazy" });
  image.addEventListener("click", () => openLightbox(source, caption));
  return element("figure", { className: "plot" }, [image, element("figcaption", { text: caption })]);
}

// ---------- charts (hand-made SVG) ----------

function legend(items) {
  return element("div", { className: "legend" }, items.map(item =>
    element("span", { className: `legend-item${item.isPending ? " is-pending" : ""}` }, [
      element("span", { className: "swatch", style: `background:${item.isPending ? "transparent" : item.colour};${item.isPending ? "border:1px dashed currentColor" : ""}` }),
      item.isPending ? `${item.label} (pending)` : item.label,
    ])));
}

function niceMaximum(values) {
  const largest = Math.max(0, ...values.filter(value => value !== null && value !== undefined));
  if (largest <= 1) return Math.min(1, Math.ceil((largest + 0.05) * 10) / 10) || 1;
  const step = 10 ** Math.floor(Math.log10(largest));
  return Math.ceil(largest / step) * step;
}

// Groups along x (one per category), one bar per series inside each group. A series value of null
// leaves its slot empty. Each value may carry an error bar (spread) of one standard deviation.
function groupedBarChart(container, { categories, series, yLabel, yMaximum, height = 320, valueLabels = true }) {
  container.replaceChildren();
  const width = 900;
  const margin = { top: 16, right: 12, bottom: 44, left: 56 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const allValues = series.flatMap(entry => entry.values.map((value, index) => value === null ? null : value + ((entry.spreads || [])[index] || 0)));
  const maximum = yMaximum || niceMaximum(allValues);
  const svg = svgElement("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": yLabel });
  const yOf = value => margin.top + plotHeight * (1 - value / maximum);

  for (let tick = 0; tick <= 5; tick++) {
    const value = (maximum * tick) / 5;
    svg.append(svgElement("line", { className: tick === 0 ? "baseline" : "gridline", x1: margin.left, x2: width - margin.right, y1: yOf(value), y2: yOf(value) }));
    svg.append(svgElement("text", { x: margin.left - 8, y: yOf(value) + 4, "text-anchor": "end", text: maximum <= 1 ? value.toFixed(1) : formatCount(value) }));
  }
  svg.append(svgElement("text", { className: "axis-title", x: 14, y: margin.top + plotHeight / 2, transform: `rotate(-90 14 ${margin.top + plotHeight / 2})`, "text-anchor": "middle", text: yLabel }));

  const groupWidth = plotWidth / categories.length;
  const presentSeries = categories.map((_, categoryIndex) => series.filter(entry => entry.values[categoryIndex] !== null && entry.values[categoryIndex] !== undefined));
  const slotCount = Math.max(1, ...presentSeries.map(entries => entries.length));
  const barWidth = Math.min(56, (groupWidth * 0.84) / slotCount);
  categories.forEach((category, categoryIndex) => {
    const entries = presentSeries[categoryIndex];
    const groupCentre = margin.left + groupWidth * (categoryIndex + 0.5);
    svg.append(svgElement("text", { x: groupCentre, y: height - margin.bottom + 20, "text-anchor": "middle", text: category }));
    entries.forEach((entry, slot) => {
      const value = entry.values[categoryIndex];
      const spread = (entry.spreads || [])[categoryIndex];
      const x = groupCentre + (slot - entries.length / 2) * barWidth + 1;
      const barHeight = Math.max(1, plotHeight * (value / maximum));
      const radius = Math.min(4, (barWidth - 2) / 2);
      const top = yOf(value);
      const bottom = yOf(0);
      const right = x + barWidth - 2;
      const path = `M${x},${bottom} V${top + radius} Q${x},${top} ${x + radius},${top} H${right - radius} Q${right},${top} ${right},${top + radius} V${bottom} Z`;
      const bar = svgElement("path", { className: "mark", d: barHeight > radius ? path : `M${x},${bottom} h${barWidth - 2} v-1 h-${barWidth - 2} Z`, fill: entry.colour });
      svg.append(bar);
      if (spread) {
        const centre = x + (barWidth - 2) / 2;
        svg.append(svgElement("line", { x1: centre, x2: centre, y1: yOf(value + spread), y2: yOf(Math.max(0, value - spread)), stroke: cssColour("--text-primary"), "stroke-width": 1.4 }));
        svg.append(svgElement("line", { x1: centre - 4, x2: centre + 4, y1: yOf(value + spread), y2: yOf(value + spread), stroke: cssColour("--text-primary"), "stroke-width": 1.4 }));
      }
      if (valueLabels && barWidth >= 26) {
        svg.append(svgElement("text", { className: "value-label", x: x + (barWidth - 2) / 2, y: yOf(value + (spread || 0)) - 5, "text-anchor": "middle", text: maximum <= 1 ? value.toFixed(2) : formatCount(value) }));
      }
      const hitArea = svgElement("rect", { x, y: margin.top, width: barWidth, height: plotHeight, fill: "transparent" });
      const lines = [`${category}: ${maximum <= 1 ? formatScore(value) : formatCount(value)}`];
      if (spread) lines.push(`± ${formatScore(spread)} (std over seeds)`);
      attachTooltip(hitArea, entry.label, lines);
      svg.append(hitArea);
    });
  });
  container.append(svg);
}

// Lines over x with optional bands (mean ± spread). xLogarithmic spaces x by its logarithm.
function lineChart(container, { series, xLabel, yLabel, xLogarithmic = false, height = 320, xFormat = formatCount, pointLabels = null }) {
  container.replaceChildren();
  const width = 900;
  const margin = { top: 16, right: 90, bottom: 48, left: 56 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const points = series.flatMap(entry => entry.points);
  const transform = value => xLogarithmic ? Math.log10(value) : value;
  const xMinimum = Math.min(...points.map(point => transform(point.x)));
  const xMaximum = Math.max(...points.map(point => transform(point.x)));
  const xPadding = (xMaximum - xMinimum || 1) * 0.04;
  const yMaximum = niceMaximum(points.map(point => point.y + (point.spread || 0)));
  const xOf = value => margin.left + plotWidth * ((transform(value) - xMinimum + xPadding) / (xMaximum - xMinimum + 2 * xPadding));
  const yOf = value => margin.top + plotHeight * (1 - value / yMaximum);
  const svg = svgElement("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": yLabel });

  for (let tick = 0; tick <= 5; tick++) {
    const value = (yMaximum * tick) / 5;
    svg.append(svgElement("line", { className: tick === 0 ? "baseline" : "gridline", x1: margin.left, x2: margin.left + plotWidth, y1: yOf(value), y2: yOf(value) }));
    svg.append(svgElement("text", { x: margin.left - 8, y: yOf(value) + 4, "text-anchor": "end", text: value.toFixed(yMaximum <= 1 ? 1 : 0) }));
  }
  const minimumTickGap = 48;
  let lastTickX = -Infinity;
  [...new Set(series[0].points.map(point => point.x))].sort((first, second) => first - second).forEach(value => {
    if (xOf(value) - lastTickX < minimumTickGap) return;
    lastTickX = xOf(value);
    svg.append(svgElement("text", { x: xOf(value), y: height - margin.bottom + 18, "text-anchor": "middle", text: xFormat(value) }));
  });
  svg.append(svgElement("text", { className: "axis-title", x: margin.left + plotWidth / 2, y: height - 6, "text-anchor": "middle", text: xLabel }));
  svg.append(svgElement("text", { className: "axis-title", x: 14, y: margin.top + plotHeight / 2, transform: `rotate(-90 14 ${margin.top + plotHeight / 2})`, "text-anchor": "middle", text: yLabel }));

  appendEndLabels(svg, series, xOf, yOf);
  for (const entry of series) {
    const sorted = [...entry.points].sort((first, second) => first.x - second.x);
    if (sorted.some(point => point.spread)) {
      const upper = sorted.map(point => `${xOf(point.x)},${yOf(point.y + (point.spread || 0))}`);
      const lower = sorted.map(point => `${xOf(point.x)},${yOf(Math.max(0, point.y - (point.spread || 0)))}`).reverse();
      svg.append(svgElement("polygon", { points: [...upper, ...lower].join(" "), fill: entry.colour, opacity: 0.18 }));
    }
    svg.append(svgElement("polyline", { points: sorted.map(point => `${xOf(point.x)},${yOf(point.y)}`).join(" "), fill: "none", stroke: entry.colour, "stroke-width": 2 }));
    for (const point of sorted) {
      if (sorted.length <= 40) {
        svg.append(svgElement("circle", { cx: xOf(point.x), cy: yOf(point.y), r: 4.5, fill: entry.colour, stroke: cssColour("--surface"), "stroke-width": 2 }));
      }
      const hitArea = svgElement("circle", { cx: xOf(point.x), cy: yOf(point.y), r: 12, fill: "transparent" });
      const lines = [`${xLabel}: ${pointLabels ? pointLabels(point) : xFormat(point.x)}`, `${yLabel}: ${formatScore(point.y)}${point.spread ? ` ± ${formatScore(point.spread)}` : ""}`];
      attachTooltip(hitArea, entry.label, lines);
      svg.append(hitArea);
    }
  }
  container.append(svg);
}

// The name of each line at its right end, pushed apart vertically so that close lines stay readable.
function appendEndLabels(svg, series, xOf, yOf) {
  const minimumGap = 13;
  const labels = series.map(entry => {
    const last = entry.points.reduce((latest, point) => point.x > latest.x ? point : latest);
    return { text: entry.label, x: xOf(last.x) + 8, y: yOf(last.y) + 4 };
  }).sort((first, second) => first.y - second.y);
  labels.forEach((label, index) => {
    if (index > 0) label.y = Math.max(label.y, labels[index - 1].y + minimumGap);
    svg.append(svgElement("text", { x: label.x, y: label.y, style: `fill:${cssColour("--text-primary")}`, text: label.text }));
  });
}

// Horizontal bars, one row per label, sorted as given.
function horizontalBarChart(container, { rows, colour, valueFormat = formatCount, highlight = null }) {
  container.replaceChildren();
  const rowHeight = 22;
  const width = 900;
  const labelWidth = 330;
  const height = rows.length * rowHeight + 12;
  const maximum = Math.max(...rows.map(row => row.value));
  const svg = svgElement("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });
  rows.forEach((row, index) => {
    const y = 6 + index * rowHeight;
    const barWidth = Math.max(2, (width - labelWidth - 80) * (row.value / maximum));
    const isHighlighted = highlight && highlight(row);
    svg.append(svgElement("text", { x: labelWidth - 10, y: y + 15, "text-anchor": "end", style: isHighlighted ? `fill:${cssColour("--good")};font-weight:700` : null, text: (isHighlighted ? "✓ " : "") + row.label }));
    const bar = svgElement("rect", { className: "mark", x: labelWidth, y: y + 3, width: barWidth, height: rowHeight - 7, rx: 3, fill: colour });
    svg.append(bar);
    svg.append(svgElement("text", { className: "value-label", x: labelWidth + barWidth + 6, y: y + 15, text: valueFormat(row.value) }));
    attachTooltip(bar, row.label, [valueFormat(row.value), ...(row.details || [])]);
  });
  container.append(svg);
}

// ---------- tables ----------

// columns: [{key, label, numeric, format}]. Clicking a numeric header sorts by it.
function sortableTable(rows, columns, { rowClass = null, initialSort = null } = {}) {
  let sortKey = initialSort ? initialSort.key : null;
  let descending = initialSort ? initialSort.descending : true;
  const table = element("table");
  const body = element("tbody");
  const headerRow = element("tr");
  columns.forEach(column => {
    const header = element("th", { className: `${column.numeric ? "number " : ""}sortable`, text: column.label });
    header.addEventListener("click", () => {
      descending = sortKey === column.key ? !descending : true;
      sortKey = column.key;
      render();
    });
    headerRow.append(header);
  });
  table.append(element("thead", {}, headerRow), body);
  function render() {
    const sorted = [...rows];
    if (sortKey) {
      sorted.sort((first, second) => {
        const a = first[sortKey], b = second[sortKey];
        const order = typeof a === "number" && typeof b === "number" ? a - b : String(a).localeCompare(String(b));
        return descending ? -order : order;
      });
    }
    body.replaceChildren(...sorted.map(row => element("tr", { className: rowClass ? rowClass(row) : null },
      columns.map(column => {
        const value = row[column.key];
        const cell = element("td", { className: column.numeric ? "number" : null });
        const shown = column.format ? column.format(value, row) : value;
        cell.append(shown instanceof Node ? shown : String(shown ?? "–"));
        return cell;
      }))));
  }
  render();
  return table;
}

function parametersText(parameters) {
  if (!parameters) return "–";
  return Object.entries(parameters).map(([name, value]) => `${name} = ${Array.isArray(value) ? `(${value.join(", ")})` : value}`).join(", ") || "none";
}

// ---------- sections ----------

function renderHeader() {
  document.getElementById("generated").textContent = `Data generated ${DATA.generated}`;
}

function bestValidationModel(target) {
  const candidates = DATA.models.filter(model => hasValidation(model) && model.name !== "dummy");
  if (!candidates.length) return null;
  return candidates.reduce((best, model) => model.validation_macro_f1[target] > best.validation_macro_f1[target] ? model : best);
}

function meanValidationScore(model) {
  const scores = DATA.targets.map(target => model.validation_macro_f1[target]);
  return scores.reduce((sum, score) => sum + score, 0) / scores.length;
}

function renderOverview() {
  const container = document.getElementById("overview-tiles");
  const tiles = DATA.targets.map(target => {
    const best = bestValidationModel(target);
    return best
      ? tile(`Best on validation · ${target}`, formatScore(best.validation_macro_f1[target]), `macro F1 · ${best.name}`)
      : tile(`Best on validation · ${target}`, "Pending", "no model scored yet", true);
  });
  if (DATA.final_model) {
    const finalModel = DATA.models.find(model => model.name === DATA.final_model);
    tiles.push(tile("Final model", DATA.final_model, `chosen on validation · mean macro F1 ${formatScore(meanValidationScore(finalModel))}`));
  }
  const splits = DATA.dataset.images_per_split;
  tiles.push(tile("Images", formatCount(Object.values(splits).reduce((sum, count) => sum + count, 0)),
    Object.entries(splits).map(([split, count]) => `${split} ${formatCount(count)}`).join(" · ")));
  container.replaceChildren(...tiles);
}

function renderComparison() {
  const splitSelect = document.getElementById("compare-split");
  const metricSelect = document.getElementById("compare-metric");
  fillSelect(splitSelect, [["validation", "Validation (chooses the model)"], ["test", "Test (reported once)"]], "validation");
  function updateMetrics() {
    const options = splitSelect.value === "validation" ? [["macro_f1", "Macro F1"]] : Object.entries(TEST_METRICS);
    const previous = metricSelect.value;
    fillSelect(metricSelect, options, options.some(([value]) => value === previous) ? previous : "macro_f1");
  }
  function draw() {
    const split = splitSelect.value;
    const metric = metricSelect.value;
    const scoreOf = (model, target) => {
      if (split === "validation") return hasValidation(model) ? model.validation_macro_f1[target] : null;
      return model.test ? model.test[target][metric] : null;
    };
    const withScores = DATA.models.filter(model => DATA.targets.some(target => scoreOf(model, target) !== null));
    const isNotApplicable = model => split === "test" && model.test && PROBABILITY_METRICS.has(metric);
    const notApplicable = DATA.models.filter(model => !withScores.includes(model) && isNotApplicable(model));
    const missing = DATA.models.filter(model => !withScores.includes(model) && !notApplicable.includes(model));
    const chartContainer = document.getElementById("compare-chart");
    chartContainer.replaceChildren();
    const chartArea = element("div");
    chartContainer.append(legend([
      ...withScores.map(model => ({ label: model.name, colour: modelColour(model.name) })),
      ...missing.map(model => ({ label: model.name, isPending: true })),
    ]), chartArea);
    if (notApplicable.length) {
      chartContainer.append(element("p", { className: "muted", text: `Not shown: ${notApplicable.map(model => model.name).join(", ")}. KMeans assigns each image a cluster, not a probability per class, so it has no ROC curve or average precision.` }));
    }
    groupedBarChart(chartArea, {
      categories: DATA.targets,
      series: withScores.map(model => ({ label: model.name, colour: modelColour(model.name), values: DATA.targets.map(target => scoreOf(model, target)) })),
      yLabel: `${split === "validation" ? "Validation" : "Test"} ${TEST_METRICS[metric].toLowerCase()}`,
      yMaximum: 1,
    });
    const missingContainer = document.getElementById("compare-missing");
    missingContainer.replaceChildren(...(missing.length ? [pendingBox(`${missing.length} model${missing.length > 1 ? "s" : ""} without ${split} scores`, missing.map(model => `${model.name}: ${model.issues.join(" ")}`))] : []));

    const rows = DATA.models.map(model => ({ model: model.name, status: model.status, ...Object.fromEntries(DATA.targets.map(target => [target, scoreOf(model, target)])) }));
    const bestByTarget = Object.fromEntries(DATA.targets.map(target => [target, Math.max(...rows.map(row => row[target] ?? -1))]));
    const columns = [
      { key: "model", label: "Model", format: (value, row) => element("span", {}, [element("span", { className: "swatch", style: `background:${modelColour(value)}` }), value, row.status !== "ready" ? element("span", { className: "pending-tag", text: row.status }) : null]) },
      ...DATA.targets.map(target => ({ key: target, label: `${target} (${TEST_METRICS[metric]})`, numeric: true, format: value => value === bestByTarget[target] && value !== null ? element("strong", { text: formatScore(value) }) : formatScore(value) })),
    ];
    document.getElementById("compare-table").replaceChildren(sortableTable(rows, columns, { rowClass: row => row.status === "pending" ? "is-pending" : null }));
  }
  splitSelect.addEventListener("change", () => { updateMetrics(); draw(); });
  metricSelect.addEventListener("change", draw);
  updateMetrics();
  draw();
}

function renderModelSection() {
  const modelSelect = document.getElementById("model-select");
  const targetSelect = document.getElementById("target-select");
  fillSelect(modelSelect, DATA.models.map(model => [model.name, `${model.name}${model.status === "ready" ? "" : ` (${model.status})`}`]),
    MODEL_NAMES.find(name => isReady(MODELS_BY_NAME[name]) && name !== "dummy") || MODEL_NAMES[0]);
  fillSelect(targetSelect, DATA.targets.map(target => [target, target]), DATA.targets[0]);
  const draw = () => renderModelDetail(MODELS_BY_NAME[modelSelect.value], targetSelect.value);
  modelSelect.addEventListener("change", draw);
  targetSelect.addEventListener("change", draw);
  draw();
}

function renderModelDetail(model, target) {
  const container = document.getElementById("model-detail");
  container.replaceChildren();
  const header = element("div", { className: "card" }, [
    element("h3", {}, [element("span", { className: "swatch", style: `background:${modelColour(model.name)}` }), model.name,
      model.status !== "ready" ? element("span", { className: "pending-tag", text: model.status }) : null]),
    element("p", { className: "muted", text: model.description }),
  ]);
  container.append(header);
  if (model.issues.length) header.append(pendingBox(model.status === "pending" ? "not trained yet" : "results to update", model.issues));
  if (model.status === "pending") return;

  const test = model.test ? model.test[target] : null;
  const scoreTiles = [];
  if (model.validation_macro_f1) scoreTiles.push(tile("Validation macro F1", formatScore(model.validation_macro_f1[target]), "chooses the model"));
  for (const [key, label] of Object.entries(TEST_METRICS)) {
    if (test && hasValue(test[key])) scoreTiles.push(tile(`Test ${label}`, formatScore(test[key])));
  }
  header.append(element("div", { className: "metric-cards" }, scoreTiles));
  const parameters = model.best_parameters ? (model.best_parameters[target] || model.best_parameters["all targets"]) : null;
  if (parameters && Object.keys(parameters).length) header.append(element("p", {}, [element("strong", { text: "Best parameters: " }), parametersText(parameters)]));

  container.append(element("div", { className: "plots" }, availablePlots(model, target).map(([source, name]) => plotFigure(source, `${name} · ${target}`))));

  if (test) container.append(perClassCard(test.per_class, target));
  if (model.kind === "network") container.append(...networkTrainingCards(model));
  else if (model.searches && model.searches[target]) container.append(featureSearchCard(model, target));
}

function hasValue(value) {
  return value !== null && value !== undefined;
}

// ROC and precision-recall need class probabilities: without them (KMeans) the files only hold a notice.
function availablePlots(model, target) {
  const plots = (model.plots || {})[target] || {};
  const test = model.test ? model.test[target] : null;
  const hasProbabilities = Boolean(test) && hasValue(test.mean_auc);
  return Object.entries(PLOT_NAMES)
    .filter(([kind]) => plots[kind] && (kind === "confusion_matrix" || hasProbabilities))
    .map(([kind, name]) => [plots[kind], name]);
}

function perClassCard(perClass, target) {
  const card = element("div", { className: "card" }, element("h3", { text: `Test scores per class · ${target}` }));
  const search = element("input", { type: "search", placeholder: "Filter classes…" });
  const tableHolder = element("div", { className: "table-wrap scroll-table" });
  const columns = [
    { key: "class", label: "Class" },
    { key: "support", label: "Test images", numeric: true, format: formatCount },
    { key: "precision", label: "Precision", numeric: true, format: value => formatScore(value) },
    { key: "recall", label: "Recall", numeric: true, format: value => formatScore(value) },
    { key: "f1", label: "F1", numeric: true, format: value => formatScore(value) },
  ];
  const draw = () => {
    const query = search.value.trim().toLowerCase();
    tableHolder.replaceChildren(sortableTable(perClass.filter(row => row.class.toLowerCase().includes(query)), columns, { initialSort: { key: "support", descending: true } }));
  };
  search.addEventListener("input", draw);
  card.append(element("div", { className: "controls" }, [search, element("span", { className: "muted", text: `${perClass.length} classes in test · click a header to sort` })]), tableHolder);
  draw();
  return card;
}

function featureSearchCard(model, target) {
  const card = element("div", { className: "card" }, element("h3", { text: `Cross-validated hyperparameter search · ${target}` }));
  const rows = model.searches[target];
  const tableRows = rows.map((row, index) => ({ rank: index + 1, parameters: parametersText(row.parameters), cv: row.cross_validated_macro_f1, train: row.train_macro_f1, spread: row.spread }));
  card.append(element("p", { className: "muted", text: "Best combinations by cross-validated macro F1 on a sample of train." }),
    element("div", { className: "table-wrap scroll-table" }, sortableTable(tableRows, [
      { key: "rank", label: "#", numeric: true },
      { key: "parameters", label: "Parameters" },
      { key: "cv", label: "Cross-validated macro F1", numeric: true, format: value => formatScore(value) },
      { key: "spread", label: "± between folds", numeric: true, format: value => formatScore(value) },
      { key: "train", label: "Train macro F1", numeric: true, format: value => formatScore(value) },
    ])));
  return card;
}

function networkTrainingCards(model) {
  const cards = [];
  if (model.training_history) {
    const historyCard = element("div", { className: "card" }, element("h3", { text: "Training of the best search run" }));
    historyCard.append(element("p", { className: "muted", text: "Held-out macro F1 of each target after every epoch; early stopping kept the best epoch." }));
    const chartArea = element("div", { className: "chart" });
    historyCard.append(chartArea);
    lineChart(chartArea, {
      series: [...DATA.targets, "mean"].map((target, index) => ({ label: target, colour: seriesColour(index), points: model.training_history.map(row => ({ x: row.epoch, y: row[target] })) })),
      xLabel: "Epoch", yLabel: "Held-out macro F1", xFormat: value => String(value),
    });
    cards.push(historyCard);
  }
  if (model.network_search) {
    const searchCard = element("div", { className: "card" }, element("h3", { text: "Hyperparameter search (80% of train, scored on the other 20%)" }));
    const searchColumns = Object.keys(model.network_search[0]).filter(key => key !== "train_loss");
    const rows = model.network_search.map(row => ({ ...row, hidden_units: row.hidden_units ?? undefined }));
    searchCard.append(element("div", { className: "table-wrap" }, sortableTable(rows, searchColumns.map(key => ({
      key, label: { mean: "mean macro F1", epoch: "best epoch" }[key] || key.replaceAll("_", " "),
      numeric: typeof model.network_search[0][key] === "number",
      format: value => typeof value === "number" && !Number.isInteger(value) ? (value < 0.01 ? value.toExponential(0) : formatScore(value)) : value,
    })), { initialSort: { key: "mean", descending: true } })));
    cards.push(searchCard);
  }
  return cards;
}

function renderExperiments() {
  const container = document.getElementById("experiment-cards");
  const experiments = DATA.experiments;
  container.append(colourFeaturesCard(experiments.colour_features));
  container.append(capacityCard(experiments.mlp_capacity));
  container.append(classSizeCard(experiments.class_size));
  container.append(learningCurveCard(experiments.learning_curve));
  container.append(seedExperimentCard({
    title: "Does data augmentation help the networks?",
    note: "Each network is trained with no augmentation, with mirror and turn, and with mirror, turn and gray. Augmentation should narrow the gap between train and held-out without lowering held-out.",
    results: experiments.augmentation,
    command: model => `python -m experiments.neural_networks.augmentation_variants ${model}`,
    draw: (area, summary) => groupedBarChart(area, {
      categories: summary.rows.map(row => row.augmentation.replaceAll("_", " ")),
      series: [["train_mean", "Train"], ["held_out_mean", "Held-out"]].map(([key, label], index) => ({
        label, colour: seriesColour(index), values: summary.rows.map(row => row[`${key}_mean`]), spreads: summary.rows.map(row => row[`${key}_std`]),
      })),
      yLabel: "Mean macro F1 of the three targets", yMaximum: 1,
    }),
    legendItems: [{ label: "Train", colour: seriesColour(0) }, { label: "Held-out", colour: seriesColour(1) }],
  }));
  container.append(seedExperimentCard({
    title: "One network for the three targets, or networks for some of them?",
    note: "The same network is trained with all three heads, with the two shape heads, and with each head alone; every target's held-out macro F1 is compared.",
    results: experiments.target_sets,
    command: model => `python -m experiments.neural_networks.target_sets ${model}`,
    draw: (area, summary) => groupedBarChart(area, {
      categories: DATA.targets,
      series: summary.rows.map((row, index) => ({
        label: row.target_set, colour: seriesColour(index),
        values: DATA.targets.map(target => row[`${target}_mean`] ?? null), spreads: DATA.targets.map(target => row[`${target}_std`] ?? null),
      })),
      yLabel: "Held-out macro F1", yMaximum: 1,
    }),
    legendItems: summary => summary.rows.map((row, index) => ({ label: row.target_set, colour: seriesColour(index) })),
  }));
}

function colourFeaturesCard(rows) {
  const card = element("div", { className: "card" }, [
    element("h3", { text: "Which colour features help baseColour?" }),
    element("p", { className: "muted", text: "The same KNN trained with each kind of colour feature and scored on validation (grayscale images left out). The chosen one is in green: the differences are small and it keeps the most information." }),
  ]);
  if (!rows) { card.append(pendingBox("not run yet", ["python -m experiments.compare_colour_features"])); return card; }
  const area = element("div", { className: "chart" });
  card.append(area);
  horizontalBarChart(area, {
    rows: [...rows].sort((first, second) => second["macro F1"] - first["macro F1"]).map(row => ({ label: row.features, value: row["macro F1"], details: [`accuracy ${formatScore(row.accuracy)}`, `${row.dimensions} numbers`] })),
    colour: seriesColour(0), valueFormat: value => formatScore(value), highlight: row => row.label === CHOSEN_COLOUR_FEATURES,
  });
  return card;
}

function capacityCard(capacity) {
  const card = element("div", { className: "card" }, [
    element("h3", { text: "How big should the MLP be?" }),
    element("p", { className: "muted", text: "Train against held-out macro F1 (mean of the three targets) for growing sizes. Both low and close: too small. Train rising while held-out stops: big enough; beyond that it only memorises." }),
  ]);
  if (!capacity) { card.append(pendingBox("not run yet", ["python -m experiments.neural_networks.mlp_capacity"])); return card; }
  if (capacity.seeds < 2) card.append(pendingBox("repeat with seeds", ["This sweep has one run per size, so there are no bands of spread. The new sweep (two-layer widths, 3 seeds each) has not come back yet."]));
  const area = element("div", { className: "chart" });
  card.append(legend([{ label: "Train", colour: seriesColour(0) }, { label: "Held-out", colour: seriesColour(1) }]), area);
  const labels = Object.fromEntries(capacity.rows.map(row => [row.weights, row.hidden_units]));
  lineChart(area, {
    series: [["train_macro_f1", "Train"], ["held_out_macro_f1", "Held-out"]].map(([key, label], index) => ({
      label, colour: seriesColour(index), points: capacity.rows.map(row => ({ x: row.weights, y: row[`${key}_mean`], spread: row[`${key}_std`] })),
    })),
    xLabel: "Weights in the network (log scale)", yLabel: "Mean macro F1", xLogarithmic: true,
    xFormat: value => value >= 1e6 ? `${(value / 1e6).toFixed(1)} M` : formatCount(value),
    pointLabels: point => `${labels[point.x]} · ${formatCount(point.x)} weights`,
  });
  return card;
}

// A select of the three targets that redraws the card's charts when it changes.
function targetPicker(onChange) {
  const select = element("select");
  fillSelect(select, DATA.targets.map(target => [target, target]), DATA.targets[0]);
  select.addEventListener("change", () => onChange(select.value));
  return element("div", { className: "controls" }, element("label", {}, ["Target", select]));
}

function classSizeCard(classSize) {
  const card = element("div", { className: "card" }, [
    element("h3", { text: "Do the classes with few images fail for lack of data?" }),
    element("p", { className: "muted", text: "Each trained model scored on validation class by class. The chart keeps only the classes with at least N train images: if the macro F1 climbs as the small classes leave, those are the ones pulling it down." }),
  ]);
  if (!classSize) { card.append(pendingBox("not run yet", ["python -m experiments.data_amount.class_size knn mlp"])); return card; }
  const models = [...new Set(classSize.thresholds.map(row => row.model))];
  const legendHolder = legend(models.map(model => ({ label: model, colour: modelColour(model) })));
  const area = element("div", { className: "chart" });
  const draw = target => lineChart(area, {
    series: models.map(model => ({
      label: model, colour: modelColour(model),
      points: classSize.thresholds.filter(row => row.model === model && row.target === target)
        .map(row => ({ x: Math.max(1, row.minimum_train_images), y: row.macro_f1, classes: row.classes })),
    })),
    xLabel: "Minimum train images of the classes kept (log scale)", yLabel: "Validation macro F1", xLogarithmic: true,
    xFormat: value => value === 1 ? "all" : formatCount(value),
    pointLabels: point => `${point.x === 1 ? "all classes" : `at least ${formatCount(point.x)} images`} · ${point.classes} classes`,
  });
  card.append(targetPicker(draw), legendHolder, area);
  draw(DATA.targets[0]);
  if (classSize.plot) card.append(element("div", { className: "plots" }, plotFigure(classSize.plot, "F1 of every class against its train images (top) and the same curves for the three targets (bottom)")));
  return card;
}

function learningCurveCard(curves) {
  const card = element("div", { className: "card" }, [
    element("h3", { text: "Would more data help?" }),
    element("p", { className: "muted", text: "The same model trained on 10%, 25%, 50% and 100% of train and scored on validation. A line still rising at the whole of train means more images would help; the rare classes (fewer than 50 train images) show it most." }),
  ]);
  const panels = Object.entries(curves).map(([modelName, curve]) => {
    const panel = element("div", {}, element("h4", { text: `${modelName.toUpperCase()}${curve ? ` · ${curve.seeds} seed${curve.seeds > 1 ? "s" : ""}` : ""}` }));
    if (!curve) { panel.append(pendingBox("not run yet", [`python -m experiments.data_amount.learning_curve ${modelName}`])); return { panel, draw: () => {} }; }
    const area = element("div", { className: "chart" });
    panel.append(legend(curve.groups.map((group, index) => ({ label: group, colour: seriesColour(index) }))), area);
    const draw = target => lineChart(area, {
      series: curve.groups.map((group, index) => ({
        label: group.split(" (")[0], colour: seriesColour(index),
        points: curve.rows.filter(row => row.target === target).map(row => ({ x: row.train_images, y: row[`${group}_mean`] ?? 0, spread: row[`${group}_std`] })),
      })),
      xLabel: "Train images used (log scale)", yLabel: "Validation macro F1", xLogarithmic: true,
    });
    return { panel, draw };
  });
  const drawAll = target => panels.forEach(({ draw }) => draw(target));
  card.append(targetPicker(drawAll), element("div", { className: "stack" }, panels.map(({ panel }) => panel)));
  drawAll(DATA.targets[0]);
  return card;
}

function seedExperimentCard({ title, note, results, command, draw, legendItems }) {
  const card = element("div", { className: "card" }, [element("h3", { text: title }), element("p", { className: "muted", text: note })]);
  const grid = element("div", { className: "grid-2" });
  for (const [modelName, summary] of Object.entries(results)) {
    const panel = element("div", {}, element("h4", { text: `${modelName.toUpperCase()}${summary ? ` · ${summary.seeds} seed${summary.seeds > 1 ? "s" : ""}` : ""}` }));
    if (!summary) {
      panel.append(pendingBox("not run yet", [command(modelName)]));
    } else {
      const area = element("div", { className: "chart" });
      panel.append(legend(typeof legendItems === "function" ? legendItems(summary) : legendItems), area);
      draw(area, summary);
    }
    grid.append(panel);
  }
  card.append(grid);
  return card;
}

function renderData() {
  const splits = DATA.dataset.images_per_split;
  const total = Object.values(splits).reduce((sum, count) => sum + count, 0);
  const tiles = Object.entries(splits).map(([split, count]) => tile(`${split} images`, formatCount(count), `${((100 * count) / total).toFixed(0)}% of the data`));
  for (const [target, counts] of Object.entries(DATA.dataset.train_class_counts)) {
    const largestShare = (100 * counts[0].images) / counts.reduce((sum, row) => sum + row.images, 0);
    tiles.push(tile(`${target} classes`, counts.length, `largest: ${counts[0].class} (${largestShare.toFixed(1)}% of train)`));
  }
  document.getElementById("data-tiles").replaceChildren(...tiles);

  const targetSelect = document.getElementById("data-target-select");
  fillSelect(targetSelect, DATA.targets.map(target => [target, target]), DATA.targets[0]);
  const draw = () => {
    const counts = DATA.dataset.train_class_counts[targetSelect.value] || [];
    horizontalBarChart(document.getElementById("class-count-chart"), {
      rows: counts.map(row => ({ label: row.class, value: row.images })),
      colour: seriesColour(0),
    });
  };
  targetSelect.addEventListener("change", draw);
  draw();

  document.getElementById("eda-gallery").replaceChildren(...DATA.eda_plots.map(path => plotFigure(path, path.split("/").pop().replace(".png", "").replaceAll("_", " "))));
}

// The whole project from scratch, in the order run_project.ipynb follows. [what it does, commands, where it runs]
const REGENERATE_STEPS = [
  ["Split the data and explore it", ["python -m splitData", "python -m eda"], "minutes"],
  ["Extract the ResNet18 features, the colour features and the augmented copies", ["python -m batch_extractor", "python -m colour_features", "python -m augmented_features"], "GPU recommended"],
  ["Train the feature models", ["python -m train_features dummy", "python -m train_features knn", "python -m train_features kmeans", "python -m train_features svm", "python -m train_features mlp_features", "python -m train_features knn --augmented", "python -m train_features kmeans --augmented"], "the SVM takes about an hour"],
  ["Train the networks", ["python -m train_images mlp", "python -m train_images cnn"], "GPU, hours"],
  ["Run the experiments and build the CNN per target", ["python -m experiments.compare_colour_features", "python -m experiments.neural_networks.mlp_capacity", "python -m experiments.neural_networks.augmentation_variants mlp", "python -m experiments.neural_networks.target_sets cnn --seeds 42 43 44", "python -m train_cnn_per_target", "python -m experiments.data_amount.class_size knn mlp cnn svm cnn_per_target mlp_features", "python -m experiments.data_amount.learning_curve knn --seeds 42 43 44"], "GPU, hours"],
  ["Evaluate every model on test", ["python -m evaluation <model>"], "minutes per model"],
  ["Rebuild the report figures and this dashboard", ["python -m report.make_figures", "python -m dashboard.build_data"], "minutes"],
];

function renderRegenerate() {
  const list = document.getElementById("regenerate-steps");
  list.replaceChildren(...REGENERATE_STEPS.map(([description, commands, cost]) => element("li", {}, [
    element("strong", { text: description }), element("span", { className: "muted", text: ` · ${cost}` }),
    element("pre", {}, element("code", { text: commands.join("\n") })),
  ])));
  const missing = missingResults();
  document.getElementById("regenerate-missing").replaceChildren(...(missing.length ? [pendingBox(`${missing.length} result${missing.length > 1 ? "s" : ""} missing`, missing.map(([subject, text]) => `${subject}: ${text}`))] : []));
}

function missingResults() {
  const items = [];
  for (const model of DATA.models) {
    for (const issue of model.issues) items.push([model.name, issue]);
  }
  const experiments = DATA.experiments;
  if (!experiments.colour_features) items.push(["colour features experiment", "python -m experiments.compare_colour_features"]);
  if (!experiments.mlp_capacity || experiments.mlp_capacity.seeds < 2) items.push(["MLP capacity sweep", "Run the sweep with 3 seeds per width: python -m experiments.neural_networks.mlp_capacity"]);
  for (const [name, results] of [["augmentation", experiments.augmentation], ["target sets", experiments.target_sets]]) {
    for (const [modelName, summary] of Object.entries(results)) {
      if (!summary) items.push([`${name} experiment · ${modelName}`, "Not run yet."]);
    }
  }
  if (!experiments.class_size) items.push(["class size analysis", "python -m experiments.data_amount.class_size knn mlp"]);
  for (const [modelName, curve] of Object.entries(experiments.learning_curve)) {
    if (!curve) items.push([`learning curve · ${modelName}`, `python -m experiments.data_amount.learning_curve ${modelName}`]);
  }
  if (!DATA.final_model) items.push(["final choice", "Choose the final model on validation macro F1 and report its test scores once."]);
  return items;
}

function renderMissingData() {
  document.querySelector("main").replaceChildren(pendingBox("no data", ["dashboard/data.js was not found. From the project root run: python -m dashboard.build_data"]));
}

if (DATA) {
  renderHeader();
  renderOverview();
  renderComparison();
  renderModelSection();
  renderExperiments();
  renderData();
  renderRegenerate();
} else {
  renderMissingData();
}
