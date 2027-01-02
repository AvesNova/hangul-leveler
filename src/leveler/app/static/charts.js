// Draws every .chart element from its Vega-Lite specification (computed and coloured on the
// server for the phone's light or dark setting). Runs on first load and after each htmx swap,
// and redraws when the colour scheme changes. Charts with tappable dots get tap selection.
import { enableTapSelection } from "./chart_taps.js";

const darkQuery = matchMedia("(prefers-color-scheme: dark)");

async function drawChart(element) {
  const scheme = darkQuery.matches ? "dark" : "light";
  const time_zone = Intl.DateTimeFormat().resolvedOptions().timeZone;
  const query = new URLSearchParams({ scheme, time_zone });
  const response = await fetch(`${element.dataset.specUrl}?${query}`);
  const specification = await response.json();
  const result = await vegaEmbed(element, specification, { actions: false });
  element.vegaView?.finalize();
  element.vegaView = result.view;
  if (specification.params?.some((param) => param.name === "picked")) enableTapSelection(result.view, element);
}

document.addEventListener("htmx:load", (event) => {
  event.target.querySelectorAll?.(".chart[data-spec-url]").forEach((element) => {
    if (!element.dataset.drawn) {
      element.dataset.drawn = "true";
      drawChart(element);
    }
  });
});

darkQuery.addEventListener("change", () => {
  document.querySelectorAll(".chart[data-drawn]").forEach(drawChart);
});
