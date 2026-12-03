// Tap (or click) selection for every scatter chart built with `tappable_points`: the dot nearest
// to the tap becomes the chart's `picked` value, whatever the input device. Vega's own click
// selection did not react to touch on a phone, so the nearest dot is found here, from the dots
// the view has drawn (marks whose data rows carry a `dot_id`).
const MOVE_LIMIT = 10; // px: a finger that moved further was scrolling, not tapping

function dotsOf(scene, offsetX = 0, offsetY = 0, found = []) {
  for (const item of scene.items ?? []) {
    if (scene.marktype === "symbol" && item.datum?.dot_id !== undefined) {
      found.push({ id: item.datum.dot_id, x: offsetX + item.x, y: offsetY + item.y });
    } else if (scene.marktype === "group") {
      for (const mark of item.items) dotsOf(mark, offsetX + item.x, offsetY + item.y, found);
    }
  }
  return found;
}

function nearestDot(view, element, event) {
  const canvas = element.querySelector("canvas, svg");
  const box = canvas.getBoundingClientRect();
  const [originX, originY] = view.origin();
  const x = event.clientX - box.left - originX;
  const y = event.clientY - box.top - originY;
  let best = null;
  for (const dot of dotsOf(view.scenegraph().root)) {
    const distance = (dot.x - x) ** 2 + (dot.y - y) ** 2;
    if (!best || distance < best.distance) best = { id: dot.id, distance };
  }
  return best?.id;
}

export function enableTapSelection(view, element) {
  let down = null;
  element.addEventListener("pointerdown", (event) => { down = { x: event.clientX, y: event.clientY }; });
  element.addEventListener("pointerup", (event) => {
    if (!down || Math.hypot(event.clientX - down.x, event.clientY - down.y) > MOVE_LIMIT) return;
    const id = nearestDot(view, element, event);
    if (id !== undefined) view.signal("picked", id).run();
  });
}
