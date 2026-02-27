/**
 * map.js — Leaflet map initialisation and route rendering.
 *
 * All map state lives here. The form submit handler posts to
 * POST /api/v1/routes/generate and draws the returned polyline.
 */

// ── Constants ─────────────────────────────────────────────────────
const API_ENDPOINT = "/api/v1/routes/generate";
const DEFAULT_CENTER = [42.3601, -71.0589]; // Boston Common
const DEFAULT_ZOOM = 13;
const ROUTE_COLOR = "#3a82f7";
const ROUTE_WEIGHT = 5;

// ── Map setup ─────────────────────────────────────────────────────
const map = L.map("map").setView(DEFAULT_CENTER, DEFAULT_ZOOM);

L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
  attribution:
    '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
  maxZoom: 19,
}).addTo(map);

/** Currently displayed route polyline (or null if none). */
let currentPolyline = null;

/** Start marker. */
let startMarker = null;

// ── DOM refs ──────────────────────────────────────────────────────
const form = document.getElementById("route-form");
const generateBtn = document.getElementById("generate-btn");
const statusMessage = document.getElementById("status-message");
const routeInfo = document.getElementById("route-info");
const routeDistanceEl = document.getElementById("route-distance");
const routeTypeDisplay = document.getElementById("route-type-display");

// ── Helpers ───────────────────────────────────────────────────────

/**
 * Show a status message to the user.
 *
 * @param {string} text - Message text.
 * @param {"error"|"loading"} type - Visual style class.
 */
function showStatus(text, type) {
  statusMessage.textContent = text;
  statusMessage.className = type;
  statusMessage.classList.remove("hidden");
}

/** Hide the status message. */
function clearStatus() {
  statusMessage.textContent = "";
  statusMessage.className = "hidden";
}

/**
 * Remove the existing route polyline and start marker from the map.
 */
function clearRoute() {
  if (currentPolyline) {
    map.removeLayer(currentPolyline);
    currentPolyline = null;
  }
  if (startMarker) {
    map.removeLayer(startMarker);
    startMarker = null;
  }
  routeInfo.classList.add("hidden");
}

/**
 * Draw a route polyline on the map and fit the viewport to it.
 *
 * @param {number[][]} coordinates - Array of [lat, lon] pairs.
 * @param {number} totalDistanceKm - Actual route length in kilometres.
 * @param {string} routeType - "loop" or "point_to_point".
 */
function drawRoute(coordinates, totalDistanceKm, routeType) {
  clearRoute();

  currentPolyline = L.polyline(coordinates, {
    color: ROUTE_COLOR,
    weight: ROUTE_WEIGHT,
    opacity: 0.85,
  }).addTo(map);

  // Place a marker at the start.
  const [startLat, startLon] = coordinates[0];
  startMarker = L.marker([startLat, startLon])
    .addTo(map)
    .bindPopup("Start")
    .openPopup();

  // Fit the map to the route bounds.
  map.fitBounds(currentPolyline.getBounds(), { padding: [40, 40] });

  // Update the info panel.
  routeDistanceEl.textContent = totalDistanceKm.toFixed(2);
  routeTypeDisplay.textContent =
    routeType === "loop" ? "Loop" : "Point to point";
  routeInfo.classList.remove("hidden");
}

// ── Form submission ───────────────────────────────────────────────

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  clearStatus();
  clearRoute();
  generateBtn.disabled = true;
  showStatus("Generating route…", "loading");

  const formData = new FormData(form);
  const payload = {
    start_location: formData.get("start_location"),
    distance: parseFloat(formData.get("distance")),
    distance_unit: formData.get("distance_unit"),
    route_type: formData.get("route_type"),
    surface_preference: formData.get("surface_preference"),
    elevation_preference: formData.get("elevation_preference"),
    pedestrian_paths: formData.get("pedestrian_paths"),
    avoid_busy_roads: formData.get("avoid_busy_roads") === "on",
  };

  try {
    const response = await fetch(API_ENDPOINT, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await response.json();

    if (!response.ok) {
      const detail =
        data?.detail ?? `Server error (${response.status})`;
      showStatus(detail, "error");
      return;
    }

    clearStatus();
    drawRoute(data.coordinates, data.total_distance_km, data.route_type);
  } catch (err) {
    showStatus(
      "Network error — is the server running? " + err.message,
      "error"
    );
  } finally {
    generateBtn.disabled = false;
  }
});
