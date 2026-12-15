// Standalone portfolio demonstration; no real GPS access or server.
function valid(lat, lon) {
  return Number.isFinite(lat) && Number.isFinite(lon) && Math.abs(lat) <= 90 && Math.abs(lon) <= 180;
}
export function distanceMetres(lat1, lon1, lat2, lon2) {
  if (!valid(lat1,lon1) || !valid(lat2,lon2)) throw new RangeError("Invalid coordinates");
  const rad = x => x * Math.PI / 180;
  const a = Math.sin(rad(lat2-lat1)/2)**2 + Math.cos(rad(lat1))*Math.cos(rad(lat2))*Math.sin(rad(lon2-lon1)/2)**2;
  return 2 * 6371000 * Math.asin(Math.sqrt(Math.max(0,Math.min(1,a))));
}
export function decide({distance, accuracy, radius, preview = false}) {
  if (preview === true) return "preview";
  if (!Number.isFinite(distance) || distance < 0 || !Number.isFinite(accuracy) || accuracy < 0 ||
      !Number.isFinite(radius) || radius <= 0) return "unknown";
  if (distance - accuracy > radius) return "outside";
  if (distance + accuracy <= radius) return "inside";
  return "uncertain";
}
