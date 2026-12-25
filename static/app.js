const PAGE = document.body.dataset.page || "dashboard";
const PREDICT_KEY = "hourglass_last_predict";
const PLACE_KEY = "xxf_place";
const PREFS_KEY = "xxf_prefs";

function dayPartLabel(d = new Date()) {
  const h = d.getHours();
  if (h >= 5 && h < 12) return "上午好";
  if (h >= 12 && h < 18) return "下午好";
  return "晚上好";
}

function setWelcome(user) {
  const el = document.getElementById("welcome-title");
  if (!el) return;
  const name = (user && (user.display_name || user.username)) || "你好";
  el.textContent = `${name}，${dayPartLabel()}！`;
}

function pad2(n) {
  return String(n).padStart(2, "0");
}

function nowText() {
  const d = new Date();
  return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
}

function clockTimeText(d = new Date()) {
  return `${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
}

function clockDateText(d = new Date()) {
  const weeks = "日一二三四五六";
  return `${d.getFullYear()}年${d.getMonth() + 1}月${d.getDate()}日 周${weeks[d.getDay()]}`;
}

function weatherKind(text, code) {
  const t = String(text || "");
  const c = String(code || "").toLowerCase();
  if (t.includes("雷") || c.includes("04") || c.includes("05") || c.includes("wmo95")) return "thunder";
  if (t.includes("雪") || /1[3-7]/.test(c) || c.includes("wmo7")) return "snow";
  if (t.includes("雨") || t.includes("阵雨") || /0[3-9]|1[0-2]|2[1-5]|80|81|82/.test(c)) return "rain";
  if (t.includes("雾") || t.includes("霾") || t.includes("沙") || c.includes("18") || c.includes("53") || c.includes("wmo45")) return "fog";
  if (t.includes("阴") || c.includes("d02") || c.includes("n02") || c.includes("wmo3")) return "overcast";
  if (t.includes("云") || c.includes("01") || c.includes("wmo1") || c.includes("wmo2")) return "cloud";
  return "sun";
}

function weatherSvg(kind) {
  const icons = {
    sun: '<svg viewBox="0 0 48 48" aria-hidden="true"><circle cx="24" cy="24" r="9" fill="#f5b942"/><g stroke="#f5b942" stroke-width="3" stroke-linecap="round"><path d="M24 6v5M24 37v5M6 24h5M37 24h5M11 11l3.5 3.5M33.5 33.5L37 37M37 11l-3.5 3.5M11 37l3.5-3.5"/></g></svg>',
    cloud: '<svg viewBox="0 0 48 48" aria-hidden="true"><circle cx="24" cy="24" r="8" fill="#f5b942"/><path d="M16 34h18a7 7 0 0 0 1-14 9 9 0 0 0-17-2 7 7 0 0 0-2 16z" fill="#c5d0e6"/></svg>',
    overcast: '<svg viewBox="0 0 48 48" aria-hidden="true"><path d="M14 34h20a8 8 0 0 0 1-16 10 10 0 0 0-19-2 8 8 0 0 0-2 18z" fill="#9aa7bf"/><path d="M12 38h18a6 6 0 0 0 .8-12 8 8 0 0 0-15-1.6A6.5 6.5 0 0 0 12 38z" fill="#c5d0e6"/></svg>',
    rain: '<svg viewBox="0 0 48 48" aria-hidden="true"><path d="M15 28h19a7 7 0 0 0 1-14 9 9 0 0 0-17-2 7 7 0 0 0-3 16z" fill="#8ea0c2"/><g stroke="#5b8def" stroke-width="2.4" stroke-linecap="round"><path d="M18 34v5M24 33v6M30 34v5"/></g></svg>',
    snow: '<svg viewBox="0 0 48 48" aria-hidden="true"><path d="M15 27h19a7 7 0 0 0 1-14 9 9 0 0 0-17-2 7 7 0 0 0-3 16z" fill="#c5d0e6"/><g fill="#7aa0d6"><circle cx="18" cy="36" r="1.8"/><circle cx="24" cy="39" r="1.8"/><circle cx="30" cy="36" r="1.8"/></g></svg>',
    thunder: '<svg viewBox="0 0 48 48" aria-hidden="true"><path d="M15 26h19a7 7 0 0 0 1-14 9 9 0 0 0-17-2 7 7 0 0 0-3 16z" fill="#8b93a7"/><path d="M26 26l-7 10h6l-2 8 9-12h-6z" fill="#f5b942"/></svg>',
    fog: '<svg viewBox="0 0 48 48" aria-hidden="true"><path d="M15 26h19a7 7 0 0 0 1-14 9 9 0 0 0-17-2 7 7 0 0 0-3 16z" fill="#c5d0e6"/><g stroke="#8b93a7" stroke-width="2.4" stroke-linecap="round"><path d="M14 32h20M16 37h16"/></g></svg>',
  };
  return icons[kind] || icons.sun;
}

function mountWeatherChip() {
  const welcome = document.querySelector(".welcome");
  if (!welcome) return null;
  let chip = document.getElementById("live-weather");
  if (chip) return chip;
  let meta = welcome.querySelector(".welcome-meta");
  if (!meta) {
    meta = document.createElement("div");
    meta.className = "welcome-meta";
    welcome.appendChild(meta);
  }
  meta.innerHTML = `
    <div class="weather-chip" id="live-weather">
      <div class="weather-icon" id="weather-icon">${weatherSvg("sun")}</div>
      <div class="weather-copy">
        <div class="weather-time" id="clock">${clockTimeText()}</div>
        <div class="weather-date" id="weather-date">${clockDateText()}</div>
        <div class="weather-cond"><span id="weather-temp">--</span><span id="weather-text">正在获取天气…</span></div>
      </div>
    </div>`;
  return document.getElementById("live-weather");
}

function tickClock() {
  const timeEl = document.getElementById("clock");
  const dateEl = document.getElementById("weather-date");
  const now = new Date();
  if (timeEl) timeEl.textContent = clockTimeText(now);
  if (dateEl) dateEl.textContent = clockDateText(now);
}

async function loadLiveWeather() {
  const tempEl = document.getElementById("weather-temp");
  const textEl = document.getElementById("weather-text");
  const iconEl = document.getElementById("weather-icon");
  if (!tempEl && !textEl) return;
  try {
    const place = typeof currentPlace === "function" ? currentPlace() : { city: "重庆市", station: "北碚天生监测站" };
    const qs = new URLSearchParams({ city: place.city || "", station: place.station || "" });
    const data = await fetch(`/api/live_weather?${qs}`).then((r) => {
      if (!r.ok) throw new Error("天气接口失败");
      return r.json();
    });
    const kind = weatherKind(data.weather, data.weather_code);
    if (iconEl) iconEl.innerHTML = weatherSvg(kind);
    if (tempEl) tempEl.textContent = data.temp == null ? "--" : `${Number(data.temp).toFixed(1)}°C`;
    if (textEl) textEl.textContent = data.weather || "--";
  } catch (err) {
    if (textEl) textEl.textContent = "天气暂不可用";
  }
}

const LOCATIONS = {
  北京市: ["奥体中心监测站"],
  重庆市: ["北碚天生监测站"],
};

function bindSearchSelect(root, getOptions, onPick) {
  const input = root.querySelector("input");
  const list = root.querySelector(".search-select-list");
  if (!input || !list) return;
  let chosen = input.value;
  const close = () => {
    list.hidden = true;
  };
  const render = () => {
    const q = input.value.trim().toLowerCase();
    const opts = getOptions().filter((name) => !q || String(name).toLowerCase().includes(q));
    list.innerHTML = "";
    if (!opts.length) {
      const empty = document.createElement("li");
      empty.className = "empty";
      empty.textContent = "暂无匹配";
      list.appendChild(empty);
    } else {
      opts.forEach((name) => {
        const li = document.createElement("li");
        li.textContent = name;
        li.dataset.value = name;
        if (name === chosen) li.classList.add("active");
        li.addEventListener("mousedown", (e) => {
          e.preventDefault();
          chosen = name;
          input.value = name;
          close();
          input.blur();
          if (onPick) onPick(name);
        });
        list.appendChild(li);
      });
    }
    list.hidden = false;
  };
  input.addEventListener("focus", render);
  input.addEventListener("click", render);
  input.addEventListener("input", render);
  input.addEventListener("blur", () => {
    setTimeout(() => {
      const match = getOptions().find((name) => name === input.value.trim());
      if (match) {
        const changed = chosen !== match;
        chosen = match;
        if (changed && onPick) onPick(match);
      } else {
        input.value = chosen;
      }
      close();
    }, 120);
  });
  return {
    setValue(v) {
      chosen = v;
      input.value = v;
    },
  };
}

const CITY_ALIASES = {
  北京: "北京市",
  北京市: "北京市",
  重庆: "重庆市",
  重庆市: "重庆市",
  北碚: "重庆市",
};
const STATION_ALIASES = {
  奥体中心: "奥体中心监测站",
  奥体中心监测站: "奥体中心监测站",
  Aotizhongxin: "奥体中心监测站",
  天生: "北碚天生监测站",
  北碚: "北碚天生监测站",
  北碚天生: "北碚天生监测站",
  北碚天生监测站: "北碚天生监测站",
};
const locationPickers = [];
let placeReady = false;
let selectedPlace = { city: "重庆市", station: "北碚天生监测站" };

function normalizeCity(name) {
  const raw = String(name || "").trim();
  return CITY_ALIASES[raw] || (LOCATIONS[raw] ? raw : Object.keys(LOCATIONS)[0]);
}

function normalizeStation(city, name) {
  const raw = String(name || "").trim();
  const canon = STATION_ALIASES[raw] || raw;
  const list = LOCATIONS[city] || [];
  return list.includes(canon) ? canon : list[0] || "";
}

function readSavedPlace() {
  try {
    const raw = sessionStorage.getItem(PLACE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    const city = normalizeCity(parsed.city);
    const station = normalizeStation(city, parsed.station);
    if (city && station) return { city, station };
  } catch (err) {
    return null;
  }
  return null;
}

function readPrefs() {
  try {
    return JSON.parse(localStorage.getItem(PREFS_KEY) || "{}") || {};
  } catch (err) {
    return {};
  }
}

function writePrefs(partial) {
  const next = { ...readPrefs(), ...partial };
  try {
    localStorage.setItem(PREFS_KEY, JSON.stringify(next));
  } catch (err) {
    /* ignore quota */
  }
  return next;
}

function applyChartPrefs(src) {
  const prefs = src || readPrefs();
  const hist = String(prefs.default_hist_days || "15");
  const fut = String(prefs.default_forecast_days || "1");
  const histEl = document.getElementById("chart-hist");
  const futEl = document.getElementById("chart-forecast");
  if (histEl && ["7", "15", "30"].includes(hist)) histEl.value = hist;
  if (futEl && ["1", "3", "5", "7"].includes(fut)) futEl.value = fut;
  return { hist, fut };
}

function preferredHistDays() {
  const fromChart = document.getElementById("chart-hist")?.value;
  const fromPrefs = readPrefs().default_hist_days;
  const n = Number(fromChart || fromPrefs || 15);
  return [7, 15, 30].includes(n) ? n : 15;
}

function clearDatasetCaches() {
  const keys = [];
  for (let i = 0; i < sessionStorage.length; i += 1) {
    const key = sessionStorage.key(i);
    if (key && key.startsWith("xxf_ds:")) keys.push(key);
  }
  keys.forEach((key) => sessionStorage.removeItem(key));
}

function rememberPlace(place) {
  selectedPlace = { city: place.city, station: place.station };
  sessionStorage.setItem(PLACE_KEY, JSON.stringify(selectedPlace));
  writePrefs({ city: selectedPlace.city, station: selectedPlace.station });
}

function persistPlace(place) {
  rememberPlace(place);
  fetch("/api/place", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(place),
  }).catch(() => {});
}

function currentPlace() {
  if (PAGE !== "profile" && typeof locationPickers !== "undefined" && locationPickers.length) {
    selectedPlace = locationPickers[0].get();
  }
  return selectedPlace;
}

function applyUserLocation(user) {
  const prefs = readPrefs();
  const saved = readSavedPlace();
  const source = user && (user.city || user.station) ? user : prefs.city ? prefs : saved;
  const city = normalizeCity(source && source.city);
  const station = normalizeStation(city, source && source.station);
  rememberPlace({ city, station });
  locationPickers.forEach((picker) => picker.set(city, station));
}

function onPlaceChanged() {
  if (!placeReady || PAGE === "profile") return;
  extrasToken = "";
  persistPlace(currentPlace());
  loadLiveWeather();
  loadDataset().catch((err) => {
    const status = document.getElementById("status-text");
    if (status) status.textContent = `数据集载入失败：${err.message}`;
  });
}

function initLocationPair(cityRoot, stationRoot) {
  const cities = Object.keys(LOCATIONS);
  let city = cities[0];
  let station = (LOCATIONS[city] || [])[0] || "";
  cityRoot.querySelector("input").value = city;
  stationRoot.querySelector("input").value = station;
  const stationCtl = bindSearchSelect(
    stationRoot,
    () => LOCATIONS[city] || [],
    (name) => {
      station = name;
      onPlaceChanged();
    }
  );
  const cityCtl = bindSearchSelect(
    cityRoot,
    () => cities,
    (name) => {
      city = name;
      station = (LOCATIONS[city] || [])[0] || "";
      stationCtl.setValue(station);
      onPlaceChanged();
    }
  );
  locationPickers.push({
    get: () => ({ city, station }),
    set(nextCity, nextStation) {
      city = normalizeCity(nextCity);
      station = normalizeStation(city, nextStation);
      cityCtl.setValue(city);
      stationCtl.setValue(station);
    },
  });
}

function initLocationFilters() {
  const cities = document.querySelectorAll('.search-select[data-field="city"]');
  const stations = document.querySelectorAll('.search-select[data-field="station"]');
  const n = Math.min(cities.length, stations.length);
  for (let i = 0; i < n; i += 1) initLocationPair(cities[i], stations[i]);
}

initLocationFilters();
applyChartPrefs(readPrefs());
(function hydratePlace() {
  const prefs = readPrefs();
  const saved = readSavedPlace();
  const src = prefs.city ? prefs : saved;
  if (!src || !src.city) return;
  const city = normalizeCity(src.city);
  const station = normalizeStation(city, src.station);
  rememberPlace({ city, station });
  locationPickers.forEach((picker) => picker.set(city, station));
})();
mountWeatherChip();
tickClock();
setInterval(tickClock, 1000);
setInterval(loadLiveWeather, 120000);
setInterval(pollAqiStatus, 5 * 60 * 1000);
document.addEventListener("mousedown", (e) => {
  document.querySelectorAll(".search-select").forEach((root) => {
    if (root.contains(e.target)) return;
    const list = root.querySelector(".search-select-list");
    if (list) list.hidden = true;
  });
});

function aqiMarkArea() {
  return {
    silent: true,
    data: [
      [{ yAxis: 0, itemStyle: { color: "rgba(52,211,153,0.16)" } }, { yAxis: 35 }],
      [{ yAxis: 35, itemStyle: { color: "rgba(251,191,36,0.16)" } }, { yAxis: 75 }],
      [{ yAxis: 75, itemStyle: { color: "rgba(249,115,22,0.16)" } }, { yAxis: 115 }],
      [{ yAxis: 115, itemStyle: { color: "rgba(239,68,68,0.16)" } }, { yAxis: 500 }],
    ],
  };
}
function aqiDot(v) {
  if (v <= 35) return "dot-good";
  if (v <= 75) return "dot-ok";
  if (v <= 115) return "dot-bad";
  return "dot-heavy";
}
function aqiLabel(v) {
  if (v <= 35) return "优";
  if (v <= 75) return "良";
  if (v <= 115) return "轻微";
  if (v <= 150) return "中度";
  if (v <= 250) return "重度";
  return "严重";
}
function aqiTone(v) {
  if (v <= 35) return "lvl-good";
  if (v <= 75) return "lvl-ok";
  if (v <= 115) return "lvl-light";
  if (v <= 150) return "lvl-mid";
  if (v <= 250) return "lvl-heavy";
  return "lvl-severe";
}

const charts = {};
function makeChart(id) {
  const el = document.getElementById(id);
  if (!el || typeof echarts === "undefined") return null;
  const c = echarts.init(el);
  charts[id] = c;
  return c;
}
window.addEventListener("resize", () => Object.values(charts).forEach((c) => c.resize()));

function setText(id, value) {
  const el = document.getElementById(id);
  if (el) el.textContent = value;
}

function setMetrics(m) {
  setText("metric-pm25", m.pm25_24h.toFixed(1));
  setText("metric-temp", m.temp_24h.toFixed(1));
  setText("metric-wind", m.wspm_24h.toFixed(1));
}
function setPollutants(p) {
  if (!p) return;
  const n = (key, digits) => {
    const v = Number(p[key]);
    return Number.isFinite(v) ? v.toFixed(digits) : "--";
  };
  const u = (text, unit) => (text === "--" ? "--" : `${text} ${unit}`);
  setText("p-pm25", u(n("PM2.5", 1), "μg/m³"));
  setText("p-pm10", u(n("PM10", 1), "μg/m³"));
  setText("p-so2", u(n("SO2", 1), "μg/m³"));
  setText("p-no2", u(n("NO2", 1), "μg/m³"));
  setText("p-co", u(n("CO", 0), "μg/m³"));
  setText("p-o3", u(n("O3", 1), "μg/m³"));
}
function setEnvironment(env, source) {
  if (!env) return;
  if (document.getElementById("e-temp") && Number.isFinite(env.TEMP)) setText("e-temp", `${env.TEMP.toFixed(1)} °C`);
  if (document.getElementById("e-rh") && Number.isFinite(env.RH)) setText("e-rh", `${env.RH.toFixed(0)} %`);
  if (document.getElementById("e-wspm") && Number.isFinite(env.WSPM)) setText("e-wspm", `${env.WSPM.toFixed(1)} m/s`);
  if (document.getElementById("e-rain") && Number.isFinite(env.RAIN)) setText("e-rain", `${env.RAIN.toFixed(1)} mm`);
  if (document.getElementById("e-aqi")) {
    if (Number.isFinite(env.AQI)) {
      const lvl = env.AQI_LEVEL ? ` · ${env.AQI_LEVEL}` : "";
      setText("e-aqi", `${env.AQI}${lvl}`);
    } else {
      setText("e-aqi", "--");
    }
  }
  if (document.getElementById("e-pres") && Number.isFinite(env.PRES)) setText("e-pres", `${env.PRES.toFixed(1)} hPa`);
  if (document.getElementById("e-dewp") && Number.isFinite(env.DEWP)) setText("e-dewp", `${env.DEWP.toFixed(1)} °C`);
  if (document.getElementById("e-source")) {
    setText("e-source", source && source.includes("实时") ? "已并入实时流" : "数据集");
  }
  if (document.getElementById("e-wd")) setText("e-wd", env.WD || "--");
}

function typeWriter(text, id = "advice-box") {
  const box = document.getElementById(id);
  if (!box || !text) return;
  box.classList.remove("caret");
  box.textContent = text;
}

function renderHistory(daily) {
  const box = document.getElementById("history-list");
  if (!box) return;
  const rows = (daily || []).slice().reverse();
  box.innerHTML = rows
    .map(
      (d) =>
        `<div class="history-item"><span><i class="dot ${aqiDot(d.pm25)}"></i>${d.date}</span><span>${d.pm25.toFixed(1)} μg/m³ · ${aqiLabel(d.pm25)}</span></div>`
    )
    .join("");
}

function renderRealtime(hourly, ingested) {
  const box = document.getElementById("realtime-list");
  if (!box) return;
  if (!ingested) {
    box.className = "queue-empty";
    box.textContent = "实时数据源写入数据集后才会在此显示。";
    return;
  }
  if (!(hourly || []).length) {
    box.className = "queue-empty";
    box.textContent = "今日暂无 PM2.5 小时数据。";
    return;
  }
  box.className = "queue-scroll";
  box.innerHTML = (hourly || [])
    .slice()
    .reverse()
    .map(
      (h) =>
        `<div class="queue-item"><span>${h.time}</span><span class="queue-level ${aqiTone(h.pm25)}">${aqiLabel(h.pm25)}</span><span>${h.pm25} μg/m³</span></div>`
    )
    .join("");
}

function renderNext2h(block) {
  const list = document.getElementById("next2h-list");
  const advice = document.getElementById("next2h-advice");
  if (!list) return;
  const hours = (block && block.hours) || [];
  if (!hours.length) {
    list.innerHTML = "";
    if (advice) advice.textContent = (block && block.advice) || "暂无未来两小时预测。";
    return;
  }
  list.innerHTML = hours
    .map(
      (h) =>
        `<div class="queue-item"><span>${h.time}</span><span class="queue-level ${aqiTone(h.pm25)}">${h.level || aqiLabel(h.pm25)}</span><span>${Number(h.pm25).toFixed(2)} μg/m³</span></div>`
    )
    .join("");
  if (advice) advice.textContent = block.advice || "";
}

let hourlyRecentAll = [];

function renderHourlyChart(rows) {
  if (rows) hourlyRecentAll = rows;
  const chart = charts["hourly-chart"] || makeChart("hourly-chart");
  if (!chart) return;
  const metric = document.getElementById("hist-metric")?.value || "PM2.5";
  const hours = Number(document.getElementById("hist-hours")?.value || 48);
  const ordered = (hourlyRecentAll || []).slice(-hours);
  const axis = ordered.map((r) => {
    const t = String(r.time || "");
    return t.length >= 16 ? t.slice(5, 16) : t;
  });
  const vals = ordered.map((r) => {
    const v = Number(r[metric]);
    return Number.isFinite(v) ? v : null;
  });
  const finite = vals.filter((v) => v != null);
  const titleEl = document.getElementById("hist-chart-title");
  if (titleEl) titleEl.textContent = `近 ${hours} 小时真实观测`;
  if (finite.length) {
    setText("hist-last", finite[finite.length - 1].toFixed(1));
    setText("hist-mean", (finite.reduce((a, b) => a + b, 0) / finite.length).toFixed(1));
    setText("hist-peak", Math.max(...finite).toFixed(1));
  }
  const series = [
    {
      name: "真实观测",
      type: "line",
      smooth: true,
      showSymbol: false,
      connectNulls: false,
      data: vals,
      lineStyle: { width: 2.4, color: "#6d5efc" },
      areaStyle: {
        color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
          { offset: 0, color: "rgba(109,94,252,0.20)" },
          { offset: 1, color: "rgba(109,94,252,0.02)" },
        ]),
      },
    },
  ];
  if (metric === "PM2.5") series[0].markArea = aqiMarkArea();
  const opt = lineOption(axis, series);
  if (metric === "TEMP") delete opt.yAxis.min;
  chart.setOption(opt, true);
  setTimeout(() => chart.resize(), 50);
  setTimeout(() => chart.resize(), 250);
}

function renderHourlyTable(rows) {
  const tb = document.getElementById("hourly-table");
  if (!tb) return;
  tb.innerHTML = (rows || [])
    .slice()
    .reverse()
    .map(
      (r) =>
        `<tr><td>${r.time}</td><td>${r["PM2.5"]}</td><td>${r.PM10}</td><td>${r.SO2}</td><td>${r.NO2}</td><td>${r.CO}</td><td>${r.O3}</td><td>${r.TEMP}</td><td>${r.WSPM}</td></tr>`
    )
    .join("");
}

let forecastDailyAll = [];
let historyDailyAll = [];
let historyDailyByMetric = {};

function metricUnit(metric) {
  if (metric === "TEMP") return "°C";
  if (metric === "WSPM") return "m/s";
  if (metric === "PRES") return "hPa";
  return "μg/m³";
}

function dailyRowValue(d) {
  const v = d && (d.value != null ? d.value : d.pm25);
  return Number(v);
}

function fillYmFilters(yearId, monthId, daily) {
  const yearSel = document.getElementById(yearId);
  const monthSel = document.getElementById(monthId);
  if (!yearSel || !monthSel) return;
  const years = [...new Set((daily || []).map((d) => String(d.date).slice(0, 4)).filter(Boolean))].sort();
  if (!years.length) years.push(String(new Date().getFullYear()));
  const prevY = yearSel.value;
  const prevM = monthSel.value;
  yearSel.innerHTML = years.map((y) => `<option value="${y}">${y} 年</option>`).join("");
  monthSel.innerHTML = Array.from({ length: 12 }, (_, i) => {
    const m = String(i + 1).padStart(2, "0");
    return `<option value="${m}">${i + 1} 月</option>`;
  }).join("");
  const latest = (daily && daily.length ? daily[daily.length - 1].date : "") || "";
  yearSel.value = years.includes(prevY) ? prevY : latest.slice(0, 4) || years[years.length - 1];
  monthSel.value = prevM || latest.slice(5, 7) || "01";
  if (![...yearSel.options].some((o) => o.value === yearSel.value)) yearSel.selectedIndex = yearSel.options.length - 1;
}

function applyYmGrid(all, yearId, monthId, boxId, emptyKind) {
  const box = document.getElementById(boxId);
  if (!box) return;
  const yearSel = document.getElementById(yearId);
  const monthSel = document.getElementById(monthId);
  const y = yearSel ? yearSel.value : "";
  const m = monthSel ? monthSel.value : "";
  const rows = (all || []).filter((d) => String(d.date).slice(0, 7) === `${y}-${m}`);
  if (!rows.length) {
    box.className = "empty-hint";
    box.textContent = y && m ? `${y} 年 ${Number(m)} 月暂无${emptyKind}。` : `暂无${emptyKind}。`;
    return;
  }
  box.className = "forecast-grid";
  box.innerHTML = rows
    .map(
      (d) =>
        `<div class="history-item"><span><i class="dot ${aqiDot(d.pm25)}"></i>${d.date}</span><span>${d.pm25.toFixed(1)} μg/m³ · ${aqiLabel(d.pm25)}</span></div>`
    )
    .join("");
}

function applyForecastFilter() {
  applyYmGrid(forecastDailyAll, "forecast-year", "forecast-month", "forecast-table", "日均预测");
}

function applyHistoryMonthFilter() {
  const box = document.getElementById("history-month-grid");
  if (!box) return;
  const metric = document.getElementById("hist-metric")?.value || "PM2.5";
  const all = historyDailyByMetric[metric] || historyDailyAll;
  const yearSel = document.getElementById("history-year");
  const monthSel = document.getElementById("history-month");
  const y = yearSel ? yearSel.value : "";
  const m = monthSel ? monthSel.value : "";
  const rows = (all || []).filter((d) => String(d.date).slice(0, 7) === `${y}-${m}`);
  const unit = metricUnit(metric);
  if (!rows.length) {
    box.className = "empty-hint";
    box.textContent = y && m ? `${y} 年 ${Number(m)} 月暂无日均记录。` : "暂无日均记录。";
    return;
  }
  box.className = "forecast-grid";
  box.innerHTML = rows
    .map((d) => {
      const v = dailyRowValue(d);
      const n = Number.isFinite(v) ? v.toFixed(1) : "--";
      const extra = metric === "PM2.5" && Number.isFinite(v) ? ` · ${aqiLabel(v)}` : "";
      const tone = metric === "PM2.5" && Number.isFinite(v) ? aqiDot(v) : "dot-ok";
      return `<div class="history-item"><span><i class="dot ${tone}"></i>${d.date}</span><span>${n} ${unit}${extra}</span></div>`;
    })
    .join("");
}

function renderForecastTable(daily) {
  const box = document.getElementById("forecast-table");
  if (!box) return;
  forecastDailyAll = daily || [];
  if (!forecastDailyAll.length) {
    box.className = "empty-hint";
    box.textContent = "暂无测试集 LSTM 日均结果。";
    return;
  }
  fillYmFilters("forecast-year", "forecast-month", forecastDailyAll);
  applyForecastFilter();
}

function renderHistoryMonth(daily) {
  const box = document.getElementById("history-month-grid");
  if (!box) return;
  if (daily && !Array.isArray(daily) && typeof daily === "object") {
    historyDailyByMetric = daily;
    historyDailyAll = daily["PM2.5"] || Object.values(daily)[0] || [];
  } else {
    historyDailyAll = daily || [];
    historyDailyByMetric = { "PM2.5": historyDailyAll };
  }
  if (!historyDailyAll.length) {
    box.className = "empty-hint";
    box.textContent = "暂无日均记录。";
    return;
  }
  fillYmFilters("history-year", "history-month", historyDailyAll);
  applyHistoryMonthFilter();
}

function lineOption(axis, series) {
  return {
    backgroundColor: "#fff",
    textStyle: { fontFamily: "Microsoft YaHei, sans-serif", color: "#64748b" },
    tooltip: {
      trigger: "axis",
      valueFormatter: (v) => (v == null || v === "-" ? "-" : Number(v).toFixed(2)),
    },
    legend: { data: series.map((s) => s.name), top: 0, type: "scroll", textStyle: { color: "#64748b" } },
    grid: { left: 48, right: 28, top: 40, bottom: 28 },
    xAxis: {
      type: "category",
      boundaryGap: false,
      data: axis,
      axisLabel: { color: "#94a3b8", hideOverlap: true },
      axisLine: { lineStyle: { color: "#e2e8f0" } },
    },
    yAxis: {
      type: "value",
      min: 0,
      axisLabel: { color: "#94a3b8" },
      splitLine: { lineStyle: { color: "#eef2f7" } },
    },
    series,
  };
}

function renderMainChart(payload) {
  const chart = charts["main-chart"] || makeChart("main-chart");
  if (!chart) return;
  const axis = payload.axis || [];
  const series = [];
  if (payload.real && payload.real.length) {
    const realSeries = {
      name: "真实观测",
      type: "line",
      smooth: true,
      showSymbol: false,
      connectNulls: false,
      data: payload.real,
      lineStyle: { width: 2.4, color: "#6d5efc" },
      areaStyle: {
        color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
          { offset: 0, color: "rgba(109,94,252,0.20)" },
          { offset: 1, color: "rgba(109,94,252,0.02)" },
        ]),
      },
    };
    if (payload.metric === "PM2.5") realSeries.markArea = aqiMarkArea();
    series.push(realSeries);
  }
  if (payload.hindcast && payload.hindcast.length) {
    series.push({
      name: "到期预测",
      type: "line",
      smooth: true,
      showSymbol: false,
      connectNulls: false,
      data: payload.hindcast,
      lineStyle: { width: 2.2, color: "#22c55e" },
    });
  }
  if (payload.forecast && payload.forecast.some((v) => v !== null)) {
    series.push({
      name:
        payload.forecast_source === "prsa"
          ? "历史相似预测"
          : payload.forecast_source === "cams"
            ? "CAMS 空气质量预报"
            : "未到期预测",
      type: "line",
      smooth: true,
      showSymbol: false,
      connectNulls: false,
      data: payload.forecast,
      lineStyle: { width: 2.4, type: "dashed", color: "#f59e0b" },
    });
  }
  if (payload.outlook && payload.outlook.some((v) => v !== null)) {
    series.push({
      name: "趋势参考（非预报）",
      type: "line",
      smooth: true,
      showSymbol: false,
      connectNulls: false,
      data: payload.outlook,
      lineStyle: { width: 1.8, type: "dotted", color: "#94a3b8" },
    });
  }
  if (payload.split_label && payload.forecast_days > 0) {
    series[0] = series[0] || { type: "line", data: [] };
    series[0].markLine = {
      silent: true,
      symbol: "none",
      label: { formatter: "预测起点", color: "#d97706" },
      lineStyle: { type: "dashed", color: "#f59e0b" },
      data: [{ xAxis: payload.split_label }],
    };
  }
  const hist = payload.hist_days || 15;
  const fut = payload.forecast_days || 0;
  setText(
    "chart-title",
    payload.has_model
      ? payload.forecast_source === "prsa"
        ? `近 ${hist} 日观测 + 历史相似 ${fut} 日`
        : payload.forecast_source === "cams"
          ? `近 ${hist} 日观测 + CAMS ${fut} 日预报`
          : `到期预测 · 近 ${hist} 日` + (fut > 0 ? ` + 未到期 ${fut} 日` : "")
      : `近 ${hist} 日真实观测`
  );
  if (payload.rmse != null) setText("chart-rmse", Number(payload.rmse).toFixed(2));
  if (payload.mae != null) setText("chart-mae", Number(payload.mae).toFixed(2));
  const opt = lineOption(axis, series);
  if (payload.metric === "TEMP" || payload.metric === "DEWP") delete opt.yAxis.min;
  chart.setOption(opt, true);
  setTimeout(() => chart.resize(), 50);
  setTimeout(() => chart.resize(), 250);

  if (payload.forecast && payload.forecast_days > 0) {
    const future = payload.forecast.filter((v) => v !== null);
    if (future.length) {
      const peak = Math.max(...future);
      const mean = future.reduce((a, b) => a + b, 0) / future.length;
      setText("forecast-peak", peak.toFixed(2));
      setText("forecast-mean", mean.toFixed(2));
    }
  }
}

async function loadMainChart() {
  const chartEl = document.getElementById("main-chart");
  if (!chartEl) return;
  const loading = document.getElementById("chart-loading");
  if (loading) loading.classList.remove("hidden");
  const metric = document.getElementById("chart-metric")?.value || "PM2.5";
  const histDays = document.getElementById("chart-hist")?.value || "15";
  const forecastDays = document.getElementById("chart-forecast")?.value || "1";
  const status = document.getElementById("status-text");
  if (status) status.textContent = "正在生成数据图（真实值 + 模型）…";
  try {
    const place = currentPlace();
    const qs = new URLSearchParams({
      metric,
      hist_days: histDays,
      forecast_days: forecastDays,
      city: place.city,
      station: place.station,
    });
    const payload = await fetch(`/api/chart?${qs}`).then((r) => {
      if (!r.ok) throw new Error("数据图接口失败");
      return r.json();
    });
    renderMainChart(payload);
    if (status) status.textContent = `数据图已更新：${payload.metric} · 近 ${payload.hist_days} 日` + (payload.forecast_days ? ` · 未来 ${payload.forecast_days} 日` : "");
  } finally {
    if (loading) loading.classList.add("hidden");
  }
}

const SERIES_CN = {
  TEMP: "气温",
  PRES: "气压",
  DEWP: "露点",
  RAIN: "降雨",
  WSPM: "风速",
  "PM2.5": "细颗粒物 PM2.5",
  PM10: "可吸入颗粒物 PM10",
  SO2: "二氧化硫",
  NO2: "二氧化氮",
  CO: "一氧化碳",
  O3: "臭氧",
};

function renderMulti(id, seriesMap, names) {
  const chart = charts[id] || makeChart(id);
  if (!chart || !seriesMap) return;
  const colors = ["#6d5efc", "#22c55e", "#f59e0b", "#ef4444", "#0ea5e9", "#ec4899"];
  const palette = { "PM2.5": "#6d5efc", PM10: "#22c55e", SO2: "#f59e0b", NO2: "#ef4444", CO: "#0ea5e9", O3: "#ec4899", TEMP: "#6d5efc", PRES: "#22c55e", WSPM: "#f59e0b" };
  const first = seriesMap[names[0]] || [];
  const axis = first.map((d) => d.date);
  const series = names.map((name, i) => ({
    name: SERIES_CN[name] || name,
    type: "line",
    smooth: true,
    showSymbol: false,
    data: (seriesMap[name] || []).map((d) => d.value),
    lineStyle: { width: 2, color: palette[name] || colors[i % colors.length] },
  }));
  chart.setOption(lineOption(axis, series), true);
}

const DS_CACHE_KEY = "xxf_ds";
let extrasToken = "";

function dsCacheKey() {
  const place = currentPlace();
  return `${DS_CACHE_KEY}:${PAGE}:${place.station || ""}`;
}

function readDatasetCache() {
  try {
    const raw = sessionStorage.getItem(dsCacheKey());
    return raw ? JSON.parse(raw) : null;
  } catch (err) {
    return null;
  }
}

function writeDatasetCache(data) {
  try {
    sessionStorage.setItem(dsCacheKey(), JSON.stringify(data));
  } catch (err) {
    /* ignore quota */
  }
}

function fallbackPollutantAdvice(p) {
  const pm = Number(p && p["PM2.5"]);
  if (Number.isFinite(pm) && pm > 150) return "六项污染物总体偏高，宜减少开窗与户外停留，外出佩戴口罩，儿童老人尽量留在室内，通勤缩短路边暴露。";
  if (Number.isFinite(pm) && pm > 75) return "部分污染物偏高，宜减少高强度户外运动，出门佩戴口罩，室内短时通风即可，敏感人群少在交通干道停留。";
  if (Number.isFinite(pm) && pm > 35) return "六项浓度总体尚可，日常出行无妨。室内可短时开窗，儿童老人避免剧烈运动，路边不宜久留。";
  return "六项污染物总体较低，适合开窗换气与户外活动。敏感人群仍宜减少路边停留，午后避免长时间暴晒运动。";
}

function fallbackMeteoAdvice(env) {
  const aqi = Number(env && env.AQI);
  const temp = Number(env && env.TEMP);
  const wind = Number(env && env.WSPM);
  if (Number.isFinite(aqi) && aqi > 150) return "空气偏差且扩散条件一般，尽量少开窗、少在户外停留。外出添衣保暖并佩戴口罩，通勤选室内换乘。室内以温水补水为主，待空气好转再做短时通风。";
  if (Number.isFinite(wind) && wind < 1.5) return "风力偏弱、近地面容易积聚，开窗宜短、宜选背风时段。体感偏凉时添一件外衣，出行避免路边久留。室内保持补水，敏感人群减少户外停留。";
  if (Number.isFinite(temp) && temp < 8) return "体感偏凉，外出请添衣防风。空气尚可时可短时开窗换气，步行通勤缩短停留。室内温水补水即可，不宜安排剧烈户外运动。";
  return "气象条件总体平稳，适合短时开窗与日常出行。按体感增减衣物，空气较好时可适度户外活动。通勤注意防风，室内保持常规补水即可。";
}

function fallbackDashboardAdvice() {
  return "饮食保持清淡补水，衣着按凉意添一件，室内宜开窗换气，出行散步和通勤都较适宜。";
}

function showAdvice(id, text) {
  const box = document.getElementById(id);
  if (!box || !text) return;
  box.classList.remove("caret");
  box.textContent = text;
}

function loadPageAdvice(kind, id) {
  const place = currentPlace();
  const qs = new URLSearchParams({ kind, city: place.city || "", station: place.station || "" });
  fetch(`/api/advice?${qs}`)
    .then((r) => (r.ok ? r.json() : null))
    .then((data) => {
      if (data && data.text) showAdvice(id, data.text);
    })
    .catch(() => {});
}

function startPageExtras(data) {
  const token = `${PAGE}|${data.station || ""}|${data.end || ""}`;
  const same = token === extrasToken;
  extrasToken = token;
  if (PAGE === "dashboard" || PAGE === "predict") {
    if (!same) {
      loadMainChart().catch((err) => {
        const status = document.getElementById("status-text");
        if (status) status.textContent = `数据图失败：${err.message}`;
      });
      const place = currentPlace();
      const pqs = new URLSearchParams({ city: place.city, station: place.station });
      fetch(`/api/predict_15d?${pqs}`)
        .then((r) => (r.ok ? r.json() : null))
        .then((pred) => {
          if (!pred) return;
          sessionStorage.setItem(PREDICT_KEY, JSON.stringify(pred));
          renderForecastTable(pred.forecast_daily);
          if (pred.metrics) {
            if (pred.metrics.forecast_peak != null) setText("forecast-peak", Number(pred.metrics.forecast_peak).toFixed(1));
            if (pred.metrics.forecast_mean != null) setText("forecast-mean", Number(pred.metrics.forecast_mean).toFixed(1));
          }
          if (PAGE === "dashboard" && pred.advice) typeWriter(pred.advice);
        })
        .catch(() => {});
    }
    if (PAGE === "dashboard") {
      showAdvice("advice-box", data.health_advice || fallbackDashboardAdvice());
      loadPageAdvice("dashboard", "advice-box");
    }
  }
  if (PAGE === "pollutants") {
    showAdvice("pollutant-advice", data.pollutant_advice || fallbackPollutantAdvice(data.pollutants));
    const all = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"];
    const only = new URLSearchParams(window.location.search).get("metric");
    const names = all.includes(only) ? [only] : all;
    const days = preferredHistDays();
    try {
      renderMulti("pollutant-chart", sliceSeriesMap(data.daily_series, days), names);
    } catch (err) {
      /* chart optional */
    }
    const kicker = document.querySelector(".hero-kicker");
    if (kicker) kicker.textContent = names.length === 1 ? `${names[0]} ${days} 日变化` : `六项污染物 ${days} 日变化`;
    loadPageAdvice("pollutant", "pollutant-advice");
  }
  if (PAGE === "meteo") {
    showAdvice("meteo-advice", (data.environment && data.environment.ADVICE) || fallbackMeteoAdvice(data.environment));
    try {
      renderMulti("meteo-chart", sliceSeriesMap(data.daily_series, preferredHistDays()), ["TEMP", "PRES", "WSPM"]);
    } catch (err) {
      /* chart optional */
    }
    loadPageAdvice("meteo", "meteo-advice");
  }
}

function sliceDaily(list, days) {
  const n = Number(days) || preferredHistDays();
  return Array.isArray(list) ? list.slice(-n) : [];
}

function sliceSeriesMap(seriesMap, days) {
  const n = Number(days) || preferredHistDays();
  const out = {};
  Object.keys(seriesMap || {}).forEach((key) => {
    out[key] = sliceDaily(seriesMap[key], n);
  });
  return out;
}

function applyDatasetView(data, ingested) {
  const sourceEl = document.getElementById("source-label");
  if (sourceEl) sourceEl.textContent = data.station ? `${data.source} · ${data.station}` : data.source;
  if (data.metrics) setMetrics(data.metrics);
  setPollutants(data.pollutants);
  setEnvironment(data.environment, data.source);
  renderHistory(sliceDaily(data.history_daily, preferredHistDays()));
  if (PAGE === "history") {
    renderHistoryMonth(data.history_daily_full || data.history_daily);
    renderHourlyChart(data.hourly_recent);
  }
  renderRealtime(data.hourly_tail, ingested);
  renderNext2h(data.next2h);
  renderHourlyTable(data.hourly_recent);
  startPageExtras(data);
}

async function loadDataset() {
  const status = document.getElementById("status-text");
  if (status) status.textContent = "正在载入本地数据集…";
  const place = currentPlace();
  const qs = new URLSearchParams({ city: place.city, station: place.station, view: PAGE });
  const data = await fetch(`/api/dataset?${qs}`).then((r) => {
    if (!r.ok) throw new Error("数据集接口失败");
    return r.json();
  });
  writeDatasetCache(data);
  applyDatasetView(data, Boolean(data.ingested));
  showAqiAlert(data.aqi_alert);
  if (status && data.start && data.end) {
    status.textContent = `已展示数据集 ${data.start.slice(0, 10)} ~ ${data.end.slice(0, 10)}`;
  }
  return data;
}

function showAqiAlert(alert) {
  if (!alert || !alert.text || !browserNotifyGranted()) return;
  let bar = document.getElementById("aqi-alert-bar");
  if (!bar) {
    bar = document.createElement("div");
    bar.id = "aqi-alert-bar";
    bar.className = "aqi-alert-bar";
    document.body.appendChild(bar);
  }
  bar.innerHTML = `<div><strong>${alert.title || "空气质量变差"}</strong><span>${alert.text}</span></div><button type="button">知道了</button>`;
  bar.hidden = false;
  bar.querySelector("button").onclick = () => {
    bar.hidden = true;
  };
  if (window.Notification && Notification.permission === "granted") {
    try {
      new Notification(alert.title || "空气质量变差", { body: alert.text });
    } catch (err) {
      /* ignore */
    }
  }
}

function pollAqiStatus() {
  if (PAGE === "login" || PAGE === "profile" || PAGE === "butler" || PAGE === "ai-admin") return;
  const place = currentPlace();
  const qs = new URLSearchParams({ city: place.city || "", station: place.station || "" });
  fetch(`/api/aqi_status?${qs}`)
    .then((r) => (r.ok ? r.json() : null))
    .then((data) => {
      if (data && data.alert) showAqiAlert(data.alert);
    })
    .catch(() => {});
}

document.querySelectorAll(".circle-btn[data-metric]").forEach((el) => {
  el.addEventListener("dblclick", () => {
    const metric = el.getAttribute("data-metric");
    if (!metric) return;
    window.location.href = `/pollutants?metric=${encodeURIComponent(metric)}`;
  });
});
const jumpHistory = document.getElementById("jump-history");
if (jumpHistory) {
  jumpHistory.addEventListener("dblclick", () => {
    window.location.href = "/history";
  });
}

["hist-metric", "hist-hours"].forEach((id) => {
  const el = document.getElementById(id);
  if (el) el.addEventListener("change", () => {
    renderHourlyChart();
    if (id === "hist-metric") applyHistoryMonthFilter();
  });
});
["history-year", "history-month"].forEach((id) => {
  const el = document.getElementById(id);
  if (el) el.addEventListener("change", applyHistoryMonthFilter);
});
["forecast-year", "forecast-month"].forEach((id) => {
  const el = document.getElementById(id);
  if (el) el.addEventListener("change", applyForecastFilter);
});
["chart-metric", "chart-hist", "chart-forecast"].forEach((id) => {
  const el = document.getElementById(id);
  if (el) el.addEventListener("change", () => loadMainChart().catch((err) => {
    document.getElementById("status-text").textContent = `数据图失败：${err.message}`;
  }));
});
const envFilter = document.getElementById("env-filter");
if (envFilter) {
  envFilter.addEventListener("input", (e) => {
    const q = e.target.value.trim();
    document.querySelectorAll(".env-tile").forEach((tile) => {
      tile.classList.toggle("hidden", q && !String(tile.dataset.key || "").includes(q) && !tile.textContent.includes(q));
    });
  });
}

async function loadMe() {
  const r = await fetch("/api/me");
  if (r.status === 401) {
    window.location.href = "/login";
    return null;
  }
  if (!r.ok) return null;
  const user = await r.json();
  writePrefs({
    default_hist_days: user.default_hist_days || "15",
    default_forecast_days: user.default_forecast_days || "1",
    city: user.city,
    station: user.station,
    display_name: user.display_name,
    notify_aqi: Boolean(user.notify_aqi),
  });
  applyChartPrefs(user);
  applyUserLocation(user);
  setWelcome(user);
  return user;
}

function fillProfile(user) {
  if (!user) return;
  const name = user.display_name || user.username || "用户";
  const av = document.getElementById("p-avatar");
  if (av) av.textContent = String(name).slice(0, 1).toUpperCase();
  setText("p-hello", `你好，${name}`);
  setText("p-username", user.username || "--");
  setText("p-station-label", user.station || "北碚天生监测站");
  applyUserLocation(user);
  const setVal = (id, v) => {
    const el = document.getElementById(id);
    if (el) el.value = v || "";
  };
  setVal("p-display-name", user.display_name);
  setVal("p-city", user.city);
  setVal("p-station", user.station);
  setVal("p-email", user.email);
  setVal("p-phone", user.phone);
  setVal("p-hist-days", user.default_hist_days || "15");
  setVal("p-forecast-days", user.default_forecast_days || "1");
  const notify = document.getElementById("p-notify");
  if (notify) notify.checked = Boolean(user.notify_aqi) && browserNotifyGranted();
}

function browserNotifyGranted() {
  return Boolean(window.Notification && Notification.permission === "granted");
}

async function ensureBrowserNotify() {
  if (!window.Notification) return false;
  if (Notification.permission === "granted") return true;
  if (Notification.permission === "denied") return false;
  try {
    const result = await Notification.requestPermission();
    return result === "granted";
  } catch (err) {
    return false;
  }
}

function setNotifyError(text) {
  const msg = document.getElementById("notify-msg");
  if (!msg) return;
  msg.textContent = text || "";
  msg.hidden = !text;
}

const notifyBox = document.getElementById("p-notify");
if (notifyBox) {
  notifyBox.addEventListener("change", async () => {
    setNotifyError("");
    if (!notifyBox.checked) return;
    notifyBox.disabled = true;
    const ok = await ensureBrowserNotify();
    notifyBox.disabled = false;
    if (!ok) {
      notifyBox.checked = false;
      setNotifyError("浏览器通知未开启，无法打开空气质量提醒。请允许本站通知后重试。");
    }
  });
}

async function loadProfile() {
  const user = await loadMe();
  fillProfile(user);
  const status = document.getElementById("status-text");
  if (status && user) status.textContent = `已登录 ${user.display_name || user.username}`;
}

let profileToastTimer = 0;
function showProfileToast(ok, text) {
  const msg = document.getElementById("profile-msg");
  if (!msg) return;
  msg.textContent = text;
  msg.classList.toggle("is-ok", Boolean(ok));
  msg.classList.toggle("is-err", !ok);
  window.clearTimeout(profileToastTimer);
  profileToastTimer = window.setTimeout(() => {
    msg.textContent = "";
    msg.classList.remove("is-ok", "is-err");
  }, 3000);
}

const profileForm = document.getElementById("profile-form");
if (profileForm) {
  profileForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const msg = document.getElementById("profile-msg");
    if (msg) {
      msg.textContent = "";
      msg.classList.remove("is-ok", "is-err");
    }
    if (document.getElementById("p-notify")?.checked && !browserNotifyGranted()) {
      document.getElementById("p-notify").checked = false;
      setNotifyError("浏览器通知未开启，无法打开空气质量提醒。请允许本站通知后重试。");
    }
    const body = {
      display_name: document.getElementById("p-display-name")?.value || "",
      city: document.getElementById("p-city")?.value || "",
      station: document.getElementById("p-station")?.value || "",
      email: document.getElementById("p-email")?.value || "",
      phone: document.getElementById("p-phone")?.value || "",
      notify_aqi: Boolean(document.getElementById("p-notify")?.checked) && browserNotifyGranted(),
      default_hist_days: document.getElementById("p-hist-days")?.value || "15",
      default_forecast_days: document.getElementById("p-forecast-days")?.value || "1",
      old_password: document.getElementById("p-old-password")?.value || "",
      new_password: document.getElementById("p-new-password")?.value || "",
    };
    try {
      const r = await fetch("/api/profile", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || "保存失败");
      const user = data.user;
      writePrefs({
        default_hist_days: user.default_hist_days || "15",
        default_forecast_days: user.default_forecast_days || "1",
        city: user.city,
        station: user.station,
        display_name: user.display_name,
        notify_aqi: Boolean(user.notify_aqi),
      });
      rememberPlace({ city: user.city, station: user.station });
      applyChartPrefs(user);
      applyUserLocation(user);
      clearDatasetCaches();
      extrasToken = "";
      fillProfile(user);
      showProfileToast(true, "保存成功");
      if (document.getElementById("p-old-password")) document.getElementById("p-old-password").value = "";
      if (document.getElementById("p-new-password")) document.getElementById("p-new-password").value = "";
      loadLiveWeather();
    } catch (err) {
      showProfileToast(false, "保存失败");
    }
  });
}
document.querySelectorAll("#logout-btn, #sidebar-logout").forEach((logoutBtn) => {
  logoutBtn.addEventListener("click", async () => {
    await fetch("/api/logout", { method: "POST" });
    window.location.href = "/login";
  });
});

document.querySelectorAll(".nav-item, .butler-btn").forEach((a) => {
  a.addEventListener(
    "pointerenter",
    () => {
      const href = a.getAttribute("href");
      if (!href || href.startsWith("#")) return;
      const link = document.createElement("link");
      link.rel = "prefetch";
      link.href = href;
      document.head.appendChild(link);
    },
    { once: true }
  );
});

const DATA_PAGES = new Set(["dashboard", "predict", "pollutants", "meteo", "history"]);
if (PAGE === "profile") {
  loadProfile().catch((err) => {
    const status = document.getElementById("status-text");
    if (status) status.textContent = `个人页载入失败：${err.message}`;
  });
  loadLiveWeather();
} else if (PAGE === "ai-admin") {
  loadMe().catch(() => {});
  loadLiveWeather();
} else if (DATA_PAGES.has(PAGE)) {
  loadMe()
    .then((user) => {
      placeReady = true;
      const cached = readDatasetCache();
      if (cached && cached.station === currentPlace().station) {
        applyDatasetView(cached, Boolean(cached.ingested));
      }
      return Promise.all([loadLiveWeather(), loadDataset()]);
    })
    .catch((err) => {
      const status = document.getElementById("status-text");
      if (status) status.textContent = `数据集载入失败：${err.message}`;
    });
}
