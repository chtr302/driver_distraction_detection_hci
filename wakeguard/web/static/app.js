/* E05_DDD product app (docs/SPEC.md "1b. Product app"). Vanilla JS, no build step, no external files: the Pi is
   offline. Hash routes; each view builds its skeleton once and then only rewrites the parts that changed, so the
   ~4 status updates per second do not swallow taps or typing. */
'use strict';

const KIND = { ok: 'An toàn', standby: 'Chưa giám sát', calibrating: 'Đang hiệu chuẩn', drowsy: 'Buồn ngủ', yawn: 'Ngáp nhiều', distracted: 'Không nhìn đường',
  microsleep: 'Ngủ gật!', sleep: 'Ngủ gật! Dừng xe', no_face: 'Không thấy mặt', degraded: 'Giám sát kém', fault: 'Lỗi hệ thống' };
const LEVEL = { ok: '', standby: 'lv-info', calibrating: 'lv-info', drowsy: 'lv-warn', yawn: 'lv-warn', distracted: 'lv-warn', microsleep: 'lv-bad',
  sleep: 'lv-bad', no_face: 'lv-info', degraded: 'lv-info', fault: 'lv-fault' };
const STATE_VI = { BOOT: 'Đang khởi động', SELF_TEST: 'Đang tự kiểm tra', STANDBY: 'Sẵn sàng', CALIBRATING: 'Đang chuẩn bị',
  MONITORING: 'Đang giám sát', DEGRADED: 'Giám sát kém', FAULT: 'Không giám sát được' };
const ALERT = { L1: ['lv1', 'Buồn ngủ'], L2: ['lv2', 'Ngủ gật'], L3: ['lv2', 'Ngủ gật kéo dài'], yawn: ['lv1', 'Ngáp nhiều'],
  distraction: ['lv1', 'Không nhìn đường'] };
const REVIEWED = new Set(['L1', 'L2', 'L3']);  // the Đúng / Sai review feeds learning; only these levels have it
const ITEM = { camera: 'Camera', outputs: 'Còi và đèn', ir_lamps: 'Đèn hồng ngoại', power: 'Nguồn · nhiệt độ' };
const MARK = { ok: '✓', warn: '! chú ý', fail: '✗ lỗi', unknown: 'chưa rõ' };
const ARM = { A1: 'nhạy nhất', A2: 'mặc định', A3: 'ít báo hơn', A4: 'ít báo nhất' };
const CHART_S = 600, STALE_MS = 5000;

const wide = matchMedia('(min-width: 820px)');
const $ = id => document.getElementById(id);
const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

const app = {
  s: null,            // last status snapshot
  online: null,       // null until the first answer
  route: ['home'],
  trips: null,
  details: {},        // trip_id -> trip with alerts
  pending: {},        // "trip/alert" -> review value waiting for the camera loop
  editing: {},        // "trip/alert" -> the driver asked to change an answer
  profiles: null,
  device: null,
  muteDefault: null,
  calibHinted: false, // the look-ahead hint was already showing at the last update
  calibCamHidden: false, // calibration screen shows the camera unless hidden on this visit
  score: [],          // [t, ema] for the 10-minute chart
};

/* ---------- small helpers ---------- */
function set(id, html) {
  const el = $(id);
  if (el && el._html !== html) { el.innerHTML = html; el._html = html; }
}
function duration(s) {
  if (s == null) return '';
  if (s < 60) return Math.floor(s) + ' giây';
  const m = Math.floor(s / 60), h = Math.floor(m / 60);
  return h ? `${h} giờ ${m % 60} phút` : `${m} phút`;
}
function when(iso) {
  const d = new Date(iso);
  if (!iso || isNaN(d)) return 'Không rõ thời gian';
  const day = x => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime();
  const ago = Math.round((day(new Date()) - day(d)) / 86400000);
  const date = ago === 0 ? 'Hôm nay' : ago === 1 ? 'Hôm qua' : `${pad(d.getDate())}/${pad(d.getMonth() + 1)}`;
  return `${date} ${clock(iso)}`;
}
const pad = n => String(n).padStart(2, '0');
function clock(iso) {
  const d = new Date(iso);
  return !iso || isNaN(d) ? '--:--' : `${pad(d.getHours())}:${pad(d.getMinutes())}`;
}
function store(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(key);
    localStorage.setItem(key, value);
  } catch (e) { /* private window: the preference is not remembered */ }
  return null;
}
let toastTimer;
function toast(text, bad) {
  const el = $('toast');
  el.textContent = text; el.className = 'toast' + (bad ? ' bad' : ''); el.hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => { el.hidden = true; }, 3500);
}
async function getJSON(url) {
  const r = await fetch(url, { cache: 'no-store' });
  if (!r.ok) throw new Error(r.status);
  return r.json();
}
async function post(url, body) {
  try {
    const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
    const j = await r.json();
    if (!j.ok) toast('Không thực hiện được: ' + j.error, true);
    return !!j.ok;
  } catch (e) { toast('Không gửi được: mất kết nối', true); return false; }
}
const action = (name, extra) => post('api/action', { action: name, ...extra });
function ask(title, text, ok, run) {
  $('dlg-title').textContent = title; $('dlg-text').textContent = text; $('dlg-ok').textContent = ok;
  $('dlg-ok').onclick = () => { $('dlg').close(); run(); };
  $('dlg').showModal();
}
$('dlg-no').onclick = () => $('dlg').close();

const CALIB_WHAT = `Hiệu chuẩn là một tính năng giúp hệ thống quan sát bạn trong 30 giây khi bạn đang tỉnh táo. Tính năng này sẽ hỗ trợ hệ thống đưa ra các cảnh báo chính xác nhất cho bạn trong thời gian bạn bắt đầu di chuyển.

Trong 30 giây đó:
• Xe đang đỗ, bạn ngồi đúng tư thế lái
• Tập trung nhìn thẳng ra đường, không quan sát xung quanh hay làm các thao tác mất tập trung
• Đang tỉnh táo, chớp mắt bình thường

Hình ảnh của bạn sẽ không được lưu.`;
const explainCalib = run => ask('Hiệu chuẩn là gì?', CALIB_WHAT, 'Bắt đầu hiệu chuẩn', run);  // new drivers only

/* ---------- theme: follow the OS; optionally force dark at night so the screen does not dazzle ---------- */
const nightDark = () => store('wg-night') !== '0';
const camHome = () => store('wg-cam-home') === '1';   // camera card on the home page: off unless this phone turns it on
const camBox = (hidden) => `<div class="cam wait"${hidden ? ' hidden' : ''}><img class="cam-img" alt="Hình camera"><span class="cam-wait">Đang mở camera…</span></div>`;
function applyTheme() {
  const h = new Date().getHours();
  if (nightDark() && (h >= 18 || h < 6)) document.documentElement.dataset.theme = 'dark';
  else delete document.documentElement.dataset.theme;
}

/* ---------- data ---------- */
async function loadTrips() {
  try { app.trips = (await getJSON('api/trips')).trips; } catch (e) { return; }
  render();
  if (wide.matches && app.route[0] === 'history' && app.trips.length && !app.details[app.trips[0].trip_id]) loadTrip(app.trips[0].trip_id);
}
async function loadTrip(id) {
  try {
    const t = await getJSON('api/trips/' + encodeURIComponent(id));
    app.details[id] = t;
    for (const a of t.alerts) if (app.pending[`${id}/${a.alert_id}`] === a.review) delete app.pending[`${id}/${a.alert_id}`];
  } catch (e) { if (e.message === '404') app.details[id] = false; }
  render();
}
async function loadProfiles() {
  try { app.profiles = (await getJSON('api/profiles')).profiles; render(); } catch (e) {}
}
async function loadDevice() {
  try { app.device = (await getJSON('api/device')).items; render(); } catch (e) {}
}
async function loadSettings() {
  try { app.muteDefault = !!(await getJSON('api/settings')).mute_default; render(); } catch (e) {}
}
async function review(id, n, value) {
  const key = `${id}/${n}`;
  app.pending[key] = value; delete app.editing[key]; render();
  if (!await post(`api/trips/${encodeURIComponent(id)}/alerts/${n}/review`, { value })) { delete app.pending[key]; render(); return; }
  for (const wait of [400, 1200, 3000]) {  // the camera loop writes it on its next frame
    await new Promise(r => setTimeout(r, wait));
    await loadTrip(id);
    if (!(key in app.pending)) return;
  }
  delete app.pending[key]; toast('Chưa lưu được đánh giá, hãy thử lại', true); render();
}

/* ---------- shared pieces ---------- */
function reviewWhy(trip) {  // once above the list, while an answer is still missing
  if (!trip.alerts.some(a => REVIEWED.has(a.level) && !a.review && !app.pending[`${trip.trip_id}/${a.alert_id}`])) return '';
  return `<div class="learning why"><b>Vì sao cần đánh giá?</b>
    <p>Đánh giá kết quả cảnh báo này sẽ giúp hệ thống có thêm thông tin để cải tiến dần qua từng chuyến đi, giúp các cảnh báo buồn ngủ phù hợp với bạn hơn.</p>
    <ul><li><b>Bấm Đúng:</b> Nếu lúc đó bạn buồn ngủ hoặc mắt nhắm</li>
    <li><b>Bấm Sai:</b> Nếu lúc đó bạn tỉnh táo nhưng hệ thống vẫn đưa ra cảnh báo</li></ul></div>`;
}
function photoStrip(id, a) {
  if (!a.photos) return '';
  const url = n => `api/trips/${encodeURIComponent(id)}/alerts/${a.alert_id}/photos/${n}.jpg`;
  return `<div class="photos">${Array.from({ length: a.photos }, (_, n) => `<img src="${url(n)}" alt="Ảnh ${n + 1} trước cảnh báo">`).join('')}</div>
    <p class="hint">Ảnh tạm, xóa ngay khi bạn trả lời.</p>`;
}
function alertRows(trip) {
  return trip.alerts.slice().reverse().map(a => {
    const [cls, name] = ALERT[a.level] || ['lv1', a.level], key = `${trip.trip_id}/${a.alert_id}`;
    const value = app.pending[key] || a.review, detail = a.level !== 'L1' && a.detail ? ' ' + esc(a.detail) : '';
    const btn = (v, c, label) => `<button type="button" class="btn ${c}" data-act="review" data-trip="${esc(trip.trip_id)}" data-n="${a.alert_id}" data-v="${v}">${label}</button>`;
    const answer = !REVIEWED.has(a.level) ? '' : value && !app.editing[key]
      ? `<span class="rated">· đã đánh giá: ${value === 'correct' ? 'đúng' : 'sai'}<button type="button" class="link" data-act="edit" data-key="${esc(key)}">đổi</button></span>`
      : `${photoStrip(trip.trip_id, a)}<div class="act">${btn('correct', 'good', 'Đúng')}${btn('wrong', 'danger', 'Sai')}</div>`;
    return `<div class="ev"><span class="t">${clock(a.wall)}</span><div><span><span class="chiplv ${cls}" style="margin:0">${name}</span>${detail}</span> ${answer}</div></div>`;
  }).join('');
}
function connPill(extra) {
  const cls = app.online ? 'on' : app.online === false ? 'off' : '';
  const text = app.online ? 'Đã kết nối' : app.online === false ? 'Mất kết nối' : 'Đang kết nối';
  return `<span class="pill ${cls} ${extra || ''}"><span class="dot"></span>${text}</span>`;
}
function deviceSummary() {
  if (!app.device) return 'chưa rõ';
  const n = s => app.device.filter(i => i.status === s).length;
  if (n('fail')) return `${n('fail')} mục lỗi`;
  if (n('warn')) return `${n('warn')} mục cần chú ý`;
  return n('unknown') ? `${n('unknown')} mục chưa rõ` : 'tốt';
}
function learningCard() {
  const l = app.s && app.s.learning;
  if (!l || typeof l !== 'object') return '';
  const arm = l.arm;
  const n = Number.isFinite(l.updates) ? ` Đã cập nhật ${Math.round(l.updates)} lần.` : '';
  return `<div class="learning"><b>Hệ thống đang học${arm ? `: cấu hình ${esc(arm)}${ARM[arm] ? ` (${ARM[arm]})` : ''}` : ''}</b>
    <p>Đánh giá Đúng / Sai cho cảnh báo buồn ngủ giúp thiết bị chọn mức nhạy phù hợp với bạn.${n}
    Cảnh báo ngủ gật không bao giờ thay đổi.</p></div>`;
}
function rulesRows() {
  const st = app.s && app.s.settings;
  if (!st) return '<div class="row"><span>Cảnh báo quay đầu, cảnh báo ngáp<small>Chưa có dữ liệu từ thiết bị</small></span></div>';
  const seg = (k, choices, cur, unit) => `<div class="seg" role="group">${choices.map(v => `<button type="button" class="${v === cur ? 'active' : ''}" aria-pressed="${v === cur}" data-act="rule" data-k="${k}" data-v="${v}">${v} ${unit}</button>`).join('')}</div>`;
  const off = !st.distraction_alert;
  const away = `<div class="seg" role="group"><button type="button" class="${off ? 'active' : ''}" aria-pressed="${off}" data-act="away-off">Tắt</button>${st.distraction_choices.map(v => {
    const on = !off && v === st.distraction_s;
    return `<button type="button" class="${on ? 'active' : ''}" aria-pressed="${on}" data-act="away" data-v="${v}">${v} giây</button>`; }).join('')}</div>`;
  return `<div class="row" style="display:block"><span>Cảnh báo khi không nhìn đường quá<small>Của tài xế ${esc(app.s.profile || '')}. Khi bật, có thể kêu cả lúc xe đang dừng.</small></span>
      ${away}</div>
    <div class="row" style="display:block"><span>Cảnh báo nhẹ khi ngáp<small>Số lần ngáp trong 10 phút. Có thể tắt tiếng như cảnh báo buồn ngủ.</small></span>
      ${seg('yawn_count', st.yawn_choices, st.yawn_count, 'lần')}</div>`;
}
function recalibrate() {
  ask('Hiệu chuẩn lại?', 'Chỉ hiệu chuẩn khi đang tỉnh táo: hiệu chuẩn lúc buồn ngủ sẽ làm hệ thống bỏ sót cơn buồn ngủ.', 'Hiệu chuẩn',
    async () => { if (await action('recalibrate')) location.hash = '#/calib'; });
}

/* ---------- views: {title(), tab, build(), update()} ---------- */
const views = {
  home: {
    tab: 'home', title: () => wide.matches ? 'Chuyến hiện tại' : 'E05_DDD', pill: () => connPill('home-pill'),
    build: () => `<div class="home">
      <div class="home-grid"><div id="hero"></div><div class="stats" id="stats"></div></div>
      ${camHome() ? `<div class="card"><h2>Camera</h2>${camBox(false)}<p class="hint">Hình chỉ hiện trên máy này, không được lưu. Tắt trong Cài đặt.</p></div>` : ''}
      <div class="home-main">
        <div class="card chart-card"><h2>Mức buồn ngủ, 10 phút gần nhất</h2><div id="chart"></div><p class="hint">Đường giữa là ngưỡng cảnh báo.</p></div>
        <div class="card actions-card"><h2>Thao tác</h2><div id="home-actions" class="actions-card"></div></div>
      </div>
      <div id="home-alerts"></div></div>`,
    update() {
      const s = app.s || {}, live = app.online !== false && !!app.s;
      const cal = s.state === 'CALIBRATING', urgent = s.kind === 'microsleep' || s.kind === 'sleep';
      let label = STATE_VI[s.state] || '', kind = KIND[s.kind] || 'Đang khởi động', level = LEVEL[s.kind] ?? 'lv-info', msg = '';
      if (s.kind === 'standby') msg = 'Ngồi vào ghế lái, nhìn thẳng ra đường rồi bấm Bắt đầu chuyến.';
      else if (s.kind && s.kind !== 'ok') msg = s.message || '';
      if (!live) { label = 'Không có dữ liệu mới'; kind = app.online === false ? 'Mất kết nối' : 'Đang kết nối'; level = 'lv-info'; msg = ''; }
      const who = [s.profile ? 'Tài xế: ' + esc(s.profile) : '', s.trip_id ? duration(s.trip_elapsed_s) : ''].filter(Boolean).join(' · ');
      const pct = Math.round((s.calib_progress || 0) * 100);
      set('hero', `<div class="hero ${level}" role="status" aria-live="${urgent ? 'assertive' : 'polite'}"><div class="label">${label}</div><div class="k">${kind}</div>
        ${msg ? `<p class="msg">${esc(msg)}</p>` : ''}${who ? `<p class="who">${who}${s.muted ? ' · đã tắt tiếng nhẹ' : ''}</p>` : ''}
        ${live && cal ? `<div class="progress"><i style="width:${pct}%"></i></div><a href="#/calib">Xem hiệu chuẩn · ${pct}% →</a>` : ''}</div>
        ${s.closure_weak ? `<div class="weak" role="note"><b>Nhận diện nhắm mắt có thể kém</b>
          <p>Lúc hiệu chuẩn, mắt đang nhìn xuống. Khi xe đã dừng, hãy hiệu chuẩn lại và nhìn thẳng ra đường.</p></div>` : ''}`);
      const c = s.trip_id && s.trip_counts;
      const yawns = s.trip_id && s.state !== 'CALIBRATING' && Number.isFinite(s.yawns) ? s.yawns : '–';
      set('stats', `<div class="stat"><b>${c ? c.L1 : '–'}</b><span>cảnh báo buồn ngủ</span></div><div class="stat"><b>${c ? c.L2 + c.L3 : '–'}</b><span>ngủ gật</span></div>
        <div class="stat"><b>${yawns}</b><span>lần ngáp, 10 phút gần nhất</span></div><div class="stat"><b>${c ? (c.distraction || 0) : '–'}</b><span>lần không nhìn đường</span></div>`);
      const off = live ? '' : 'disabled';
      const main = !live || s.trip_id || ['CALIBRATING', 'MONITORING', 'DEGRADED'].includes(s.state)
        ? `<button type="button" class="btn" data-act="end" ${live && !urgent ? '' : 'disabled'}>${s.trip_id || !cal ? 'Kết thúc chuyến' : 'Hủy bắt đầu chuyến'}</button>`
        : `<button type="button" class="btn" data-act="start" ${s.state === 'STANDBY' ? '' : 'disabled'}>Bắt đầu chuyến</button>`;
      set('home-actions', `${main}<button type="button" class="btn ghost ${s.muted ? 'on' : ''}" data-act="mute" ${off}>${s.muted ? 'Bật lại tiếng cảnh báo nhẹ' : 'Tắt tiếng cảnh báo nhẹ'}</button>`);
      const t = s.trip_id && app.details[s.trip_id];
      const rows = t && t.alerts.length ? reviewWhy(t) + alertRows(t)
        : `<p class="muted">${s.trip_id ? 'Chưa có cảnh báo nào.' : cal ? 'Đang hiệu chuẩn. Cảnh báo được ghi lại sau khi xong.' : 'Chưa có chuyến đang chạy.'}</p>`;
      set('home-alerts', `<div class="card"><h2>Cảnh báo trong chuyến</h2>${rows}</div>`);
      if (wide.matches) drawChart();
    },
  },

  history: {
    tab: 'history', title: () => 'Lịch sử chuyến',
    enter: () => loadTrips(),
    build: () => '<div class="hist"><div id="trip-list"></div><div id="trip-pane"></div></div>',
    update() {
      const list = app.trips, sel = app.route[0] === 'trip' ? app.route[1] : list && list[0] && list[0].trip_id;
      if (!list) { set('trip-list', '<p class="muted">Đang tải…</p>'); return; }
      if (!list.length) { set('trip-list', '<p class="muted">Chưa có chuyến nào. Bấm Bắt đầu chuyến ở Trang chủ.</p>'); set('trip-pane', ''); return; }
      const rows = list.map(t => `<a class="trip ${wide.matches && t.trip_id === sel ? 'on' : ''}" href="#/trip/${encodeURIComponent(t.trip_id)}">
        <div>${when(t.start)}<small>${esc(t.driver || 'Không rõ tài xế')} · ${duration(t.duration_s)}${t.open ? ' · đang chạy' : ''}</small></div>
        <div class="counts"><span class="chiplv lv1" title="buồn ngủ">${t.counts.L1}</span><span class="chiplv lv2" title="ngủ gật">${t.counts.L2 + t.counts.L3}</span></div></a>`).join('');
      const body = `${rows}<div class="hint">Vàng: buồn ngủ · Đỏ: ngủ gật</div>`;
      set('trip-list', wide.matches ? `<div class="card">${body}</div>` : body);
      set('trip-pane', wide.matches ? `<div class="card">${tripBody(sel, true)}</div>` : '');
    },
  },

  trip: {
    tab: 'history',
    title: () => { const t = app.details[app.route[1]]; return t ? when(t.start) : 'Chi tiết chuyến'; },
    enter: () => { loadTrip(app.route[1]); if (wide.matches) loadTrips(); },
    build: () => wide.matches ? views.history.build() : '<div id="trip-pane"></div>',
    update() { if (wide.matches) views.history.update(); else set('trip-pane', tripBody(app.route[1], false)); },
  },

  calib: {
    tab: 'drivers', title: () => 'Hiệu chuẩn', pill: () => app.s && app.s.profile ? `<span class="pill">${esc(app.s.profile)}</span>` : '',
    build: () => `<div class="content narrow" style="padding:0">${camBox(app.calibCamHidden)}
      <button type="button" class="btn ghost" data-act="cam-toggle" id="cam-toggle">${app.calibCamHidden ? 'Hiện hình camera' : 'Ẩn hình camera'}</button>
      <div id="calib" class="content" style="padding:0"></div></div>`,
    update() {
      const s = app.s;
      if (!s || app.online === false) { set('calib', '<p class="muted">Chưa có dữ liệu từ thiết bị.</p>'); return; }
      if (s.state !== 'CALIBRATING') {
        const done = s.state === 'MONITORING' || s.state === 'DEGRADED';
        set('calib', `<p class="instruction center">${done ? 'Đã hiệu chuẩn. Thiết bị đang giám sát.' : esc(s.message || STATE_VI[s.state] || '')}</p>
          ${done ? '<div class="ring" style="--p:100"><div>✓</div></div>' : ''}
          <a class="btn" style="text-align:center;text-decoration:none" href="#/home">Về trang chủ</a>
          ${s.state === 'STANDBY' ? '<button type="button" class="btn" data-act="start">Bắt đầu chuyến</button>'
            : '<button type="button" class="btn ghost" data-act="recal">Hiệu chuẩn lại</button>'}`);
        return;
      }
      if (s.calib_hint && !app.calibHinted) hideCalibCam(true); // "do not look at the screen": the picture invites it
      app.calibHinted = !!s.calib_hint;
      const pct = Math.round((s.calib_progress || 0) * 100);
      set('calib', `<p class="instruction center">${s.calib_hint ? 'Nhìn thẳng ra đường, đừng nhìn màn hình' : 'Nhìn thẳng về phía trước'}</p>
        ${s.calib_hint ? '<div class="weak" role="alert"><b>Đang đo lại</b><p>Lần vừa rồi mắt nhìn xuống nên chưa dùng được.</p></div>' : ''}
        <div class="ring" style="--p:${pct}" role="progressbar" aria-valuenow="${pct}" aria-valuemin="0" aria-valuemax="100"><div>${pct}%</div></div>
        <ul class="checks"><li><span>Thấy mặt</span><span class="${s.face ? 'st-ok' : 'st-fail'}">${s.face ? '✓' : '✗ chưa thấy'}</span></li></ul>
        <p class="muted">Giữ tỉnh táo trong khoảng 30 giây. Nếu thiết bị ít thấy mặt, hiệu chuẩn tự bắt đầu lại.</p>`);
    },
  },

  drivers: {
    tab: 'drivers', title: () => 'Tài xế',
    enter: () => loadProfiles(),
    build: () => `<div class="content narrow" style="padding:0">
      <div class="card"><h2>Hồ sơ tài xế</h2><p class="muted" style="margin-bottom:8px">Mỗi người một hồ sơ. Đổi tài xế khi đang chạy sẽ mở chuyến mới và hiệu chuẩn lại.</p><div id="drivers"></div></div>
      <form class="card" id="new-form"><h2>Tài xế mới</h2><div class="newrow"><input type="text" id="new-name" maxlength="32" placeholder="Tên tài xế" aria-label="Tên tài xế mới" autocomplete="off"><button class="btn ghost" type="submit">Tạo và chọn</button></div></form>
      <button type="button" class="btn" data-act="recal" id="drivers-recal">Hiệu chuẩn lại</button>
      <div id="learning"></div></div>`,
    update() {
      const active = app.s && app.s.profile, list = app.profiles;
      set('drivers', !list ? '<p class="muted">Đang tải…</p>' : list.map(n => `<div class="row"><span>${esc(n)}</span>${n === active
        ? '<span class="pill on">Đang lái</span>'
        : `<button type="button" class="btn ghost inline" data-act="driver" data-name="${esc(n)}">Chọn</button>`}</div>`).join('') || '<p class="muted">Chưa có hồ sơ.</p>');
      $('drivers-recal').hidden = !app.s || app.s.state === 'STANDBY';  // a trip starts with a calibration anyway
      set('learning', learningCard());
    },
  },

  settings: {
    tab: 'settings', title: () => 'Cài đặt',
    enter: () => { loadSettings(); loadDevice(); },
    build: () => '<div class="narrow" id="settings"></div>',
    update() {
      const sw = (act, on, label) => `<button type="button" class="switch" role="switch" aria-checked="${!!on}" aria-label="${label}" data-act="${act}"></button>`;
      set('settings', `<div class="row"><span>Tắt tiếng cảnh báo nhẹ<small>Mặc định mỗi khi thiết bị khởi động</small></span>${sw('mute-default', app.muteDefault, 'Tắt tiếng cảnh báo nhẹ')}</div>
        <div class="row"><span>Giao diện tối ban đêm<small>Từ 18:00 đến 06:00, trên máy này</small></span>${sw('night', nightDark(), 'Giao diện tối ban đêm')}</div>
        <div class="row"><span>Xem camera trên trang chủ<small>Trên máy này. Hình không được lưu.</small></span>${sw('cam-home', camHome(), 'Xem camera trên trang chủ')}</div>
        ${rulesRows()}
        <a class="row" href="#/device"><span>Tình trạng thiết bị</span><span class="rated">${deviceSummary()} ›</span></a>
        <p class="lock">🔒 Cảnh báo ngủ gật luôn kêu và không chỉnh được ngưỡng: đây là giới hạn an toàn của thiết bị.</p>`);
    },
  },

  device: {
    tab: 'settings', title: () => 'Kiểm tra thiết bị', noTabs: true,
    enter: () => loadDevice(),
    build: () => `<div class="content narrow" style="padding:0">
      <div class="card"><p class="muted" style="margin-bottom:10px">Thiết bị tự kiểm tra từng bộ phận. Mục chưa đo được ghi “chưa rõ”.</p><div id="device"></div></div>
      <a class="btn" style="text-align:center;text-decoration:none" href="#/home">Tiếp tục</a></div>`,
    update() {
      set('device', !app.device ? '<p class="muted">Đang tải…</p>' : `<ul class="checks">${app.device.map(i =>
        `<li><span>${ITEM[i.id] || esc(i.id)}<small>${esc(i.detail)}</small></span><span class="st-${esc(i.status)}">${MARK[i.status] || 'chưa rõ'}</span></li>`).join('')}</ul>`);
    },
  },
};

function tripBody(id, heading) {
  const t = id && app.details[id];
  if (t === false) return '<p class="muted">Không tìm thấy chuyến này.</p>';
  if (!t) return '<p class="muted">Đang tải…</p>';
  const head = heading ? `<h2>${when(t.start)} · ${esc(t.driver || 'Không rõ tài xế')}</h2>` : '';
  if (!t.alerts.length) return `${head}<p class="muted">Chuyến này không có cảnh báo.</p>`;
  return head + reviewWhy(t) + alertRows(t);
}

function drawChart() {
  const delta = (app.s && app.s.delta) ?? 2, W = 600, H = 110;
  const y = v => H / 2 - Math.max(-6, Math.min(6, v - delta)) / 6 * (H / 2 - 4);
  const end = app.score.length ? app.score[app.score.length - 1][0] : 0;
  const lines = [[]];
  for (const [t, v] of app.score) {
    if (v == null) lines.push([]);
    else lines[lines.length - 1].push(`${(W - (end - t) / CHART_S * W).toFixed(1)},${y(v).toFixed(1)}`);
  }
  set('chart', `<svg class="spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="Điểm buồn ngủ 10 phút gần nhất">
    <line class="mid" x1="0" x2="${W}" y1="${H / 2}" y2="${H / 2}" vector-effect="non-scaling-stroke"/>
    ${lines.filter(p => p.length > 1).map(p => `<polyline points="${p.join(' ')}" vector-effect="non-scaling-stroke"/>`).join('')}</svg>`);
}
function addScore(t, ema) {
  const last = app.score[app.score.length - 1];
  if (last && t < last[0] - 1) app.score = [];  // the device restarted: its clock began again
  else if (last && t - last[0] < 1) return;
  app.score.push([t, ema]);
  while (app.score.length && app.score[0][0] < t - CHART_S) app.score.shift();
}

/* ---------- shell ---------- */
let built = '';
function render() {
  const name = app.route[0], view = views[name];
  const shape = `${wide.matches && name === 'trip' ? 'history' : app.route.join('/')}|${wide.matches}`;
  if (built !== shape) { document.querySelectorAll('.cam img').forEach(camStop); $('view').innerHTML = view.build(); built = shape; }
  $('title').textContent = wide.matches && name === 'trip' ? views.history.title() : view.title();
  set('bar-pill', view.pill ? view.pill() : '');
  view.update();
  $('app').classList.toggle('no-tabs', !!view.noTabs);
  document.querySelectorAll('.nav a[data-tab]').forEach(a => {
    const on = a.dataset.tab === view.tab;
    a.classList.toggle('on', on);
    if (on) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  });
  $('conn').hidden = app.online !== false;
  document.querySelector('.foot .conn-pill').outerHTML = connPill('conn-pill');
  $('foot-device').textContent = 'Thiết bị: ' + deviceSummary();
}
function navigate() {
  const parts = location.hash.replace(/^#\/?/, '').split('/').filter(Boolean).map(decodeURIComponent);
  app.route = views[parts[0]] && (parts[0] !== 'trip' || parts[1]) ? parts : ['home'];
  built = '';
  render();
  window.scrollTo(0, 0);
  const view = views[app.route[0]];
  if (view.enter) view.enter();
}

document.addEventListener('click', e => {
  const b = e.target.closest('[data-act]');
  if (!b || b.disabled) return;
  const s = app.s || {}, act = b.dataset.act;
  if (act === 'review') review(b.dataset.trip, Number(b.dataset.n), b.dataset.v);
  else if (act === 'edit') { app.editing[b.dataset.key] = true; render(); }
  else if (act === 'recal') recalibrate();
  else if (act === 'mute') action(s.muted ? 'unmute' : 'mute').then(ok => ok && toast(s.muted ? 'Đã bật tiếng' : 'Đã tắt tiếng cảnh báo nhẹ. Ngủ gật vẫn kêu.'));
  else if (act === 'start') {
    const go = async () => { if (await action('start_trip')) location.hash = '#/calib'; };
    if (s.new_driver) explainCalib(go); else go();
  }
  else if (act === 'end') ask(s.trip_id ? 'Kết thúc chuyến?' : 'Dừng giám sát?', 'Thiết bị sẽ ngừng giám sát: không còn cảnh báo nào, kể cả ngủ gật. Chỉ làm khi xe đã dừng.', s.trip_id ? 'Kết thúc' : 'Dừng',
    async () => { if (await post('api/trip/end')) toast('Đã gửi lệnh kết thúc chuyến.'); });
  else if (act === 'driver') chooseDriver(b.dataset.name);
  else if (act === 'night') { store('wg-night', nightDark() ? '0' : '1'); applyTheme(); render(); }
  else if (act === 'cam-home') { store('wg-cam-home', camHome() ? '0' : '1'); render(); }
  else if (act === 'cam-toggle') {
    hideCalibCam(!app.calibCamHidden);
  }
  else if (act === 'rule') {
    const k = b.dataset.k, v = Number(b.dataset.v);
    action('set_rules', { [k]: v }).then(ok => ok && toast(`Cảnh báo sau ${v} lần ngáp trong 10 phút`));
  }
  else if (act === 'away') action('set_rules', { distraction_alert: true, distraction_s: Number(b.dataset.v) }).then(ok => ok && toast(`Cảnh báo khi không nhìn đường quá ${b.dataset.v} giây`));
  else if (act === 'away-off') action('set_rules', { distraction_alert: false }).then(ok => ok && toast('Đã tắt cảnh báo quay đầu. Ngủ gật vẫn kêu.'));
  else if (act === 'mute-default') {
    const value = !app.muteDefault;
    post('api/settings', { mute_default: value }).then(ok => { if (ok) { app.muteDefault = value; render(); } });
  }
});
function chooseDriver(name, done) {
  const idle = app.s && app.s.state === 'STANDBY';
  const isNew = !idle && app.profiles && !app.profiles.includes(name);  // calibration follows at once
  ask(`Đổi sang tài xế ${name}?`, idle ? 'Chuyến tiếp theo sẽ dùng hồ sơ này.' : 'Chuyến đang chạy sẽ kết thúc và thiết bị hiệu chuẩn lại. Chỉ làm khi đang tỉnh táo.', 'Đổi tài xế', () => isNew ? explainCalib(change) : change());
  async function change() {
    if (!await action('select_profile', { name })) return;
    if (done) done();
    setTimeout(() => { loadProfiles(); location.hash = idle ? '#/home' : '#/calib'; }, 600);
  }
}
document.addEventListener('submit', e => {
  if (e.target.id !== 'new-form') return;
  e.preventDefault();
  const input = $('new-name'), name = input.value.trim().normalize('NFC');
  if (!name) return;
  if (!/^[\p{L}\p{N}_ .-]{1,32}$/u.test(name)) { toast('Tên: 1-32 chữ, số, dấu cách, . _ -', true); return; }
  chooseDriver(name, () => { input.value = ''; });
});

/* ---------- live status ---------- */
let staleTimer, source, tripKey = '';
function alive() {
  clearTimeout(staleTimer);
  staleTimer = setTimeout(() => { app.online = false; render(); }, STALE_MS);
}
function onStatus(s) {
  const before = app.s;
  app.s = s; app.online = true;
  if (s.t != null) addScore(s.t, s.ema);
  const c = s.trip_counts || {}, key = `${s.trip_id}|${c.L1}|${c.L2}|${c.L3}|${c.yawn}|${c.distraction}`;
  if (key !== tripKey) {
    tripKey = key;
    if (s.trip_id) loadTrip(s.trip_id);
    if (app.route[0] === 'history' || app.route[0] === 'trip') loadTrips();
  }
  if (before && before.profile !== s.profile) loadProfiles();
  render();
}
function connect() {
  source = new EventSource('api/stream');
  source.onmessage = m => { alive(); onStatus(JSON.parse(m.data)); };
  source.onerror = () => {
    app.online = false; render();
    if (source.readyState === EventSource.CLOSED) setTimeout(connect, 3000);
  };
}

setInterval(() => {  // slow refresh: closure lengths and reviews from other phones, device check
  const s = app.s;
  if (app.route[0] === 'home' && s && s.trip_id) loadTrip(s.trip_id);
  if (app.route[0] === 'device' || app.route[0] === 'settings' || wide.matches) loadDevice();
}, 5000);
setInterval(applyTheme, 60000);
/* Camera preview: one MJPEG stream per visible .cam box; asking is what makes the Pi produce it. The server ends a
   stream after 2 minutes, so it is reopened here; hidden boxes and hidden tabs close theirs. */
function hideCalibCam(hidden) {
  app.calibCamHidden = hidden;
  const box = document.querySelector('.cam'); box.hidden = hidden; if (hidden) camStop(box.querySelector('img'));
  $('cam-toggle').textContent = hidden ? 'Hiện hình camera' : 'Ẩn hình camera';
}
function camStop(img) { if (img.getAttribute('src')) { img.removeAttribute('src'); img.closest('.cam').classList.add('wait'); } }
setInterval(() => {
  document.querySelectorAll('.cam').forEach(box => {
    const img = box.querySelector('img');
    if (box.hidden || document.hidden || app.online === false) { camStop(img); return; }
    if (img.getAttribute('src') && Date.now() - img._opened < 115000) return;  // reopen just before the server ends it
    img.onload = () => box.classList.remove('wait');
    img.onerror = () => { camStop(img); };
    img._opened = Date.now();
    img.src = 'api/preview.mjpg?' + img._opened;
  });
}, 1000);
wide.addEventListener('change', navigate);
window.addEventListener('hashchange', navigate);

applyTheme();
let seen = true;
try { seen = !!sessionStorage.getItem('wg-checked'); sessionStorage.setItem('wg-checked', '1'); } catch (e) {}
if (!location.hash && !seen) history.replaceState(null, '', '#/device');  // first visit: device check, then "Tiếp tục"
navigate();
loadDevice();
getJSON('api/status').then(s => { for (const h of s.history || []) addScore(h[0], h[1]); if (!app.s && s.seq) { app.s = s; render(); } }).catch(() => {});
alive();
connect();
