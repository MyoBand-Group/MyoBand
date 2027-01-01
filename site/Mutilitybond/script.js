/* ===== YOUR MEDIA: put a file name between the quotes and it replaces the placeholder.
      Images: jpg, png, webp, gif. Videos: mp4, webm. Example: bandModel:'band.mp4' ===== */
const MEDIA = {
    bandModel: '',      // Home: What is Mutilitybond
    stepTechnology: '', // Home: How it works, 1
    stepApp: '',        // Home: How it works, 2
    stepResults: '',    // Home: How it works, 3
    pcbVideo: '',       // Home and Product: PCB Blender video
    bandSecond: '',     // Home: How are we different
    costPhoto: '',      // Product: Cost
    pcbPhoto: '',       // Product: PCB protection
    road1: '', road2: '', road3: '', road4: '', road5: '', road6: '', // Roadmap stages
    teamPhoto: '', teamWork: '', person1: '', person2: '', person3: '', person4: '' // Team
};
/* ===== ROADMAP: status, title, text, placeholder label ===== */
const ROAD = [
    ['Done', 'Idea and research', 'Started with the dessire to do something substential .We started doing alot of reasearch into EMG, AI, PCB manufacturing, denoising and more. ', 'Early sketches'],
    ['Done', 'First EMG signals', 'At first we decidet to buy an ECG sensor but repourpess it to detected signals form the hand. We even built the first AI prototipe on these sensors', 'First test'],
    ['Now', 'Prototyping', 'Till now we have made three differnet prototypes', 'Current prototype'],
    ['Next', 'Working with clinics', 'After we have dessigned our Product we will first start selling to clinics to build popularity and because it doesnt require Fda clearance', 'Photo of a clinic'],
    ['Goal', 'FDA clearance', 'After we have gained enough we will submit our product for Fda clearance', 'Image for this goal'],
    ['Goal', 'Selling to hospitals', 'After geting the clearance we will start selling to hospitals for a bigger profit', 'Photo of a hospital']
];
/* ===== GESTURES: button text, name in data.json, image strip in the hands folder ===== */
const GESTURES = [
    ['Palm', 'palm', 'hands/palm.webp'],
    ['Chill', 'chill', 'hands/chill.webp'],
    ['Pointer', 'pointer', 'hands/pointer.webp'],
    ['Two fingers', 'two fingers', 'hands/two_fingers.webp'],
    ['Thumb', 'thumb', 'hands/thumb.webp'],
    ['Pinkie', 'pinkie', 'hands/pinkie.webp']
];
/* ===== HAND AND SIGNAL TIMING: 60 = one second ===== */
const TIMING = {
    open: 54,                 // fist -> gesture
    close: 54,                // gesture -> fist (the same video in reverse)
    rest: 40,                 // pause between gestures on the home page
    fade: 16,                 // fade from one video to the next
    randomMin: 50, randomMax: 100 // decorative lines: a random gesture every 3 to 7 seconds
};
const COLORS = { Done: ['--text', '--background'], Now: ['--main', '--background'], Next: ['--secondary', '--background'], Goal: ['--box', '--text'] };
{
    const $ = i => document.getElementById(i), all = (s, r = document) => [...r.querySelectorAll(s)], still = matchMedia('(prefers-reduced-motion:reduce)').matches;

    $('line').innerHTML = ROAD.map(([s, t, p, m], i) => `<article style="--c:var(${COLORS[s][0]});--k:var(${COLORS[s][1]})"><div class="bar">${s}</div><figure class="media" data-slot="road${i + 1}"><b>Media here</b><span>${m}</span></figure><h3>${t}</h3><p class="ex">Date here</p><p>${p}</p></article>`).join('');
    $('ppl').innerHTML = [1, 2, 3, 4].map(i => `<div><figure class="media" data-slot="person${i}"><b>Media here</b><span>Portrait</span></figure><h3>Name here</h3><p>Role here</p></div>`).join('');
    for (const f of all('[data-slot]')) { const s = MEDIA[f.dataset.slot]; if (!s) continue; const v = /\.(mp4|webm)$/i.test(s), e = document.createElement(v ? 'video' : 'img'); if (v) { e.muted = e.loop = e.autoplay = e.playsInline = true } else e.alt = f.innerText; e.src = s; f.replaceChildren(e) }

    /* drawn hand, now used only in the Home -> Product transition: index, middle, ring, little finger, thumb (1 = straight, 0 = folded) */
    const F = [[160, 130, 270, 38], [202, 104, 264, 38], [243, 126, 270, 38], [281, 170, 284, 34]], hands = [];
    function hand(el, pose) {
        const ln = (c, w, a = '') => `<line class="${c}" stroke-width="${w}" ${a}/>`, O = 'stroke="var(--secondary)"', I = 'stroke="var(--background)"';
        el.innerHTML = `<svg viewBox="0 0 400 560" aria-hidden="true" stroke-linecap="round"><g ${O}>${F.map((f, i) => ln('f' + i, f[3] + 12)).join('')}${ln('t', 52)}<rect x="141" y="288" width="157" height="146" rx="46" stroke-width="12"/><rect x="168" y="400" width="104" height="220" stroke-width="12"/></g>
  <g ${I} fill="var(--background)">${F.map((f, i) => ln('f' + i, f[3])).join('')}<rect x="141" y="288" width="157" height="146" rx="46" stroke="none"/><rect x="168" y="400" width="104" height="220" stroke="none"/></g>
  <g class="to" ${O}>${ln('t', 52)}</g><g ${I}>${ln('t', 40)}</g>
  <rect x="154" y="440" width="132" height="62" rx="16" fill="var(--text)"/><rect x="188" y="432" width="64" height="78" rx="14" fill="var(--secondary)" stroke="var(--background)" stroke-width="4"/><path d="M198 471h10l6-16 9 32 7-16h12" fill="none" stroke="var(--background)" stroke-width="5" stroke-linejoin="round"/></svg>`;
        const h = {
            cur: [...pose], to: pose, put() {
                F.forEach(([x, a, b], i) => all('.f' + i, el).forEach(l => { l.setAttribute('x1', x); l.setAttribute('x2', x); l.setAttribute('y1', 316); l.setAttribute('y2', b + (a - b) * h.cur[i]) }));
                const k = h.cur[4]; all('.t', el).forEach(l => { l.setAttribute('x1', 161); l.setAttribute('y1', 384); l.setAttribute('x2', 228 - 138 * k); l.setAttribute('y2', 346 - 44 * k) }); el.querySelector('.to').style.opacity = Math.max(0, 1 - k * 2)
            },
            set(p) { h.to = p; if (still) { h.cur = [...p]; h.put() } }, step() { let d = 0; h.cur = h.cur.map((c, i) => { const e = h.to[i] - c; d += Math.abs(e); return c + e * .16 }); if (d > .002) h.put() }
        };
        h.put(); hands.push(h); return h
    }
    hand($('tapHand'), [1, 0, 0, 0, 0]);

    /* EMG lines */
    const sigs = all('canvas[data-sig]').map(c => ({ c, n: +c.dataset.sig, auto: 'auto' in c.dataset, pos: 0, idle: 0, wait: 0, col: '' }));
    const sig = id => sigs.find(s => s.c.id === id), tint = () => sigs.forEach(s => s.col = getComputedStyle(s.c).color);

    let emg = null;      // data.json once it has loaded
    const currSig = [];  // the points now on screen, for each canvas and channel
    const step = 4, compression = 8; // px between two points, samples skipped between two points

    /* start a gesture on a line. It plays once and then goes back to "nothing" by itself */
    function playSig(s, gesture) { s.c.setAttribute('gesture', gesture); s.pos = 0 }

    /* add one new point to every channel of a line */
    function feedSig(s, i) {
        const c = s.c, range = c.getAttribute('vertical') === '1' ? c.clientHeight : c.clientWidth;
        if (!emg || !range) return;
        const need = Math.ceil(range / step) + 2, rest = emg['nothing'];
        const idle = k => { const a = rest[k + 1]; return a[(s.idle + i * 700) % a.length] };
        if (!currSig[i]) currSig[i] = Array.from({ length: s.n }, () => []);
        while (currSig[i][0].length < need) { currSig[i].forEach((line, k) => line.unshift(idle(k))); s.idle += compression }
        const gesture = c.getAttribute('gesture'), data = gesture && gesture !== 'nothing' ? emg[gesture] : null;
        currSig[i].forEach((line, k) => {
            line.push(data ? data[k + 1][s.pos] ?? 0 : idle(k));
            line.splice(0, line.length - need);
        });
        if (data) { s.pos += compression; if (s.pos >= data['1'].length) c.setAttribute('gesture', 'nothing') }
        else s.idle += compression;
    }

    function drawSig(s, i, amplitude = 0.015) {
        const c = s.c, w = c.clientWidth, h = c.clientHeight;
        if (!w || !h || !currSig[i]) return;
        const r = c.getBoundingClientRect(); if (r.bottom < 0 || r.top > innerHeight) return;
        const d = Math.min(2, devicePixelRatio || 1), W = Math.round(w * d), H = Math.round(h * d);
        if (c.width !== W || c.height !== H) { c.width = W; c.height = H }
        const vertical = c.getAttribute('vertical') === '1', ctx = c.getContext('2d');
        ctx.setTransform(d, 0, 0, d, 0, 0);
        ctx.clearRect(0, 0, w, h);
        ctx.strokeStyle = s.col;
        ctx.lineWidth = 2.5;
        ctx.lineJoin = 'round';
        const gap = (vertical ? w : h) / s.n, size = Math.min(amplitude, gap / 2400); // smaller waves on narrow lines
        currSig[i].forEach((line, k) => {
            const offset = (k + 0.5) * gap;
            ctx.beginPath();
            for (let j = 0; j < line.length; j++) { // the newest point is at the right end, or at the top when vertical
                const y = offset + line[line.length - 1 - j] * size;
                if (vertical) ctx.lineTo(y, j * step); else ctx.lineTo(w - j * step, y);
            }
            ctx.stroke();
        });
    }

    /* how many ticks a gesture's signal lasts, and when its first strong burst comes */
    function signalInfo(gesture) {
        if (!emg) return { length: 60, burst: 10 };
        const ch = Object.values(emg[gesture]), n = ch[0].length; let best = 0, burst = 0;
        for (let x = 0; x < n / 2; x += 10) { let e = 0; for (let y = x; y < x + 60 && y < n; y++) for (const a of ch) e += Math.abs(a[y]); if (e > best) { best = e; burst = x + 30 } }
        return { length: Math.ceil(n / compression), burst: burst / compression };
    }

    /* Blender hand: each strip has 30 frames, 6 in a row, fist -> gesture */
    const FRAMES = 30, COLS = 6, strips = GESTURES.map(([, , src]) => { const m = new Image(); m.onload = () => players.forEach(p => p.draw()); m.src = src; return m });
    const players = [];
    function player(el, line, done = () => { }) {
        const c = document.createElement('canvas'); c.className = 'handvid'; c.setAttribute('aria-hidden', 'true'); el.replaceChildren(c);
        const p = {
            now: 0, before: 0, mix: 1, frame: 0, phase: 'rest', t: 0, next: null,
            play(i) { // a press during another gesture first closes the hand, then plays the new one
                if (p.phase !== 'rest') { p.next = i; p.phase = 'close'; line.c.setAttribute('gesture', 'nothing'); return }
                if (i !== p.now) { p.before = p.now; p.now = i; p.mix = 0 }
                const { length, burst } = signalInfo(GESTURES[i][1]);
                p.delay = Math.max(0, Math.round(TIMING.open * .5 - burst)); // strong part of the signal = fingers moving
                p.hold = Math.max(TIMING.open + 10, p.delay + length);       // reverse starts when the signal is over
                p.t = 0; p.next = null; p.phase = 'open';
            },
            tick() {
                if (!el.offsetWidth) return;
                p.mix = Math.min(1, p.mix + 1 / TIMING.fade);
                if (p.phase === 'open') {
                    if (p.t === p.delay) playSig(line, GESTURES[p.now][1]);
                    p.t++; p.frame = Math.min(1, p.t / TIMING.open);
                    if (p.t >= p.hold) p.phase = 'close';
                } else if (p.phase === 'close') {
                    p.frame = Math.max(0, p.frame - (p.next === null ? 1 : 2) / TIMING.close);
                    if (!p.frame) { p.phase = 'rest'; p.t = 0; const n = p.next; p.next = null; if (n !== null) p.play(n); else done() }
                } else p.t++;
            },
            draw() {
                const w = c.clientWidth, h = c.clientHeight; if (!w || !h) return;
                const d = Math.min(2, devicePixelRatio || 1), W = Math.round(w * d), H = Math.round(h * d), f = Math.round(p.frame * (FRAMES - 1));
                const key = [p.now, p.before, p.mix, f, W, H, strips[p.now].naturalWidth, strips[p.before].naturalWidth].join(); if (key === p.key) return; p.key = key;
                if (c.width !== W || c.height !== H) { c.width = W; c.height = H }
                const g = c.getContext('2d'); g.clearRect(0, 0, W, H); g.globalCompositeOperation = 'lighter';
                const put = (i, f, a) => {
                    const m = strips[i]; if (!m.naturalWidth || a <= 0) return;
                    const fw = m.naturalWidth / COLS, fh = m.naturalHeight / (FRAMES / COLS), k = Math.min(W / fw, H / fh);
                    g.globalAlpha = a; g.drawImage(m, f % COLS * fw + 2, Math.floor(f / COLS) * fh + 3, fw - 4, fh - 4, (W - (fw - 4) * k) / 2, H - (fh - 4) * k, (fw - 4) * k, (fh - 4) * k); // the small cut keeps neighbouring frames out
                };
                put(p.before, 0, 1 - p.mix); put(p.now, f, p.mix);
            }
        };
        players.push(p); return p
    }
    const hero = player($('heroHand'), sig('heroSig'));
    const gh = player($('gestHand'), sig('gestSig'), () => press(-1));

    /* product page buttons */
    const press = i => all('#pick button').forEach((b, j) => b.setAttribute('aria-pressed', j === i));
    $('pick').innerHTML = GESTURES.map(([n]) => `<button aria-pressed="false">${n}</button>`).join('');
    all('#pick button').forEach((b, i) => b.onclick = () => { press(i); if (still) freeze(gh, sig('gestSig'), i); else gh.play(i) });
    tint();

    /* reduced motion: show the finished gesture and its signal without moving */
    function freeze(p, line, i) {
        const k = sigs.indexOf(line); p.now = p.before = i; p.frame = 1; p.draw();
        if (!line.c.clientWidth || !emg) return;
        playSig(line, GESTURES[i][1]); for (let x = signalInfo(GESTURES[i][1]).length + 10; x > 0; x--) feedSig(line, k); drawSig(line, k);
    }

    /* one clock for the hands and all lines, so they always stay together */
    let gi = -1, last = 0, left = 0;
    const pause = () => TIMING.randomMin + Math.random() * (TIMING.randomMax - TIMING.randomMin);
    sigs.forEach(s => s.wait = pause());
    function tick() {
        if (hero.phase === 'rest' && hero.t >= TIMING.rest) { gi = (gi + 1) % GESTURES.length; hero.play(gi) }
        players.forEach(p => p.tick());
        sigs.forEach((s, i) => {
            if (s.auto && emg && s.c.clientWidth && --s.wait <= 0) { const g = GESTURES[Math.floor(Math.random() * GESTURES.length)][1]; playSig(s, g); s.wait = signalInfo(g).length + pause() }
            feedSig(s, i);
        });
    }
    if (still) {
        const f = () => { freeze(hero, sig('heroSig'), 0); players.forEach(p => p.draw()); sigs.forEach((s, i) => { feedSig(s, i); drawSig(s, i) }) };
        f(); addEventListener('resize', f); addEventListener('scroll', () => sigs.forEach((s, i) => drawSig(s, i)), { passive: true }); addEventListener('hashchange', () => setTimeout(f)); addEventListener('emg', f);
    } else requestAnimationFrame(function f(ms) {
        left = Math.min(left + (ms - (last || ms)) * .06, 6); last = ms; // 60 ticks a second on every screen
        for (; left >= 1; left--) tick();
        players.forEach(p => p.draw()); sigs.forEach((s, i) => drawSig(s, i)); requestAnimationFrame(f)
    });

    /* my EMG lines code */
    async function loadData() {
        const response = await fetch('https://raw.githubusercontent.com/MyoBand-Group/MyoBand/refs/heads/Website/data.json');
        if (!response.ok) throw new Error('data.json: ' + response.status);
        return response.json();
    }
    loadData().then(samples => { emg = samples; dispatchEvent(new Event('emg')) }).catch(console.error);

    /* scroll steps and counting numbers */
    // const steps = all('.step'), shots = all('#stage .media'), so = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) shots.forEach((m, i) => m.classList.toggle('on', i === steps.indexOf(e.target))) }), { rootMargin: '-55% 0px -44% 0px' }); steps.forEach(s => so.observe(s));
    // const no = new IntersectionObserver(es => es.forEach(e => { if (!e.isIntersecting) return; const el = e.target, n = +el.dataset.n, t0 = performance.now(); no.unobserve(el); (function f() { const p = Math.min(1, (performance.now() - t0) / 1300); el.textContent = Math.round(n * (1 - (1 - p) ** 3)); if (p < 1) requestAnimationFrame(f) })() }), { threshold: .6 });
    // if (!still) all('[data-n]').forEach(e => no.observe(e));

    // /* accuracy graph (example data) */
    // const DATA = [62, 74, 82, 88, 92, 95], svg = $('chart');
    // const plot = () => {
    //     const w = svg.clientWidth, h = 300; if (!w) return; const X = i => 44 + i * (w - 74) / 5, Y = v => h - 44 - (v - 50) * (h - 80) / 50;
    //     svg.innerHTML = [50, 75, 100].map(v => `<line x1="44" x2="${w}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="0" y="${Y(v) + 5}">${v}%</text>`).join('') + `<polyline points="${DATA.map((v, i) => X(i) + ',' + Y(v))}" fill="none" stroke="var(--main)" stroke-width="4" stroke-linejoin="round"/>` + DATA.map((v, i) => `<circle cx="${X(i)}" cy="${Y(v)}" r="6" fill="var(--main)"/><text x="${X(i)}" y="${h - 20}" text-anchor="middle">${i + 1}</text>`).join('') + `<text x="${X(0)}" y="${Y(62) - 14}" text-anchor="middle" font-weight="700">62%</text><text x="${X(5)}" y="${Y(95) - 14}" text-anchor="middle" font-weight="700">95%</text><text x="${w / 2 + 20}" y="${h}" text-anchor="middle">Training sessions</text>`
    // };
    // const ro = new ResizeObserver(plot); ro.observe(svg);

    /* pages and header links */
    const nav = $('nav'), shut = () => { nav.classList.remove('open'); $('menu').setAttribute('aria-expanded', false) };
    $('menu').onclick = () => $('menu').setAttribute('aria-expanded', nav.classList.toggle('open'));
    const IDS = ['home', 'product', 'development', 'about', 'specs', 'technology', 'roadmap', 'team'];
    function route() {
        const id = IDS.includes(location.hash.slice(1)) ? location.hash.slice(1) : 'home', el = $(id), v = el.closest('.view'), was = all('.view').find(x => !x.hidden);
        if (v !== was) { was.hidden = true; v.hidden = false; if (id === v.id) scrollTo({ top: 0, behavior: 'instant' }); else el.scrollIntoView({ behavior: 'instant' }) }
        all('a', nav).forEach(a => a.hash === '#' + id ? a.setAttribute('aria-current', 'true') : a.removeAttribute('aria-current')); shut()
    }
    addEventListener('hashchange', route); route();
    let busy = false;
    document.addEventListener('click', async e => {
        const a = e.target.closest('a[href^="#"]'); if (!a) return; shut();
        const top = a.hash === '#home' || a.hash === '#product'; if (top && !$(a.hash.slice(1)).hidden) { e.preventDefault(); scrollTo({ top: 0 }); location.hash = a.hash; return }
        if (a.hash !== '#product' || still) return; e.preventDefault(); if (busy) return; busy = true;
        const o = $('hello'); o.hidden = false; const H = o.querySelector('.hand'), B = o.querySelector('.btn'), D = o.querySelector('.dot'), x = { fill: 'forwards', easing: 'cubic-bezier(.3,.8,.3,1)' };
        const as = [H.animate([{ transform: 'translateY(100%)' }, { transform: 'translateY(9%)', offset: .6 }, { transform: 'translateY(12%)', offset: .78 }, { transform: 'none' }], { ...x, duration: 0 })];

        as.push(B.animate([{ scale: 1 }, { scale: .9 }, { scale: 1 }], { duration: 0 }));
        as.push(D.animate([{ transform: 'scale(0)' }, { transform: `scale(${Math.hypot(innerWidth, innerHeight) / 16})` }], { duration: 0, delay: 0, fill: 'forwards', easing: 'ease-in' }));
        
        location.hash = 'product'; route(); o.animate([{ opacity: 1 }, { opacity: 0 }], 250).onfinish = () => { o.hidden = true; as.forEach(q => q.cancel()); busy = false }
    });

    /* roadmap buttons */
    // const L = $('line'), mv = d => L.scrollBy({ left: d * L.firstElementChild.offsetWidth, behavior: still ? 'auto' : 'smooth' }); $('prev').onclick = () => mv(-1); $('next').onclick = () => mv(1);
    //L.onkeydown = e => { const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (d) { e.preventDefault(); mv(d) } };

    /* color palette panel */
    if ($('pal')) {
        const P = [['main', 'Main color'], ['secondary', 'Secondary color'], ['background', 'Background'], ['box', 'Boxes'], ['text', 'Text']], R = document.documentElement, D0 = Object.fromEntries(P.map(([k]) => [k, getComputedStyle(R).getPropertyValue('--' + k).trim()])); let v = { ...D0 };
        try { const s = JSON.parse(localStorage.getItem('myoband-colors') || '{}'); for (const k in D0) if (/^#[0-9a-f]{6}$/i.test(s[k])) v[k] = s[k] } catch { }
        $('sw').innerHTML = P.map(([k, n]) => `<label><input type="color" id="c-${k}"><span>${n}</span><code id="h-${k}"></code></label>`).join('');
        const put = () => { for (const [k] of P) { R.style.setProperty('--' + k, v[k]); $('c-' + k).value = v[k]; $('h-' + k).textContent = v[k].toUpperCase() } tint() }, save = () => { try { localStorage.setItem('myoband-colors', JSON.stringify(v)) } catch { } };
        put(); P.forEach(([k]) => $('c-' + k).oninput = e => { v[k] = e.target.value; put(); save() });
        $('rs').onclick = () => { v = { ...D0 }; put(); try { localStorage.removeItem('myoband-colors') } catch { } };
        $('cp').onclick = async () => { const b = $('cp'); try { await navigator.clipboard.writeText(P.map(([k]) => `  --${k}:${v[k].toUpperCase()};`).join('\n')); b.textContent = 'Copied' } catch { b.textContent = 'Copy failed' } setTimeout(() => b.textContent = 'Copy colors', 1500) };
        $('palBtn').onclick = () => { $('panel').hidden = !$('panel').hidden; $('palBtn').setAttribute('aria-expanded', !$('panel').hidden) }
    }
}

const container = document.getElementById('bandModel');
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 100);
camera.position.set(0, 0, 4);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
container.appendChild(renderer.domElement);

container.querySelector('canvas').style.cssText = 'width:100%;height:100%;display:block';

scene.add(new THREE.HemisphereLight(0xffffff, 0x444444, 2));

const light = new THREE.DirectionalLight(0xffffff, 2);
light.position.set(2, 3, 4);
scene.add(light);

const model = new THREE.Group();
const modelContents = new THREE.Group();
model.add(modelContents);
scene.add(model);

async function loadStepModel() {
    const response = await fetch('./band.step');
    if (!response.ok) throw new Error(`Could not load band.step: ${response.status}`);
    if (typeof window.occtimportjs !== 'function') throw new Error('The STEP parser did not load');
    const occt = await window.occtimportjs();
    const result = occt.ReadStepFile(new Uint8Array(await response.arrayBuffer()), null);
    if (!result || !result.meshes || result.meshes.length === 0) throw new Error('No geometry found in band.step');

    for (const part of result.meshes) {
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute('position', new THREE.Float32BufferAttribute(part.attributes.position.array, 3));
        if (part.attributes.normal) {
            geometry.setAttribute('normal', new THREE.Float32BufferAttribute(part.attributes.normal.array, 3));
        } else {
            geometry.computeVertexNormals();
        }
        if (part.index) geometry.setIndex(part.index.array || part.index);
        const color = part.color ? new THREE.Color(...part.color) : new THREE.Color(0x2369ff);
        const material = new THREE.MeshStandardMaterial({ color, roughness: 0.45, metalness: 0.1, side: THREE.DoubleSide });
        modelContents.add(new THREE.Mesh(geometry, material));
    }

    const bounds = new THREE.Box3().setFromObject(modelContents);
    const size = bounds.getSize(new THREE.Vector3());
    const center = bounds.getCenter(new THREE.Vector3());
    const largestSide = Math.max(size.x, size.y, size.z);
    if (!largestSide) throw new Error('The STEP model has no measurable size');
    const fitScale = 1.8 / largestSide;
    modelContents.position.copy(center).multiplyScalar(-fitScale);
    modelContents.scale.setScalar(fitScale);
}

loadStepModel().catch(error => console.error('Could not display band.step:', error));

function resize() {
    const { width, height } = container.getBoundingClientRect();
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
}

new ResizeObserver(resize).observe(container);
resize();
let isDragging = false, lastX = 0, lastY = 0, lastMoveTime = 0;
let velocityX = 0, velocityY = 0;
const canvas = renderer.domElement, sensitivity = 0.01;
canvas.style.cursor = 'grab';
canvas.addEventListener('pointerdown', e => {
    if (e.pointerType !== 'mouse' || e.button !== 0) return;
    isDragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
    lastMoveTime = performance.now();
    velocityX = velocityY = 0;
    canvas.style.cursor = 'grabbing';
    canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener('pointermove', e => {
    if (!isDragging) return;
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    const now = performance.now(), elapsed = Math.max((now - lastMoveTime) / 1000, 1 / 240);
    model.rotation.y += dx * sensitivity;
    model.rotation.x += dy * sensitivity;
    velocityY = Math.max(-12, Math.min(12, dx * sensitivity / elapsed));
    velocityX = Math.max(-12, Math.min(12, dy * sensitivity / elapsed));
    lastX = e.clientX;
    lastY = e.clientY;
    lastMoveTime = now;
});
const stopDragging = () => {
    isDragging = false;
    canvas.style.cursor = 'grab';
};
canvas.addEventListener('pointerup', stopDragging);
canvas.addEventListener('pointercancel', stopDragging);

let previousFrame = performance.now();
function animate() {
    requestAnimationFrame(animate);
    const now = performance.now(), delta = Math.min((now - previousFrame) / 1000, 0.05);
    previousFrame = now;
    if (!isDragging) {
        model.rotation.x += velocityX * delta;
        model.rotation.y += velocityY * delta;
        const friction = Math.exp(-4 * delta);
        velocityX *= friction;
        velocityY *= friction;
        if (Math.abs(velocityX) < 0.01) velocityX = 0;
        if (Math.abs(velocityY) < 0.01) velocityY = 0;
    }
    renderer.render(scene, camera);
}
animate();