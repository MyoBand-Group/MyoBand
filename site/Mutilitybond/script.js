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
    ['Done', 'Idea and research', 'Text here: how the project started.', 'Early sketches'],
    ['Done', 'First EMG signals', 'Text here: your first working test.', 'First test'],
    ['Now', 'Prototyping', 'We are building and testing the prototype. Text here.', 'Current prototype'],
    ['Next', 'Working with clinics', 'Text here: what you want to test with clinics.', 'Photo of a clinic'],
    ['Goal', 'FDA clearance', 'Our goal is clearance for clinical use. Text here.', 'Image for this goal'],
    ['Goal', 'Selling to hospitals', 'Text here: how Mutilitybond reaches hospitals.', 'Photo of a hospital']
];
const COLORS = { Done: ['--text', '--background'], Now: ['--main', '--background'], Next: ['--secondary', '--background'], Goal: ['--box', '--text'] };
{
    const $ = i => document.getElementById(i), all = (s, r = document) => [...r.querySelectorAll(s)], still = matchMedia('(prefers-reduced-motion:reduce)').matches;

    $('line').innerHTML = ROAD.map(([s, t, p, m], i) => `<article style="--c:var(${COLORS[s][0]});--k:var(${COLORS[s][1]})"><div class="bar">${s}</div><figure class="media" data-slot="road${i + 1}"><b>Media here</b><span>${m}</span></figure><h3>${t}</h3><p class="ex">Date here</p><p>${p}</p></article>`).join('');
    $('ppl').innerHTML = [1, 2, 3, 4].map(i => `<div><figure class="media" data-slot="person${i}"><b>Media here</b><span>Portrait</span></figure><h3>Name here</h3><p>Role here</p></div>`).join('');
    for (const f of all('[data-slot]')) { const s = MEDIA[f.dataset.slot]; if (!s) continue; const v = /\.(mp4|webm)$/i.test(s), e = document.createElement(v ? 'video' : 'img'); if (v) { e.muted = e.loop = e.autoplay = e.playsInline = true } else e.alt = f.innerText; e.src = s; f.replaceChildren(e) }

    /* hand: index, middle, ring, little finger, thumb (1 = straight, 0 = folded) */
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
    const G = [['Open hand', [1, 1, 1, 1, 1]], ['Fist', [0, 0, 0, 0, 0]], ['Point', [1, 0, 0, 0, 0]], ['Two fingers', [1, 1, 0, 0, 0]], ['Thumb out', [0, 0, 0, 0, 1]], ['Little finger', [0, 0, 0, 1, 0]]];
    const hero = hand($('heroHand'), G[0][1]), gh = hand($('gestHand'), G[0][1]); hand($('tapHand'), G[2][1]);

    /* EMG lines */
    const sigs = all('canvas[data-sig]').map(c => ({ c, n: +c.dataset.sig, fan: 'fan' in c.dataset, auto: 'auto' in c.dataset, b: [-.6, -2], gain: null, col: '' }));
    const sig = id => sigs.find(s => s.c.id === id), tint = () => sigs.forEach(s => s.col = getComputedStyle(s.c).color);
    function draw(s, t) {
        // const c = s.c, w = c.clientWidth, h = c.clientHeight; if (!w) return; const r = c.getBoundingClientRect(); if (!still && (r.bottom < 0 || r.top > innerHeight)) return;
        // const d = Math.min(2, devicePixelRatio || 1); if (c.width !== Math.round(w * d) || c.height !== Math.round(h * d)) { c.width = Math.round(w * d); c.height = Math.round(h * d) }
        // const g = c.getContext('2d'), V = 260, gap = h / (s.n + (s.fan ? 0 : .4)); g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h); g.strokeStyle = s.col; g.lineWidth = 2.5; g.lineJoin = 'round';
        // if (s.auto && t - s.b[0] > 1.7) s.b.unshift(t); s.b = s.b.filter(b => (t - b) * V < w + 500);
        // for (let k = 0; k < s.n; k++) {
        //     const q = s.gain ? s.gain[k] : 1 - .18 * k; g.beginPath();
        //     for (let x = 0; x <= w; x += 2) {
        //         const u = x + t * V; let e = .05; for (const b of s.b) { const z = (x - w + (t - b) * V - 60) / 80; e += Math.exp(-z * z) }
        //         const y = (Math.sin(u * .19 + k * 2) * .5 + Math.sin(u * .47 + k) * .35 + Math.sin(u * .083 + k * 3) * .3) * Math.min(e, 1) * q * gap * .44, o = (k - (s.n - 1) / 2) * gap, m = s.fan ? Math.min(1, (w - x) / 130) : 1;
        //         g.lineTo(x, h / 2 + (o + y) * m)
        //     } g.stroke()
        // }
    }
    let time = 0
    function drawSig(data, amplitude, signalofstep = 4, compression = 16) {
        time++
        sigs.forEach(s => {
            const c = s.c;
            const vertical = c.getAttribute('vertical') === '1';
            c.width = c.clientWidth;
            c.height = c.clientHeight;
            const ctx = c.getContext('2d');
            ctx.clearRect(0, 0, c.width, c.height);
            ctx.strokeStyle = s.col;
            ctx.lineWidth = 2.5;
            for (let k = 0; k < s.n; k++) {
                let offset
                let signalragne;
                ctx.beginPath();
                if (vertical) {
                    offset = (k + 0.5) * c.width / s.n;
                    ctx.moveTo(offset, 0);
                    signalragne = c.height;
                } else {
                    offset = (k + 0.5) * c.height / s.n;
                    ctx.moveTo(0, offset);
                    signalragne = c.width;
                }
                for (let x = 0; x <= signalragne; x += signalofstep) {
                    if (vertical) {
                        ctx.lineTo(offset + (data[k][(Math.abs(x / signalofstep - time) * compression) % data[k].length] - 1900) * amplitude, x); // Adjust the amplitude as needed
                    } else {
                        ctx.lineTo(x, offset + (data[k][((x / signalofstep + time) * compression) % data[k].length] - 1900) * amplitude); // Adjust the amplitude as needed
                    }
                }
                ctx.stroke();
            }
        });
    }
    let emgLoad = false;
    /* my EMG lines code */
    async function loadData() {
        const response = await fetch('https://raw.githubusercontent.com/MyoBand-Group/MyoBand/Website/data.json');
        const data = await response.json();
        emgLoad = true;
        return data.emg;
    }
    loadData()
        .then(samples => {
            setInterval(() => drawSig(samples, 0.02, 4), 1000 / 60); // Call drawSig at 60 FPS
        })
        .catch(console.error);

    const go = i => { const p = G[i][1]; gh.set(p); const s = sig('gestSig'); s.gain = p.map(v => .12 + .88 * v); if (i === 1) s.gain = [.7, .7, .7, .7, .7]; all('#pick button').forEach((b, j) => b.setAttribute('aria-pressed', j === i)); if (still) draw(s, 3) };
    $('pick').innerHTML = G.map(([n]) => `<button>${n}</button>`).join(''); all('#pick button').forEach((b, i) => b.onclick = () => go(i));
    tint(); go(0);
    let gi = 0, last = 0;
    if (still) { const f = () => sigs.forEach(s => { s.auto = false; s.b = [2.2, .6, -1]; draw(s, 3) }); f(); addEventListener('resize', f); addEventListener('hashchange', () => setTimeout(f)) }
    else requestAnimationFrame(function f(ms) { const t = ms / 1000; if (t - last > 1.9) { last = t; gi = (gi + 1) % G.length; hero.set(G[gi][1]); sig('heroSig').b.unshift(t) } hands.forEach(h => h.step()); sigs.forEach(s => draw(s, t)); requestAnimationFrame(f) });

    /* scroll steps and counting numbers */
    const steps = all('.step'), shots = all('#stage .media'), so = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) shots.forEach((m, i) => m.classList.toggle('on', i === steps.indexOf(e.target))) }), { rootMargin: '-55% 0px -44% 0px' }); steps.forEach(s => so.observe(s));
    const no = new IntersectionObserver(es => es.forEach(e => { if (!e.isIntersecting) return; const el = e.target, n = +el.dataset.n, t0 = performance.now(); no.unobserve(el); (function f() { const p = Math.min(1, (performance.now() - t0) / 1300); el.textContent = Math.round(n * (1 - (1 - p) ** 3)); if (p < 1) requestAnimationFrame(f) })() }), { threshold: .6 });
    if (!still) all('[data-n]').forEach(e => no.observe(e));

    /* accuracy graph (example data) */
    const DATA = [62, 74, 82, 88, 92, 95], svg = $('chart');
    const plot = () => {
        const w = svg.clientWidth, h = 300; if (!w) return; const X = i => 44 + i * (w - 74) / 5, Y = v => h - 44 - (v - 50) * (h - 80) / 50;
        svg.innerHTML = [50, 75, 100].map(v => `<line x1="44" x2="${w}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="0" y="${Y(v) + 5}">${v}%</text>`).join('') + `<polyline points="${DATA.map((v, i) => X(i) + ',' + Y(v))}" fill="none" stroke="var(--main)" stroke-width="4" stroke-linejoin="round"/>` + DATA.map((v, i) => `<circle cx="${X(i)}" cy="${Y(v)}" r="6" fill="var(--main)"/><text x="${X(i)}" y="${h - 20}" text-anchor="middle">${i + 1}</text>`).join('') + `<text x="${X(0)}" y="${Y(62) - 14}" text-anchor="middle" font-weight="700">62%</text><text x="${X(5)}" y="${Y(95) - 14}" text-anchor="middle" font-weight="700">95%</text><text x="${w / 2 + 20}" y="${h}" text-anchor="middle">Training sessions</text>`
    };
    const ro = new ResizeObserver(plot); ro.observe(svg);

    /* pages and header links */
    const nav = $('nav'), shut = () => { nav.classList.remove('open'); $('menu').setAttribute('aria-expanded', false) };
    $('menu').onclick = () => $('menu').setAttribute('aria-expanded', nav.classList.toggle('open'));
    const IDS = ['home', 'product', 'development', 'about','specs', 'technology', 'roadmap', 'team'];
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
        const as = [H.animate([{ transform: 'translateY(100%)' }, { transform: 'translateY(9%)', offset: .6 }, { transform: 'translateY(12%)', offset: .78 }, { transform: 'none' }], { ...x, duration: 900 })];
        await as[0].finished.catch(() => { });
        as.push(B.animate([{ scale: 1 }, { scale: .9 }, { scale: 1 }], { duration: 200 }));
        as.push(D.animate([{ transform: 'scale(0)' }, { transform: `scale(${Math.hypot(innerWidth, innerHeight) / 16})` }], { duration: 350, delay: 120, fill: 'forwards', easing: 'ease-in' }));
        await as[2].finished.catch(() => { });
        location.hash = 'product'; route(); o.animate([{ opacity: 1 }, { opacity: 0 }], 250).onfinish = () => { o.hidden = true; as.forEach(q => q.cancel()); busy = false }
    });

    /* roadmap buttons */
    const L = $('line'), mv = d => L.scrollBy({ left: d * L.firstElementChild.offsetWidth, behavior: still ? 'auto' : 'smooth' }); $('prev').onclick = () => mv(-1); $('next').onclick = () => mv(1);
    L.onkeydown = e => { const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (d) { e.preventDefault(); mv(d) } };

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