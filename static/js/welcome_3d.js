// Standalone 3D Welcome Scene for DubSync AI (Three.js WebGL + Canvas 2D Fallback)

const THREE_CDN_URL = "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js";

const state = {
    renderMode: "initializing",
    framesRendered: 0,
    webglSupported: false,
    reducedMotion: false,
    ready: false,
    error: null,
};

window.__WELCOME_3D_STATE__ = state;

function initNavigationTransitions() {
    const body = document.body;
    const enterBtn = document.getElementById("enterWebsiteBtn");
    const skipBtn = document.getElementById("skipIntroBtn");
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    [enterBtn, skipBtn].forEach((link) => {
        if (!link) return;
        link.addEventListener("click", (event) => {
            if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) {
                return;
            }
            const targetHref = link.getAttribute("href") || body.dataset.homeUrl || "/home";
            event.preventDefault();
            if (reduced) {
                window.location.assign(targetHref);
                return;
            }
            body.classList.add("welcome-exiting");
            window.setTimeout(() => {
                window.location.assign(targetHref);
            }, 250);
        });
    });
}

function createScreenTextureCanvas() {
    const texCanvas = document.createElement("canvas");
    texCanvas.width = 640;
    texCanvas.height = 360;
    const ctx = texCanvas.getContext("2d");

    function drawScreen(elapsed) {
        const w = texCanvas.width;
        const h = texCanvas.height;
        const grad = ctx.createLinearGradient(0, 0, w, h);
        grad.addColorStop(0, "#09181B");
        grad.addColorStop(0.55, "#0F292E");
        grad.addColorStop(1, "#071316");
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, w, h);

        // Subtle studio radial highlight
        const glow = ctx.createRadialGradient(w * 0.5, h * 0.42, 20, w * 0.5, h * 0.42, 250);
        glow.addColorStop(0, "rgba(20, 184, 166, 0.30)");
        glow.addColorStop(1, "rgba(20, 184, 166, 0)");
        ctx.fillStyle = glow;
        ctx.fillRect(0, 0, w, h);

        // Top virtual window bar
        ctx.fillStyle = "rgba(7, 13, 14, 0.65)";
        ctx.fillRect(0, 0, w, 40);
        ctx.fillStyle = "#5EEAD4";
        ctx.font = "600 15px Inter, sans-serif";
        ctx.fillText("DUBSYNC AI · VIDEO DUBBING STUDIO", 22, 25);

        // Language cycle indicator
        const langs = ["EN  ->  हिंदी (Hindi)", "EN  ->  ಕನ್ನಡ (Kannada)"];
        const activeIdx = Math.floor(elapsed / 2.6) % langs.length;
        ctx.fillStyle = "rgba(20, 184, 166, 0.22)";
        ctx.fillRect(w - 224, 9, 204, 22);
        ctx.fillStyle = "#CCFBF1";
        ctx.font = "600 13px Inter, sans-serif";
        ctx.fillText(langs[activeIdx], w - 212, 24);

        // Center stylized speaker portrait silhouette + lip-sync pulse rings
        const cx = w * 0.5;
        const cy = h * 0.43;
        const pulse = 0.5 + 0.5 * Math.sin(elapsed * 4.2);

        for (let r = 0; r < 3; r++) {
            ctx.beginPath();
            ctx.arc(cx, cy, 44 + r * 20 + pulse * 6, 0, Math.PI * 2);
            ctx.strokeStyle = `rgba(94, 234, 212, ${0.34 - r * 0.09})`;
            ctx.lineWidth = 2;
            ctx.stroke();
        }

        // Play / Voice node emblem
        ctx.beginPath();
        ctx.arc(cx, cy, 34, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(20, 184, 166, 0.28)";
        ctx.fill();
        ctx.strokeStyle = "#5EEAD4";
        ctx.lineWidth = 2.5;
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(cx - 10, cy - 14);
        ctx.lineTo(cx + 16, cy);
        ctx.lineTo(cx - 10, cy + 14);
        ctx.closePath();
        ctx.fillStyle = "#F0FDFA";
        ctx.fill();

        // Dual waveform timeline tracks at bottom
        const barCount = 36;
        const trackX = 44;
        const trackW = w - 88;
        const step = trackW / barCount;

        // Track labels
        ctx.fillStyle = "#94A3B8";
        ctx.font = "600 12px Inter, sans-serif";
        ctx.fillText("ORIGINAL AUDIO", trackX, h - 98);
        ctx.fillStyle = "#5EEAD4";
        ctx.fillText("DUBBED SYNC TRACK", trackX, h - 48);

        for (let i = 0; i < barCount; i++) {
            const x = trackX + i * step;
            const waveA = 6 + 13 * Math.abs(Math.sin(elapsed * 3.1 + i * 0.45));
            const waveB = 7 + 16 * Math.abs(Math.cos(elapsed * 3.6 + i * 0.4));

            ctx.fillStyle = "rgba(56, 189, 248, 0.72)";
            ctx.fillRect(x, h - 86 - waveA / 2, step * 0.62, waveA);

            ctx.fillStyle = "rgba(94, 234, 212, 0.92)";
            ctx.fillRect(x, h - 34 - waveB / 2, step * 0.62, waveB);
        }
    }

    drawScreen(0);
    return { texCanvas, drawScreen };
}

function createBadgeCanvas(label, accentHex) {
    const c = document.createElement("canvas");
    c.width = 256;
    c.height = 96;
    const ctx = c.getContext("2d");

    ctx.fillStyle = "rgba(9, 22, 25, 0.9)";
    ctx.beginPath();
    ctx.roundRect(8, 12, 240, 72, 22);
    ctx.fill();

    ctx.strokeStyle = accentHex;
    ctx.lineWidth = 3.5;
    ctx.stroke();

    ctx.fillStyle = "#F0FDFA";
    ctx.font = "700 30px 'Plus Jakarta Sans', Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(label, 128, 49);
    return c;
}

async function initThreeScene(canvas, stage) {
    const THREE = await import(THREE_CDN_URL);

    let renderer;
    try {
        renderer = new THREE.WebGLRenderer({
            canvas,
            antialias: true,
            alpha: true,
            powerPreference: "high-performance",
        });
    } catch (err) {
        throw new Error(`WebGLRenderer failed: ${err.message}`);
    }

    const gl = renderer.getContext();
    if (!gl) {
        throw new Error("WebGL context unavailable");
    }

    state.webglSupported = true;
    state.renderMode = "webgl-threejs";

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 100);
    camera.position.set(0, 0.25, 7.2);

    // Cinematic studio lighting
    const ambient = new THREE.AmbientLight(0x9be7dc, 0.85);
    scene.add(ambient);

    const keyLight = new THREE.DirectionalLight(0x5eead4, 2.2);
    keyLight.position.set(4.5, 5.5, 5.0);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 1.6);
    rimLight.position.set(-5.0, -2.5, 3.2);
    scene.add(rimLight);

    const warmFill = new THREE.PointLight(0xf59e0b, 1.1, 16);
    warmFill.position.set(2.8, -2.2, 4.0);
    scene.add(warmFill);

    // Root stage group for gentle pointer parallax & floating
    const studioGroup = new THREE.Group();
    scene.add(studioGroup);

    // 1. Floating 3D Cinema Screen Frame
    const frameGroup = new THREE.Group();
    studioGroup.add(frameGroup);

    const { texCanvas, drawScreen } = createScreenTextureCanvas();
    const screenTexture = new THREE.CanvasTexture(texCanvas);
    screenTexture.colorSpace = THREE.SRGBColorSpace;

    const bezelMesh = new THREE.Mesh(
        new THREE.BoxGeometry(3.86, 2.24, 0.14),
        new THREE.MeshStandardMaterial({
            color: 0x0f2529,
            metalness: 0.72,
            roughness: 0.28,
        })
    );
    frameGroup.add(bezelMesh);

    const glowEdge = new THREE.Mesh(
        new THREE.BoxGeometry(3.92, 2.30, 0.08),
        new THREE.MeshBasicMaterial({
            color: 0x14b8a6,
            transparent: true,
            opacity: 0.28,
            wireframe: true,
        })
    );
    frameGroup.add(glowEdge);

    const screenPlane = new THREE.Mesh(
        new THREE.PlaneGeometry(3.64, 2.04),
        new THREE.MeshBasicMaterial({ map: screenTexture })
    );
    screenPlane.position.z = 0.08;
    frameGroup.add(screenPlane);

    // 2. Orbital Glowing Torus Rings
    const ringMaterialA = new THREE.MeshStandardMaterial({
        color: 0x14b8a6,
        emissive: 0x0f766e,
        emissiveIntensity: 0.9,
        metalness: 0.5,
        roughness: 0.25,
        transparent: true,
        opacity: 0.78,
    });
    const outerRing = new THREE.Mesh(new THREE.TorusGeometry(2.65, 0.028, 16, 120), ringMaterialA);
    outerRing.rotation.x = Math.PI * 0.36;
    outerRing.rotation.y = Math.PI * 0.14;
    studioGroup.add(outerRing);

    const ringMaterialB = new THREE.MeshStandardMaterial({
        color: 0x38bdf8,
        emissive: 0x0284c7,
        emissiveIntensity: 0.8,
        metalness: 0.5,
        roughness: 0.25,
        transparent: true,
        opacity: 0.65,
    });
    const innerRing = new THREE.Mesh(new THREE.TorusGeometry(2.28, 0.022, 16, 100), ringMaterialB);
    innerRing.rotation.x = -Math.PI * 0.31;
    innerRing.rotation.y = -Math.PI * 0.18;
    studioGroup.add(innerRing);

    // 3. Orbiting Dual 3D Audio Waveform Bars
    const waveBarsGroup = new THREE.Group();
    studioGroup.add(waveBarsGroup);
    const waveBars = [];
    const barTotal = 40;
    const barGeom = new THREE.BoxGeometry(0.055, 0.32, 0.055);
    for (let i = 0; i < barTotal; i++) {
        const angle = (i / barTotal) * Math.PI * 2;
        const isPrimaryArc = i % 2 === 0;
        const mat = new THREE.MeshStandardMaterial({
            color: isPrimaryArc ? 0x5eead4 : 0x38bdf8,
            emissive: isPrimaryArc ? 0x14b8a6 : 0x0ea5e9,
            emissiveIntensity: 0.65,
            roughness: 0.3,
        });
        const bar = new THREE.Mesh(barGeom, mat);
        const radius = isPrimaryArc ? 2.52 : 2.18;
        bar.position.set(Math.cos(angle) * radius, Math.sin(angle) * 0.55, Math.sin(angle) * radius * 0.68);
        bar.lookAt(0, 0, 0);
        waveBarsGroup.add(bar);
        waveBars.push({ mesh: bar, phase: i * 0.35, baseY: bar.position.y });
    }

    // 4. Floating Language Transformation Badges (EN, हिंदी, ಕನ್ನಡ)
    function makeBadgeSprite(label, colorHex, x, y, z) {
        const badgeTex = new THREE.CanvasTexture(createBadgeCanvas(label, colorHex));
        badgeTex.colorSpace = THREE.SRGBColorSpace;
        const sprite = new THREE.Sprite(
            new THREE.SpriteMaterial({ map: badgeTex, transparent: true })
        );
        sprite.position.set(x, y, z);
        sprite.scale.set(1.18, 0.44, 1);
        studioGroup.add(sprite);
        return { sprite, basePos: new THREE.Vector3(x, y, z) };
    }

    const badges = [
        makeBadgeSprite("EN", "#38BDF8", -2.25, 1.25, 0.85),
        makeBadgeSprite("हिंदी", "#5EEAD4", 2.28, 1.05, 0.95),
        makeBadgeSprite("ಕನ್ನಡ", "#F59E0B", 2.05, -1.28, 0.72),
    ];

    // 5. Floating Studio Sound-Wave Particles
    const particleCount = 160;
    const positions = new Float32Array(particleCount * 3);
    for (let i = 0; i < particleCount; i++) {
        const r = 2.3 + Math.random() * 2.8;
        const theta = Math.random() * Math.PI * 2;
        const phi = (Math.random() - 0.5) * Math.PI * 0.75;
        positions[i * 3] = r * Math.cos(theta) * Math.cos(phi);
        positions[i * 3 + 1] = r * Math.sin(phi) * 0.85;
        positions[i * 3 + 2] = r * Math.sin(theta) * Math.cos(phi);
    }
    const particleGeo = new THREE.BufferGeometry();
    particleGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    const particles = new THREE.Points(
        particleGeo,
        new THREE.PointsMaterial({
            color: 0x5eead4,
            size: 0.055,
            transparent: true,
            opacity: 0.72,
        })
    );
    studioGroup.add(particles);

    // Resize handling
    function syncSize() {
        const rect = stage.getBoundingClientRect();
        const width = Math.max(240, Math.floor(rect.width));
        const height = Math.max(220, Math.floor(rect.height));
        renderer.setSize(width, height, false);
        camera.aspect = width / height;
        camera.position.z = width < 520 ? 8.3 : 7.0;
        camera.updateProjectionMatrix();
    }

    syncSize();
    const resizeObserver = new ResizeObserver(syncSize);
    resizeObserver.observe(stage);
    window.addEventListener("resize", syncSize);

    // Mouse / Pointer tilt
    let pointerX = 0;
    let pointerY = 0;
    window.addEventListener("pointermove", (e) => {
        pointerX = (e.clientX / Math.max(1, window.innerWidth) - 0.5) * 2;
        pointerY = (e.clientY / Math.max(1, window.innerHeight) - 0.5) * 2;
    }, { passive: true });

    const clock = new THREE.Clock();
    let rafId = null;
    let paused = false;

    function renderFrame(elapsed) {
        drawScreen(elapsed);
        screenTexture.needsUpdate = true;

        frameGroup.rotation.y = Math.sin(elapsed * 0.65) * 0.18 + pointerX * 0.16;
        frameGroup.rotation.x = Math.cos(elapsed * 0.55) * 0.06 - pointerY * 0.10;
        frameGroup.position.y = Math.sin(elapsed * 1.1) * 0.12;

        outerRing.rotation.z = elapsed * 0.24;
        innerRing.rotation.z = -elapsed * 0.30;
        waveBarsGroup.rotation.y = elapsed * 0.22;
        particles.rotation.y = -elapsed * 0.08;

        for (const barItem of waveBars) {
            const scaleY = 0.5 + 1.35 * Math.abs(Math.sin(elapsed * 3.0 + barItem.phase));
            barItem.mesh.scale.y = scaleY;
            barItem.mesh.position.y = barItem.baseY + Math.sin(elapsed * 1.8 + barItem.phase) * 0.08;
        }

        badges.forEach((b, idx) => {
            b.sprite.position.y = b.basePos.y + Math.sin(elapsed * 1.4 + idx * 1.9) * 0.14;
            b.sprite.position.x = b.basePos.x + Math.cos(elapsed * 0.9 + idx * 1.4) * 0.08;
        });

        camera.position.x += (pointerX * 0.45 - camera.position.x) * 0.05;
        camera.position.y += (0.25 - pointerY * 0.28 - camera.position.y) * 0.05;
        camera.lookAt(0, 0, 0);

        renderer.render(scene, camera);
        state.framesRendered += 1;
    }

    if (state.reducedMotion) {
        renderFrame(0.8);
        state.ready = true;
        return;
    }

    function animate() {
        if (paused) return;
        const elapsed = clock.getElapsedTime();
        renderFrame(elapsed);
        rafId = window.requestAnimationFrame(animate);
    }

    document.addEventListener("visibilitychange", () => {
        if (document.hidden) {
            paused = true;
            if (rafId !== null) window.cancelAnimationFrame(rafId);
        } else {
            paused = false;
            animate();
        }
    });

    state.ready = true;
    animate();
}

function initCanvas2DFallback(canvas, stage) {
    state.renderMode = "canvas2d-fallback";
    const ctx = canvas.getContext("2d");
    if (!ctx) {
        state.error = "No 2D/WebGL context available";
        return;
    }

    const { texCanvas, drawScreen } = createScreenTextureCanvas();
    let pointerX = 0;
    let pointerY = 0;
    window.addEventListener("pointermove", (e) => {
        pointerX = (e.clientX / Math.max(1, window.innerWidth) - 0.5) * 2;
        pointerY = (e.clientY / Math.max(1, window.innerHeight) - 0.5) * 2;
    }, { passive: true });

    function syncSize() {
        const rect = stage.getBoundingClientRect();
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        canvas.width = Math.max(240, Math.floor(rect.width * dpr));
        canvas.height = Math.max(220, Math.floor(rect.height * dpr));
    }

    syncSize();
    const ro = new ResizeObserver(syncSize);
    ro.observe(stage);

    const startTime = performance.now();
    let rafId = null;
    let paused = false;

    function drawFrame(now) {
        const elapsed = (now - startTime) / 1000;
        const w = canvas.width;
        const h = canvas.height;
        const cx = w * 0.5;
        const cy = h * 0.5;

        ctx.clearRect(0, 0, w, h);

        // Orbiting 3D-projected rings
        for (let rIdx = 0; rIdx < 2; rIdx++) {
            ctx.save();
            ctx.translate(cx, cy);
            ctx.rotate((rIdx === 0 ? 0.25 : -0.28) + Math.sin(elapsed * 0.5 + rIdx) * 0.08 + pointerX * 0.05);
            ctx.beginPath();
            ctx.ellipse(0, 0, w * (0.37 - rIdx * 0.05), h * (0.21 - rIdx * 0.03), 0, 0, Math.PI * 2);
            ctx.strokeStyle = rIdx === 0 ? "rgba(94, 234, 212, 0.55)" : "rgba(56, 189, 248, 0.45)";
            ctx.lineWidth = 2.5;
            ctx.stroke();
            ctx.restore();
        }

        // Orbiting 3D waveform dots
        for (let i = 0; i < 28; i++) {
            const ang = (i / 28) * Math.PI * 2 + elapsed * 0.45;
            const px = cx + Math.cos(ang) * (w * 0.36);
            const py = cy + Math.sin(ang) * (h * 0.22);
            const barH = 10 + 18 * Math.abs(Math.sin(elapsed * 3.2 + i * 0.4));
            ctx.fillStyle = i % 2 === 0 ? "rgba(94, 234, 212, 0.85)" : "rgba(56, 189, 248, 0.78)";
            ctx.fillRect(px - 2, py - barH / 2, 4, barH);
        }

        // Floating 16:9 Screen Card
        drawScreen(elapsed);
        const cardW = Math.min(w * 0.64, h * 1.18);
        const cardH = cardW * (9 / 16);
        const floatY = Math.sin(elapsed * 1.2) * 8;

        ctx.save();
        ctx.translate(cx + pointerX * 14, cy + floatY + pointerY * 10);
        ctx.fillStyle = "#0F2529";
        ctx.beginPath();
        ctx.roundRect(-cardW / 2 - 8, -cardH / 2 - 8, cardW + 16, cardH + 16, 14);
        ctx.fill();
        ctx.strokeStyle = "rgba(94, 234, 212, 0.55)";
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.drawImage(texCanvas, -cardW / 2, -cardH / 2, cardW, cardH);
        ctx.restore();

        state.framesRendered += 1;
    }

    if (state.reducedMotion) {
        drawFrame(performance.now() + 800);
        state.ready = true;
        return;
    }

    function loop(now) {
        if (paused) return;
        drawFrame(now);
        rafId = window.requestAnimationFrame(loop);
    }

    document.addEventListener("visibilitychange", () => {
        if (document.hidden) {
            paused = true;
            if (rafId !== null) window.cancelAnimationFrame(rafId);
        } else {
            paused = false;
            loop(performance.now());
        }
    });

    state.ready = true;
    loop(performance.now());
}

async function bootstrapWelcome3D() {
    initNavigationTransitions();

    const canvas = document.getElementById("welcome3dCanvas");
    const stage = document.getElementById("welcomeCanvasStage");
    if (!canvas || !stage) {
        state.error = "Canvas or stage missing";
        return;
    }

    state.reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    try {
        await initThreeScene(canvas, stage);
    } catch (err) {
        state.error = err?.message || String(err);
        initCanvas2DFallback(canvas, stage);
    }
}

bootstrapWelcome3D();
