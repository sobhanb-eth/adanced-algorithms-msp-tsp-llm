/* Shared WebGL stage. A canvas projection keeps diagrams usable without WebGL. */
function createGraphStage(host) {
  const three = window.THREE;
  const labels = document.createElement("div");
  labels.className = "labels";
  let renderer, scene, camera, group, geometries;
  let fallback, ctx;
  let frame = {};
  let size = { width: 1, height: 1, viewHeight: 3.5 };
  let rotation = { x: 0, y: 0 };
  let progress = { value: 1, nodes: 1 };
  let revealStart = 0;
  let animateAttentionOnly = false;
  let nodeById = new Map();
  let sceneEdges = [];
  let sceneNodes = [];
  let sceneLabels = [];
  let screenNodes = [];
  let drag;

  function useCanvas() {
    renderer?.domElement.remove();
    renderer = null;
    fallback = document.createElement("canvas");
    ctx = fallback.getContext("2d");
    host.prepend(fallback);
    host.dataset.renderer = "canvas";
  }

  try {
    if (!three) throw new Error("Three.js unavailable");
    const canvas = document.createElement("canvas");
    const options = { alpha: true, antialias: true };
    const context = canvas.getContext("webgl2", options) || canvas.getContext("webgl", options);
    if (!context) throw new Error("WebGL unavailable");
    renderer = new three.WebGLRenderer({ canvas, context, ...options });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setClearColor(0, 0);
    camera = new three.OrthographicCamera(-2, 2, 2, -2, .1, 30);
    camera.position.z = 8;
    scene = new three.Scene();
    group = new three.Group();
    scene.add(group, new three.AmbientLight(0xf9f2ff, .85));
    const light = new three.DirectionalLight(0xfffcf0, 1.08);
    light.position.set(-2, 4, 6);
    scene.add(light);
    geometries = {
      ball: new three.SphereGeometry(1, 16, 12),
      edge: new three.CylinderGeometry(1, 1, 1, 7),
      up: new three.Vector3(0, 1, 0),
    };
    host.prepend(canvas);
    canvas.addEventListener("webglcontextlost", event => {
      event.preventDefault();
      useCanvas();
      resize();
    }, { once: true });
  } catch {
    useCanvas();
  }
  host.append(labels);

  function resize() {
    const width = host.clientWidth;
    const height = host.clientHeight;
    if (!width || !height) return;
    const aspect = width / height;
    size = { width, height, viewHeight: Math.max(frame.height || 3.48, (frame.width || 4.5) / aspect) };
    if (renderer) {
      const half = size.viewHeight / 2;
      camera.left = -half * aspect;
      camera.right = half * aspect;
      camera.top = half;
      camera.bottom = -half;
      camera.updateProjectionMatrix();
      renderer.setSize(width, height, false);
    } else {
      const dpr = Math.min(devicePixelRatio, 2);
      fallback.width = Math.round(width * dpr);
      fallback.height = Math.round(height * dpr);
      ctx?.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    paint();
  }

  function point(node) {
    return [node.x, node.y, node.z || 0];
  }

  function project([x, y, z]) {
    const sy = Math.sin(rotation.y), cy = Math.cos(rotation.y);
    const sx = Math.sin(rotation.x), cx = Math.cos(rotation.x);
    const rx = x * cy + z * sy;
    const rz = z * cy - x * sy;
    const scale = size.height / size.viewHeight;
    return [size.width / 2 + rx * scale, size.height / 2 - (y * cx - rz * sx) * scale, y * sx + rz * cx];
  }

  function buildScene() {
    if (!renderer) return;
    for (const obj of group.children.slice()) {
      if (obj.geometry !== geometries.ball && obj.geometry !== geometries.edge) obj.geometry.dispose();
      obj.material.dispose();
      group.remove(obj);
    }
    for (const guide of frame.guides || []) {
      const geometry = new three.BufferGeometry().setFromPoints(guide.points.map(p => new three.Vector3(...p)));
      group.add(new three.Line(geometry, new three.LineBasicMaterial({
        color: guide.color, transparent: true, opacity: guide.alpha ?? .55, depthWrite: false,
      })));
    }
    sceneNodes = frame.nodes.map((node, index) => {
      const transparent = node.alpha != null || !!node.hollow;
      const mesh = new three.Mesh(geometries.ball, new three.MeshStandardMaterial({
        color: node.color, roughness: node.hollow ? .85 : .63, transparent,
        opacity: node.alpha ?? (node.hollow ? .50 : 1), depthWrite: !transparent,
      }));
      mesh.position.set(...point(node));
      group.add(mesh);
      return { node, mesh, index };
    });
    sceneEdges = frame.links.map(link => {
      if (link.dashed) {
        const geometry = new three.BufferGeometry();
        geometry.setAttribute("position", new three.BufferAttribute(new Float32Array(64 * 2 * 3), 3));
        geometry.setDrawRange(0, 0);
        const mesh = new three.LineSegments(geometry, new three.LineBasicMaterial({
          color: link.color, transparent: link.alpha != null, opacity: link.alpha ?? 1, depthWrite: false,
        }));
        group.add(mesh);
        return { link, mesh, isDashed: true };
      }
      const mesh = new three.Mesh(geometries.edge, new three.MeshBasicMaterial({
        color: link.color, transparent: link.alpha != null, opacity: link.alpha ?? 1,
        depthWrite: link.alpha == null,
      }));
      group.add(mesh);
      return { link, mesh, isDashed: false };
    });
  }

  function lineEnds(link, index) {
    const from = point(nodeById.get(link.from));
    const to = point(nodeById.get(link.to));
    const portion = Math.min(1, Math.max(0, progress.value * (frame.links.length - revealStart) - (index - revealStart)));
    return [from, to.map((v, axis) => from[axis] + (v - from[axis]) * portion), portion];
  }

  function nodeRadius(node, index) {
    const radius = node.radius || .07;
    if (animateAttentionOnly && !node.attention) return radius;
    const stagger = frame.nodes.length > 1 ? index / (frame.nodes.length - 1) * .38 : 0;
    const reveal = Math.min(1, Math.max(0, (progress.nodes - stagger) / .62));
    return radius * (.34 + .66 * Math.sin(reveal * Math.PI / 2));
  }

  function paintCanvas() {
    if (!ctx) return;
    ctx.clearRect(0, 0, size.width, size.height);
    function trace(points, color, width, opacity, dashed = false) {
      ctx.beginPath();
      points.map(project).forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
      ctx.lineWidth = width;
      ctx.lineCap = "round";
      ctx.strokeStyle = color;
      ctx.globalAlpha = opacity;
      ctx.setLineDash(dashed ? [7, 5] : []);
      ctx.stroke();
      if (dashed) ctx.setLineDash([]);
    }
    for (const line of frame.guides || []) trace(line.points, line.color, 1, line.alpha ?? .55);
    frame.links.forEach((link, i) => {
      const [a, b, portion] = lineEnds(link, i);
      if (portion) trace([a, b], link.color, Math.max(1, (link.width || .014) * 2 * size.height / size.viewHeight), link.alpha ?? 1, !!link.dashed);
    });
    for (const { node, pos: [x, y], index } of screenNodes.slice().sort((a, b) => a.pos[2] - b.pos[2])) {
      const r = nodeRadius(node, index) * size.height / size.viewHeight;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = node.hollow ? "#fbfaf6" : node.color;
      ctx.globalAlpha = node.alpha ?? 1;
      ctx.fill();
      ctx.strokeStyle = node.hollow ? node.color : "#fff";
      ctx.lineWidth = node.hollow ? 1.8 : 1;
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  function paint() {
    if (!frame.nodes || !host.clientHeight) return;
    screenNodes = frame.nodes.map((node, index) => ({ node, index, pos: project(point(node)) }));
    if (renderer) {
      group.rotation.set(rotation.x, rotation.y, 0, "XYZ");
      sceneNodes.forEach(({ node, mesh, index }) => mesh.scale.setScalar(nodeRadius(node, index)));
      sceneEdges.forEach(({ link, mesh, isDashed }, index) => {
        const [p, q, portion] = lineEnds(link, index);
        mesh.visible = portion > 0;
        if (!mesh.visible) return;
        const start = new three.Vector3(...p);
        const delta = new three.Vector3(...q).sub(start);
        const len = delta.length();
        if (len < 1e-6) {
          mesh.visible = false;
          return;
        }
        if (isDashed) {
          const pos = mesh.geometry.attributes.position;
          const arr = pos.array;
          const dashLen = link.dashLen || .08, gapLen = link.gapLen || .055, stride = dashLen + gapLen;
          const zOff = link.zOffset || 0;
          const dirX = delta.x / len, dirY = delta.y / len, dirZ = delta.z / len;
          let count = 0;
          for (let t = 0; t < len && count < 64; t += stride) {
            const t1 = Math.min(len, t + dashLen);
            const o = count * 6;
            arr[o] = p[0] + dirX * t;
            arr[o + 1] = p[1] + dirY * t;
            arr[o + 2] = p[2] + dirZ * t + zOff;
            arr[o + 3] = p[0] + dirX * t1;
            arr[o + 4] = p[1] + dirY * t1;
            arr[o + 5] = p[2] + dirZ * t1 + zOff;
            count++;
          }
          mesh.geometry.setDrawRange(0, count * 2);
          pos.needsUpdate = true;
          return;
        }
        const width = link.width || .014;
        mesh.scale.set(width, len, width);
        mesh.position.copy(start).addScaledVector(delta, .5);
        mesh.quaternion.setFromUnitVectors(geometries.up, delta.normalize());
      });
      renderer.render(scene, camera);
    } else {
      paintCanvas();
    }
    for (const { vertex, element } of sceneLabels) {
      const [x, y] = project(point(vertex));
      element.style.left = x + "px";
      element.style.top = y + "px";
    }
  }

  function setFrame(next, { reset = false, animate = false, startAt = 0, revealNodes = false } = {}) {
    window.gsap?.killTweensOf(progress);
    frame = next;
    nodeById = new Map(frame.nodes.map(node => [node.id, node]));
    if (frame.flat) rotation = { x: 0, y: 0 };
    else if (reset) rotation = { x: frame.pitch || 0, y: frame.yaw || 0 };
    host.dataset.flat = frame.flat ? "true" : "false";
    labels.replaceChildren();
    sceneLabels = [...frame.nodes, ...(frame.labels || [])].filter(v => v.label).map(vertex => {
      const element = document.createElement("span");
      element.className = "node-label";
      element.classList.toggle("emphasis", !!vertex.emphasis);
      element.classList.toggle("above", vertex.labelPosition === "above");
      element.classList.toggle("below", vertex.labelPosition === "below");
      element.classList.toggle("edge-label", vertex.kind === "edge");
      element.classList.toggle("muted-label", !!vertex.muted);
      element.textContent = vertex.label;
      labels.append(element);
      return { vertex, element };
    });
    const canAnimate = !!window.gsap && !matchMedia("(prefers-reduced-motion: reduce)").matches;
    const moving = animate && canAnimate && frame.links.length > startAt;
    const growing = revealNodes && canAnimate;
    revealStart = startAt;
    animateAttentionOnly = frame.nodes.some(node => node.attention);
    progress = { value: moving ? 0 : 1, nodes: growing ? 0 : 1 };
    buildScene();
    resize();
    if (moving) window.gsap.to(progress, { value: 1, duration: frame.links.length > 12 ? 1.6 : 1.05, ease: "power1.out", onUpdate: paint });
    if (growing) window.gsap.to(progress, { nodes: 1, duration: .78, ease: "power2.out", onUpdate: paint, overwrite: false });
  }

  host.addEventListener("pointerdown", event => {
    if (event.button !== 0 || !frame.nodes || frame.flat) return;
    drag = { x: event.clientX, y: event.clientY, moved: false };
    host.setPointerCapture(event.pointerId);
  });
  host.addEventListener("pointermove", event => {
    if (!drag || frame.flat) return;
    const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 5) return;
    drag = { x: event.clientX, y: event.clientY, moved: true };
    rotation.y += dx * .008;
    rotation.x = Math.max(-1, Math.min(1, rotation.x + dy * .008));
    paint();
  });
  host.addEventListener("pointerup", () => { drag = null; });
  host.addEventListener("pointercancel", () => { drag = null; });
  host.addEventListener("lostpointercapture", () => { drag = null; });
  new ResizeObserver(resize).observe(host);
  host.dataset.renderer = renderer ? "three" : "canvas";
  return { setFrame };
}
