import * as T from "three";
export function draw(el: HTMLElement) {
  const canvas = document.createElement("canvas");
  const context = canvas.getContext("webgl2", { antialias: true, alpha: true });
  if (!context) return;
  const renderer = new T.WebGLRenderer({
    canvas,
    context,
    alpha: true,
    antialias: true,
  });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.35));
  const scene = new T.Scene(),
    camera = new T.OrthographicCamera(-5, 5, 5, -5, 0.1, 80);
  camera.position.set(0, 0, 23);
  const axis = new T.Group(),
    dna = new T.Group();
  scene.add(axis);
  axis.add(dna);
  axis.rotation.z = -0.69;
  axis.rotation.x = -0.15;
  const dot = new T.SphereGeometry(1, 14, 10),
    bar = new T.CylinderGeometry(1, 1, 1, 8);
  const paints = [
    0x1952df, 0x009981, 0x91b6ff, 0x8c63ed, 0x48c3ab, 0xc1b2f7,
  ].map(
    (color) =>
      new T.MeshStandardMaterial({ color, roughness: 0.29, metalness: 0.1 }),
  );
  function ball(pos: T.Vector3, r: number, c: number) {
    const m = new T.Mesh(dot, paints[c]);
    m.scale.setScalar(r);
    m.position.copy(pos);
    dna.add(m);
  }
  function rod(a: T.Vector3, b: T.Vector3, r: number, c: number) {
    const m = new T.Mesh(bar, paints[c]);
    m.position.lerpVectors(a, b, 0.5);
    m.scale.set(r, a.distanceTo(b), r);
    m.quaternion.setFromUnitVectors(
      new T.Vector3(0, 1, 0),
      b.clone().sub(a).normalize(),
    );
    dna.add(m);
  }
  const point = (i: number, s: number) => {
    const t = i * 0.59 + s * Math.PI + 0.25;
    return new T.Vector3(1.65 * Math.cos(t), i * 0.49, 1.65 * Math.sin(t));
  };
  for (let i = -12; i <= 12; i++) {
    const a = point(i, 0),
      b = point(i, 1),
      mid = a.clone().lerp(b, 0.5);
    for (const s of [0, 1]) {
      const u = point(i, s),
        color = [2, 3, 4, 5][(i + 12 + s * 2) % 4];
      ball(u, 0.205, s);
      if (i < 12) {
        const h = point(i + 0.5, s);
        rod(u, h, 0.086, s);
        rod(h, point(i + 1, s), 0.086, s);
        ball(h, 0.129, s);
      }
      const end = u.clone().lerp(mid, 0.95);
      rod(u, end, 0.077, color);
      for (const t of [0.34, 0.63, 0.9])
        ball(u.clone().lerp(mid, t), 0.108, color);
    }
  }
  const batches: T.InstancedMesh[] = [];
  for (const geometry of [dot, bar]) {
    const pieces = dna.children.filter(
      (m): m is T.Mesh => m instanceof T.Mesh && m.geometry === geometry,
    );
    const batch = new T.InstancedMesh(
      geometry,
      new T.MeshStandardMaterial({ roughness: 0.29, metalness: 0.1 }),
      pieces.length,
    );
    pieces.forEach((m, i) => {
      m.updateMatrix();
      batch.setMatrixAt(i, m.matrix);
      batch.setColorAt(i, (m.material as T.MeshStandardMaterial).color);
      dna.remove(m);
    });
    dna.add(batch);
    batches.push(batch);
  }
  scene.add(new T.HemisphereLight(0xffffff, 0xc8d7ff, 1.55));
  const sun = new T.DirectionalLight(0xffffff, 2.45);
  sun.position.set(-4, 6, 5);
  scene.add(sun);
  const rim = new T.DirectionalLight(0xd5eaff, 1.9);
  rim.position.set(4, 3, -4);
  scene.add(rim);
  el.append(canvas);
  let frame = 0,
    last = 0,
    drag = 0,
    target = 0,
    active = true;
  const resize = new ResizeObserver(() => {
    const w = el.clientWidth,
      h = el.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h);
    const unit = Math.max(10.8 / h, 11.3 / w);
    camera.top = (h * unit) / 2;
    camera.bottom = -camera.top;
    camera.right = (w * unit) / 2;
    camera.left = -camera.right;
    camera.updateProjectionMatrix();
    renderer.render(scene, camera);
  });
  resize.observe(el);
  const watch = new IntersectionObserver(([v]) => {
    active = v.isIntersecting;
  });
  watch.observe(el);
  canvas.onpointermove = (e) => {
    target = (e.offsetX / canvas.clientWidth - 0.5) * 1.1;
  };
  canvas.onpointerleave = () => {
    target = 0;
  };
  function loop(now: number) {
    frame = requestAnimationFrame(loop);
    if (now - last < 32 || !active || el.dataset.moving !== "true") return;
    dna.rotation.y += Math.min(50, now - last) * 0.00022;
    last = now;
    drag += (target - drag) * 0.07;
    axis.rotation.y = drag;
    renderer.render(scene, camera);
  }
  loop(0);
  return () => {
    cancelAnimationFrame(frame);
    watch.disconnect();
    resize.disconnect();
    dot.dispose();
    bar.dispose();
    paints.forEach((p) => p.dispose());
    batches.forEach((m) => {
      m.dispose();
      (m.material as T.Material).dispose();
    });
    renderer.dispose();
    canvas.remove();
  };
}
