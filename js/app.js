/* ============================================================================
 * app.js —— Web 端无人机器人控制台
 * ----------------------------------------------------------------------------
 * 将 SRUPolicy (端到端策略) 与 Simulator (无图环境) 接成闭环, 并通过 Web UI
 * 提供: 自动导航 / 手动遥控、点击设目标、场景切换、实时遥测 (cmd_vel、
 * 2576 维观察、512 维循环记忆、深度图) 与任务指标。
 * ==========================================================================*/

(function () {
  'use strict';

  // ---- DOM -----------------------------------------------------------------
  var canvas = document.getElementById('world');
  var ctx = canvas.getContext('2d');
  var depthCanvas = document.getElementById('depthView');
  var dctx = depthCanvas.getContext('2d');

  // ---- 状态 ----------------------------------------------------------------
  var sim = new Sim.Simulator({ scenario: 'corridor', numRays: 64 });
  var policy = new SRU.Policy({ policyScale: SRU.CONST.POLICY_SCALE.slice(), controlFrequency: 5.0 });

  var running = false;
  var mode = 'auto';                 // 'auto' | 'manual'
  var speedMultiplier = 1.0;
  var showDepthRays = true;
  var showTrail = true;
  var trail = [];
  var lastTs = 0;
  var policyAccum = 0;
  var lastCmd = [0, 0, 0];
  var lastResult = null;
  var statAccum = 0, statFrames = 0, statFps = 0;
  var manualKeys = {};

  var CONTROL_DT = 1.0 / policy.controlFrequency;   // 0.2s, 与训练一致
  var PHYSICS_DT = 1.0 / 60;                        // 渲染/物理平滑步长
  var physAccum = 0;

  // ---- 场景缩放 ------------------------------------------------------------
  var view = { scale: 1, ox: 0, oy: 0 };
  function resize() {
    var rect = canvas.getBoundingClientRect();
    var dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    var pad = 16;
    var sw = rect.width - pad * 2, sh = rect.height - pad * 2;
    view.scale = Math.min(sw / sim.size[0], sh / sim.size[1]);
    view.ox = pad + (sw - sim.size[0] * view.scale) / 2;
    view.oy = pad + (sh - sim.size[1] * view.scale) / 2;
  }
  function wx(x) { return view.ox + x * view.scale; }
  function wy(y) { return view.oy + y * view.scale; }

  // ---- 渲染 ----------------------------------------------------------------
  function draw() {
    var rect = canvas.getBoundingClientRect();
    var W = rect.width, H = rect.height;
    ctx.clearRect(0, 0, W, H);

    // 场地背景
    ctx.fillStyle = '#0f1623';
    ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = '#111c2e';
    ctx.fillRect(view.ox, view.oy, sim.size[0] * view.scale, sim.size[1] * view.scale);

    // 网格
    ctx.strokeStyle = 'rgba(120,160,220,0.06)';
    ctx.lineWidth = 1;
    for (var gx = 0; gx <= sim.size[0]; gx += 1) {
      ctx.beginPath(); ctx.moveTo(wx(gx), view.oy); ctx.lineTo(wx(gx), view.oy + sim.size[1] * view.scale); ctx.stroke();
    }
    for (var gy = 0; gy <= sim.size[1]; gy += 1) {
      ctx.beginPath(); ctx.moveTo(view.ox, wy(gy)); ctx.lineTo(view.ox + sim.size[0] * view.scale, wy(gy)); ctx.stroke();
    }

    // 轨迹 (无图导航路径)
    if (showTrail && trail.length > 1) {
      ctx.strokeStyle = 'rgba(80,220,180,0.55)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(wx(trail[0].x), wy(trail[0].y));
      for (var t = 1; t < trail.length; t++) ctx.lineTo(wx(trail[t].x), wy(trail[t].y));
      ctx.stroke();
    }

    // 静态障碍
    for (var i = 0; i < sim.obstacles.length; i++) {
      var o = sim.obstacles[i];
      ctx.fillStyle = '#33415c';
      ctx.fillRect(wx(o.x - o.w / 2), wy(o.y - o.d / 2), o.w * view.scale, o.d * view.scale);
      ctx.strokeStyle = '#4a5d80';
      ctx.strokeRect(wx(o.x - o.w / 2), wy(o.y - o.d / 2), o.w * view.scale, o.d * view.scale);
    }
    // 动态障碍
    for (var k = 0; k < sim.dynamic.length; k++) {
      var dyn = sim.dynamic[k];
      ctx.beginPath();
      ctx.arc(wx(dyn.curX), wy(dyn.curY), dyn.r * view.scale, 0, Math.PI * 2);
      ctx.fillStyle = '#c05a4a';
      ctx.fill();
      ctx.strokeStyle = '#e88a7a'; ctx.stroke();
    }

    // 目标
    var gx = wx(sim.goal.x), gy = wy(sim.goal.y);
    var pulse = 6 + 3 * Math.sin(Date.now() / 300);
    ctx.beginPath(); ctx.arc(gx, gy, pulse, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(255,190,60,0.22)'; ctx.fill();
    ctx.beginPath(); ctx.arc(gx, gy, 5, 0, Math.PI * 2);
    ctx.fillStyle = '#ffbe3c'; ctx.fill();
    ctx.fillStyle = '#ffd98a'; ctx.font = '12px sans-serif';
    ctx.fillText('GOAL', gx + 10, gy - 8);

    // 深度射线 (Odin1 感知可视化)
    var r = sim.robot;
    if (showDepthRays) {
      for (var d = 0; d < sim.numRays; d += 2) {
        var theta = r.yaw + (d / sim.numRays) * sim.fov - sim.fov / 2;
        var dist = sim.depth[d];
        var nx = r.x + Math.cos(theta) * dist;
        var ny = r.y + Math.sin(theta) * dist;
        var near = 1 - (dist - SRU.CONST.MIN_DEPTH) / (SRU.CONST.MAX_DEPTH - SRU.CONST.MIN_DEPTH);
        ctx.strokeStyle = 'rgba(' + Math.round(80 + 175 * near) + ',' + Math.round(220 - 160 * near) + ',180,' + (0.15 + 0.35 * near) + ')';
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(wx(r.x), wy(r.y)); ctx.lineTo(wx(nx), wy(ny)); ctx.stroke();
      }
    }

    // 机器人 (带朝向箭头)
    var rx = wx(r.x), ry = wy(r.y), R = Sim.ROBOT_RADIUS * view.scale;
    ctx.save();
    ctx.translate(rx, ry); ctx.rotate(r.yaw);
    ctx.beginPath(); ctx.arc(0, 0, R, 0, Math.PI * 2);
    ctx.fillStyle = mode === 'auto' ? '#3ddc97' : '#5aa9ff';
    ctx.fill();
    ctx.strokeStyle = '#eaf6ff'; ctx.lineWidth = 2; ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(R + 8, 0);
    ctx.strokeStyle = '#eaf6ff'; ctx.lineWidth = 3; ctx.stroke();
    ctx.restore();

    // 状态角标
    ctx.fillStyle = 'rgba(10,16,28,0.7)';
    ctx.fillRect(8, 8, 210, 26);
    ctx.fillStyle = '#7fe9c4'; ctx.font = '12px monospace';
    ctx.fillText('MAPLESS · no SLAM · no occupancy grid', 16, 25);
  }

  function drawDepth() {
    var W = depthCanvas.width, H = depthCanvas.height;
    var n = sim.numRays;
    var img = dctx.createImageData(W, H);
    for (var y = 0; y < H; y++) {
      for (var x = 0; x < W; x++) {
        var idx = Math.floor(x / W * n);
        var d = sim.depth[idx];
        var near = 1 - clamp((d - SRU.CONST.MIN_DEPTH) / (SRU.CONST.MAX_DEPTH - SRU.CONST.MIN_DEPTH), 0, 1);
        var p = (y * W + x) * 4;
        img.data[p] = Math.round(30 + near * 225);
        img.data[p + 1] = Math.round(180 - near * 120);
        img.data[p + 2] = Math.round(210 - near * 150);
        img.data[p + 3] = 255;
      }
    }
    dctx.putImageData(img, 0, 0);
  }
  function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }

  // ---- 遥测面板 ------------------------------------------------------------
  function $(id) { return document.getElementById(id); }
  function setText(id, v) { var e = $(id); if (e) e.textContent = v; }
  function fmt(v, n) { return (v >= 0 ? ' ' : '') + v.toFixed(n); }

  function updateTelemetry() {
    var r = sim.robot;
    setText('tPos', '(' + r.x.toFixed(2) + ', ' + r.y.toFixed(2) + ')');
    setText('tYaw', (r.yaw * 180 / Math.PI).toFixed(1) + '°');
    setText('tVel', fmt(lastCmd[0], 2) + ' / ' + fmt(lastCmd[1], 2) + ' / ' + fmt(lastCmd[2], 2));
    var dist = Math.hypot(sim.goal.x - r.x, sim.goal.y - r.y);
    setText('tDist', dist.toFixed(2) + ' m');
    setText('tTime', sim.time.toFixed(1) + ' s');
    setText('tCollision', String(sim.collisions));
    setText('tPath', sim.pathLength.toFixed(1) + ' m');
    setText('tFps', statFps.toFixed(0));

    if (lastResult) {
      setText('tRaw', fmt(lastResult.rawAction[0], 2) + ' / ' + fmt(lastResult.rawAction[1], 2) + ' / ' + fmt(lastResult.rawAction[2], 2));
      setText('tObs', lastResult.info.obsDim + '  (16 状态 + 2560 深度)');
      setText('tHidden', lastResult.info.hiddenDim + ' × ' + SRU.CONST.NUM_LAYERS + ' 层');
      setText('tFront', (lastResult.info.frontClear * 100).toFixed(0) + '%');
    }

    // 循环记忆热力条 (64 槽)
    var bar = $('memBar');
    if (bar) {
      if (!bar.children.length) {
        for (var i = 0; i < 64; i++) {
          var s = document.createElement('span');
          bar.appendChild(s);
        }
      }
      var trace = policy.debug.memoryTrace;
      for (var j = 0; j < 64; j++) {
        var v = clamp(trace[j] || 0, 0, 1);
        bar.children[j].style.background = 'hsl(' + (190 - v * 160) + ',85%,' + (20 + v * 45) + '%)';
      }
    }

    // 到达状态
    var badge = $('statusBadge');
    if (dist < SRU.CONST.ARRIVE_THRESHOLD) {
      badge.textContent = '✓ 已到达目标';
      badge.className = 'badge success';
    } else if (mode === 'manual') {
      badge.textContent = '● 手动遥控';
      badge.className = 'badge manual';
    } else if (running) {
      badge.textContent = '● 自动导航中';
      badge.className = 'badge running';
    } else {
      badge.textContent = '○ 已暂停';
      badge.className = 'badge';
    }
  }

  // ---- 控制循环 ------------------------------------------------------------
  function manualControl() {
    var speed = 0.9, turn = 1.4;
    var vx = 0, vy = 0, wz = 0;
    if (manualKeys['w'] || manualKeys['arrowup']) vx = speed;
    if (manualKeys['s'] || manualKeys['arrowdown']) vx = -speed;
    if (manualKeys['a']) vy = speed * 0.6;
    if (manualKeys['d']) vy = -speed * 0.6;
    if (manualKeys['arrowleft']) wz = turn;
    if (manualKeys['arrowright']) wz = -turn;
    return [vx, vy, wz];
  }

  function frame(ts) {
    if (!lastTs) lastTs = ts;
    var dt = Math.min((ts - lastTs) / 1000, 0.1);
    lastTs = ts;

    statAccum += dt; statFrames++;
    if (statAccum >= 0.5) { statFps = statFrames / statAccum; statAccum = 0; statFrames = 0; }

    if (running) {
      var scaled = dt * speedMultiplier;
      physAccum += scaled;
      policyAccum += scaled;

      // 物理以 60Hz 平滑推进 (使用最近一次策略输出)
      while (physAccum >= PHYSICS_DT) {
        sim.step(lastCmd, PHYSICS_DT);
        physAccum -= PHYSICS_DT;
      }
      // 策略以 5Hz 运行 (与训练控制频率一致)
      while (policyAccum >= CONTROL_DT) {
        if (mode === 'auto') {
          lastResult = policy.predict(sim.getPolicyState());
          lastCmd = lastResult.cmdVel;
        } else {
          lastCmd = manualControl();
          lastResult = null;
        }
        policyAccum -= CONTROL_DT;
        trail.push({ x: sim.robot.x, y: sim.robot.y });
        if (trail.length > 900) trail.shift();
      }
    }

    draw();
    drawDepth();
    updateTelemetry();
    requestAnimationFrame(frame);
  }

  // ---- 交互绑定 ------------------------------------------------------------
  $('btnRun').addEventListener('click', function () {
    running = !running;
    this.textContent = running ? '⏸ 暂停' : '▶ 开始';
    this.classList.toggle('primary', !running);
    lastTs = 0;
  });
  $('btnReset').addEventListener('click', function () {
    sim.reset(); policy.resetHiddenState(); trail = []; lastCmd = [0, 0, 0]; lastResult = null;
  });
  $('btnResetMemory').addEventListener('click', function () {
    policy.resetHiddenState();
    flash('循环记忆 h/c 已清零');
  });
  $('scenario').addEventListener('change', function (e) {
    sim.loadScenario(e.target.value);
    policy.resetHiddenState(); trail = []; lastCmd = [0, 0, 0]; lastResult = null;
    resize();
    flash('场景: ' + Sim.SCENARIOS[e.target.value].name);
  });
  $('speed').addEventListener('input', function (e) {
    speedMultiplier = parseFloat(e.target.value);
    setText('speedVal', speedMultiplier.toFixed(1) + '×');
  });
  $('chkRays').addEventListener('change', function (e) { showDepthRays = e.target.checked; });
  $('chkTrail').addEventListener('change', function (e) { showTrail = e.target.checked; });

  document.querySelectorAll('[data-mode]').forEach(function (b) {
    b.addEventListener('click', function () {
      mode = b.getAttribute('data-mode');
      document.querySelectorAll('[data-mode]').forEach(function (x) { x.classList.remove('active'); });
      b.classList.add('active');
      policy.resetHiddenState();
      flash(mode === 'auto' ? '端到端自动导航' : '手动遥控 (WASD / 方向键)');
    });
  });

  // 点击场地设置目标
  canvas.addEventListener('click', function (e) {
    var rect = canvas.getBoundingClientRect();
    var px = e.clientX - rect.left, py = e.clientY - rect.top;
    var gx = (px - view.ox) / view.scale;
    var gy = (py - view.oy) / view.scale;
    if (gx >= 0 && gx <= sim.size[0] && gy >= 0 && gy <= sim.size[1]) {
      sim.goal = { x: gx, y: gy };
      trail = [];
      flash('目标已设置 → (' + gx.toFixed(1) + ', ' + gy.toFixed(1) + ')');
    }
  });

  // 键盘遥控
  window.addEventListener('keydown', function (e) {
    if (['w','a','s','d','arrowup','arrowdown','arrowleft','arrowright',' '].indexOf(e.key.toLowerCase()) >= 0) e.preventDefault();
    manualKeys[e.key.toLowerCase()] = true;
    if (e.key === ' ') { $('btnRun').click(); }
    if (e.key.toLowerCase() === 'r') $('btnReset').click();
  });
  window.addEventListener('keyup', function (e) { manualKeys[e.key.toLowerCase()] = false; });
  window.addEventListener('resize', resize);

  var toastTimer = null;
  function flash(msg) {
    var el = $('toast');
    el.textContent = msg; el.style.opacity = 1;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { el.style.opacity = 0; }, 1800);
  }

  // ---- 启动 ----------------------------------------------------------------
  resize();
  requestAnimationFrame(frame);
  flash('点击「开始」运行端到端无图导航 · 点击场景任意处设置目标');
})();