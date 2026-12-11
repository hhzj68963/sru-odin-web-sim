/* ============================================================================
 * simulator.js
 * ----------------------------------------------------------------------------
 * 2D 无图导航模拟环境。模拟 Odin1 深度传感 + 机器人本体运动学, 为 SRUPolicy
 * 提供与真实部署同构的输入/输出:
 *   - 传感器: 64 条深度射线 (对应 Odin1 depth 的 64 列), 距离裁剪 [0.25, 10]m
 *   - 本体: 全向底盘 [vx, vy, wz], 世界坐标积分, 圆形碰撞体
 *   - 环境: 多个可切换场景 (走廊/障碍场/仓储), 含静态障碍与动态障碍
 *   - 无地图: 策略只拿到深度射线与目标点, 拿不到障碍物真值 —— 复现 mapless
 * ==========================================================================*/

(function (global) {
  'use strict';

  var MIN_DEPTH = 0.25, MAX_DEPTH = 10.0;
  var ROBOT_RADIUS = 0.22;   // m, 近似 Go2 机身半径

  function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }

  // ---- 场景定义 (单位: 米) --------------------------------------------------
  var SCENARIOS = {
    corridor: {
      name: '障碍走廊',
      size: [22, 14],
      start: { x: 2.0, y: 7.0, yaw: 0 },
      goal: { x: 20.0, y: 7.0 },
      obstacles: [
        // 交错障碍柱: 留出宽敞的蛇形通道 (宽 ~4m), 适合反应式无图导航
        { x: 6.5, y: 3.3, w: 1.2, d: 4.0 },
        { x: 6.5, y: 11.8, w: 1.2, d: 3.0 },
        { x: 11.5, y: 9.5, w: 1.3, d: 4.6 },
        { x: 16.5, y: 3.2, w: 1.2, d: 4.2 },
        { x: 16.5, y: 11.2, w: 1.2, d: 3.4 }
      ],
      dynamic: [
        { x: 9, y: 6.5, r: 0.5, ax: 0, ay: 1.8, phase: 0, speed: 0.8 },
        { x: 14, y: 7.0, r: 0.45, ax: 0, ay: 1.5, phase: 1.5, speed: 1.1 }
      ]
    },
    clutter: {
      name: '杂乱障碍场',
      size: [20, 16],
      start: { x: 2.0, y: 8.0, yaw: 0 },
      goal: { x: 18.0, y: 8.0 },
      obstacles: [
        { x: 5.5, y: 4.0, w: 1.0, d: 1.0 },
        { x: 6.5, y: 11.0, w: 1.4, d: 1.4 },
        { x: 9.0, y: 6.0, w: 1.2, d: 2.6 },
        { x: 9.0, y: 12.0, w: 1.0, d: 1.0 },
        { x: 11.5, y: 3.0, w: 1.6, d: 1.2 },
        { x: 13.0, y: 9.5, w: 1.2, d: 2.2 },
        { x: 15.5, y: 5.5, w: 1.0, d: 1.0 },
        { x: 16.0, y: 12.0, w: 1.4, d: 1.4 }
      ],
      dynamic: [
        { x: 8, y: 9, r: 0.5, ax: 1.8, ay: 0, phase: 0, speed: 0.9 },
        { x: 14, y: 7, r: 0.5, ax: 0, ay: 2.2, phase: 0.8, speed: 1.0 }
      ]
    },
    warehouse: {
      name: '仓储货架',
      size: [24, 15],
      start: { x: 2.0, y: 7.5, yaw: 0 },
      goal: { x: 22.0, y: 7.5 },
      obstacles: [
        // 货架交错排列, 上下均留出 ~3m 宽的通道
        { x: 6.5,  y: 4.0, w: 1.0, d: 5.0 },   // y[1.5,6.5]
        { x: 6.5,  y: 11.0, w: 1.0, d: 5.0 },  // y[8.5,13.5]
        { x: 12.0, y: 4.0, w: 1.0, d: 5.0 },
        { x: 12.0, y: 11.0, w: 1.0, d: 5.0 },
        { x: 17.5, y: 4.0, w: 1.0, d: 5.0 },
        { x: 17.5, y: 11.0, w: 1.0, d: 5.0 }
      ],
      dynamic: [
        { x: 9.5, y: 7.5, r: 0.45, ax: 0, ay: 1.6, phase: 0, speed: 0.7 },
        { x: 15, y: 7.5, r: 0.45, ax: 0, ay: 1.6, phase: 1.2, speed: 0.9 }
      ]
    }
  };

  // ---- Simulator -----------------------------------------------------------
  function Simulator(options) {
    options = options || {};
    this.numRays = options.numRays || 64;
    // 环视深度感知 (64 条射线覆盖 360°), 对应深度图 64 列
    this.fov = options.fov || (2 * Math.PI);
    this.maxRange = options.maxRange || MAX_DEPTH;
    this.time = 0;
    this.collisions = 0;
    this.pathLength = 0;
    this.loadScenario(options.scenario || 'corridor');
  }

  Simulator.prototype.loadScenario = function (key) {
    var s = SCENARIOS[key] || SCENARIOS.corridor;
    this.scenarioKey = key;
    this.scenario = s;
    this.size = s.size.slice();
    this.obstacles = s.obstacles.map(function (o) { return Object.assign({}, o); });
    this.dynamic = (s.dynamic || []).map(function (o) { return Object.assign({}, o); });
    this.goal = { x: s.goal.x, y: s.goal.y };
    this.reset();
  };

  Simulator.SCENARIOS = SCENARIOS;

  Simulator.prototype.reset = function (customStart, customGoal) {
    var s = this.scenario;
    var st = customStart || s.start;
    this.robot = {
      x: st.x, y: st.y, yaw: st.yaw != null ? st.yaw : 0,
      vx: 0, vy: 0, wz: 0
    };
    if (customGoal) this.goal = { x: customGoal.x, y: customGoal.y };
    else this.goal = { x: s.goal.x, y: s.goal.y };
    this.time = 0;
    this.collisions = 0;
    this.pathLength = 0;
    this.depth = new Float32Array(this.numRays);
    this.updateDynamic(0);
    this.castDepth();
    return this;
  };

  /** 更新动态障碍物位置 (正弦往返运动) */
  Simulator.prototype.updateDynamic = function (t) {
    for (var i = 0; i < this.dynamic.length; i++) {
      var o = this.dynamic[i];
      o.x = o._baseX != null ? o._baseX : (o._baseX = o.x);
      o.y = o._baseY != null ? o._baseY : (o._baseY = o.y);
      var s = Math.sin(t * o.speed + o.phase);
      o.curX = o.x + o.ax * s;
      o.curY = o.y + o.ay * s;
    }
  };

  /** 射线与轴对齐矩形求交, 返回距离 (无交点返回 Infinity) */
  function rayRect(ox, oy, dx, dy, rect) {
    var minX = rect.x - rect.w / 2, maxX = rect.x + rect.w / 2;
    var minY = rect.y - rect.d / 2, maxY = rect.y + rect.d / 2;
    var tmin = -Infinity, tmax = Infinity;
    if (Math.abs(dx) < 1e-9) {
      if (ox < minX || ox > maxX) return Infinity;
    } else {
      var t1 = (minX - ox) / dx, t2 = (maxX - ox) / dx;
      tmin = Math.max(tmin, Math.min(t1, t2));
      tmax = Math.min(tmax, Math.max(t1, t2));
    }
    if (Math.abs(dy) < 1e-9) {
      if (oy < minY || oy > maxY) return Infinity;
    } else {
      var t3 = (minY - oy) / dy, t4 = (maxY - oy) / dy;
      tmin = Math.max(tmin, Math.min(t3, t4));
      tmax = Math.min(tmax, Math.max(t3, t4));
    }
    if (tmax < 0) return Infinity;
    var t = tmin >= 0 ? tmin : tmax;
    return t >= 0 ? t : Infinity;
  }

  /** 射线与圆求交 */
  function rayCircle(ox, oy, dx, dy, cx, cy, r) {
    var fx = ox - cx, fy = oy - cy;
    var b = fx * dx + fy * dy;
    var c = fx * fx + fy * fy - r * r;
    var disc = b * b - c;
    if (disc < 0) return Infinity;
    var sq = Math.sqrt(disc);
    var t = -b - sq;
    if (t < 0) t = -b + sq;
    return t >= 0 ? t : Infinity;
  }

  /** Odin1 风格深度感知: 沿 64 方向投射射线, 命中最近障碍距离 */
  Simulator.prototype.castDepth = function () {
    var r = this.robot, n = this.numRays;
    var depth = this.depth;
    for (var i = 0; i < n; i++) {
      var theta = r.yaw + (i / n) * this.fov - this.fov / 2;
      var dx = Math.cos(theta), dy = Math.sin(theta);
      var best = this.maxRange;
      // 静态障碍
      for (var j = 0; j < this.obstacles.length; j++) {
        var d = rayRect(r.x, r.y, dx, dy, this.obstacles[j]);
        if (d < best) best = d;
      }
      // 动态障碍
      for (var k = 0; k < this.dynamic.length; k++) {
        var o = this.dynamic[k];
        var d2 = rayCircle(r.x, r.y, dx, dy, o.curX, o.curY, o.r);
        if (d2 < best) best = d2;
      }
      // 边界墙
      var bx = this.size[0], by = this.size[1];
      if (dx > 1e-6) best = Math.min(best, (bx - r.x) / dx);
      else if (dx < -1e-6) best = Math.min(best, (0 - r.x) / dx);
      if (dy > 1e-6) best = Math.min(best, (by - r.y) / dy);
      else if (dy < -1e-6) best = Math.min(best, (0 - r.y) / dy);
      depth[i] = clamp(best, MIN_DEPTH, this.maxRange);
    }
    return depth;
  };

  /** 判断机器人当前是否与障碍重叠 */
  Simulator.prototype._inCollision = function () {
    var r = this.robot, R = ROBOT_RADIUS;
    for (var j = 0; j < this.obstacles.length; j++) {
      var o = this.obstacles[j];
      var nx = clamp(r.x, o.x - o.w / 2, o.x + o.w / 2);
      var ny = clamp(r.y, o.y - o.d / 2, o.y + o.d / 2);
      var ddx = r.x - nx, ddy = r.y - ny;
      if (ddx * ddx + ddy * ddy < R * R) return true;
    }
    for (var k = 0; k < this.dynamic.length; k++) {
      var o2 = this.dynamic[k];
      var ddx2 = r.x - o2.curX, ddy2 = r.y - o2.curY;
      var rr = R + o2.r;
      if (ddx2 * ddx2 + ddy2 * ddy2 < rr * rr) return true;
    }
    return false;
  };

  /** 推进一个仿真步: cmd_vel(body) -> 世界运动学 -> 碰撞 -> 重算深度 */
  Simulator.prototype.step = function (cmdVel, dt) {
    var r = this.robot;
    this.time += dt;
    this.updateDynamic(this.time);

    var vx = cmdVel[0], vy = cmdVel[1], wz = cmdVel[2];
    // body -> world 速度变换
    var cb = Math.cos(r.yaw), sb = Math.sin(r.yaw);
    var wx = cb * vx - sb * vy;
    var wy = sb * vx + cb * vy;

    var nx = r.x + wx * dt;
    var ny = r.y + wy * dt;
    var nyaw = r.yaw + wz * dt;

    // 边界约束
    nx = clamp(nx, ROBOT_RADIUS, this.size[0] - ROBOT_RADIUS);
    ny = clamp(ny, ROBOT_RADIUS, this.size[1] - ROBOT_RADIUS);

    var oldX = r.x, oldY = r.y;
    r.x = nx; r.y = ny; r.yaw = nyaw;
    r.vx = vx; r.vy = vy; r.wz = wz;

    // 碰撞检测: 若重叠则回退并计数
    if (this._inCollision()) {
      r.x = oldX; r.y = oldY;
      this.collisions++;
      // 碰撞时给一个沿墙滑动的轻微扰动, 帮助脱困
      r.yaw += 0.12 * Math.sign(wz || 1);
    }

    this.pathLength += Math.hypot(r.x - oldX, r.y - oldY);
    this.castDepth();
    return r;
  };

  /** 组装给策略的状态 (严格对应部署节点喂给 model.predict 的量) */
  Simulator.prototype.getPolicyState = function () {
    var r = this.robot;
    return {
      x: r.x, y: r.y, yaw: r.yaw,
      vx: r.vx, vy: r.vy, wz: r.wz,
      depth: this.depth,
      goal: { x: this.goal.x, y: this.goal.y }
    };
  };

  global.Sim = {
    Simulator: Simulator,
    SCENARIOS: SCENARIOS,
    ROBOT_RADIUS: ROBOT_RADIUS
  };
})(window);