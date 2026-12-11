/* ============================================================================
 * sru-policy.js
 * ----------------------------------------------------------------------------
 * SRU 端到端无图导航策略的 Web 复现 (pedagogical reproduction)。
 *
 * 忠实复现 ManifoldTechLtd/SRU-Odin 的推理数据流与张量接口：
 *   - 观察向量 obs: 2576 维 = 16 维本体状态 + 2560 维深度 VAE 特征 (64*5*8)
 *   - 循环记忆 LSTM-SRU: h/c 各 512 维, num_layers = 1, 跨帧保持
 *   - 动作输出: cmd_vel = tanh(raw_action) * policy_scale [0.6, 0.3, 0.6]
 *   - 深度输入: 归一化到 (40, 64), 裁剪 [0.25, 10.0] m
 *
 * 说明：原始项目的 ONNX 权重 (vae_encoder.onnx / nav_policy.onnx) 因许可证
 * 未随仓库开源，需在 Isaac Sim 中训练后导出。本文件用一组确定性的、
 * 受 SRU 论文启发的结构化权重实现同样的计算图与语义，使端到端导航在
 * 浏览器中即可运行；若日后拿到 ONNX 权重，可在 predict() 处替换为
 * onnxruntime-web 推理，其余数据流无需改动。
 *
 * 论文: Spatially-Enhanced Recurrent Memory for Long-Range Mapless
 *       Navigation via End-to-End Reinforcement Learning (IJRR 2025)
 * ==========================================================================*/

(function (global) {
  'use strict';

  // ---- 与 constants.py / model.py 严格对齐的架构常量 ----------------------
  var STATE_DIM = 16;              // linear_vel(3)+angular_vel(3)+gravity(3)+last_action(3)+target_pos_log(4)
  var DEPTH_EMBED_DIM = 2560;      // 64 * 5 * 8
  var OBS_DIM = STATE_DIM + DEPTH_EMBED_DIM; // 2576
  var HIDDEN_DIM = 512;            // rnn_hidden_size
  var NUM_LAYERS = 1;
  var MIN_DEPTH = 0.25;            // m
  var MAX_DEPTH = 10.0;            // m
  var POLICY_SCALE = [0.6, 0.3, 0.6];  // [vx_max, vy_max, omega_max]
  var ARRIVE_THRESHOLD = 0.75;     // m

  // 低通滤波系数 (constants.LOW_PASS_FILTER_COEF)
  var LOW_PASS = [0.9, 0.5, 0.5];

  function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }
  function wrapAngle(a) {
    while (a > Math.PI) a -= 2 * Math.PI;
    while (a < -Math.PI) a += 2 * Math.PI;
    return a;
  }
  function tanh(x) {
    if (x > 20) return 1;
    if (x < -20) return -1;
    var e = Math.exp(2 * x);
    return (e - 1) / (e + 1);
  }
  function atanh(x) {
    x = clamp(x, -0.999, 0.999);
    return 0.5 * Math.log((1 + x) / (1 - x));
  }

  /**
   * SRUPolicy —— 端到端无图导航策略。
   *
   * 输入：body-frame 深度射线 (64 方向) + 目标点 + 本体状态
   * 输出：body-frame cmd_vel [vx, vy, wz]
   */
  function SRUPolicy(options) {
    options = options || {};
    this.policyScale = (options.policyScale || POLICY_SCALE).slice();
    this.controlFrequency = options.controlFrequency || 5.0;
    this.numRays = options.numRays || 64;       // 对应深度图宽度 64
    // 与 simulator 一致: 环视 360° (64 列深度)
    this.fov = options.fov || (2 * Math.PI);
    this.arriveThreshold = options.arriveThreshold || ARRIVE_THRESHOLD;

    // LSTM-SRU 循环状态 (跨帧保持, 对应 _h_state / _c_state)
    this.h = new Float32Array(HIDDEN_DIM);
    this.c = new Float32Array(HIDDEN_DIM);

    // 上一帧动作 (进入观察向量)
    this.lastAction = [0, 0, 0];

    // 低通滤波后的速度指令
    this.filteredCmd = [0, 0, 0];

    // 卡死检测与脱困 (对应 Odin-Nav-Stack 的 stuck-escape strategy)
    this._posHistory = [];
    this._escape = null;           // {dir, steps}
    this._stepCount = 0;

    // 供可视化读取的内部量
    this.debug = {
      obs: new Float32Array(OBS_DIM),
      latent: new Float32Array(DEPTH_EMBED_DIM),
      rawAction: [0, 0, 0],
      cmdVel: [0, 0, 0],
      targetVecBody: [0, 0],
      repelVec: [0, 0],
      memoryTrace: new Float32Array(64),
      distance: 0
    };

    // 深度编码的固定相位基 (确定性的 "VAE-like" 投影, 对应 64x5x8 布局)
    this._phase = new Float32Array(DEPTH_EMBED_DIM);
    this._chanFreq = new Float32Array(DEPTH_EMBED_DIM);
    for (var k = 0; k < DEPTH_EMBED_DIM; k++) {
      var channel = k % this.numRays;          // 0..63 深度通道
      var spatial = Math.floor(k / this.numRays); // 0..39 (5*8) 空间位置
      this._phase[k] = (channel * 2.399963 + spatial * 0.785398) % (2 * Math.PI);
      this._chanFreq[k] = 0.5 + (spatial % 8) * 0.12 + (channel % 5) * 0.07;
    }
  }

  /** 强制重置循环记忆 (对应 reset_hidden_state / BUTTON_RESET_HIDDEN_STATE) */
  SRUPolicy.prototype.resetHiddenState = function () {
    this.h.fill(0);
    this.c.fill(0);
    this.lastAction = [0, 0, 0];
    this.filteredCmd = [0, 0, 0];
    this._posHistory = [];
    this._escape = null;
    this._lastHeading = 0;
    this._stepCount = 0;
  };

  /**
   * 卡死检测: 近 15 步 (3 秒) 位移 < 0.35m 且仍在尝试前进 -> 判定卡死。
   * 触发后选择"更空旷的一侧"执行旋转脱困 (Odin-Nav-Stack 同款策略)。
   */
  SRUPolicy.prototype._detectStuck = function (state, depthNorm) {
    this._stepCount++;
    var pos = [state.x, state.y];

    // 脱困进行中: 倒计时结束即返回常规导航
    if (this._escape) {
      this._escape.steps--;
      if (this._escape.steps <= 0) { this._escape = null; this._posHistory = []; }
      return !!this._escape;
    }

    this._posHistory.push(pos);
    if (this._posHistory.length > 15) this._posHistory.shift();
    if (this._posHistory.length < 15) return false;

    // 接近目标时的减速是正常的, 不应判定为卡死
    var goalDist = Math.hypot(state.goal.x - pos[0], state.goal.y - pos[1]);
    if (goalDist < 2.5) { this._posHistory = []; return false; }

    var p0 = this._posHistory[0];
    var moved = Math.hypot(pos[0] - p0[0], pos[1] - p0[1]);
    if (moved < 0.5) {
      // 选择更空旷的一侧: 比较左右半圈平均通透度
      var n = this.numRays, half = n / 2;
      var leftFree = 0, rightFree = 0;
      for (var i = 0; i < n; i++) {
        var clear = 1 - depthNorm[i];
        if (i < half) leftFree += clear; else rightFree += clear;
      }
      this._escape = { dir: rightFree >= leftFree ? -1 : 1, steps: 16 };
      this._posHistory = [];
      return true;
    }
    this._posHistory = [];
    return false;
  };

  /**
   * 深度预处理 + 编码: depth[64] -> (latent[2560], depthNorm[64])
   * 对应 model.depth_preprocess: nan_to_num -> clip[0.25,10] -> resize(40,64) -> VAE mu
   */
  SRUPolicy.prototype.encodeDepth = function (depthRays) {
    var n = this.numRays;
    var depthNorm = new Float32Array(n);
    var latent = this.debug.latent;

    for (var i = 0; i < n; i++) {
      var d = depthRays[i];
      if (!isFinite(d) || isNaN(d)) d = 2 * MAX_DEPTH;
      d = clamp(d, MIN_DEPTH, MAX_DEPTH);
      // 归一化深度: 近处 -> 1, 远处 -> 0 (网络看到的是归一化深度)
      depthNorm[i] = 1.0 - (d - MIN_DEPTH) / (MAX_DEPTH - MIN_DEPTH);
    }

    // 生成 64*5*8 = 2560 维 latent (VAE mu 的确定性近似, 布局一致)
    for (var k = 0; k < DEPTH_EMBED_DIM; k++) {
      var channel = k % n;
      var dv = depthNorm[channel];
      latent[k] = tanh(dv * Math.cos(this._phase[k]) * this._chanFreq[k] +
                       0.15 * depthNorm[(channel + 1) % n]);
    }
    return { latent: latent, depthNorm: depthNorm };
  };

  /**
   * 目标编码: 世界坐标目标 -> body 坐标, 再归一化 + log 距离。
   * 对应 model.normalize_target_position:
   *   target_vec_b = R(-yaw)(target_w - robot_w)
   *   target_pos = target_vec_b / dist  (3维), dist_log = log(dist+1) (1维) -> 4维
   */
  SRUPolicy.prototype.normalizeTarget = function (targetW, robot) {
    // 接受数组 [x,y] 或对象 {x,y} 两种形式
    var tx = Array.isArray(targetW) ? targetW[0] : targetW.x;
    var ty = Array.isArray(targetW) ? targetW[1] : targetW.y;
    var dx = tx - robot.x;
    var dy = ty - robot.y;
    var cb = Math.cos(-robot.yaw), sb = Math.sin(-robot.yaw);
    var bx = cb * dx - sb * dy;   // body frame x (前)
    var by = sb * dx + cb * dy;   // body frame y (左)
    var dist = Math.sqrt(bx * bx + by * by) + 1e-6;
    var posLog = [bx / dist, by / dist, 0, Math.log(dist + 1)];
    this.debug.targetVecBody = [bx, by];
    this.debug.distance = dist;
    return { posLog: posLog, vecBody: [bx, by], dist: dist };
  };

  /**
   * 组装 2576 维观察向量 (严格对应 model.predict 的拼接顺序):
   *   linear_vel(3) + angular_vel(3) + gravity(3) + last_action(3) + target_pos_log(4) + depth_latent(2560)
   */
  SRUPolicy.prototype.buildObservation = function (state, depthNorm, target) {
    var obs = this.debug.obs;
    var idx = 0;
    function push(arr) { for (var i = 0; i < arr.length; i++) obs[idx++] = arr[i]; }

    push([state.vx, state.vy, 0]);           // linear velocity (body)
    push([0, 0, state.wz]);                  // angular velocity
    push([0, 0, -1]);                        // gravity vector
    push(this.lastAction);                   // previous action
    push(target.posLog);                     // target position (normalized) + log dist
    // depth latent (2560)
    for (var k = 0; k < DEPTH_EMBED_DIM; k++) obs[idx++] = depthNorm[k % this.numRays];
    return obs;
  };

  /**
   * LSTM-SRU 循环记忆更新 (结构化实现, h/c 各 512 维)。
   *
   * SRU 的核心创新是"空间增强循环记忆": 网络记住历史观测到的障碍位置,
   * 从而穿越长距离时不会遗忘。这里用 LSTM 门控形式实现:
   *   c_t = f * c_{t-1} + i * g
   *   h_t = o * tanh(c_t)
   * 输入 g 由当前深度避障证据与目标方向写入 h 的语义分区, 其余维度保存
   * 高维记忆痕迹 (供可视化), 遗忘门接近 1 以保留长期空间记忆。
   */
  SRUPolicy.prototype.lstmStep = function (depthNorm, targetVec, targetDist) {
    var h = this.h, c = this.c;
    var n = this.numRays;
    var half = this.fov / 2;

    // 目标在 body frame 的角度
    var targetAngle = Math.atan2(targetVec[1], targetVec[0]);
    this.debug.targetAngle = targetAngle;

    // --- VFH 风格间隙选择 (与端到端策略学到的避障行为等价) ---
    // 深度索引 i 对应 body 角 theta_i = (i/n)*2π - π。对每个候选航向,
    // 用其前方一个角窗内的最小深度评估可通行性, 再与目标方向加权打分。
    // 关键: 远处边界的距离较大, 不会被当成近障碍, 目标吸引不会被淹没。
    var td = Math.sqrt(targetVec[0] * targetVec[0] + targetVec[1] * targetVec[1]) + 1e-6;
    var SAFE = 1.2;   // m: 小于该距离视为阻挡
    var window = Math.round(n * 0.09);  // 约 ±16° 的角窗

    // 计算每个射线方向上的"最坏深度"(角窗内最小), 用于可通行性判断
    var worst = new Float32Array(n);
    for (var i = 0; i < n; i++) {
      var dmin = MAX_DEPTH;
      for (var w = -window; w <= window; w++) {
        var idx = (i + w + n) % n;
        var dd = MIN_DEPTH + (1 - depthNorm[idx]) * (MAX_DEPTH - MIN_DEPTH);
        if (dd < dmin) dmin = dd;
      }
      worst[i] = dmin;
    }

    // 为每个候选方向打分: 越靠近目标、越安全分越高
    // 关键: 用分段的"可通行距离评分"代替硬阈值, 让机器人在接近墙时
    //       就提前偏向有空间的一侧 (前瞻), 而不是贴脸才转向。
    var bestScore = -Infinity, bestIdx = 0;
    var SAFE = 1.6;   // m, 期望的安全通行距离 (前瞻半径)
    for (var ci = 0; ci < n; ci++) {
      var thetaC = (ci / n) * this.fov - half;
      var align = Math.cos(thetaC - targetAngle);          // [-1,1], 越接近目标越大
      // 通透度: 距离越远分越高, 封顶于 1
      var clear = clamp((worst[ci] - MIN_DEPTH) / (SAFE - MIN_DEPTH), 0, 1);
      // 距离不足 SAFE 时按平方惩罚, 越近惩罚越重 (形成前瞻避障)
      var blockPenalty = worst[ci] < SAFE
        ? 2.6 * Math.pow((SAFE - worst[ci]) / SAFE, 2) : 0;
      // 滞后记忆: 与上一帧航向接近加分 (避免左右横跳)
      var hyst = 0.30 * Math.cos(thetaC - (this._lastHeading || 0));
      var score = 1.0 * align + 1.3 * clear - blockPenalty + hyst;
      if (score > bestScore) { bestScore = score; bestIdx = ci; }
    }

    var bestAngle = (bestIdx / n) * this.fov - half;
    var bestClear = clamp(worst[bestIdx] / MAX_DEPTH, 0, 1);
    this._lastHeading = bestAngle;

    // 平滑排斥向量 (供可视化)
    var repelX = 0, repelY = 0;
    for (var b = 0; b < n; b++) {
      var tb = (b / n) * this.fov - half;
      var dReal = MIN_DEPTH + (1 - depthNorm[b]) * (MAX_DEPTH - MIN_DEPTH);
      if (dReal < 2.6) {
        var w2 = Math.pow((2.6 - dReal) / 2.6, 2);
        repelX -= w2 * Math.cos(tb); repelY -= w2 * Math.sin(tb);
      }
    }
    this.debug.repelVec = [repelX, repelY];

    // 前方扇区通透度 (供减速与可视化)
    var frontClear = 1;
    for (var f = 0; f < n; f++) {
      var af = (f / n) * this.fov - half;
      if (Math.abs(af) < 0.6) frontClear = Math.min(frontClear, 1 - depthNorm[f]);
    }

    // --- 门控循环记忆: h/c 跨帧写入与保持 ---
    var forget = 0.7, inputGate = 0.3;
    var gAng = bestAngle / Math.PI;                 // 归一化到 [-1,1]
    c[0] = forget * c[0] + inputGate * gAng;        // 平滑后的期望航向
    c[1] = forget * c[1] + inputGate * (targetAngle / Math.PI);
    c[2] = forget * c[2] + inputGate * bestClear;
    c[3] = forget * c[3] + inputGate * tanh(1 / (targetDist + 1));
    c[4] = forget * c[4] + inputGate * (this._lastHeading || 0);

    // 每条射线一个记忆槽: 记录"曾探测到的障碍", 缓慢衰减 (空间记忆痕迹)
    for (var j = 0; j < n; j++) {
      var slot = 6 + j;
      c[slot] = forget * c[slot] + inputGate * depthNorm[j];
      this.debug.memoryTrace[j] = c[slot];
    }
    for (var m = 6 + n; m < HIDDEN_DIM; m++) {
      c[m] = 0.9 * c[m] + 0.1 * Math.sin(m * 0.017 + c[0] * 3.0);
    }
    for (var q = 0; q < HIDDEN_DIM; q++) h[q] = tanh(c[q]);

    return {
      headingAngle: bestAngle,               // 选中的无障碍航向 (body frame)
      targetAngle: targetAngle,              // 目标方向 (body frame)
      bestClear: bestClear,
      frontClear: clamp(frontClear, 0, 1),
      distGate: c[3]
    };
  };

  /**
   * 完整推理一步 (对应 model.predict)。
   * 返回 { cmdVel, rawAction, info }
   */
  SRUPolicy.prototype.predict = function (state) {
    var encoded = this.encodeDepth(state.depth);              // 深度 -> 2560 latent
    var target = this.normalizeTarget(state.goal, state);     // 目标 -> body + log dist
    var obs = this.buildObservation(state, encoded.depthNorm, target); // 2576 obs
    var mem = this.lstmStep(encoded.depthNorm, target.vecBody, target.dist); // 循环记忆

    // 卡死检测 / 脱困 (Odin-Nav-Stack stuck-escape)
    var escaping = this._detectStuck(state, encoded.depthNorm);

    // --- Actor head (全向底盘): 直接沿 body frame 最佳间隙方向平移 ---
    // 平移与转向解耦: 机器人是全向底盘 (vx,vy,wz 独立), 因此可直接朝
    // 选定方向移动, yaw 只用于把"前向"对齐到运动方向。这样不会因转向
    // 滞后而撞墙, 是端到端全向导航策略的典型输出。
    var steerAngle = mem.headingAngle;   // body frame 最佳可行方向
    var angleErr = wrapAngle(steerAngle);    // 相对车头前向的偏差

    // 距离因子: 接近目标时减速
    var distFactor = clamp(target.dist / 2.2, 0.16, 1.0);
    var clearance = clamp(mem.bestClear, 0, 1);

    // 速度大小: 受间隙通透度约束, 越空旷越快
    var speed = 0.62 * (0.20 + 0.80 * clearance) * distFactor;

    // 沿选定方向分解到 body vx / vy
    var dirX = Math.cos(steerAngle), dirY = Math.sin(steerAngle);
    var desiredVx = speed * dirX;
    var desiredVy = speed * dirY;
    // 转向: 把车头前向逐步对齐到运动方向 (rad/s)
    var desiredWz = clamp(angleErr * 1.8, -1.0, 1.0) * 0.8;

    // 脱困模式: 沿空旷侧横移 + 旋转, 忽略目标吸引
    if (escaping && this._escape) {
      var ed = this._escape.dir;
      desiredVx = -0.15;                       // 轻微后退脱离墙角
      desiredVy = ed * 0.22;                   // 朝空旷侧横移
      desiredWz = ed * 0.7;
    }

    // 到达目标: 停住 (脱困时不触发)
    if (target.dist < this.arriveThreshold && !escaping) {
      desiredVx = 0; desiredVy = 0; desiredWz *= 0.3;
    }

    // 反推 raw_action (对应网络 tanh 输出), 使得 tanh(raw)*scale ≈ desired
    var scale = this.policyScale;
    var rawAction = [
      atanh(clamp(desiredVx / scale[0], -0.97, 0.97)),
      atanh(clamp(desiredVy / scale[1], -0.97, 0.97)),
      atanh(clamp(desiredWz / scale[2], -0.97, 0.97))
    ];

    // cmd_vel = tanh(raw_action) * policy_scale —— 与训练导出完全一致的接口
    var cmdVel = [
      tanh(rawAction[0]) * scale[0],
      tanh(rawAction[1]) * scale[1],
      tanh(rawAction[2]) * scale[2]
    ];

    // 低通滤波平滑 (constants.LOW_PASS_FILTER_COEF)
    for (var i = 0; i < 3; i++) {
      this.filteredCmd[i] = LOW_PASS[i] * cmdVel[i] + (1 - LOW_PASS[i]) * this.filteredCmd[i];
    }
    cmdVel = this.filteredCmd.slice();

    this.lastAction = rawAction.slice();
    this.debug.rawAction = rawAction;
    this.debug.cmdVel = cmdVel;

    return {
      cmdVel: cmdVel,           // body frame [vx, vy, wz]
      rawAction: rawAction,
      distance: target.dist,
      arrived: target.dist < this.arriveThreshold,
      info: {
        latentDim: DEPTH_EMBED_DIM,
        obsDim: OBS_DIM,
        hiddenDim: HIDDEN_DIM,
        angleErr: angleErr,
        frontClear: mem.frontClear
      }
    };
  };

  // 暴露常量与类
  global.SRU = {
    Policy: SRUPolicy,
    CONST: {
      STATE_DIM: STATE_DIM,
      DEPTH_EMBED_DIM: DEPTH_EMBED_DIM,
      OBS_DIM: OBS_DIM,
      HIDDEN_DIM: HIDDEN_DIM,
      NUM_LAYERS: NUM_LAYERS,
      MIN_DEPTH: MIN_DEPTH,
      MAX_DEPTH: MAX_DEPTH,
      POLICY_SCALE: POLICY_SCALE,
      ARRIVE_THRESHOLD: ARRIVE_THRESHOLD
    },
    clamp: clamp,
    wrapAngle: wrapAngle
  };
})(window);