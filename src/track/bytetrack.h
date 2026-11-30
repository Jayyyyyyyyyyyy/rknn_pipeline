#pragma once
// ByteTrack 轻量 C++ 移植(header-only,无图像/Eigen 依赖):
// 8 维 Kalman(cx,cy,area,ratio + 速度) + IoU 关联(KM 匈牙利) + 两轮匹配 + 类别门控。
// 移植自 FoundationVision/ByteTrack(byte_tracker.py / kalman_filter.py / matching.py),
// 关键改动:
//   1. predict 用实际帧差 dt(跳帧/gap 时速度预测不偏;连续帧 dt=1 与官方一致)
//   2. lost 生命周期用源帧差(max_time_lost = fps * max_lost_s),gap 不误杀
//   3. 类别门控:不同 cls 代价置 1.0(高于一切 match_thresh),跨类绝不互配
// 输入:每帧 NMS 后检测框(原图坐标)+ 帧序号;输出:写回 dets[i].tid。
// 未匹配检测 tid=-1;只画"当前帧匹配到的轨迹"(预测框不渲染)。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <vector>

namespace track {

// ---------------------------------------------------------------------------
// KM 匈牙利(最小代价,e-maxx 版,O(n^3);n,m<=64 足够)
// 返回每行匹配列( cost<=thresh ),否则 -1
// ---------------------------------------------------------------------------
inline std::vector<int> lap_min(const std::vector<std::vector<float>>& cost, float thresh) {
  const int n = (int)cost.size();
  if (n == 0) return {};
  const int m = (int)cost[0].size();
  const int N = std::max(n, m);
  // pad 成方阵。e-maxx KM 直接求 min Σa:a 填 cost 原值(= scipy linear_sum_assignment
  // 的最小代价语义)。pad = 1e4(贵):真实行优先配真实列,多余行落 pad,再被 thresh 过滤。
  // (旧实现填 -cost,把最小代价问题变成最大代价 —— 每条轨迹配最差检测,全帧 NEW,id 爆炸根因)
  std::vector<std::vector<float>> a(N, std::vector<float>(N, 1e4f));
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < m; ++j) a[i][j] = cost[i][j];
  const float INF = std::numeric_limits<float>::max() / 4;
  std::vector<float> u(N + 1, 0), v(N + 1, 0), minv(N + 1);
  std::vector<int> p(N + 1, 0), way(N + 1, 0);
  std::vector<char> used(N + 1);
  for (int i = 1; i <= N; ++i) {
    p[0] = i;
    int j0 = 0;
    std::fill(minv.begin(), minv.end(), INF);
    std::fill(used.begin(), used.end(), 0);
    do {
      used[j0] = 1;
      const int i0 = p[j0];
      float delta = INF;
      int j1 = -1;
      for (int j = 1; j <= N; ++j)
        if (!used[j]) {
          const float cur = a[i0 - 1][j - 1] - u[i0] - v[j];  // 最短路求最小代价
          if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
          if (minv[j] < delta) { delta = minv[j]; j1 = j; }
        }
      for (int j = 0; j <= N; ++j) {
        if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
        else minv[j] -= delta;
      }
      j0 = j1;
    } while (p[j0] != 0);
    do { const int j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
  }
  std::vector<int> row_to_col(n, -1);
  for (int j = 1; j <= N; ++j) {
    const int i = p[j] - 1;  // 行 i 匹配列 j-1
    if (i >= 0 && i < n && (j - 1) < m && cost[i][j - 1] <= thresh)
      row_to_col[i] = j - 1;
  }
  return row_to_col;
}

// ---------------------------------------------------------------------------
// 8 维 Kalman(官方 kalman_filter.py 直译;矩阵手写,Q/R 按当前 mean 算)
// state: [cx, cy, a(面积), r(宽高比), vx, vy, va, vr]
// ---------------------------------------------------------------------------
struct KalmanF {
  static constexpr int ND = 4;
  float F[8][8], H[4][8];
  float x[8]{}, P[8][8]{};

  void init(float cx, float cy, float area, float ratio) {
    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < 8; ++j) F[i][j] = (i == j) ? 1.f : 0.f;
    for (int i = 0; i < ND; ++i) F[i][ND + i] = 1.f;
    for (int i = 0; i < ND; ++i)
      for (int j = 0; j < 8; ++j) H[i][j] = (i == j) ? 1.f : 0.f;
    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < 8; ++j) P[i][j] = 0;
    for (int i = 0; i < 8; ++i) P[i][i] = (i < ND ? 10.f : 1000.f);
    x[0] = cx; x[1] = cy; x[2] = area; x[3] = ratio;
    for (int i = ND; i < 8; ++i) x[i] = 0;
  }

  // 官方 predict():位置/速度 std 按"高度"缩放(h/20、h/160,DeepSORT XYAH 语义)。
  // state=[cx,cy,area,ratio]:面积/比例各自用无量纲相对量
  // (旧实现 1e-2 错映射到面积 ~75000 导致面积冻结,ratio 错拿 h/20≈12.5 巨量噪声)
  void predict(float dt) {
    for (int i = 0; i < ND; ++i) F[i][ND + i] = dt;
    const float area = std::max(x[2], 1.f);
    const float ratio = std::max(x[3], 1e-3f);
    const float h = std::sqrt(area / ratio);
    float q[8];
    q[0] = h / 20.f;   q[1] = h / 20.f;   // cx, cy
    q[2] = area / 20.f;                   // 面积(相对 5%/步)
    q[3] = 1.f / 20.f;                    // ratio(无量纲,绝对小量)
    q[4] = h / 160.f;  q[5] = h / 160.f;  // vx, vy
    q[6] = area / 160.f;                  // va
    q[7] = 1.f / 160.f;                   // vr
    float nx[8]{};
    for (int i = 0; i < 8; ++i)
      for (int k = 0; k < 8; ++k) nx[i] += F[i][k] * x[k];
    for (int i = 0; i < 8; ++i) x[i] = nx[i];
    float FP[8][8]{};
    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < 8; ++j)
        for (int k = 0; k < 8; ++k) FP[i][j] += F[i][k] * P[k][j];
    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < 8; ++j) {
        float s = 0;
        for (int k = 0; k < 8; ++k) s += FP[i][k] * F[j][k];  // F P F'
        // Q 只加对角(官方 np.diag(std^2));旧实现 q[i]*q[j] 填满全矩阵 =
        // 秩 1 协方差,给所有维度强造虚假相关(ratio 会随 cx 新息乱跳)
        P[i][j] = s + (i == j ? q[i] * q[i] * dt : 0.f);
      }
  }

  // 官方 update():K = PH' S^-1, P -= K S K'
  void update(const float z[4]) {
    const float area = std::max(x[2], 1.f);
    const float ratio = std::max(x[3], 1e-3f);
    const float h = std::sqrt(area / ratio);
    float r[4];
    r[0] = h / 20.f; r[1] = h / 20.f;  // cx, cy 观测噪声
    r[2] = area / 20.f;                // 面积观测噪声(相对)
    r[3] = 1.f / 20.f;                 // ratio 观测噪声(无量纲)
    float PHt[8][4]{}, S[4][4]{};
    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < ND; ++j)
        for (int k = 0; k < 8; ++k) PHt[i][j] += P[i][k] * H[j][k];
    for (int i = 0; i < ND; ++i)
      for (int j = 0; j < ND; ++j) {
        float s = 0;
        for (int k = 0; k < 8; ++k) s += H[i][k] * PHt[k][j];
        S[i][j] = s + (i == j ? r[i] * r[i] : 0.f);
      }
    // S^-1(4x4 高斯-约当)
    float Si[4][4];
    {
      float A[4][8];
      for (int i = 0; i < ND; ++i) {
        for (int j = 0; j < ND; ++j) A[i][j] = S[i][j];
        for (int j = 0; j < ND; ++j) A[i][ND + j] = (i == j) ? 1.f : 0.f;
      }
      for (int col = 0; col < ND; ++col) {
        int piv = col;
        for (int i = col + 1; i < ND; ++i)
          if (std::fabs(A[i][col]) > std::fabs(A[piv][col])) piv = i;
        if (std::fabs(A[piv][col]) < 1e-12f) continue;
        if (piv != col)
          for (int j = 0; j < 2 * ND; ++j) std::swap(A[col][j], A[piv][j]);
        const float d = A[col][col];
        for (int j = 0; j < 2 * ND; ++j) A[col][j] /= d;
        for (int i = 0; i < ND; ++i)
          if (i != col) {
            const float f = A[i][col];
            if (f != 0)
              for (int j = 0; j < 2 * ND; ++j) A[i][j] -= f * A[col][j];
          }
      }
      for (int i = 0; i < ND; ++i)
        for (int j = 0; j < ND; ++j) Si[i][j] = A[i][ND + j];
    }
    float K[8][4];
    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < ND; ++j) {
        float s = 0;
        for (int k = 0; k < ND; ++k) s += PHt[i][k] * Si[k][j];
        K[i][j] = s;
      }
    float y[4];
    for (int i = 0; i < ND; ++i) y[i] = z[i] - x[i];
    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < ND; ++j) x[i] += K[i][j] * y[j];
    // P' = P − K·S·K^T(官方 update):KS=K·S 先算好,减 (KS)·K^T 即
    // Σ_m KS[i][m]*K[j][m]。旧实现错写成 (KS)·(KS)^T = K·S²·K^T,
    // S² 特征值 ~1e15,首次 update 就把 P 打成负定,增益全废 —— id 爆炸根因
    float KS[8][4]{};
    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < ND; ++j)
        for (int k = 0; k < ND; ++k) KS[i][j] += K[i][k] * S[k][j];
    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < 8; ++j) {
        float s = 0;
        for (int m = 0; m < ND; ++m) s += KS[i][m] * K[j][m];
        P[i][j] -= s;
      }
  }
};

inline float iou_xyxy(const float a[4], const float b[4]) {
  const float ix1 = std::max(a[0], b[0]), iy1 = std::max(a[1], b[1]);
  const float ix2 = std::min(a[2], b[2]), iy2 = std::min(a[3], b[3]);
  const float iw = std::max(0.f, ix2 - ix1), ih = std::max(0.f, iy2 - iy1);
  const float inter = iw * ih;
  const float areaA = std::max(0.f, a[2] - a[0]) * std::max(0.f, a[3] - a[1]);
  const float areaB = std::max(0.f, b[2] - b[0]) * std::max(0.f, b[3] - b[1]);
  const float uni = areaA + areaB - inter;
  return uni > 0 ? inter / (uni + 1e-6f) : 0.f;
}

inline void xyxy_to_cxa_r(const float b[4], float out[4]) {
  const float w = std::max(0.f, b[2] - b[0]);
  const float h = std::max(0.f, b[3] - b[1]);
  out[0] = b[0] + w / 2;
  out[1] = b[1] + h / 2;
  out[2] = w * h;
  out[3] = (h > 1e-3f) ? w / h : 1.f;
}
inline void cxa_r_to_xyxy(const float s[8], float out[4]) {
  const float a = std::max(0.f, s[2]);
  const float r = std::max(0.f, s[3]);
  const float w = std::sqrt(a * r);
  const float h = (r > 1e-3f) ? a / w : 0.f;
  out[0] = s[0] - w / 2; out[1] = s[1] - h / 2;
  out[2] = s[0] + w / 2; out[3] = s[1] + h / 2;
}

// ---------------------------------------------------------------------------
// ByteTracker:一个 (model, epoch) 一个实例,单线程独占
// ---------------------------------------------------------------------------
struct TrackConfig {
  float high = 0.5f;     // 高分门槛(第一轮)
  float low = 0.1f;      // 低分门槛(低于丢弃)
  float new_track = 0.6f;  // 新轨迹门槛
  float confirm_score = 0.8f;  // 直通确认:score>=此值的新轨迹立即 confirmed,
                               // 后续闪断由第二轮低分恢复吸收(防 yo-yo 造新 id)
  float match1 = 0.8f;   // 第一轮 IoU 距离阈值
  float match_unconf = 0.7f;
  float match2 = 0.5f;   // 第二轮(低分恢复)阈值
  float fps = 30.f;
  float max_lost_s = 1.0f;
  float min_area = 100.f;
  bool class_gate = true;
};

struct STrack {
  KalmanF kf;
  int id = 0, cls = 0;
  float score = 0.f;
  int state = 0;  // 0 tracked, 1 lost, 2 removed
  bool is_activated = false;
  long start_frame = 0, end_frame = 0;
};

class ByteTracker {
 public:
  ByteTracker(const TrackConfig& c, const char* name) : cfg_(c), name_(name) {
    max_time_lost_ = (long)std::max(1.f, c.fps * c.max_lost_s);
  }

  // dets: 原图坐标 xyxy;返回时匹配上的 det.tid = 轨迹 id,未匹配 = -1
  template <typename DetT>
  void update(std::vector<DetT>& dets, long seq) {
    float dt = (float)(seq - last_seq_);
    if (dt < 1.f) dt = 1.f;
    if (dt > 10.f) dt = 10.f;  // 大 gap 限幅,速度不爆炸
    last_seq_ = seq;

    // 1) predict(tracked + lost)
    //    end_frame 只在 assign/新建时写(最后匹配帧);predict 不碰它 ——
    //    否则 lost 过期(步骤7)永不触发,lost 只能堆到上限被裁,KM 规模失控
    for (auto& t : tracks_)
      if (t.state == 0 || t.state == 1) t.kf.predict(dt);

    // 调试快照(RKNN_TRACK_DEBUG=1 时):predict 后拷贝各轨迹状态,匹配结束后对比 id 断链
    struct DbgTr { int state; float x[8]; };
    std::map<int, DbgTr> prev;
    if (dbg())
      for (auto& t : tracks_) {
        prev[t.id].state = t.state;
        for (int k = 0; k < 8; ++k) prev[t.id].x[k] = t.kf.x[k];
      }

    // 2) 分组:high / second;过滤非法框与过小框
    std::vector<int> hi, sec;
    for (int i = 0; i < (int)dets.size(); ++i) {
      const auto& d = dets[i];
      const float w = d.x2 - d.x1, h = d.y2 - d.y1;
      if (!(std::isfinite(d.x1) && std::isfinite(d.y1) && std::isfinite(d.x2) &&
            std::isfinite(d.y2) && std::isfinite(d.score)) ||
          w <= 0 || h <= 0)
        continue;
      if (w * h < cfg_.min_area) continue;
      if (d.score >= cfg_.high) hi.push_back(i);
      else if (d.score >= cfg_.low) sec.push_back(i);
    }
    const int nh = (int)hi.size();
    std::vector<float> hbuf(nh * 4);
    for (int i = 0; i < nh; ++i) {
      const auto& d = dets[hi[i]];
      hbuf[i * 4] = d.x1; hbuf[i * 4 + 1] = d.y1; hbuf[i * 4 + 2] = d.x2; hbuf[i * 4 + 3] = d.y2;
    }

    std::vector<STrack*> tracked, unconf;
    for (auto& t : tracks_)
      if (t.state == 0) (t.is_activated ? tracked : unconf).push_back(&t);
    // 官方 update_state 会把 lost 并回匹配池:遮挡后 IoU 命中即 re_activate 恢复
    for (auto& t : tracks_)
      if (t.state == 1) tracked.push_back(&t);

    std::vector<int> det_tid(dets.size(), -1);
    std::vector<char> hi_taken(nh, 0);
    std::vector<int> u_trk;  // 第一轮未匹配的 tracked 索引
    std::vector<STrack*> u2;  // 未确认但存活:进第二轮低分恢复

    // 3) 第一轮:tracked vs high
    {
      const int nt = (int)tracked.size();
      std::vector<std::vector<float>> cost(nt, std::vector<float>(nh, 1.f));
      for (int i = 0; i < nt; ++i) {
        float pb[4];
        cxa_r_to_xyxy(tracked[i]->kf.x, pb);
        for (int j = 0; j < nh; ++j)
          cost[i][j] = (cfg_.class_gate && tracked[i]->cls != dets[hi[j]].cls)
                           ? 1.f
                           : 1.f - iou_xyxy(pb, &hbuf[j * 4]);
      }
      auto m = lap_min(cost, cfg_.match1);
      for (int i = 0; i < nt; ++i) {
        if (m[i] >= 0) {
          const int dj = hi[m[i]];
          det_tid[dj] = tracked[i]->id;
          assign(*tracked[i], dets[dj], seq);
          hi_taken[m[i]] = 1;
        } else if (tracked[i]->state == 0) {
          u_trk.push_back(i);
        }
      }
    }

    // 4) unconfirmed vs 剩余高分(cost 只含剩余 det),一帧不匹配即移除(官方语义)
    {
      const int nu = (int)unconf.size();
      if (nu > 0) {
        std::vector<int> rem;  // 第一轮剩余的高分 det 索引
        for (int j = 0; j < nh; ++j)
          if (!hi_taken[j]) rem.push_back(j);
        const int nr = (int)rem.size();
        std::vector<std::vector<float>> cost(nu, std::vector<float>(nr, 1.f));
        for (int i = 0; i < nu; ++i) {
          float pb[4];
          cxa_r_to_xyxy(unconf[i]->kf.x, pb);
          for (int j = 0; j < nr; ++j)
            cost[i][j] = (cfg_.class_gate && unconf[i]->cls != dets[hi[rem[j]]].cls)
                             ? 1.f
                             : 1.f - iou_xyxy(pb, &hbuf[rem[j] * 4]);
        }
        auto m = lap_min(cost, cfg_.match_unconf);
        for (int i = 0; i < nu; ++i) {
          if (m[i] >= 0) {
            const int dj = hi[rem[m[i]]];
            det_tid[dj] = unconf[i]->id;
            assign(*unconf[i], dets[dj], seq);  // update 置 is_activated=true
            hi_taken[rem[m[i]]] = 1;
          } else {
            // 官方:一轮不中即删。量化模型分数 yo-yo(0.85<->0.3)会让
            // 新轨迹在低分闪断帧一击即死再重建(id+1);放它进第二轮,
            // 和低分框 IoU 命中(>=match2)即确认,真消失则下帧仍死
            u2.push_back(unconf[i]);
          }
        }
      }
    }

    // 5) 第二轮:u_trk(仍 tracked)+ 未确认 vs 低分(恢复遮挡,不新建)
    {
      std::vector<STrack*> cand;
      for (int i : u_trk)
        if (tracked[i]->state == 0) cand.push_back(tracked[i]);
      for (auto* t : u2) cand.push_back(t);
      const int ns = (int)sec.size();
      const int nc = (int)cand.size();
      std::vector<float> sbuf(ns * 4);
      for (int i = 0; i < ns; ++i) {
        const auto& d = dets[sec[i]];
        sbuf[i * 4] = d.x1; sbuf[i * 4 + 1] = d.y1; sbuf[i * 4 + 2] = d.x2; sbuf[i * 4 + 3] = d.y2;
      }
      std::vector<std::vector<float>> cost(nc, std::vector<float>(ns, 1.f));
      for (int i = 0; i < nc; ++i) {
        float pb[4];
        cxa_r_to_xyxy(cand[i]->kf.x, pb);
        for (int j = 0; j < ns; ++j)
          cost[i][j] = (cfg_.class_gate && cand[i]->cls != dets[sec[j]].cls)
                           ? 1.f
                           : 1.f - iou_xyxy(pb, &sbuf[j * 4]);
      }
      auto m = lap_min(cost, cfg_.match2);
      for (int i = 0; i < nc; ++i) {
        if (m[i] >= 0) {
          const int dj = sec[m[i]];
          det_tid[dj] = cand[i]->id;
          assign(*cand[i], dets[dj], seq);
        } else {
          // → lost:速度清零。1-2 帧估出的速度全是噪声,惯性外推会让预测框
          //   越漂越远,复现帧 IoU 命中不了 → 全部 NEW 新 id。冻结位置等回归。
          cand[i]->kf.x[4] = cand[i]->kf.x[5] = 0.f;
          cand[i]->kf.x[6] = cand[i]->kf.x[7] = 0.f;
          cand[i]->state = 1;
        }
      }
    }

    // 6) 新轨迹:剩余高分 且 score>=new_track(低分从不新建)
    for (int j = 0; j < nh; ++j) {
      if (hi_taken[j]) continue;
      const int dj = hi[j];
      if (dets[dj].score < cfg_.new_track) continue;
      // NMS 漏合并:与本帧已配轨迹的同类框 IoU 过高 = 同一物体的重复框,
      // 不新建 id(否则双框每帧互换配对角色,id 无意义翻倍)
      bool dup = false;
      for (int k = 0; k < (int)dets.size() && !dup; ++k)
        if (k != dj && det_tid[k] >= 0 && dets[k].cls == dets[dj].cls) {
          const float ba[4] = {dets[k].x1, dets[k].y1, dets[k].x2, dets[k].y2};
          const float bb[4] = {dets[dj].x1, dets[dj].y1, dets[dj].x2, dets[dj].y2};
          if (iou_xyxy(ba, bb) >= 0.55f) dup = true;
        }
      if (dup) continue;
      tracks_.emplace_back();
      STrack& t = tracks_.back();
      float c4[4];
      const float b[4] = {dets[dj].x1, dets[dj].y1, dets[dj].x2, dets[dj].y2};
      xyxy_to_cxa_r(b, c4);
      t.kf.init(c4[0], c4[1], c4[2], c4[3]);
      t.id = next_id_++;
      t.cls = dets[dj].cls;
      t.score = dets[dj].score;
      t.state = 0;
      t.start_frame = t.end_frame = seq;
      // 官方:tracker 第一帧直接确认;此后新轨迹先 unconfirmed,下帧确认。
      // 量化模型分数 yo-yo(0.85<->0.3)会让未确认轨迹一击即死再重建,
      // 高分检测直通确认,闪断帧由第二轮低分恢复吸收
      t.is_activated = (frame_count_ == 0) || dets[dj].score >= cfg_.confirm_score;
      det_tid[dj] = t.id;
    }
    ++frame_count_;

    // 7) lost 过期(按源帧差)
    for (auto& t : tracks_)
      if (t.state == 1 && seq - t.end_frame > max_time_lost_) t.state = 2;

    // 8) 压缩 removed;超上限时淘汰最老 lost,其次最老 unconfirmed,
    //    绝不裁 confirmed tracked / 刚建轨迹(旧 resize 截尾部 = 砍新轨迹,
    //    造成"建号→秒删→再建号"死循环 + KM O(n^3) 规模膨胀拖垮吞吐)
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                                 [](const STrack& t) { return t.state == 2; }),
                  tracks_.end());
    if (tracks_.size() > kMaxTracks) {
      for (int pass = 0; pass < 2 && tracks_.size() > kMaxTracks; ++pass) {
        const bool lost_pass = (pass == 0);
        std::vector<size_t> cand;
        for (size_t i = 0; i < tracks_.size(); ++i)
          if (lost_pass ? (tracks_[i].state == 1)
                        : (tracks_[i].state == 0 && !tracks_[i].is_activated))
            cand.push_back(i);
        if (cand.empty()) break;
        std::sort(cand.begin(), cand.end(), [&](size_t a, size_t b) {
          return tracks_[a].end_frame < tracks_[b].end_frame;
        });
        size_t need = std::min(tracks_.size() - kMaxTracks, cand.size());
        std::vector<char> kill(tracks_.size(), 0);
        for (size_t k = 0; k < need; ++k) kill[cand[k]] = 1;
        size_t w = 0;
        for (size_t i = 0; i < tracks_.size(); ++i) {
          if (kill[i]) continue;
          if (w != i) tracks_[w] = std::move(tracks_[i]);
          ++w;
        }
        tracks_.resize(w);
      }
    }

    // 9) 写回 tid
    for (int i = 0; i < (int)dets.size(); ++i) dets[i].tid = det_tid[i];

    // 调试级别>=2:打印每帧每条存活轨迹 update 后的实际框(排查 Kalman 漂移)
    if (dbg_level() >= 2)
      for (auto& t : tracks_) {
        float pb[4];
        cxa_r_to_xyxy(t.kf.x, pb);
        std::fprintf(stderr,
                     "[trackst] %s seq=%ld id=%d st=%d act=%d box=(%.0f,%.0f,%.0f,%.0f) v=(%.1f,%.1f,%.0f,%.2f) score=%.2f\n",
                     name_, seq, t.id, t.state, (int)t.is_activated, pb[0], pb[1],
                     pb[2], pb[3], t.kf.x[4], t.kf.x[5], t.kf.x[6], t.kf.x[7],
                     t.score);
      }

    // 调试输出(RKNN_TRACK_DEBUG=1):id 断链排查。
    // UNMATCH = 本帧失配(下帧大概率 NEW);NEW 带 best_iou:
    //   best_iou 高 ≈ 匹配环节漏配(轨迹其实还在,该修匹配);
    //   best_iou 低 ≈ 检测闪断(框过门槛边缘消失几帧,属检测层问题);
    // REACT = 从 lost 恢复(id 连续,正常语义)。
    if (dbg()) {
      for (int i = 0; i < (int)dets.size(); ++i) {
        const DetT& d = dets[i];
        if (d.tid < 0) {
          std::fprintf(stderr,
                       "[trackdbg] %s seq=%ld UNMATCH cls=%d score=%.3f box=(%.0f,%.0f,%.0f,%.0f) trk=%zu lost=%zu\n",
                       name_, seq, d.cls, d.score, d.x1, d.y1, d.x2, d.y2,
                       tracks_.size(), lost_tracks());
          continue;
        }
        auto it = prev.find(d.tid);
        if (it == prev.end()) {
          float best = 0.f;
          int bid = -1;
          for (auto& kv : prev) {
            if (kv.second.state != 0) continue;
            float pb[4];
            cxa_r_to_xyxy(kv.second.x, pb);
            const float b1[4] = {d.x1, d.y1, d.x2, d.y2};
            const float v = iou_xyxy(pb, b1);
            if (v > best) { best = v; bid = kv.first; }
          }
          std::fprintf(stderr,
                       "[trackdbg] %s seq=%ld NEW id=%d cls=%d score=%.3f box=(%.0f,%.0f,%.0f,%.0f) best_iou=%.2f prev_id=%d trk=%zu lost=%zu\n",
                       name_, seq, d.tid, d.cls, d.score, d.x1, d.y1, d.x2, d.y2,
                       best, bid, tracks_.size(), lost_tracks());
        } else if (it->second.state == 1) {
          std::fprintf(stderr, "[trackdbg] %s seq=%ld REACT id=%d cls=%d score=%.3f\n",
                       name_, seq, d.tid, d.cls, d.score);
        }
      }
    }
  }

  size_t live_tracks() const {
    size_t n = 0;
    for (auto& t : tracks_)
      if (t.state == 0) ++n;
    return n;
  }
  size_t lost_tracks() const {
    size_t n = 0;
    for (auto& t : tracks_)
      if (t.state == 1) ++n;
    return n;
  }
  size_t total_tracks() const { return tracks_.size(); }
  int total_ids() const { return next_id_ - 1; }  // 已分配 id 数(next_id_ 从 1 起步)

 private:
  template <typename DetT>
  void assign(STrack& t, const DetT& d, long seq) {
    const float b[4] = {d.x1, d.y1, d.x2, d.y2};
    float c4[4];
    xyxy_to_cxa_r(b, c4);
    t.kf.update(c4);
    t.cls = d.cls;
    t.score = d.score;
    t.state = 0;
    t.is_activated = true;
    t.end_frame = seq;
  }

  static constexpr size_t kMaxTracks = 256;  // 轨迹预算:超限淘汰最老 lost/unconfirmed
  const char* name_ = "?";
  // 调试级别:未设置=关;1=事件行(NEW/UNMATCH/REACT);2=加 TRACK_STATE(每帧各轨迹框)
  static int dbg_level() {
    static const int lv = [] {
      const char* e = std::getenv("RKNN_TRACK_DEBUG");
      return e ? atoi(e) : 0;
    }();
    return lv;
  }
  static bool dbg() { return dbg_level() >= 1; }
  TrackConfig cfg_;
  std::vector<STrack> tracks_;
  long max_time_lost_ = 30;
  long last_seq_ = -1000000;
  long frame_count_ = 0;
  int next_id_ = 1;
};

}  // namespace track
