#pragma once
#include <cmath>
#include <string>
#include <vector>

#include "scenario.hpp"

namespace fleet {

struct Row { double x, y, th, v, w, ped_clear, obs_clear; };

struct Result {
  std::string outcome;  // reached | timeout | collision
  int ticks = 0;
  double min_ped_clear = 99, path_len = 0;
  std::vector<Row> trace;
};

constexpr double kVMax = 1.0, kWMax = 1.5, kAccV = 1.5, kAccW = 8.0;
constexpr double kReach = 0.4;

inline double wrap(double a) { return std::remainder(a, 2 * M_PI); }

inline double obstacle_clear(const Scenario& s, double x, double y) {
  double c = 99;
  for (const auto& o : s.obstacles) c = std::min(c, std::hypot(x - o.x, y - o.y) - o.r - s.robot_r);
  return c;
}

inline double ped_clear(const Scenario& s, double x, double y, const std::vector<Vec>& ps) {
  double c = 99;
  for (const auto& p : ps) c = std::min(c, std::hypot(x - p.x, y - p.y) - s.ped_r - s.robot_r);
  return c;
}

struct Cmd { double v, w; };

// Dynamic window: sample (v, w) inside what the robot can reach this tick, roll each
// out against the predicted pedestrian positions (every half prediction step, straight
// line between predictions), and keep the best by progress, clearance and speed. If
// every candidate would hit something, take the one that gets least close.
inline Cmd plan(const Scenario& s, int t, double x, double y, double th, double v0, double w0) {
  const double vlo = std::max(0.0, v0 - kAccV * s.dt), vhi = std::min(kVMax, v0 + kAccV * s.dt);
  const double wlo = std::max(-kWMax, w0 - kAccW * s.dt), whi = std::min(kWMax, w0 + kAccW * s.dt);
  const double d0 = std::hypot(s.gx - x, s.gy - y);
  const double h = s.pred_dt / 2;
  Cmd best{vlo, 0.0}, safest{vlo, 0.0};
  double best_j = -1e18, safest_c = -1e18;
  std::vector<Vec> now = s.gt[t], future(s.peds);
  for (int iv = 0; iv <= 4; ++iv) {
    const double v = vlo + (vhi - vlo) * iv / 4.0;
    for (int iw = 0; iw <= 10; ++iw) {
      const double w = wlo + (whi - wlo) * iw / 10.0;
      double px = x, py = y, pth = th, cmin = 99;
      for (int m = 1; m <= 2 * kHorizon; ++m) {
        px += v * std::cos(pth + w * h / 2) * h;
        py += v * std::sin(pth + w * h / 2) * h;
        pth += w * h;
        for (int i = 0; i < s.peds; ++i) {
          if (m % 2 == 0) {  // a prediction step
            future[i] = s.pred[t][i][m / 2 - 1];
          } else {  // halfway between the previous point (or the observation) and the next prediction
            const Vec& a = m == 1 ? now[i] : s.pred[t][i][(m - 1) / 2 - 1];
            const Vec& b = s.pred[t][i][(m + 1) / 2 - 1];
            future[i] = {(a.x + b.x) / 2, (a.y + b.y) / 2};
          }
        }
        double c = std::min(ped_clear(s, px, py, future), obstacle_clear(s, px, py));
        if (px < 0.3 || py < 0.3 || px > s.arena - 0.3 || py > s.arena - 0.3) c = std::min(c, -1.0);
        cmin = std::min(cmin, c);
      }
      if (cmin > safest_c) { safest_c = cmin; safest = {v, w}; }
      if (cmin < 0.05) continue;
      const double d_end = std::hypot(s.gx - px, s.gy - py);
      const double hd = std::fabs(wrap(std::atan2(s.gy - py, s.gx - px) - pth));
      const double j = 3.0 * (d0 - d_end) - 0.3 * hd + std::min(cmin, 1.5) -
                       4.0 * std::max(0.0, 0.5 - cmin) + 0.2 * v;
      if (j > best_j) { best_j = j; best = {v, w}; }
    }
  }
  return best_j > -1e17 ? best : safest;
}

inline Result run(const Scenario& s) {
  Result r;
  double x = s.sx, y = s.sy, th = s.sth, v = 0, w = 0;
  r.outcome = "timeout";
  for (int t = 0; t < s.max_ticks; ++t) {
    const double pc = ped_clear(s, x, y, s.gt[t]), oc = obstacle_clear(s, x, y);
    r.trace.push_back({x, y, th, v, w, pc, oc});
    r.min_ped_clear = std::min(r.min_ped_clear, pc);
    r.ticks = t + 1;
    if (pc < 0 || oc < 0) { r.outcome = "collision"; break; }
    if (std::hypot(s.gx - x, s.gy - y) < kReach) { r.outcome = "reached"; break; }
    const Cmd c = plan(s, t, x, y, th, v, w);
    v = c.v;
    w = c.w;
    x += v * std::cos(th + w * s.dt / 2) * s.dt;
    y += v * std::sin(th + w * s.dt / 2) * s.dt;
    th = wrap(th + w * s.dt);
    r.path_len += v * s.dt;
  }
  return r;
}

}  // namespace fleet
