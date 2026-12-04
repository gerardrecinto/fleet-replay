#pragma once
#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fleet {

constexpr int kHorizon = 8;  // prediction steps, pred_dt apart

struct Vec { double x = 0, y = 0; };
struct Obstacle { double x, y, r; };

struct Scenario {
  double dt = 0.1, pred_dt = 0.2;
  double robot_r = 0.3, ped_r = 0.25, arena = 20.0;
  double sx = 0, sy = 0, sth = 0, gx = 0, gy = 0;
  int max_ticks = 600, peds = 0;
  std::vector<Obstacle> obstacles;
  std::vector<std::vector<Vec>> gt;                    // gt[t][ped]
  std::vector<std::vector<std::vector<Vec>>> pred;     // pred[t][ped][k]
};

[[noreturn]] inline void fail(int line, const std::string& msg) {
  throw std::runtime_error("scenario line " + std::to_string(line) + ": " + msg);
}

inline Scenario load(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  Scenario s;
  std::string line;
  int n = 0, ticks = 0, g_lines = 0, p_lines = 0;
  while (std::getline(in, line)) {
    ++n;
    std::istringstream ss(line);
    std::string key;
    if (!(ss >> key)) continue;
    if (key == "dt") ss >> s.dt;
    else if (key == "pred_dt") ss >> s.pred_dt;
    else if (key == "robot_r") ss >> s.robot_r;
    else if (key == "ped_r") ss >> s.ped_r;
    else if (key == "arena") ss >> s.arena;
    else if (key == "max_ticks") ss >> s.max_ticks;
    else if (key == "start") ss >> s.sx >> s.sy >> s.sth;
    else if (key == "goal") ss >> s.gx >> s.gy;
    else if (key == "obs") { Obstacle o{}; ss >> o.x >> o.y >> o.r; s.obstacles.push_back(o); }
    else if (key == "peds") ss >> s.peds;
    else if (key == "ticks") {
      ss >> ticks;
      if (!ss || ticks <= 0 || s.peds < 0) fail(n, "bad ticks or peds");
      s.gt.assign(ticks, std::vector<Vec>(s.peds));
      s.pred.assign(ticks, std::vector<std::vector<Vec>>(s.peds, std::vector<Vec>(kHorizon)));
    } else if (key == "g") {
      int t = -1;
      ss >> t;
      if (t < 0 || t >= ticks) fail(n, "g tick out of range");
      for (int i = 0; i < s.peds; ++i) ss >> s.gt[t][i].x >> s.gt[t][i].y;
      ++g_lines;
    } else if (key == "p") {
      int t = -1, i = -1;
      ss >> t >> i;
      if (t < 0 || t >= ticks || i < 0 || i >= s.peds) fail(n, "p index out of range");
      for (int k = 0; k < kHorizon; ++k) ss >> s.pred[t][i][k].x >> s.pred[t][i][k].y;
      ++p_lines;
    } else {
      fail(n, "unknown key " + key);
    }
    if (!ss) fail(n, "could not read values for " + key);
  }
  if (ticks == 0) throw std::runtime_error("scenario has no ticks line");
  if (g_lines != ticks) throw std::runtime_error("expected one g line per tick");
  if (p_lines != ticks * s.peds) throw std::runtime_error("expected one p line per tick and pedestrian");
  s.max_ticks = std::min(s.max_ticks, ticks);
  return s;
}

}  // namespace fleet
