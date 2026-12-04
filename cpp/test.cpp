#include <cstdio>
#include <cstdlib>

#include "dwa.hpp"

using namespace fleet;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)

// One pedestrian that stays at `at`; `believed` is where the planner thinks it will be.
static Scenario world(Vec at, Vec believed, int ticks = 400) {
  Scenario s;
  s.sx = 2; s.sy = 10; s.sth = 0; s.gx = 18; s.gy = 10;
  s.peds = 1;
  s.max_ticks = ticks;
  s.gt.assign(ticks, std::vector<Vec>(1, at));
  s.pred.assign(ticks, std::vector<std::vector<Vec>>(1, std::vector<Vec>(kHorizon, believed)));
  return s;
}

int main() {
  {  // nobody in the way: drive straight to the goal
    Scenario s = world({0, 0}, {0, 0});
    s.gt.assign(400, std::vector<Vec>(1, {19, 19}));
    s.pred.assign(400, std::vector<std::vector<Vec>>(1, std::vector<Vec>(kHorizon, {19, 19})));
    Result r = run(s);
    CHECK(r.outcome == "reached");
    CHECK(r.path_len < 18.0);
  }
  {  // a pedestrian standing on the line, correctly predicted: go around, never touch
    Result r = run(world({10, 10}, {10, 10}));
    CHECK(r.outcome == "reached");
    CHECK(r.min_ped_clear > 0.05);
  }
  {  // same pedestrian, but the planner believes it is elsewhere: the run must end in a collision
    Result r = run(world({10, 10}, {10, 19}));
    CHECK(r.outcome == "collision");
    CHECK(r.min_ped_clear < 0);
  }
  {  // an obstacle on the line is avoided
    Scenario s = world({19, 19}, {19, 19});
    s.obstacles.push_back({10, 10, 1.0});
    Result r = run(s);
    CHECK(r.outcome == "reached");
    for (const auto& row : r.trace) CHECK(row.obs_clear > 0);
  }
  {  // the loader rejects a file with a missing prediction line
    const char* path = "bad_scenario.txt";
    FILE* f = std::fopen(path, "w");
    std::fputs("peds 1\nticks 2\ng 0 1 1\ng 1 1 1\np 0 0 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1\n", f);
    std::fclose(f);
    bool threw = false;
    try { load(path); } catch (const std::exception&) { threw = true; }
    std::remove(path);
    CHECK(threw);
  }
  if (failures) return 1;
  std::puts("ok");
  return 0;
}
