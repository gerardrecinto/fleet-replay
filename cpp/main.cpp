#include <cstdio>
#include <exception>
#include <fstream>

#include "dwa.hpp"

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: fleet_planner scenario.txt trace.txt\n");
    return 2;
  }
  try {
    const fleet::Scenario s = fleet::load(argv[1]);
    const fleet::Result r = fleet::run(s);
    std::ofstream out(argv[2]);
    if (!out) throw std::runtime_error(std::string("cannot write ") + argv[2]);
    out << "result " << r.outcome << "\nticks " << r.ticks << "\nmin_ped_clear " << r.min_ped_clear
        << "\npath_len " << r.path_len << "\n# x y th v w ped_clear obs_clear\n";
    for (const auto& row : r.trace)
      out << row.x << ' ' << row.y << ' ' << row.th << ' ' << row.v << ' ' << row.w << ' '
          << row.ped_clear << ' ' << row.obs_clear << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "fleet_planner: %s\n", e.what());
    return 1;
  }
}
