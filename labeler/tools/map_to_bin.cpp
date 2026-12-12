// Voxelize a PCD map (any supported encoding) and write float32 x y z.
//
//   map_to_bin MAP.pcd OUT.bin [voxel_m=0.3] [f32|f64]
//
// Lets Python tools read maps without an LZF decoder. f64 keeps the voxel
// centroids exactly as label_sequence sees them (the GPU labeler needs that).

#include <cstdio>
#include <fstream>
#include <string>

#include "degenbench/labeler/io.hpp"
#include "degenbench/labeler/map.hpp"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: map_to_bin MAP.pcd OUT.bin [voxel_m] [f32|f64]\n");
    return 2;
  }
  const double voxel = argc > 3 ? std::stod(argv[3]) : 0.3;
  const auto pts = degenbench::voxel_downsample(degenbench::read_pcd(argv[1]), voxel);
  const bool f64 = argc > 4 && std::string(argv[4]) == "f64";
  std::ofstream f(argv[2], std::ios::binary);
  for (const auto& p : pts) {
    if (f64) {
      f.write(reinterpret_cast<const char*>(p.data()), 3 * sizeof(double));
    } else {
      const float v[3] = {float(p.x()), float(p.y()), float(p.z())};
      f.write(reinterpret_cast<const char*>(v), sizeof(v));
    }
  }
  std::printf("%zu points\n", pts.size());
  return 0;
}
