// Standalone reference driver for the ParaLeSTO local-perturbation mapping.
//
// Uses only the Apache-2.0 para_lsm boundary/level-set core and Eigen. The
// generated output is compared by test/LevelSet/test_paralesto_reference.jl
// against the production local-perturbation mapping configured with the same
// nodal-ratio element volume-fraction map.

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

#include "boundary.h"
#include "grid_math.h"
#include "lsm_3d.h"

int main() {
  const int nx = 5, ny = 4, nz = 4;
  const double perturbation = 0.15;
  para_lsm::Grid grid(nx, ny, nz);
  para_lsm::LevelSet3D lsm(grid);

  for (int x = 0; x <= nx; ++x) {
    for (int y = 0; y <= ny; ++y) {
      for (int z = 0; z <= nz; ++z) {
        const double dx = x - 2.5;
        const double dy = y - 2.0;
        const double dz = z - 2.0;
        const double value = 0.8 - std::sqrt(dx * dx + dy * dy + dz * dz);
        lsm.phi[grid.GridPtToIndex(x, y, z)].val = value;
      }
    }
  }

  lsm.ComputeVolumeFractions();
  para_lsm::Boundary boundary(lsm);
  boundary.MarchCubes();
  boundary.ComputePerturbationSensitivities(perturbation);

  std::vector<double> element_sensitivities(lsm.nCells);
  for (int i = 0; i < lsm.nCells; ++i) {
    element_sensitivities[i] = std::cos(0.23 * (i + 1)) + 0.3;
  }

  std::cout << std::setprecision(17);
  std::cout << "nTri " << boundary.numTriangles << "\n";
  std::cout << "nCells " << lsm.nCells << "\n";
  for (int i = 0; i < boundary.numTriangles; ++i) {
    std::cout << "bp " << i << " " << boundary.bPoints[i][0] << " "
              << boundary.bPoints[i][1] << " " << boundary.bPoints[i][2] << "\n";
  }
  for (int i = 0; i < boundary.numTriangles; ++i) {
    double mapped_sensitivity = 0.0;
    double raw_volume_sensitivity = 0.0;
    for (const auto &entry : boundary.perturb_indicies_values[i]) {
      mapped_sensitivity += element_sensitivities[entry.index] * entry.value;
      raw_volume_sensitivity += entry.value;
    }
    mapped_sensitivity /= perturbation;
    raw_volume_sensitivity /= perturbation;
    std::cout << "bs " << i << " " << mapped_sensitivity << "\n";
    std::cout << "vs " << i << " " << raw_volume_sensitivity << "\n";
  }
  return 0;
}
