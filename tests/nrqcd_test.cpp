#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdio>

#include <quda.h>
#include <gauge_field.h>
#include <color_spinor_field.h>
#include <host_utils.h>
#include "command_line_params.h"

static bool isLittleEndian() {
  const uint16_t one = 1;
  return *reinterpret_cast<const uint8_t*>(&one) == 1;
}

static double readBigEndianDouble(std::ifstream &in) {
  uint8_t bytes[8];
  in.read(reinterpret_cast<char*>(bytes), 8);
  if (isLittleEndian()) std::reverse(bytes, bytes + 8);
  double val;
  std::memcpy(&val, bytes, 8);
  return val;
}

int main(int argc, char **argv) {
  // Initialize QUDA
  initComms(argc, argv, gridsize_from_cmdline);
  initQuda(device_ordinal);

  // Lattice dimensions: 4x4x4x8
  int lx = 4, ly = 4, lz = 4, lt = 8;
  int V = lx * ly * lz * lt;

  QudaGaugeParam gauge_param = newQudaGaugeParam();
  gauge_param.X[0] = lx;
  gauge_param.X[1] = ly;
  gauge_param.X[2] = lz;
  gauge_param.X[3] = lt;
  gauge_param.anisotropy = 1.0;
  gauge_param.type = QUDA_WILSON_LINKS;
  gauge_param.gauge_order = QUDA_QDP_GAUGE_ORDER;
  gauge_param.t_boundary = QUDA_PERIODIC_T;  // APBC applied manually below
  gauge_param.cpu_prec = QUDA_DOUBLE_PRECISION;
  gauge_param.cuda_prec = QUDA_DOUBLE_PRECISION;
  gauge_param.reconstruct = QUDA_RECONSTRUCT_NO;
  gauge_param.cuda_prec_sloppy = QUDA_DOUBLE_PRECISION;
  gauge_param.reconstruct_sloppy = QUDA_RECONSTRUCT_NO;
  gauge_param.gauge_fix = QUDA_GAUGE_FIXED_NO;
  gauge_param.ga_pad = 0;

  // Read converted QDP double precision gauge field (reunitarized)
  const char *gauge_file = "/home/tanishks/chroma_laph_suite/verification/nrqcd/gauge_qdp_double_eo_reunit.bin";
  FILE *gfile = fopen(gauge_file, "rb");
  if (!gfile) {
    std::cerr << "Failed to open gauge file: " << gauge_file << std::endl;
    endQuda();
    return 1;
  }

  std::vector<std::vector<double>> h_gauge(4, std::vector<double>(V * 18));
  void *h_gauge_ptrs[4];
  for (int d = 0; d < 4; d++) {
    size_t read_bytes = fread(h_gauge[d].data(), sizeof(double), V * 18, gfile);
    if (read_bytes != (size_t)(V * 18)) {
      fprintf(stderr, "Error reading gauge data for dir %d\n", d);
      fclose(gfile);
      endQuda();
      return 1;
    }
    h_gauge_ptrs[d] = h_gauge[d].data();
  }
  fclose(gfile);

  // NOTE: APBC (flipping t=7 temporal links) has NO effect on the 7-step forward
  // NRQCD propagator from t=0 to t=7 because the t=7 temporal link is never
  // accessed during propagation (only U_t at t=0..t=6 are used in the backward gather).

  // ── Unit-gauge diagnostic ─────────────────────────────────────────────────────
  // With U_mu(x) = identity for all x,mu, the spatial Laplacian becomes purely real
  // and the result should match Chroma exactly (no FP accumulation from gauge links).
  // If this doesn't match, there is a logic/convention error; if it does, the
  // differences in the physical gauge case are due to FP accumulation on GPU.
  {
    std::vector<std::vector<double>> h_unit_gauge(4, std::vector<double>(V * 18, 0.0));
    void *h_unit_ptrs[4];
    for (int d = 0; d < 4; d++) {
      for (int site = 0; site < V; site++) {
        // Identity: U[row][col] = delta(row, col) → real part = 1 for diagonal, rest 0
        for (int c = 0; c < 3; c++)
          h_unit_gauge[d][site * 18 + c * 3 * 2 + c * 2 + 0] = 1.0;  // real diagonal
      }
      h_unit_ptrs[d] = h_unit_gauge[d].data();
    }
    loadGaugeQuda(h_unit_ptrs, &gauge_param);

    QudaInvertParam unit_inv_param = newQudaInvertParam();
    unit_inv_param.cpu_prec = QUDA_DOUBLE_PRECISION;
    unit_inv_param.cuda_prec = QUDA_DOUBLE_PRECISION;
    unit_inv_param.dirac_order = QUDA_DIRAC_ORDER;
    unit_inv_param.gamma_basis = QUDA_UKQCD_GAMMA_BASIS;

    QudaNRQCDParam unit_param = newQudaNRQCDParam();
    unit_param.mass = 2.8;
    unit_param.u0 = 1.0;
    unit_param.stability = 2;
    unit_param.t_dir = 3;
    unit_param.symmetric = 1;
    unit_param.source_time = 0;
    unit_param.c1 = 0.0; unit_param.c4 = 0.0; unit_param.c5 = 0.0; unit_param.c6 = 0.0;

    std::vector<double> h_src_u(V * 24, 0.0);
    std::vector<double> h_out_u(V * 24, 0.0);
    // Point source at (0,0,0,0): even parity, cb_site=0 => quda_site=0
    h_src_u[0 * 24 + 0 * 6 + 0 * 2 + 0] = 1.0;  // spin=0, color=0, re=1
    nrqcdPropagatorQuda(h_out_u.data(), h_src_u.data(), &unit_param, &unit_inv_param);

    // With U=1, u0=1, mass=2.8, n=2, symmetric:
    // Kinetic stability: inv = 1/(2*2*2.8)=1/11.2; Delta2 of delta-source:
    //   at (0,0,0,0): -6; at neighbors: +1 each (from 6 neighbors)
    // After two stability steps, then U_t†=1 transport, then two more stability steps.
    // The result should be EXACTLY computable (all rational arithmetic with U=1).
    std::cout << "\n── Unit-gauge baseline (U=1, no corrections) ──" << std::endl;
    std::cout << "  (src_spin=0, src_color=0, sink_spin=0, sink_color=0)" << std::endl;
    for (int t = 0; t < lt; t++) {
      for (int z = 0; z < lz; z++) for (int y = 0; y < ly; y++) for (int x = 0; x < lx; x++) {
        int par = (x+y+z+t)%2, fs = x+lx*(y+ly*(z+lz*t)), cb = fs/2;
        int qs = par*(V/2)+cb;
        double re = h_out_u[qs*24+0*6+0*2+0];
        double im = h_out_u[qs*24+0*6+0*2+1];
        if (std::abs(re) > 1e-10 || std::abs(im) > 1e-10)
          printf("  t=%d (%d,%d,%d): re=%.10e im=%.10e\n", t,x,y,z,re,im);
      }
    }
  }
  // ──────────────────────────────────────────────────────────────────────────────

  loadGaugeQuda(h_gauge_ptrs, &gauge_param);

  // Setup NRQCD params & Invert params
  QudaInvertParam inv_param = newQudaInvertParam();
  inv_param.cpu_prec = QUDA_DOUBLE_PRECISION;
  inv_param.cuda_prec = QUDA_DOUBLE_PRECISION;
  inv_param.dirac_order = QUDA_DIRAC_ORDER;
  inv_param.gamma_basis = QUDA_UKQCD_GAMMA_BASIS;

  struct TestCase {
    std::string name;
    double c1, c4, c5, c6;
    std::string bin_path;
  };

  std::vector<TestCase> cases = {
    {"baseline", 0.0, 0.0, 0.0, 0.0, "/home/tanishks/chroma_laph_suite/verification/nrqcd/chroma_improvement_baseline_fortran_layout.bin"},
    {"c1",       1.0, 0.0, 0.0, 0.0, "/home/tanishks/chroma_laph_suite/verification/nrqcd/chroma_improvement_c1_fortran_layout.bin"},
    {"c4",       0.0, 1.0, 0.0, 0.0, "/home/tanishks/chroma_laph_suite/verification/nrqcd/chroma_improvement_c4_fortran_layout.bin"},
    {"c5",       0.0, 0.0, 1.0, 0.0, "/home/tanishks/chroma_laph_suite/verification/nrqcd/chroma_improvement_c5_fortran_layout.bin"},
    {"c6",       0.0, 0.0, 0.0, 1.0, "/home/tanishks/chroma_laph_suite/verification/nrqcd/chroma_improvement_c6_fortran_layout.bin"},
    {"all",      1.0, 1.0, 1.0, 1.0, "/home/tanishks/chroma_laph_suite/verification/nrqcd/chroma_improvement_all_fortran_layout.bin"}
  };

  std::cout << "\n========================================================" << std::endl;
  std::cout << "  QUDA vs Chroma NRQCD Multi-Term Precision Comparison  " << std::endl;
  std::cout << "========================================================" << std::endl;

  for (const auto &tc : cases) {
    QudaNRQCDParam nrqcd_param = newQudaNRQCDParam();
    nrqcd_param.mass = 2.8;
    nrqcd_param.u0 = 1.0;
    nrqcd_param.stability = 2;
    nrqcd_param.t_dir = 3;
    nrqcd_param.symmetric = 1;
    nrqcd_param.source_time = 0;
    nrqcd_param.c1 = tc.c1;
    nrqcd_param.c4 = 0.5 * tc.c4; // QUDA's Fmunu has a factor of 2 relative to Chroma's taproj
    nrqcd_param.c5 = tc.c5;
    nrqcd_param.c6 = tc.c6;

    // QUDA spin-color fields: V * 4 * 3 * 2 doubles = V * 24 doubles
    std::vector<double> h_source(V * 24, 0.0);
    std::vector<double> h_out(V * 24, 0.0);

    // Read Chroma reference binary
    std::ifstream bin_file(tc.bin_path, std::ios::binary);
    if (!bin_file) {
      std::cerr << "Failed to open Chroma ref binary: " << tc.bin_path << std::endl;
      continue;
    }

    std::vector<double> chroma_ref(4 * 3 * 2 * 4 * 3 * lt * lz * ly * lx);
    for (size_t i = 0; i < chroma_ref.size(); i++) {
      chroma_ref[i] = readBigEndianDouble(bin_file);
    }
    bin_file.close();

    // Propagator array for QUDA: 4 src_spins x 3 src_colors
    // Fortran layout: src_spin(4), src_color(3), reim(2), sink_spin(4), sink_color(3), t(8), z(4), y(4), x(4)
    std::vector<double> quda_full_prop(4 * 3 * 2 * 4 * 3 * lt * lz * ly * lx, 0.0);

    for (int src_spin = 0; src_spin < 2; src_spin++) { // Chroma test used upper 2 spins
      for (int src_color = 0; src_color < 3; src_color++) {
        std::fill(h_source.begin(), h_source.end(), 0.0);
        std::fill(h_out.begin(), h_out.end(), 0.0);

        // Point source at x=0, y=0, z=0, t=0 (parity=0, cb_site=0)
        int src_parity = (0 + 0 + 0 + 0) % 2;
        int src_cb_site = (((0 * lt + 0) * lz + 0) * ly + 0) / 2;
        int src_site = src_parity * (V / 2) + src_cb_site;
        h_source[src_site * 24 + src_spin * 6 + src_color * 2 + 0] = 1.0;

        nrqcdPropagatorQuda(h_out.data(), h_source.data(), &nrqcd_param, &inv_param);

        // Pack into Fortran layout array for direct comparison with Chroma
        for (int sink_spin = 0; sink_spin < 4; sink_spin++) {
          for (int sink_color = 0; sink_color < 3; sink_color++) {
            for (int t = 0; t < lt; t++) {
              for (int z = 0; z < lz; z++) {
                for (int y = 0; y < ly; y++) {
                  for (int x = 0; x < lx; x++) {
                    int parity = (x + y + z + t) % 2;
                    int full_site = ((t * lz + z) * ly + y) * lx + x;
                    int cb_site = full_site / 2;
                    int quda_site = parity * (V / 2) + cb_site;

                    double re = h_out[quda_site * 24 + sink_spin * 6 + sink_color * 2 + 0];
                    double im = h_out[quda_site * 24 + sink_spin * 6 + sink_color * 2 + 1];

                    size_t idx_re = (((((((src_spin * 3 + src_color) * 2 + 0) * 4 + sink_spin) * 3 + sink_color) * lt + t) * lz + z) * ly + y) * lx + x;
                    size_t idx_im = (((((((src_spin * 3 + src_color) * 2 + 1) * 4 + sink_spin) * 3 + sink_color) * lt + t) * lz + z) * ly + y) * lx + x;

                    quda_full_prop[idx_re] = re;
                    quda_full_prop[idx_im] = im;
                  }
                }
              }
            }
          }
        }
      }
    }

    // Compute max abs difference and RMS difference against Chroma reference
    double max_diff = 0.0;
    double sum_sq_diff = 0.0;
    size_t count = 0;
    size_t max_idx = 0;

    for (size_t i = 0; i < quda_full_prop.size(); i++) {
      double diff = std::abs(quda_full_prop[i] - chroma_ref[i]);
      if (diff > max_diff) {
        max_diff = diff;
        max_idx = i;
      }
      sum_sq_diff += diff * diff;
      count++;
    }

    double rms_diff = std::sqrt(sum_sq_diff / count);

    printf("Case %-10s | Max Abs Diff: %.16e | RMS Diff: %.16e\n",
           tc.name.c_str(), max_diff, rms_diff);

    if (tc.name == "baseline") {
      FILE *fp = fopen("/home/tanishks/chroma_laph_suite/verification/nrqcd/quda_baseline_prop.bin", "wb");
      if (fp) {
        // Write in big-endian double to match fortran/chroma dumps
        for (double v : quda_full_prop) {
          uint64_t u;
          std::memcpy(&u, &v, sizeof(double));
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
          u = __builtin_bswap64(u);
#endif
          fwrite(&u, sizeof(u), 1, fp);
        }
        fclose(fp);
        printf("  Saved quda_baseline_prop.bin\n");
      }
    }

    if (tc.name == "baseline") {
      printf("\nDetailed comparison for 'baseline' (site values at t=0..7, src_spin=0, src_color=0):\n");
      for (int t = 0; t < lt; t++) {
        size_t idx = (((((((0 * 3 + 0) * 2 + 0) * 4 + 0) * 3 + 0) * lt + t) * lz + 0) * ly + 0) * lx + 0;
        printf("  t=%d | QUDA: %18.10e | Chroma: %18.10e | Diff: %18.10e\n",
               t, quda_full_prop[idx], chroma_ref[idx], quda_full_prop[idx] - chroma_ref[idx]);
      }
      printf("\n");
    }
  }

  std::cout << "========================================================\n" << std::endl;

  freeGaugeQuda();
  endQuda();
  return 0;
}
