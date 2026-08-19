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
  gauge_param.t_boundary = QUDA_ANTI_PERIODIC_T;  // Matches Chroma boundary = 1 1 1 -1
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


  loadGaugeQuda(h_gauge_ptrs, &gauge_param);

    // Setup Invert params for Clover
    QudaInvertParam inv_param = newQudaInvertParam();
    inv_param.cpu_prec = QUDA_DOUBLE_PRECISION;
    inv_param.cuda_prec = QUDA_DOUBLE_PRECISION;
    inv_param.clover_cpu_prec = QUDA_DOUBLE_PRECISION;
    inv_param.clover_cuda_prec = QUDA_DOUBLE_PRECISION;
    inv_param.clover_location = QUDA_CUDA_FIELD_LOCATION;
    inv_param.clover_order = QUDA_NATIVE_CLOVER_ORDER;
    inv_param.dirac_order = QUDA_DIRAC_ORDER;
    inv_param.gamma_basis = QUDA_DIRAC_PAULI_GAMMA_BASIS;
    inv_param.dslash_type = QUDA_CLOVER_WILSON_DSLASH;
    inv_param.inv_type = QUDA_CG_INVERTER;
    inv_param.solution_type = QUDA_MAT_SOLUTION;
    inv_param.solve_type = QUDA_DIRECT_SOLVE;
    inv_param.matpc_type = QUDA_MATPC_EVEN_EVEN;
    inv_param.mass_normalization = QUDA_MASS_NORMALIZATION;
    inv_param.dagger = QUDA_DAG_NO;
    // Chroma params: Mass=-0.05, xi_0=2.5, nu=1.2, clovCoeffR=1.25, clovCoeffT=0.95
    // Chroma: diag_mass = 1 + (Nd-1)*(nu/xi_0) + Mass = 1 + 3*0.48 - 0.05 = 2.39
    //         kappa_Chroma = 1/(2*diag_mass) = 1/4.78
    const double xi_0 = 2.5, nu = 1.2;
    const double diag_mass = 1.0 + 3.0*(nu/xi_0) + (-0.05); // = 2.39
    const double kappa_eff = 1.0 / (2.0 * diag_mass);         // = 0.2092
    const double spatial_hopping = nu / xi_0;                 // = 0.48
    const double clovCoeffR = 1.25 / xi_0;                    // = 0.5
    const double clovCoeffT = 0.95;                           // = 0.95
    inv_param.kappa          = kappa_eff;
    inv_param.nu             = spatial_hopping;
    inv_param.clover_coeff   = kappa_eff * clovCoeffR;
    inv_param.clover_coeff_B = kappa_eff * clovCoeffR;
    inv_param.clover_coeff_E = kappa_eff * clovCoeffT;
    inv_param.compute_clover = 1;
    inv_param.compute_clover_inverse = 1;
    inv_param.return_clover = 0;
    inv_param.return_clover_inverse = 0;


    std::vector<double> h_source(V * 24, 0.0);
    std::vector<double> h_out(V * 24, 0.0);

    // Read Chroma reference binary
    std::string bin_path = "chroma_rhq_dump.bin";
    std::ifstream bin_file(bin_path, std::ios::binary);
    if (!bin_file) {
      std::cerr << "Failed to open Chroma ref binary: " << bin_path << std::endl;
      freeGaugeQuda();
      endQuda();
      return 1;
    }

    std::vector<double> chroma_ref(4 * 3 * 2 * 4 * 3 * lt * lz * ly * lx);
    for (size_t i = 0; i < chroma_ref.size(); i++) {
      chroma_ref[i] = readBigEndianDouble(bin_file);
    }
    bin_file.close();

    std::vector<double> quda_full_prop(4 * 3 * 2 * 4 * 3 * lt * lz * ly * lx, 0.0);

    // We use the propagator for src_spin=0, src_color=0 as the source for MatQuda
    int src_spin = 0;
    int src_color = 0;
    
    std::fill(h_source.begin(), h_source.end(), 0.0);
    std::fill(h_out.begin(), h_out.end(), 0.0);

    // Pack chroma_ref into h_source in QUDA layout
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

                            size_t idx_re = (((((((src_spin * 3 + src_color) * 2 + 0) * 4 + sink_spin) * 3 + sink_color) * lt + t) * lz + z) * ly + y) * lx + x;
                            size_t idx_im = (((((((src_spin * 3 + src_color) * 2 + 1) * 4 + sink_spin) * 3 + sink_color) * lt + t) * lz + z) * ly + y) * lx + x;

                            h_source[quda_site * 24 + sink_spin * 6 + sink_color * 2 + 0] = chroma_ref[idx_re];
                            h_source[quda_site * 24 + sink_spin * 6 + sink_color * 2 + 1] = chroma_ref[idx_im];
                        }
                    }
                }
            }
        }
    }

    // Load clover field (allocates cloverPrecise and computes it)
    loadCloverQuda(nullptr, nullptr, &inv_param);
    
    printf("\n--- QUDA Params ---\n");
    printf("kappa = %f\n", inv_param.kappa);
    printf("clover_coeff_E = %f\n", inv_param.clover_coeff_E);
    printf("clover_coeff_B = %f\n", inv_param.clover_coeff_B);
    printf("-------------------\n\n");

    // Apply Clover Dirac Operator to the Chroma propagator
    // If operators match, output should be exactly the point source!
    MatQuda(h_out.data(), h_source.data(), &inv_param);

    // Compute expected point source
    std::vector<double> expected_out(V * 24, 0.0);
    int src_parity = (0 + 0 + 0 + 0) % 2;
    int src_cb_site = (((0 * lt + 0) * lz + 0) * ly + 0) / 2;
    int src_site = src_parity * (V / 2) + src_cb_site;
    expected_out[src_site * 24 + src_spin * 6 + src_color * 2 + 0] = 1.0;

    // Compute max abs difference and RMS difference against expected point source
    double max_diff = 0.0;
    double sum_sq_diff = 0.0;
    size_t count = 0;
    size_t max_idx = 0;

    for (size_t i = 0; i < expected_out.size(); i++) {
      double diff = std::abs(h_out[i] - expected_out[i]);
      if (diff > max_diff) {
        max_diff = diff;
        max_idx = i;
      }
      sum_sq_diff += diff * diff;
      count++;
    }

    double rms_diff = std::sqrt(sum_sq_diff / count);

    printf("Comparison | Max Abs Diff: %.16e | RMS Diff: %.16e\n",
           max_diff, rms_diff);

    // Print values at origin
    printf("\nOrigin output (t=0, z=0, y=0, x=0, spin=%d, color=%d):\n", src_spin, src_color);
    printf("  QUDA computed: %.16e + i %.16e\n", h_out[src_site * 24 + src_spin * 6 + src_color * 2 + 0], h_out[src_site * 24 + src_spin * 6 + src_color * 2 + 1]);
    printf("  Expected:      %.16e + i %.16e\n", expected_out[src_site * 24 + src_spin * 6 + src_color * 2 + 0], expected_out[src_site * 24 + src_spin * 6 + src_color * 2 + 1]);


    FILE *fp = fopen("/home/tanishks/chroma_laph_suite/verification/rhq/quda_rhq_prop.bin", "wb");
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
      printf("  Saved quda_rhq_prop.bin\n");
    }

    printf("\nDetailed comparison (site values at t=0..7, src_spin=0, src_color=0):\n");
    for (int t = 0; t < lt; t++) {
      size_t idx = (((((((0 * 3 + 0) * 2 + 0) * 4 + 0) * 3 + 0) * lt + t) * lz + 0) * ly + 0) * lx + 0;
      printf("  t=%d | QUDA: %18.10e | Chroma: %18.10e | Diff: %18.10e\n",
             t, quda_full_prop[idx], chroma_ref[idx], quda_full_prop[idx] - chroma_ref[idx]);
    }
    printf("\n");

  std::cout << "========================================================\n" << std::endl;

  freeCloverQuda();
  freeGaugeQuda();
  endQuda();
  return 0;
}
