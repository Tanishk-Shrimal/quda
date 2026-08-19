#include <instantiate_dslash.h>

/**
   This is the Wilson-clover preconditioned linear operator
*/

namespace quda
{

  template <typename Float, int nColor, typename DDArg, QudaReconstructType recon>
  struct WilsonCloverPreconditionedApply {
    template <bool distance_pc>
    WilsonCloverPreconditionedApply(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                    cvector_ref<const ColorSpinorField> &x, const GaugeField &U, const CloverField &A,
                                    double a, double alpha0, int t0, int parity, bool dagger, const int *comm_override,
                                    DistanceType<distance_pc>, TimeProfile &profile, double spatial_hopping,
                                       double spatial_wilson, double temporal_wilson);
  };

  template <typename Float, int nColor, typename DDArg, QudaReconstructType recon>
  struct WilsonCloverPreconditionedRHQApply {
    template <bool distance_pc>
    WilsonCloverPreconditionedRHQApply(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                       cvector_ref<const ColorSpinorField> &x, const GaugeField &U, const CloverField &A,
                                       double a, double alpha0, int t0, int parity, bool dagger,
                                       const int *comm_override, DistanceType<distance_pc>, TimeProfile &profile,
                                       double spatial_hopping, double spatial_wilson, double temporal_wilson);
  };

  // Apply the preconditioned Wilson-clover operator
  // out(x) = M*in = a * A(x)^{-1} (\sum_mu U_{-\mu}(x)in(x+mu) + U^\dagger_mu(x-mu)in(x-mu))
  // Uses the kappa normalization for the Wilson operator.
  void ApplyWilsonCloverPreconditioned(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                       const GaugeField &U, const CloverField &A, double a,
                                       cvector_ref<const ColorSpinorField> &x, int parity, bool dagger,
                                       const int *comm_override, TimeProfile &profile, double spatial_hopping,
                                       double spatial_wilson, double temporal_wilson)
  {
    if constexpr (is_enabled<QUDA_CLOVER_WILSON_DSLASH>()) {
      auto dummy = DistanceType<false>();
      if (spatial_wilson == spatial_hopping && temporal_wilson == 1.0)
        instantiate<WilsonCloverPreconditionedApply>(out, in, x, U, A, a, 0.0, -1, parity, dagger, comm_override, dummy,
                                                     profile, spatial_hopping, spatial_wilson, temporal_wilson);
      else
        instantiate<WilsonCloverPreconditionedRHQApply>(out, in, x, U, A, a, 0.0, -1, parity, dagger, comm_override,
                                                        dummy, profile, spatial_hopping, spatial_wilson, temporal_wilson);
    } else {
      errorQuda("Wilson-clover operator has not been built");
    }
  }

} // namespace quda
