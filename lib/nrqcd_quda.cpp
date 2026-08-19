#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include <blas_quda.h>
#include <clover_field.h>
#include <color_spinor_field.h>
#include <comm_quda.h>
#include <dslash_quda.h>
#include <gauge_field.h>
#include <gauge_tools.h>
#include <quda.h>
#include <quda_internal.h>
#include <timer.h>

namespace quda
{

  GaugeField *getResidentGauge();
  void applyNRQCDC4(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                    const GaugeField &field_strength);

  QudaNRQCDParam makeNRQCDParam(void)
  {
    QudaNRQCDParam param = {};
    param.struct_size = sizeof(param);
    param.mass = 1.0;
    param.u0 = 1.0;
    param.stability = 2;
    param.t_dir = 3;
    param.symmetric = 1;
    return param;
  }

  namespace
  {
    static std::unique_ptr<GaugeField> cached_field_strength;
    static const GaugeField *cached_gauge_ptr = nullptr;
    static QudaPrecision cached_gauge_prec = QUDA_INVALID_PRECISION;

    const GaugeField *getNRQCDFieldStrength(const GaugeField &gauge, double c4)
    {
      if (c4 == 0.0) return nullptr;
      if (!cached_field_strength || cached_gauge_ptr != &gauge || cached_gauge_prec != gauge.Precision()) {
        GaugeFieldParam tensor_param(gauge.X(), gauge.Precision(), QUDA_RECONSTRUCT_NO, 0,
                                     QUDA_TENSOR_GEOMETRY, QUDA_GHOST_EXCHANGE_NO);
        tensor_param.location = QUDA_CUDA_FIELD_LOCATION;
        tensor_param.setPrecision(gauge.Precision(), true);
        cached_field_strength = std::make_unique<GaugeField>(tensor_param);
        computeFmunu(*cached_field_strength, gauge);
        cached_gauge_ptr = &gauge;
        cached_gauge_prec = gauge.Precision();
      }
      return cached_field_strength.get();
    }

    void setComms(int comm_dim[4], int direction)
    {
      for (int d = 0; d < 4; ++d) comm_dim[d] = 0;
      comm_dim[direction] = comm_dim_partitioned(direction);
    }

    void applySpatialLaplacian(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                               const GaugeField &gauge, double u0, TimeProfile &profile)
    {
      int comm_dim[4];
      setComms(comm_dim, 3);
      comm_dim[3] = 0;

      ApplyLaplace(out, in, gauge, 3, 1.0 / u0, -6.0, in,
                   QUDA_INVALID_PARITY, comm_dim, profile);
    }

    void applyDirectionalLaplacian(cvector_ref<ColorSpinorField> &out, cvector_ref<ColorSpinorField> &transport,
                                   cvector_ref<const ColorSpinorField> &in, const GaugeField &gauge,
                                   int direction, double u0, TimeProfile &profile)
    {
      int comm_dim[4];
      setComms(comm_dim, direction);

      blas::zero(out);
      ApplyCovDev(out, in, gauge, direction, QUDA_INVALID_PARITY, false,
                  comm_dim, profile);
      blas::zero(transport);
      ApplyCovDev(transport, in, gauge, direction + 4, QUDA_INVALID_PARITY, false,
                  comm_dim, profile);
      blas::xpy(transport, out);
      blas::ax(Complex(1.0 / u0), out);
      blas::axpy(-2.0, in, out);
    }

    void applySpatialDeltaFourth(cvector_ref<ColorSpinorField> &out, cvector_ref<ColorSpinorField> &deriv,
                                 cvector_ref<ColorSpinorField> &second, cvector_ref<ColorSpinorField> &transport,
                                 cvector_ref<const ColorSpinorField> &in, const GaugeField &gauge,
                                 double u0,
                                 TimeProfile &profile)
    {
      blas::zero(out);
      for (int direction = 0; direction < 3; ++direction) {
        applyDirectionalLaplacian(deriv, transport, in, gauge, direction, u0, profile);
        applyDirectionalLaplacian(second, transport, deriv, gauge, direction, u0, profile);
        blas::axpy(1.0, second, out);
      }
    }

    void applyKineticStability(cvector_ref<ColorSpinorField> &psi, cvector_ref<ColorSpinorField> &laplacian,
                               const GaugeField &gauge, const QudaNRQCDParam &param,
                               TimeProfile &profile)
    {
      const double inv_stability = 1.0 / (param.symmetric ? 2.0 * param.stability : param.stability);
      for (int iteration = 0; iteration < param.stability; ++iteration) {
        applySpatialLaplacian(laplacian, psi, gauge, param.u0, profile);
        blas::axpy(inv_stability / (2.0 * param.mass), laplacian, psi);
      }
    }

    void applyDeltaHamiltonian(cvector_ref<ColorSpinorField> &psi, cvector_ref<ColorSpinorField> &correction,
                               cvector_ref<ColorSpinorField> &laplacian, cvector_ref<ColorSpinorField> &work,
                               cvector_ref<ColorSpinorField> &work2, cvector_ref<ColorSpinorField> &work3,
                               const GaugeField &gauge, const GaugeField *field_strength,
                               const QudaNRQCDParam &param, TimeProfile &profile)
    {
      const bool has_c1 = param.c1 != 0.0;
      const bool has_c4 = param.c4 != 0.0;
      const bool has_c5 = param.c5 != 0.0;
      const bool has_c6 = param.c6 != 0.0;
      if (!has_c1 && !has_c4 && !has_c5 && !has_c6) return;

      blas::zero(correction);
      if (has_c1 || has_c6) {
        applySpatialLaplacian(laplacian, psi, gauge, param.u0, profile);
        applySpatialLaplacian(work, laplacian, gauge, param.u0, profile);
        const double mass2 = param.mass * param.mass;
        const double mass3 = mass2 * param.mass;
        const double coefficient = -param.c1 / (8.0 * mass3)
          - param.c6 / (16.0 * param.stability * mass2);
        blas::axpy(coefficient, work, correction);
      }

      if (has_c5) {
        applySpatialDeltaFourth(work, laplacian, work2, work3, psi, gauge, param.u0, profile);
        blas::axpy(param.c5 / (24.0 * param.mass), work, correction);
      }

      if (has_c4) {
        if (field_strength == nullptr) errorQuda("NRQCD c4 requested without field strength");
        applyNRQCDC4(work, psi, *field_strength);
        blas::axpy(param.c4 / (2.0 * param.mass), work, correction);
      }

      blas::mxpy(correction, psi);
    }

    void applyTimeTransport(cvector_ref<ColorSpinorField> &next, cvector_ref<const ColorSpinorField> &current,
                            const GaugeField &gauge, int t_dir, TimeProfile &profile)
    {
      int comm_dim[4];
      setComms(comm_dim, t_dir);

      blas::zero(next);
      ApplyCovDev(next, current, gauge, t_dir + 4, QUDA_INVALID_PARITY, true,
                  comm_dim, profile);
    }
  }

  void nrqcdPropagatorMultiSrcQudaImpl(void **hp_out, void **hp_source, int num_src,
                                       QudaNRQCDParam *nrqcd_param, QudaInvertParam *inv_param)
  {
    if (nrqcd_param == nullptr || inv_param == nullptr) errorQuda("NRQCD parameters cannot be null");
    if (hp_out == nullptr || hp_source == nullptr) errorQuda("NRQCD host field arrays cannot be null");
    if (num_src <= 0) errorQuda("Invalid num_src: %d", num_src);

    GaugeField *gauge = getResidentGauge();
    if (gauge == nullptr) errorQuda("NRQCD evolution requires a resident gauge field");
    if (nrqcd_param->struct_size != 0 && nrqcd_param->struct_size != sizeof(QudaNRQCDParam))
      errorQuda("Invalid QudaNRQCDParam size");
    if (nrqcd_param->mass <= 0.0) errorQuda("NRQCD mass must be positive");
    if (nrqcd_param->u0 <= 0.0) errorQuda("NRQCD u0 must be positive");
    if (nrqcd_param->stability < 1) errorQuda("NRQCD stability must be positive");
    if (nrqcd_param->t_dir != 3) errorQuda("NRQCD currently requires t_dir=3");

    QudaInvertParam spinor_param = *inv_param;
    spinor_param.dslash_type = QUDA_WILSON_DSLASH;
    spinor_param.dirac_order = QUDA_DIRAC_ORDER;
    spinor_param.solution_type = QUDA_MAT_SOLUTION;
    spinor_param.struct_size = sizeof(spinor_param);
    if (spinor_param.cuda_prec != gauge->Precision())
      errorQuda("NRQCD spinor precision %d does not match resident gauge precision %d",
                spinor_param.cuda_prec, gauge->Precision());

    ColorSpinorParam cpu_param(nullptr, spinor_param, gauge->X(), false, QUDA_CPU_FIELD_LOCATION);
    ColorSpinorParam device_param(cpu_param, spinor_param, QUDA_CUDA_FIELD_LOCATION);
    device_param.create = QUDA_NULL_FIELD_CREATE;

    std::vector<ColorSpinorField> current;
    std::vector<ColorSpinorField> next;
    std::vector<ColorSpinorField> result;
    std::vector<ColorSpinorField> laplacian;
    std::vector<ColorSpinorField> correction;
    std::vector<ColorSpinorField> work;
    std::vector<ColorSpinorField> work2;
    std::vector<ColorSpinorField> work3;

    current.reserve(num_src);
    next.reserve(num_src);
    result.reserve(num_src);
    laplacian.reserve(num_src);
    correction.reserve(num_src);
    work.reserve(num_src);
    work2.reserve(num_src);
    work3.reserve(num_src);

    for (int i = 0; i < num_src; i++) {
      cpu_param.v = hp_source[i];
      ColorSpinorField src_h(cpu_param);
      current.emplace_back(device_param);
      current.back() = src_h;

      device_param.create = QUDA_ZERO_FIELD_CREATE;
      next.emplace_back(device_param);
      result.emplace_back(device_param);
      laplacian.emplace_back(device_param);
      correction.emplace_back(device_param);
      work.emplace_back(device_param);
      work2.emplace_back(device_param);
      work3.emplace_back(device_param);
      device_param.create = QUDA_NULL_FIELD_CREATE;
    }

    const GaugeField *field_strength = getNRQCDFieldStrength(*gauge, nrqcd_param->c4);

    TimeProfile profile("NRQCD");
    blas::zero(result);
    blas::xpy(current, result);

    const int time_extent = gauge->X()[3] * comm_dim_global(nrqcd_param->t_dir);
    const int source_time = ((nrqcd_param->source_time % time_extent) + time_extent) % time_extent;
    (void)source_time;

    for (int step = 0; step < time_extent - 1; ++step) {
      applyDeltaHamiltonian(current, correction, laplacian, work, work2, work3,
                            *gauge, field_strength, *nrqcd_param, profile);
      applyKineticStability(current, laplacian, *gauge, *nrqcd_param, profile);
      applyTimeTransport(next, current, *gauge, nrqcd_param->t_dir, profile);
      blas::ax(Complex(1.0 / nrqcd_param->u0), next);
      if (nrqcd_param->symmetric)
        applyKineticStability(next, laplacian, *gauge, *nrqcd_param, profile);
      blas::xpy(next, result);
      std::swap(current, next);
    }

    for (int i = 0; i < num_src; i++) {
      cpu_param.v = hp_out[i];
      ColorSpinorField res_h(cpu_param);
      res_h = result[i];
    }
  }

} // namespace quda

QudaNRQCDParam newQudaNRQCDParam(void)
{
  return quda::makeNRQCDParam();
}

void nrqcdPropagatorQuda(void *h_out, const void *h_source, QudaNRQCDParam *nrqcd_param,
                         QudaInvertParam *inv_param)
{
  void *hp_out[1] = {h_out};
  void *hp_source[1] = {const_cast<void *>(h_source)};
  quda::nrqcdPropagatorMultiSrcQudaImpl(hp_out, hp_source, 1, nrqcd_param, inv_param);
}

void nrqcdPropagatorMultiSrcQuda(void **hp_out, void **hp_source, QudaNRQCDParam *nrqcd_param,
                                 QudaInvertParam *inv_param)
{
  int num_src = (inv_param && inv_param->num_src > 0) ? inv_param->num_src : 1;
  quda::nrqcdPropagatorMultiSrcQudaImpl(hp_out, hp_source, num_src, nrqcd_param, inv_param);
}

