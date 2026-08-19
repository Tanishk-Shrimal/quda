#include <color_spinor_field.h>
#include <color_spinor_field_order.h>
#include <color_spinor.h>
#include <gauge_field.h>
#include <gauge_field_order.h>
#include <kernel.h>
#include <kernels/field_strength_tensor.cuh>
#include <tunable_nd.h>

namespace quda
{

  template <typename Float> struct NRQCDC4Arg : kernel_param<>
  {
    using real = typename mapper<Float>::type;
    using Spinor = typename colorspinor_mapper<Float, 4, 3, false, false, true>::type;
    using Tensor = typename gauge_mapper<Float, QUDA_RECONSTRUCT_NO>::type;

    Spinor out;
    Spinor in;
    Tensor field_strength;

    NRQCDC4Arg(ColorSpinorField &out, const ColorSpinorField &in, const GaugeField &field_strength) :
      kernel_param(dim3(out.VolumeCB(), out.SiteSubset(), 1)),
      out(out),
      in(in),
      field_strength(field_strength)
    {
    }
  };

  template <typename Arg> struct NRQCDC4Apply
  {
    const Arg &arg;

    constexpr NRQCDC4Apply(const Arg &arg) : arg(arg) { }

    static constexpr const char *filename() { return KERNEL_FILE; }

    __device__ __host__ inline void operator()(int x_cb, int parity)
    {
      using real = typename Arg::real;
      using Vector = ColorSpinor<real, 3, 4>;
      using Link = Matrix<complex<real>, 3>;

      const Vector source = arg.in(x_cb, parity);
      Link F10 = arg.field_strength(0, x_cb, parity);
      Link F20 = arg.field_strength(1, x_cb, parity);
      Link F21 = arg.field_strength(2, x_cb, parity);

      // Chroma taproj: subtract (1/3) * Tr(F) * I
      const complex<real> inv3 = static_cast<real>(1.0 / 3.0);
      const complex<real> tr10 = (F10(0, 0) + F10(1, 1) + F10(2, 2)) * inv3;
      const complex<real> tr20 = (F20(0, 0) + F20(1, 1) + F20(2, 2)) * inv3;
      const complex<real> tr21 = (F21(0, 0) + F21(1, 1) + F21(2, 2)) * inv3;
      F10(0, 0) -= tr10; F10(1, 1) -= tr10; F10(2, 2) -= tr10;
      F20(0, 0) -= tr20; F20(1, 1) -= tr20; F20(2, 2) -= tr20;
      F21(0, 0) -= tr21; F21(1, 1) -= tr21; F21(2, 2) -= tr21;

      Vector source_copy = source;

      const Vector term21 = F21 * source_copy.gamma(2).gamma(1);
      const Vector term20 = F20 * source_copy.gamma(0).gamma(2);
      const Vector term10 = F10 * source_copy.gamma(1).gamma(0);

      Vector result = term21 + static_cast<real>(-1.0) * term20 + term10;
      arg.out(x_cb, parity) = result;
    }
  };

  template <typename Float> class NRQCDC4Kernel : TunableKernel2D
  {
    NRQCDC4Arg<Float> arg;
    const ColorSpinorField &out_field;
    const ColorSpinorField &in_field;
    const GaugeField &field_strength;
    unsigned int minThreads() const override { return out_field.VolumeCB(); }

  public:
    NRQCDC4Kernel(ColorSpinorField &out, const ColorSpinorField &in, const GaugeField &field_strength) :
      TunableKernel2D(out, out.SiteSubset()),
      arg(out, in, field_strength),
      out_field(out),
      in_field(in),
      field_strength(field_strength)
    {
      apply(device::get_default_stream());
    }

    void apply(const qudaStream_t &stream)
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
      launch<NRQCDC4Apply>(tp, stream, arg);
    }

    long long flops() const { return 0; }
    long long bytes() const { return out_field.Bytes() + in_field.Bytes() + field_strength.Bytes(); }
  };

  void applyNRQCDC4(ColorSpinorField &out, const ColorSpinorField &in, const GaugeField &field_strength)
  {
    if (out.Nspin() != 4 || in.Nspin() != 4)
      errorQuda("NRQCD c4 term requires four-spin ColorSpinorFields");
    if (out.Ncolor() != 3 || in.Ncolor() != 3)
      errorQuda("NRQCD c4 term requires three colors");
    if (field_strength.Geometry() != QUDA_TENSOR_GEOMETRY)
      errorQuda("NRQCD c4 term requires a field-strength tensor");
    checkPrecision(out, in);
    checkPrecision(out, field_strength);
    checkNative(out, in);
    checkNative(out, field_strength);

    if (out.Precision() == QUDA_DOUBLE_PRECISION) {
      NRQCDC4Kernel<double>(out, in, field_strength);
    } else if (out.Precision() == QUDA_SINGLE_PRECISION) {
      NRQCDC4Kernel<float>(out, in, field_strength);
    } else {
      errorQuda("NRQCD c4 term supports only double and single precision");
    }
  }

  void applyNRQCDC4(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                    const GaugeField &field_strength)
  {
    if (out.size() != in.size()) errorQuda("out size %lu and in size %lu do not match", out.size(), in.size());
    for (auto i = 0u; i < out.size(); i++) {
      applyNRQCDC4(out[i], in[i], field_strength);
    }
  }

} // namespace quda
