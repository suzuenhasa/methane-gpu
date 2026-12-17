#pragma once
// ============================================================================
// Small-Area Uniform-Background Empirical XCH4 Albedo Bias Correction (v1)
// Fitted on N=218777 snow-free pixels across 1353 uniform 1.5x1.5 deg boxes (6 multi-season orbits).
// Zero TCCON and zero SRON L2 input used in fit; anchored to f_alb(0.20) = 0.
// Applied as: xch4_bias_corrected = xch4_raw - f_alb(alb_swir).
// Raw physics output xch4_raw is always preserved unmodified.
// ============================================================================

namespace ch4_bc {
static constexpr int N_ALB_KNOTS = 8;

static constexpr float ALB_KNOTS[N_ALB_KNOTS] = {
    0.0500f, 0.0800f, 0.1100f, 0.1500f, 0.2000f, 0.2700f, 0.3600f, 0.4800f
};
static constexpr float ALB_BIAS_PPB[N_ALB_KNOTS] = {
    -15.6167f, -3.8389f, -2.2506f, -1.9773f, +0.0000f, +5.8150f, +13.0887f, +20.8697f
};

inline float eval_alb_bias_ppb(float alb_swir) {
    if (alb_swir <= ALB_KNOTS[0]) return ALB_BIAS_PPB[0];
    if (alb_swir >= ALB_KNOTS[N_ALB_KNOTS - 1]) return ALB_BIAS_PPB[N_ALB_KNOTS - 1];
    for (int k = 0; k < N_ALB_KNOTS - 1; ++k) {
        if (alb_swir <= ALB_KNOTS[k + 1]) {
            float t = (alb_swir - ALB_KNOTS[k]) / (ALB_KNOTS[k + 1] - ALB_KNOTS[k]);
            return ALB_BIAS_PPB[k] + t * (ALB_BIAS_PPB[k + 1] - ALB_BIAS_PPB[k]);
        }
    }
    return ALB_BIAS_PPB[N_ALB_KNOTS - 1];
}

inline float apply_bias_correction(float xch4_raw, float alb_swir) {
    return xch4_raw - eval_alb_bias_ppb(alb_swir);
}
} // namespace ch4_bc
