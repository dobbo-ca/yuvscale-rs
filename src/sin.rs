//! `sin` for the tap builder: a port of musl's `sin` (`sin.c`, `__sin.c`, `__cos.c`,
//! `__rem_pio2.c`; origin FreeBSD msun, from fdlibm: Copyright (C) 1993 by Sun Microsystems, Inc.;
//! see NOTICE for the notices). Only `+ - * /` on `f64`, so the result is the same on every target
//! and does not depend on the platform libm or on FMA contraction.
//!
//! The taps need `|x| <= 3 pi`. The reduction keeps musl's fast paths up to `9 pi / 4` and its
//! medium case above; musl's large-argument reduction (`|x| >= 2^20 pi / 2`) is not ported, and
//! such an argument goes through the medium case, which is less accurate there.

const S1: f64 = f64::from_bits(0xBFC5_5555_5555_5549);
const S2: f64 = f64::from_bits(0x3F81_1111_1110_F8A6);
const S3: f64 = f64::from_bits(0xBF2A_01A0_19C1_61D5);
const S4: f64 = f64::from_bits(0x3EC7_1DE3_57B1_FE7D);
const S5: f64 = f64::from_bits(0xBE5A_E5E6_8A2B_9CEB);
const S6: f64 = f64::from_bits(0x3DE5_D93A_5ACF_D57C);

const C1: f64 = f64::from_bits(0x3FA5_5555_5555_554C);
const C2: f64 = f64::from_bits(0xBF56_C16C_16C1_5177);
const C3: f64 = f64::from_bits(0x3EFA_01A0_19CB_1590);
const C4: f64 = f64::from_bits(0xBE92_7E4F_809C_52AD);
const C5: f64 = f64::from_bits(0x3E21_EE9E_BDB4_B1C4);
const C6: f64 = f64::from_bits(0xBDA8_FAE9_BE88_38D4);

const TO_INT: f64 = 1.5 / f64::EPSILON;
const PIO4: f64 = std::f64::consts::FRAC_PI_4;
/// 53 bits of 2/pi.
const INV_PIO2: f64 = f64::from_bits(0x3FE4_5F30_6DC9_C883);
/// First 33 bits of pi/2, and pi/2 - PIO2_1.
const PIO2_1: f64 = f64::from_bits(0x3FF9_21FB_5440_0000);
const PIO2_1T: f64 = f64::from_bits(0x3DD0_B461_1A62_6331);
/// Second 33 bits of pi/2, and pi/2 - (PIO2_1 + PIO2_2).
const PIO2_2: f64 = f64::from_bits(0x3DD0_B461_1A60_0000);
const PIO2_2T: f64 = f64::from_bits(0x3BA3_198A_2E03_7073);
/// Third 33 bits of pi/2, and pi/2 - (PIO2_1 + PIO2_2 + PIO2_3).
const PIO2_3: f64 = f64::from_bits(0x3BA3_198A_2E00_0000);
const PIO2_3T: f64 = f64::from_bits(0x397B_839A_2520_49C1);

/// The high word of `|x|`.
fn high(x: f64) -> u32 {
    (x.to_bits() >> 32) as u32 & 0x7fff_ffff
}

/// `sin(x)`, musl's `sin`.
pub(crate) fn sin(x: f64) -> f64 {
    let ix = high(x);
    if ix <= 0x3fe9_21fb {
        // |x| ~< pi/4
        if ix < 0x3e50_0000 {
            // |x| < 2^-26
            return x;
        }
        return k_sin(x, 0.0, false);
    }
    if ix >= 0x7ff0_0000 {
        return f64::NAN;
    }
    let (n, y0, y1) = rem_pio2(x, ix);
    match n & 3 {
        0 => k_sin(y0, y1, true),
        1 => k_cos(y0, y1),
        2 => -k_sin(y0, y1, true),
        _ => -k_cos(y0, y1),
    }
}

/// musl's `__sin`: sin on `[-pi/4, pi/4]`, `y` the tail of `x` when `tail`.
fn k_sin(x: f64, y: f64, tail: bool) -> f64 {
    let z = x * x;
    let w = z * z;
    let r = S2 + z * (S3 + z * S4) + z * w * (S5 + z * S6);
    let v = z * x;
    if tail {
        x - ((z * (0.5 * y - v * r) - y) - v * S1)
    } else {
        x + v * (S1 + z * r)
    }
}

/// musl's `__cos`: cos on `[-pi/4, pi/4]`, `y` the tail of `x`.
fn k_cos(x: f64, y: f64) -> f64 {
    let z = x * x;
    let w = z * z;
    let r = z * (C1 + z * (C2 + z * C3)) + w * w * (C4 + z * (C5 + z * C6));
    let hz = 0.5 * z;
    let w = 1.0 - hz;
    w + (((1.0 - w) - hz) + (z * r - x * y))
}

/// musl's `__rem_pio2` without the large-argument case: `(n, y0, y1)` with
/// `x = n pi/2 + y0 + y1`, `|y0 + y1| <= pi/4`. `ix` is `high(x)`, above `pi/4`.
fn rem_pio2(x: f64, ix: u32) -> (i32, f64, f64) {
    let neg = x.is_sign_negative();
    // x - k pi/2 in two parts, for the small k of the fast paths.
    let near = |k: f64| {
        if neg {
            let z = x + k * PIO2_1;
            let y0 = z + k * PIO2_1T;
            (y0, (z - y0) + k * PIO2_1T)
        } else {
            let z = x - k * PIO2_1;
            let y0 = z - k * PIO2_1T;
            (y0, (z - y0) - k * PIO2_1T)
        }
    };
    let signed = |k: i32| if neg { -k } else { k };
    if ix <= 0x400f_6a7a {
        // |x| ~<= 5pi/4
        if (ix & 0xfffff) != 0x921fb {
            // not |x| ~= pi/2 or 2pi/2 (cancellation: the medium case)
            let k = if ix <= 0x4002_d97c { 1 } else { 2 };
            let (y0, y1) = near(f64::from(k));
            return (signed(k), y0, y1);
        }
    } else if ix <= 0x401c_463b {
        // |x| ~<= 9pi/4; not |x| ~= 3pi/2 or 4pi/2 (the medium case)
        let k = if ix <= 0x4015_fdbc { 3 } else { 4 };
        if ix != 0x4012_d97c && ix != 0x4019_21fb {
            let (y0, y1) = near(f64::from(k));
            return (signed(k), y0, y1);
        }
    }
    medium(x, ix)
}

/// musl's medium case: `rint(x / (pi/2))` and three rounds of subtraction.
fn medium(x: f64, ix: u32) -> (i32, f64, f64) {
    let mut f_n = x * INV_PIO2 + TO_INT - TO_INT;
    let mut n = f_n as i32;
    let mut r = x - f_n * PIO2_1;
    let mut w = f_n * PIO2_1T;
    // Matters only with directed rounding.
    if r - w < -PIO4 {
        n -= 1;
        f_n -= 1.0;
        r = x - f_n * PIO2_1;
        w = f_n * PIO2_1T;
    } else if r - w > PIO4 {
        n += 1;
        f_n += 1.0;
        r = x - f_n * PIO2_1;
        w = f_n * PIO2_1T;
    }
    let mut y0 = r - w;
    let ex = (ix >> 20) as i32;
    let ey = |y: f64| ((y.to_bits() >> 52) & 0x7ff) as i32;
    if ex - ey(y0) > 16 {
        // 2nd round, good to 118 bits
        let t = r;
        w = f_n * PIO2_2;
        r = t - w;
        w = f_n * PIO2_2T - ((t - r) - w);
        y0 = r - w;
        if ex - ey(y0) > 49 {
            // 3rd round, good to 151 bits
            let t = r;
            w = f_n * PIO2_3;
            r = t - w;
            w = f_n * PIO2_3T - ((t - r) - w);
            y0 = r - w;
        }
    }
    (n, y0, (r - y0) - w)
}

#[cfg(test)]
mod tests {
    use super::sin;

    /// Within a few ulp of the platform's `sin` over the range the taps use, and exact at 0.
    #[test]
    fn close_to_std() {
        let lim = 3.0 * std::f64::consts::PI;
        let n: i32 = 200_000;
        for i in 0..=n {
            let x = -lim + 2.0 * lim * f64::from(i) / f64::from(n);
            let (a, b) = (sin(x), x.sin());
            assert!((a - b).abs() <= 4e-16, "sin({x}) = {a}, std {b}");
        }
        assert_eq!(sin(0.0), 0.0);
    }
}
