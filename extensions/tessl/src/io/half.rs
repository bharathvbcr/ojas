//! IEEE-754 half-precision (`bf16` and `f16`) conversions for `safetensors`.

pub(crate) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

pub(crate) fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let exp = bits & 0x7f80_0000;
    let frac = bits & 0x007f_ffff;
    if exp == 0x7f80_0000 && frac != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let round_bias = 0x7fff_u32 + lsb;
    (bits.wrapping_add(round_bias) >> 16) as u16
}

pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            let biased = (e + 127) as u32;
            sign | (biased << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        if frac == 0 {
            sign | 0x7f80_0000
        } else {
            sign | 0x7fc0_0000 | (frac << 13)
        }
    } else {
        let biased = exp + (127 - 15);
        sign | (biased << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

pub(crate) fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 0xff {
        if frac == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((frac >> 13) as u16);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32;
        let mant = 0x0080_0000 | frac;
        let round_bit = 1u32 << (shift + 12);
        let sticky_mask = round_bit - 1;
        let shifted = mant >> (shift + 13);
        let half = (mant & round_bit) != 0;
        let sticky = (mant & sticky_mask) != 0;
        let inc = u32::from(half && (sticky || (shifted & 1) != 0));
        return sign | ((shifted + inc) as u16);
    }

    let h_exp = ((unbiased + 15) as u32) << 10;
    let h_frac = frac >> 13;
    let rem = frac & 0x1fff;
    let round = if rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) != 0) {
        1
    } else {
        0
    };
    let combined = h_exp + h_frac + round;
    if combined >= 0x7c00 {
        sign | 0x7c00
    } else {
        sign | (combined as u16)
    }
}
