//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;

/// Parses `NATEZEE_FORCE_AF`: accepts `1..=16`; unset, `0`, or invalid values disable the override.
fn parse_force_af(value: Option<&str>) -> Option<u32> {
    value?
        .trim()
        .parse::<u32>()
        .ok()
        .filter(|&af| (1..=16).contains(&af))
}

/// Optional minimum anisotropy (`1..=16`) from `NATEZEE_FORCE_AF`, applied strictly to
/// samplers that are ALREADY plain `D3D12_FILTER_ANISOTROPIC` (`0x55`, non-comparison,
/// non-MIN/MAX reduction). Logs once at startup when active.
pub(crate) fn force_anisotropy() -> Option<u32> {
    static FORCE_AF: OnceLock<Option<u32>> = OnceLock::new();
    *FORCE_AF.get_or_init(|| {
        let af = parse_force_af(std::env::var("NATEZEE_FORCE_AF").ok().as_deref());
        if let Some(af) = af {
            tracing::info!(
                anisotropy = af,
                "samplers: forcing minimum anisotropy on anisotropic non-comparison samplers"
            );
        }
        af
    })
}

/// Upgrades `desc.MaxAnisotropy` to at least `force_af` (clamped to `1..=16`) strictly
/// when `desc.Filter` is already `D3D12_FILTER_ANISOTROPIC` (`0x55`). Point, linear,
/// comparison (`0xD5`), and MIN/MAX reduction (`0x155`/`0x1D5`) samplers are never touched.
pub(crate) fn apply_force_af_with(desc: &mut D3D12_SAMPLER_DESC, force_af: Option<u32>) {
    if let Some(af) = force_af.filter(|&v| (1..=16).contains(&v))
        && desc.Filter == D3D12_FILTER_ANISOTROPIC
    {
        desc.MaxAnisotropy = desc.MaxAnisotropy.clamp(1, 16).max(af).min(16);
    }
}

/// Applies the `NATEZEE_FORCE_AF` override (if configured) to a host sampler description.
pub(crate) fn apply_force_af(desc: &mut D3D12_SAMPLER_DESC) {
    apply_force_af_with(desc, force_anisotropy());
}

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
}

impl Fields {
    fn host(&self) -> D3D12_SAMPLER_DESC {
        self.host_with(force_anisotropy())
    }

    fn host_with(&self, force_af: Option<u32>) -> D3D12_SAMPLER_DESC {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        let aniso = self.mag >= 2 || self.min >= 2;
        // The console compares when the instruction says so, with the
        // sampler's function; the host needs a comparison sampler for that.
        // A sampler given a real test (less ... greater-or-equal) is one;
        // never, always and none are plain samplers.
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            0x55
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        let mut desc = D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(self.address[0] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(self.address[1] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(self.address[2] as i32),
            MipLODBias: self.bias,
            MaxAnisotropy: if aniso {
                self.anisotropy.clamp(1, 16)
            } else {
                1
            },
            ComparisonFunc: D3D12_COMPARISON_FUNC(self.compare.max(1) as i32),
            BorderColor: self.border,
            MinLOD: self.min_lod,
            // Without a mip filter the console samples mip 0 only.
            MaxLOD: if self.mip == 0 {
                self.min_lod
            } else {
                self.max_lod
            },
        };
        apply_force_af_with(&mut desc, force_af);
        desc
    }
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
pub(crate) fn console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: f(11),
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
    .host()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_fields(mag: u32, min: u32, mip: u32, mode: u32, anisotropy: u32, compare: u32) -> Fields {
        Fields {
            mag,
            min,
            mip,
            mode,
            address: [1, 1, 1],
            anisotropy,
            compare,
            min_lod: 0.0,
            max_lod: f32::MAX,
            bias: 0.0,
            border: [0.0; 4],
        }
    }

    #[test]
    fn force_af_upgrades_plain_anisotropic_samplers() {
        let f = sample_fields(3, 3, 2, 0, 4, 0);
        let stock = f.host_with(None);
        assert_eq!(stock.Filter, D3D12_FILTER_ANISOTROPIC);
        assert_eq!(stock.MaxAnisotropy, 4);

        let boosted = f.host_with(Some(16));
        assert_eq!(boosted.Filter, D3D12_FILTER_ANISOTROPIC);
        assert_eq!(boosted.MaxAnisotropy, 16);

        // Existing higher anisotropy is preserved (`max(current, force_af)`).
        let already_high = sample_fields(3, 3, 2, 0, 16, 0).host_with(Some(8));
        assert_eq!(already_high.MaxAnisotropy, 16);

        // `View::Sampler` direct `D3D12_SAMPLER_DESC` path: `4x -> 16x`.
        let mut raw = stock;
        apply_force_af_with(&mut raw, Some(16));
        assert_eq!(raw.Filter, D3D12_FILTER_ANISOTROPIC);
        assert_eq!(raw.MaxAnisotropy, 16);
    }

    #[test]
    fn force_af_leaves_comparison_and_reduction_anisotropic_untouched() {
        // Comparison anisotropic (e.g. shadow sampler, compare = LESS_EQUAL = 4).
        let cmp = sample_fields(3, 3, 2, 0, 4, 4).host_with(Some(16));
        assert_eq!(cmp.Filter, D3D12_FILTER_COMPARISON_ANISOTROPIC);
        assert_eq!(cmp.MaxAnisotropy, 4);

        // MIN / MAX reduction anisotropic samplers stay untouched too.
        let min_aniso = sample_fields(3, 3, 2, 1, 4, 0).host_with(Some(16));
        assert_eq!(min_aniso.Filter, D3D12_FILTER_MINIMUM_ANISOTROPIC);
        assert_eq!(min_aniso.MaxAnisotropy, 4);

        let max_aniso = sample_fields(3, 3, 2, 2, 4, 0).host_with(Some(16));
        assert_eq!(max_aniso.Filter, D3D12_FILTER_MAXIMUM_ANISOTROPIC);
        assert_eq!(max_aniso.MaxAnisotropy, 4);

        // Direct `View::Sampler` path on comparison anisotropic.
        let mut raw_cmp = D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER_COMPARISON_ANISOTROPIC,
            MaxAnisotropy: 4,
            ..Default::default()
        };
        apply_force_af_with(&mut raw_cmp, Some(16));
        assert_eq!(raw_cmp.MaxAnisotropy, 4);
    }

    #[test]
    fn force_af_leaves_linear_and_point_samplers_untouched() {
        // Trilinear (`MIN_MAG_MIP_LINEAR`, 0x15).
        let linear = sample_fields(1, 1, 2, 0, 1, 0).host_with(Some(16));
        assert_eq!(linear.Filter, D3D12_FILTER_MIN_MAG_MIP_LINEAR);
        assert_eq!(linear.MaxAnisotropy, 1);

        // Point (`MIN_MAG_MIP_POINT`, 0x00).
        let point = sample_fields(0, 0, 1, 0, 1, 0).host_with(Some(16));
        assert_eq!(point.Filter, D3D12_FILTER_MIN_MAG_MIP_POINT);
        assert_eq!(point.MaxAnisotropy, 1);

        // Direct `View::Sampler` path on linear, point, and comparison linear.
        for filter in [
            D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT,
            D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR,
        ] {
            let mut raw = D3D12_SAMPLER_DESC { Filter: filter, MaxAnisotropy: 1, ..Default::default() };
            apply_force_af_with(&mut raw, Some(16));
            assert_eq!(raw.Filter, filter);
            assert_eq!(raw.MaxAnisotropy, 1);
        }
    }

    #[test]
    fn parse_force_af_validates_bounds() {
        assert_eq!(parse_force_af(None), None);
        assert_eq!(parse_force_af(Some("")), None);
        assert_eq!(parse_force_af(Some("0")), None);
        assert_eq!(parse_force_af(Some("17")), None);
        assert_eq!(parse_force_af(Some("off")), None);
        assert_eq!(parse_force_af(Some("-4")), None);
        assert_eq!(parse_force_af(Some("1")), Some(1));
        assert_eq!(parse_force_af(Some(" 8 ")), Some(8));
        assert_eq!(parse_force_af(Some("16")), Some(16));
    }
}
