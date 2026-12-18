//! PC-level texture filtering for samplers the title makes (`TARPON_ANISO`,
//! `TARPON_ANISO_UPGRADE`, `TARPON_MIP_BIAS`; all off unless set). Plain std,
//! so its tests run everywhere.
//!
//! The title's `settings.xml` keys `anisotropicFiltering` and `texLodScale_*`
//! have no field in the Series X settings struct,
//! so the console's filtering is whatever its sampler descriptors say. This
//! module changes the descriptors on the way to Metal instead:
//!
//! - `TARPON_ANISO=N` (2..=16): samplers that are already anisotropic (filter
//!   `D3D12_FILTER_ANISOTROPIC`, 0x55 family, no comparison) get
//!   `MaxAnisotropy = max(own, N)`. Point, comparison (shadow) and plain
//!   bilinear/trilinear samplers are not touched.
//! - `TARPON_ANISO_UPGRADE=1` (needs `TARPON_ANISO`): plain trilinear
//!   samplers (0x15) that look like world-texture samplers become anisotropic
//!   too: wrap or mirror addressing on U and V (UI, LUT and post-process
//!   samplers clamp) and a full mip range (min LOD 0, max LOD >= 8). This is
//!   a heuristic: the sampler does not say what it samples.
//! - `TARPON_MIP_BIAS=f` (-2..=2, negative = sharper): added to the mip LOD
//!   bias of those same world samplers (anisotropic ones, and upgraded ones).
//!   The nearest thing to `texLodScale_*` that the backend can do.

/// The sampler fields that matter here.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampler {
    pub filter: i32,
    pub address_u: i32,
    pub address_v: i32,
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub min_lod: f32,
    pub max_lod: f32,
}

/// What was asked for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    pub aniso: u32,
    pub upgrade: bool,
    pub mip_bias: f32,
}

const COMPARISON: i32 = 0x80;
const ANISOTROPIC: i32 = 0x40;
const TRILINEAR: i32 = 0x15;
/// `D3D12_FILTER_ANISOTROPIC`.
const FILTER_ANISOTROPIC: i32 = 0x55;
const WRAP: i32 = 1;
const MIRROR: i32 = 2;

impl Config {
    /// From the three switches' values (`None` = unset); `None` while nothing is on.
    pub fn parse(aniso: Option<&str>, upgrade: Option<&str>, bias: Option<&str>) -> Option<Config> {
        let aniso = aniso
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|n| (2..=16).contains(n))
            .unwrap_or(0);
        let upgrade = aniso != 0 && matches!(upgrade.map(str::trim), Some("1" | "true" | "on"));
        let mip_bias = bias
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|b| b.is_finite())
            .map_or(0.0, |b| b.clamp(-2.0, 2.0));
        (aniso != 0 || mip_bias != 0.0).then_some(Config {
            aniso,
            upgrade,
            mip_bias,
        })
    }

    /// The switches as the process has them, read once.
    pub fn from_env() -> Option<Config> {
        use std::sync::OnceLock;
        static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
        *CONFIG.get_or_init(|| {
            let get = |k: &str| std::env::var(k).ok();
            Config::parse(
                get("TARPON_ANISO").as_deref(),
                get("TARPON_ANISO_UPGRADE").as_deref(),
                get("TARPON_MIP_BIAS").as_deref(),
            )
        })
    }

    /// `s` as this configuration changes it (`s` itself when not a world sampler).
    pub fn tune(&self, s: Sampler) -> Sampler {
        if s.filter & COMPARISON != 0 {
            return s;
        }
        let mut out = s;
        let is_aniso = s.filter & ANISOTROPIC != 0;
        let upgradable = self.upgrade
            && self.aniso != 0
            && s.filter == TRILINEAR
            && matches!(s.address_u, WRAP | MIRROR)
            && matches!(s.address_v, WRAP | MIRROR)
            && s.min_lod <= 0.0
            && s.max_lod >= 8.0;
        if !is_aniso && !upgradable {
            return s;
        }
        if self.aniso != 0 {
            out.filter = FILTER_ANISOTROPIC;
            out.max_anisotropy = s.max_anisotropy.max(self.aniso).min(16);
        }
        out.mip_lod_bias = (s.mip_lod_bias + self.mip_bias).clamp(-3.0, 3.0);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(filter: i32, au: i32, av: i32, aniso: u32, max_lod: f32) -> Sampler {
        Sampler {
            filter,
            address_u: au,
            address_v: av,
            mip_lod_bias: 0.0,
            max_anisotropy: aniso,
            min_lod: 0.0,
            max_lod,
        }
    }

    #[test]
    fn nothing_on_is_none() {
        assert_eq!(Config::parse(None, Some("1"), None), None);
        assert_eq!(Config::parse(Some("0"), None, Some("0")), None);
        assert_eq!(Config::parse(Some("1"), None, None), None);
        assert_eq!(Config::parse(Some("17"), None, None), None);
        assert_eq!(Config::parse(Some("abc"), None, Some("nan")), None);
    }

    #[test]
    fn aniso_raises_only_anisotropic_samplers() {
        let c = Config::parse(Some("16"), None, None).unwrap();
        assert_eq!(c.tune(s(0x55, 1, 1, 4, 13.0)).max_anisotropy, 16);
        assert_eq!(c.tune(s(0x55, 1, 1, 16, 13.0)).max_anisotropy, 16);
        for f in [0x15, 0x14, 0x00, 0x05] {
            let x = s(f, 1, 1, 1, 13.0);
            assert_eq!(c.tune(x), x, "filter {f:#x} must stay");
        }
    }

    #[test]
    fn comparison_samplers_never_change() {
        let c = Config::parse(Some("16"), Some("1"), Some("-1")).unwrap();
        for f in [0xd5, 0x95, 0x80 | 0x15] {
            let x = s(f, 1, 1, 4, 13.0);
            assert_eq!(c.tune(x), x);
        }
    }

    #[test]
    fn upgrade_needs_wrap_full_mips_and_the_switch() {
        let on = Config::parse(Some("8"), Some("1"), None).unwrap();
        let off = Config::parse(Some("8"), None, None).unwrap();
        let world = s(0x15, 1, 2, 1, 13.0);
        let up = on.tune(world);
        assert_eq!((up.filter, up.max_anisotropy), (0x55, 8));
        assert_eq!(off.tune(world), world);
        for clamped in [s(0x15, 3, 1, 1, 13.0), s(0x15, 1, 4, 1, 13.0)] {
            assert_eq!(on.tune(clamped), clamped, "clamp/border is UI or LUT");
        }
        let one_mip = s(0x15, 1, 1, 1, 0.0);
        assert_eq!(on.tune(one_mip), one_mip);
    }

    #[test]
    fn mip_bias_is_added_to_world_samplers_and_clamped() {
        let c = Config::parse(Some("16"), Some("1"), Some("-0.5")).unwrap();
        let mut x = s(0x55, 1, 1, 8, 13.0);
        x.mip_lod_bias = -0.25;
        assert_eq!(c.tune(x).mip_lod_bias, -0.75);
        x.mip_lod_bias = -2.9;
        assert_eq!(c.tune(x).mip_lod_bias, -3.0);
        let ui = s(0x15, 3, 3, 1, 13.0);
        assert_eq!(c.tune(ui), ui);
    }

    #[test]
    fn bias_alone_leaves_the_filter_alone() {
        let c = Config::parse(None, None, Some("-1")).unwrap();
        let out = c.tune(s(0x55, 1, 1, 4, 13.0));
        assert_eq!((out.filter, out.max_anisotropy, out.mip_lod_bias), (0x55, 4, -1.0));
    }
}
