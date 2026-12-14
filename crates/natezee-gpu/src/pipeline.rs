//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// PSO-level dead output pruning key for specialized shader caching.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum PruneKey {
    /// Pixel shader specialized to a PSO's live render-target channel mask.
    Ps { live_rt_mask: u32, lists: bool },
    /// Mesh/vertex shader specialized to the paired PS `ISG1` arbitrary rows
    /// (or empty for depth-only pipelines).
    Geo { live_rows: Vec<(u32, u8)>, lists: bool },
}

impl PruneKey {
    pub(crate) fn with_lists(&self, lists: bool) -> Self {
        match self {
            PruneKey::Ps { live_rt_mask, .. } => PruneKey::Ps { live_rt_mask: *live_rt_mask, lists },
            PruneKey::Geo { live_rows, .. } => PruneKey::Geo { live_rows: live_rows.clone(), lists },
        }
    }
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    container: Vec<u8>,
    translated: OnceLock<Option<Translated>>,
    /// Pure translation without `shader_replace`, built only if D3D12 refuses a
    /// pipeline that used a shader replacement (`490597c` safeguard).
    unreplaced: OnceLock<Option<Translated>>,
    /// A pixel program's quad mask variant ([`Shader::quad_translated`]).
    quad: OnceLock<Option<Translated>>,
    /// Its translation that reads every table constant view through the lists
    /// ([`Shader::lists_translated`]).
    lists: OnceLock<Option<Translated>>,
    /// PSO-specialized dead-output-pruned variants shared across pipelines.
    pruned: Mutex<HashMap<PruneKey, Option<Arc<Translated>>>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table keeps in memory: containers and their bytes,
/// translations and their bytes.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
    ]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    shader_hashed(stage, bytes, blake3::hash(bytes))
}

/// `full` was computed from these bytes, not from a pipeline's short recorded name.
fn shader_hashed(stage: &'static str, bytes: &[u8], full: blake3::Hash) -> Arc<Shader> {
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            Arc::new(Shader {
                stage,
                hash: full.to_hex()[..16].to_owned(),
                container: bytes.to_vec(),
                translated: OnceLock::new(),
                unreplaced: OnceLock::new(),
                quad: OnceLock::new(),
                lists: OnceLock::new(),
                pruned: Mutex::new(HashMap::new()),
            })
        })
        .clone()
}

/// Which cached variant a [`Translated`] came from so [`shed_dxil`] and
/// [`Shader::dxil_bytes`] reload the matching DXIL bytes on demand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DxilVariant {
    Base,
    Lists,
    Quad,
    Pruned(PruneKey),
    Synthetic,
}

/// A translated shader and the console resources its code reads.
pub(crate) struct Translated {
    pub(crate) host: natezee_shader::emit::HostShader,
    /// Heap copy of `host.dxil`, moved out at creation so [`shed_dxil`] can
    /// drop it once pipelines are warm without changing the rest of [`Translated`].
    dxil: Mutex<Option<Arc<[u8]>>>,
    pub(crate) variant: DxilVariant,
    pub(crate) used: Vec<natezee_shader::UsedResource>,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]);
    /// true when its code is not known.
    pub(crate) stores_by_address: bool,
    /// Whether it can store to textures through unordered access
    /// ([`stores_images`]); true when its code is not known.
    pub(crate) stores_images: bool,
    /// A compute program's thread-group size on the console (`numthreads`;
    /// a host group runs one console group, whatever its own size).
    pub(crate) threads: Option<[u32; 3]>,
    /// Its code is a replacement's (`crate::shader_replace`), not the translation's.
    pub(crate) replaced: bool,
}

impl Translated {
    /// Moves `self.host.dxil` into the sheddable `Mutex<Option<Arc<[u8]>>>` slot.
    pub(crate) fn store_dxil(&mut self) {
        let bytes = std::mem::take(&mut self.host.dxil);
        if !bytes.is_empty() {
            *self.dxil.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::from(bytes.into_boxed_slice()));
        }
    }

    pub(crate) fn held_dxil(&self) -> Option<Arc<[u8]>> {
        if let Some(bytes) = self.dxil.lock().unwrap_or_else(|e| e.into_inner()).clone() {
            return Some(bytes);
        }
        (!self.host.dxil.is_empty()).then(|| Arc::from(self.host.dxil.as_slice()))
    }

    pub(crate) fn dxil_len(&self) -> usize {
        self.dxil
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(self.host.dxil.len(), |b| b.len())
    }

    fn take_dxil(&self) -> usize {
        self.dxil
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .map_or(0, |b| b.len())
    }
}

impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        timed(
            &self.translated,
            || {
                let zone = natezee_tracy::zone!("shader translation", "{} {}", self.stage, self.hash);
                // A program with a replacement: start with `lists = false` when a
                // replacement exists so Direct Root CBV-aware replacements (binding
                // `cb128..cb135, space1`) can consume `LDC` Root CBVs natively, while
                // legacy replacements that do not bind `cb128+` automatically
                // reconcile back to the exact `lists = true` interface (0% impact on
                // non-replaced shaders or existing replacements).
                // (a program with a screen effect left out keeps its translation: the
                // replacement has the effect)
                let stripped = crate::shader_cache::postfx_strips(&self.container).any();
                let has_replacement = !stripped && crate::shader_replace::has(&self.hash, self.stage);
                let mut done = translate(&self.container, false, false);
                if has_replacement && done.is_err() {
                    done = translate(&self.container, false, true);
                }
                drop(zone);
                // A program that does not translate, with a replacement whose interface is made
                // from the console layout (`shader_replace::without_translation`).
                let mut without = false;
                if let Err(e) = &done
                    && let Some(t) = untranslated(&self.container, &self.hash, self.stage)
                {
                    tracing::debug!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: does not translate, its replacement is used without a translation"
                    );
                    done = Ok(t);
                    without = true;
                }
                // `NATEZEE_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("NATEZEE_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                // Our own code for the program in place of the translation's, its bindings the
                // translation's (`shader_replace`); after the save, which keeps the translator's
                // output.
                match &mut done {
                    Ok(t) if has_replacement && !without => {
                        let lists_base = translate(&self.container, false, true).ok().map(|l| l.host);
                        let direct_orig_srvs = t.host.root_srvs.clone();
                        let direct_orig_user_data = t.host.user_data.clone();
                        let direct_orig_slot_views = t.host.slot_views.clone();
                        if let Some(lb) = &lists_base {
                            for &slot in &[natezee_shader::emit::SLOT_TABLES, natezee_shader::emit::SLOT_SHIFTS] {
                                if lb.root_srvs.contains(&slot) && !t.host.root_srvs.contains(&slot) {
                                    t.host.root_srvs.push(slot);
                                }
                            }
                            restore_sparse_user_data(&mut t.host, lb);
                            for &sv in &lb.slot_views {
                                if !t.host.slot_views.contains(&sv) {
                                    t.host.slot_views.push(sv);
                                }
                            }
                        }
                        let direct_orig_user_len = t.host.user_data.len();
                        let applied = crate::shader_replace::apply(&self.hash, self.stage, &mut t.host);
                        t.replaced = applied.is_some();
                        if applied.is_some() {
                            let (bound_direct, binds_tables, binds_shifts) =
                                psv0_direct_bindings(&t.host.dxil);
                            reconcile_replaced_host(
                                &mut t.host,
                                &direct_orig_srvs,
                                direct_orig_user_len,
                                lists_base,
                                &bound_direct,
                                binds_tables,
                                binds_shifts,
                            );
                        } else {
                            t.host.user_data = direct_orig_user_data;
                            t.host.root_srvs = direct_orig_srvs;
                            t.host.slot_views = direct_orig_slot_views;
                        }
                    }
                    Ok(_) if stripped && !without => {}
                    Ok(t) => {
                        let applied = crate::shader_replace::apply(&self.hash, self.stage, &mut t.host);
                        t.replaced = applied.is_some();
                        if without && applied.is_none() {
                            done = Err("it does not translate, and its replacement was refused".to_owned());
                        }
                    }
                    Err(_) => crate::shader_replace::untranslated(&self.hash, self.stage),
                }
                if let Ok(t) = &mut done {
                    crate::halves::translated(&self.hash, self.stage, &t.host);
                    t.store_dxil();
                    #[cfg(feature = "diagnostics")]
                    if let [made, left] = t.host.lds_meetings
                        && made + left > 0
                    {
                        use std::sync::atomic::Ordering::Relaxed;
                        LDS_MEETINGS[0].fetch_add(1, Relaxed);
                        LDS_MEETINGS[1].fetch_add(u64::from(made), Relaxed);
                        LDS_MEETINGS[2].fetch_add(u64::from(left), Relaxed);
                        tracing::debug!(
                            hash = %self.hash,
                            made,
                            left,
                            "console waves in two host waves: LDS meetings made, and left out where no LDS write lies \
                             since they met"
                        );
                    }
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    KEPT[3].fetch_add(t.dxil_len() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                match &done {
                    Ok(t) => tracing::trace!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader: translated"
                    ),
                    // One of the title's known ones (#81): counted, and said in one line for all.
                    Err(e) if known::harmless(self.stage, &self.hash, e) => {
                        tracing::debug!(
                            stage = self.stage,
                            hash = %self.hash,
                            error = %e,
                            "shader: does not translate, its pipelines' draws are dropped (known, harmless, see #81)"
                        );
                        known::met();
                    }
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: does not translate, its pipelines' draws are dropped"
                    ),
                }
                if let Some(e) = natezee_shader::emit::live_quads_fell_back() {
                    tracing::debug!(
                        hash = %self.hash,
                        error = %e,
                        "killed lanes: leave at the kill in this program, which does not translate with them going on \
                         with their quad"
                    );
                }
                #[cfg(feature = "diagnostics")]
                if done.is_ok() && self.stage == "pixel" {
                    let kills = natezee_shader::emit::live_quad_kills(&self.container);
                    if kills > 0 {
                        use std::sync::atomic::Ordering::Relaxed;
                        LIVE_QUADS[0].fetch_add(1, Relaxed);
                        LIVE_QUADS[1].fetch_add(kills as u64, Relaxed);
                        tracing::trace!(hash = %self.hash, kills, "killed lanes go on with their quad");
                    }
                }
                #[cfg(feature = "diagnostics")]
                if done.is_ok() {
                    use std::sync::atomic::Ordering::Relaxed;
                    for (k, n) in natezee_shader::emit::lane_reads(&self.container).into_iter().enumerate() {
                        if n > 0 {
                            LANE_READS[2 * k].fetch_add(1, Relaxed);
                            LANE_READS[2 * k + 1].fetch_add(n as u64, Relaxed);
                        }
                    }
                }
                done.ok()
            },
        )
    }

    /// Pure translation of the console container without `shader_replace`,
    /// used only as a fallback if D3D12 refuses a pipeline built with a
    /// replaced shader (e.g. an incompatible shader-replace pack).
    pub(crate) fn unreplaced_translated(&self) -> Option<&Translated> {
        timed(&self.unreplaced, || {
            if self.container.is_empty() {
                return None;
            }
            let zone = natezee_tracy::zone!("shader translation (unreplaced fallback)", "{} {}", self.stage, self.hash);
            let done = translate(&self.container, false, false).or_else(|_| translate(&self.container, false, true));
            drop(zone);
            match done {
                Ok(mut t) => {
                    t.store_dxil();
                    Some(t)
                }
                Err(e) => {
                    tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: unreplaced fallback does not translate"
                    );
                    None
                }
            }
        })
    }

    /// A pixel program's quad mask variant, made on first use: its translation
    /// that begins by killing the pixels the draw's quad sample mask leaves out
    /// and is depth-tested after it runs
    /// (`natezee_shader::emit::translate_quad_masked`). None for other stages, for
    /// a program that does not translate, and for one whose code is a
    /// replacement's (a replacement has no variant): its draws with a quad
    /// sample mask are drawn whole. Each is said once.
    pub(crate) fn quad_translated(&self) -> Option<&Translated> {
        timed(
            &self.quad,
            || {
                if self.stage != "pixel" || self.translated()?.replaced {
                    if self.stage == "pixel" {
                        tracing::warn!(
                            hash = %self.hash,
                            "quad mask variant: none for a replaced pixel program, its draws with a quad sample \
                             mask are drawn whole"
                        );
                    }
                    return None;
                }
                let zone = natezee_tracy::zone!("shader translation (quad mask variant)", "{}", self.hash);
                let done = translate(&self.container, true, false);
                drop(zone);
                match done {
                    Ok(mut t) => {
                        let first = depth_first(&self.container);
                        let stores = t.stores || t.stores_images;
                        tracing::trace!(
                            hash = %self.hash,
                            depth_tested_first_on_the_console = first,
                            stores,
                            "quad mask variant: translated"
                        );
                        #[cfg(feature = "diagnostics")]
                        crate::draw::quad_variant_translated(first, stores);
                        t.store_dxil();
                        Some(t)
                    }
                    Err(e) => {
                        tracing::warn!(
                            hash = %self.hash,
                            error = %e,
                            "quad mask variant: does not translate, draws with a quad sample mask are drawn whole"
                        );
                        None
                    }
                }
            },
        )
    }

    /// The translation that reads every table constant view through the lists
    /// (`natezee_shader::emit::translate_with_lists`), made on first use: for a
    /// pipeline whose stages' root SRVs of those views pass the root signature's
    /// 64 dwords (`host::bindings`).
    pub(crate) fn lists_translated(&self) -> Option<&Translated> {
        timed(&self.lists, || {
            translate(&self.container, false, true)
                .inspect_err(|e| tracing::warn!(hash = %self.hash, error = %e, "shader: no translation through the lists"))
                .ok()
                .map(|mut t| {
                    t.store_dxil();
                    t
                })
        })
    }

    /// DXIL bytes for `t` of this shader: returns the held copy while still
    /// resident, or reloads from `shader_cache` on demand without re-pinning.
    pub(crate) fn dxil_bytes(&self, t: &Translated) -> Option<Arc<[u8]>> {
        if let Some(bytes) = t.held_dxil() {
            return Some(bytes);
        }
        reload_dxil(&self.container, &t.variant)
            .inspect_err(|e| {
                tracing::warn!(
                    stage = self.stage,
                    hash = %self.hash,
                    error = %e,
                    "shader: failed to reload DXIL after shedding"
                )
            })
            .ok()
            .map(|bytes| Arc::from(bytes.into_boxed_slice()))
    }

    /// PSO-specialized translation with dead `SV_Target` (PS) or dead `OSG1` (MS/VS)
    /// outputs pruned, deduplicated in memory and persisted in `shader_cache`.
    pub(crate) fn pruned_translated(&self, key: &PruneKey) -> Option<Arc<Translated>> {
        if self.container.is_empty() {
            return None;
        }
        if let Some(hit) = self.pruned.lock().unwrap_or_else(|e| e.into_inner()).get(key) {
            return hit.clone();
        }
        let began = std::time::Instant::now();
        let made = translate_pruned(&self.container, key)
            .inspect_err(|e| tracing::debug!(hash = %self.hash, ?key, error = %e, "shader: pruned variant fell back to base"))
            .ok()
            .map(Arc::new);
        let ns = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
        TRANSLATION_NS[0].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
        let mut map = self.pruned.lock().unwrap_or_else(|e| e.into_inner());
        map.entry(key.clone()).or_insert_with(|| made.clone()).clone()
    }
}

/// The time taken to have a shader's translation (or its quad mask
/// variant's), in ns since the start: by the thread that made it (with the
/// cache's read and the console program's parse; a variant's includes its
/// program's translation where that was made for it), and by threads that
/// waited for another's to be made. Read by the "host pipelines: all made" line.
pub(crate) static TRANSLATION_NS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// `cell`'s translation, made by `init` on first use, its time counted in
/// [`TRANSLATION_NS`] unless it was there already.
fn timed(cell: &OnceLock<Option<Translated>>, init: impl FnOnce() -> Option<Translated>) -> Option<&Translated> {
    if let Some(t) = cell.get() {
        return t.as_ref();
    }
    let began = std::time::Instant::now();
    let mut made_here = false;
    let t = cell.get_or_init(|| {
        made_here = true;
        init()
    });
    let ns = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
    TRANSLATION_NS[usize::from(!made_here)].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    t.as_ref()
}

/// Whether the console depth-tests the pixel program of `container` before it
/// runs (its depth control's test-before-the-program bit, 12, with no depth,
/// stencil or coverage export, bits 0 to 2 and 8). For the diagnostics'
/// counts: the translation declares such a program early depth and stencil
/// to the host unless its outputs' kinds forbid it (`natezee_shader`
/// `lower::early_depth`), and its quad mask variant does not.
fn depth_first(container: &[u8]) -> bool {
    use natezee_shader::{Container, FourCC, HwStage, native::StageIo};
    let Some(programs) = Container::parse(container)
        .ok()
        .and_then(|c| natezee_shader::native_programs(c.part(FourCC::DXIL)?.data).ok())
    else {
        return false;
    };
    programs.iter().any(|p| {
        matches!((p.stage, &p.io), (HwStage::Ps, StageIo::Ps { db_shader_control, .. })
            if db_shader_control & 1 << 12 != 0 && db_shader_control & (0b111 | 1 << 8) == 0)
    })
}

/// The pixel stage of the quad mask variant of a pipeline that has none, for
/// its first stage `first` (`natezee_shader::emit::quad_mask_ps`): it reads
/// nothing of the title's and stores nothing.
pub(crate) fn quad_mask_stage(first: &Shader) -> Option<Arc<Shader>> {
    let first_t = first.translated()?;
    let first_dxil = first.dxil_bytes(first_t)?;
    let host = match natezee_shader::emit::quad_mask_ps(&first_dxil) {
        Ok(host) => host,
        Err(e) => {
            tracing::warn!(first = %first.hash, error = %e, "quad mask variant: no pixel stage made");
            return None;
        }
    };
    let mut t = Translated {
        host,
        dxil: Mutex::new(None),
        variant: DxilVariant::Synthetic,
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
    };
    t.store_dxil();
    let translated = OnceLock::new();
    let _ = translated.set(Some(t));
    Some(Arc::new(Shader {
        stage: "pixel",
        // (not a program's hash: nothing is found by it)
        hash: format!("{}-quad-mask", first.hash),
        container: Vec::new(),
        translated,
        unreplaced: OnceLock::new(),
        quad: OnceLock::new(),
        lists: OnceLock::new(),
        pruned: Mutex::new(HashMap::new()),
    }))
}

/// For a program that does not translate, what its replacement binds when
/// the folder has one with an interface (`shader_replace::without_translation`),
/// and the console resources its code reads, as [`translate`] gives them.
fn untranslated(container: &[u8], hash: &str, stage: &str) -> Option<Translated> {
    use natezee_shader::{Container, FourCC};
    let c = Container::parse(container).ok()?;
    let programs = natezee_shader::native_programs(c.part(FourCC::DXIL)?.data).ok()?;
    use natezee_shader::HwStage;
    let native = programs.iter().find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))?;
    let host = crate::shader_replace::without_translation(hash, stage, native)?;
    Some(native_half(host, programs, DxilVariant::Synthetic))
}

/// The translation of `container`, or with `quad_masked` its quad mask variant
/// (`natezee_shader::emit::translate_quad_masked`), or with `lists` the one that
/// reads every table constant view through the lists
/// (`natezee_shader::emit::translate_with_lists`).
fn translate(container: &[u8], quad_masked: bool, lists: bool) -> Result<Translated, String> {
    use natezee_shader::{Container, FourCC};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL) {
        Some(part) => natezee_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let (host, variant) = if quad_masked {
        (crate::shader_cache::host_shader_quad_masked(container)?, DxilVariant::Quad)
    } else if lists {
        (crate::shader_cache::host_shader_with_lists(container)?, DxilVariant::Lists)
    } else {
        (crate::shader_cache::host_shader(container)?, DxilVariant::Base)
    };
    Ok(native_half(host, programs, variant))
}

fn translate_pruned(container: &[u8], key: &PruneKey) -> Result<Translated, String> {
    use natezee_shader::{Container, FourCC};
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL) {
        Some(part) => natezee_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let host = match key {
        PruneKey::Ps { live_rt_mask, lists } => {
            crate::shader_cache::host_shader_ps_pruned(container, *live_rt_mask, *lists)?
        }
        PruneKey::Geo { live_rows, lists } => {
            crate::shader_cache::host_shader_geo_pruned(container, live_rows, *lists)?
        }
    };
    let mut out = native_half(host, programs, DxilVariant::Pruned(key.clone()));
    out.store_dxil();
    Ok(out)
}

/// [`Translated`] of `host` and the console programs of its container.
fn native_half(
    host: natezee_shader::emit::HostShader,
    programs: Vec<natezee_shader::NativeProgram>,
    variant: DxilVariant,
) -> Translated {
    use natezee_shader::HwStage;
    let stores = programs.is_empty() || programs.iter().any(stores);
    let stores_by_address = programs.is_empty() || programs.iter().any(stores_by_address);
    let stores_images = programs.is_empty() || programs.iter().any(stores_images);
    let threads = programs.iter().find_map(|p| match p.io {
        natezee_shader::native::StageIo::Cs(cs) => Some(cs.threads),
        _ => None,
    });
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    Translated {
        host,
        dxil: Mutex::new(None),
        variant,
        used,
        stores,
        stores_by_address,
        stores_images,
        threads,
        replaced: false,
    }
}

fn reload_dxil(container: &[u8], variant: &DxilVariant) -> Result<Vec<u8>, String> {
    if container.is_empty() {
        return Err("empty container".to_owned());
    }
    let host = match variant {
        DxilVariant::Base => crate::shader_cache::host_shader(container)?,
        DxilVariant::Lists => crate::shader_cache::host_shader_with_lists(container)?,
        DxilVariant::Quad => crate::shader_cache::host_shader_quad_masked(container)?,
        DxilVariant::Pruned(PruneKey::Ps { live_rt_mask, lists }) => {
            crate::shader_cache::host_shader_ps_pruned(container, *live_rt_mask, *lists)?
        }
        DxilVariant::Pruned(PruneKey::Geo { live_rows, lists }) => {
            crate::shader_cache::host_shader_geo_pruned(container, live_rows, *lists)?
        }
        DxilVariant::Synthetic => return Err("synthetic stage".to_owned()),
    };
    Ok(host.dxil)
}

fn parse_shed_dxil(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "false" | "no" | "off")
    )
}

pub(crate) fn shed_dxil_enabled() -> bool {
    parse_shed_dxil(std::env::var("NATEZEE_SHED_DXIL").ok().as_deref())
}

fn shed_slot_with<F>(container: &[u8], t: &Translated, reload: &F) -> usize
where
    F: Fn(&[u8], &DxilVariant) -> Result<Vec<u8>, String>,
{
    if t.replaced || container.is_empty() || matches!(t.variant, DxilVariant::Synthetic) {
        return 0;
    }
    let Some(held) = t.held_dxil() else {
        return 0;
    };
    let Ok(reloaded) = reload(container, &t.variant) else {
        return 0;
    };
    if reloaded != &*held {
        return 0;
    }
    t.take_dxil()
}

static SHEDDING_DXIL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Drops heap-resident translated DXIL bytecodes once warm pipeline creation
/// settles (`NATEZEE_SHED_DXIL=1` default), only when `shader_cache` is active and
/// reloads match bit-for-bit. Replacements and synthetic stages remain pinned.
pub(crate) fn shed_dxil() {
    if !shed_dxil_enabled() {
        return;
    }
    let (hits, misses) = crate::shader_cache::counts();
    if hits + misses == 0 {
        return;
    }
    if SHEDDING_DXIL
        .compare_exchange(
            false,
            true,
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Relaxed,
        )
        .is_err()
    {
        return;
    }
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            SHEDDING_DXIL.store(false, std::sync::atomic::Ordering::Release);
        }
    }
    let _guard = Guard;

    let list: Vec<Arc<Shader>> = {
        let shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = shaders.as_ref() else { return };
        map.values().cloned().collect()
    };

    let mut shed_count = 0usize;
    let mut shed_bytes = 0usize;
    let mut kept_subtract = 0u64;
    for shader in &list {
        for (is_primary, cell) in [
            (true, &shader.translated),
            (false, &shader.unreplaced),
            (false, &shader.quad),
            (false, &shader.lists),
        ] {
            if let Some(Some(t)) = cell.get() {
                let bytes = shed_slot_with(&shader.container, t, &reload_dxil);
                if bytes > 0 {
                    shed_count += 1;
                    shed_bytes += bytes;
                    if is_primary {
                        kept_subtract += bytes as u64;
                    }
                }
            }
        }
        let pruned_list: Vec<Arc<Translated>> = shader
            .pruned
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .flatten()
            .cloned()
            .collect();
        for t in pruned_list {
            let bytes = shed_slot_with(&shader.container, &t, &reload_dxil);
            if bytes > 0 {
                shed_count += 1;
                shed_bytes += bytes;
            }
        }
    }
    if kept_subtract > 0 {
        let _ = KEPT[3].fetch_update(
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
            |cur| Some(cur.saturating_sub(kept_subtract)),
        );
    }
    if shed_count > 0 {
        tracing::info!(
            shaders = shed_count,
            mb = format_args!("{:.1}", shed_bytes as f64 / (1024.0 * 1024.0)),
            "shaders: shed translated DXIL kept on disk"
        );
    }
}

/// The console's ray-tracing structure builder (`XboxBvhBuilder.dll`; its programs are the
/// ones with a spilled user-data table) never runs: its calls are answered by host structures
/// (`crate::bvh`), so its stages are dispatched only when those calls are not hooked. Its
/// pipelines are created by the DLL as any other; none gets a host pipeline, and a dispatch of
/// one is dropped (`draw.rs`).
/// Whether `shaders` are a pipeline of the structure builder.
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use natezee_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| natezee_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(natezee_shader::spill::is_spilled))
}

/// Whether the title's pipeline `this` is one of the structure builder's.
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// Whether a console program can store to buffer memory: it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that is not all known (an instruction of those kinds outside our table,
/// an indirect jump, code that does not decode). Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
fn stores(program: &natezee_shader::NativeProgram) -> bool {
    use natezee_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

/// Whether a console program can store to a texture through unordered
/// access: an image store or atomic, or code that does not decode. With
/// [`stores`] these are all of a program's unordered-access writes.
fn stores_images(program: &natezee_shader::NativeProgram) -> bool {
    use natezee_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        matches!(i.encoding, Encoding::Mimg) && i.name().is_none_or(|n| n.contains("store") || n.contains("atomic"))
    })
}

/// Whether a console program can store through a raw address (title
/// memory by address, `memory.rs`): a flat, global or scalar-memory store
/// or atomic, or code that is not all known. A program that reads by
/// address and stores only through its views writes no copy of title
/// memory by address.
fn stores_by_address(program: &natezee_shader::NativeProgram) -> bool {
    use natezee_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Smem | Encoding::Flat | Encoding::Global => {
                name.is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch"))
            }
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    host: Arc<make::Pending>,
    /// Its quad mask variant's ([`quad_pipeline`]): the one queued at the
    /// start if the list had it (`make::listed`), else queued when a draw
    /// first asks for it.
    quad: OnceLock<Arc<make::Pending>>,
    /// One of the ray-tracing structure builder's ([`of_builder`]): never made nor run.
    builder: bool,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::trace!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "pipeline: first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// The quad mask variant of a title pipeline's host pipeline: its pixel
/// program's variant in place of the program (`Shader::quad_translated`), or a
/// pixel stage that kills by the mask where it has none, and the sample mask
/// all enabled (the quad mask takes the pipeline's place). Queued on first use;
/// `None` while it is being made, or if it cannot be made.
pub(crate) fn quad_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    make::ready(p.quad.get_or_init(|| make::shared(make::Pending::quad_of(&p.host))))
}

/// Host pipelines queued and not made yet.
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Host pipelines, for the performance panel: made (compiled by the
/// driver) and loaded from the library since the start; being made now (our
/// translation and the driver's compile), and queued and not made yet.
pub(crate) fn host_counts() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    [blobs::MADE.load(Relaxed), blobs::LOADED.load(Relaxed), make::making_now(), make::waiting()]
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(feature = "diagnostics")]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "NATEZEE_SKIP_PIPELINES: expects 16-digit shader hashes, this one is ignored"
                );
                None
            }
        })
        .collect()
}

fn skipped_shader(shaders: &[Arc<Shader>]) -> Option<&str> {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("NATEZEE_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    });
    if hashes.is_empty() {
        return None;
    }
    shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(&pipeline(this).shaders).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(&p.shaders)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| {
                let why = make::missing(&p.host);
                if why.as_deref() == Some("being made") {
                    make::note_dropped(&p.host);
                }
                why
            })
    };
    if let Some(why) = why {
        note_why_of(this, why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why(why: String) {
    note_why_of(std::ptr::null_mut(), why);
}

/// [`note_why`] for a draw or dispatch of `this`: its listing line names
/// the pipeline's programs (and whether they are the structure builder's).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why_of(this: This, why: String) {
    crate::capture::op(0, || {
        let mut line = format!("DROPPED {why}");
        if !this.is_null() {
            let p = pipeline(this);
            for shader in &p.shaders {
                line.push_str(" | ");
                line.push_str(&shader.hash);
                if p.builder {
                    line.push_str(" (the structure builder's)");
                }
            }
        }
        line
    });
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    graphics: Option<Arc<host::GraphicsState>>,
    mut record: created::Record,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline: created");
    let host = make::Pending::new(shaders.clone(), graphics);
    let builder = of_builder(&shaders);
    // The structure builder's are never made; every other is queued for
    // the workers now, and listed for the next start.
    let host = if builder || shaders.is_empty() {
        Arc::new(host)
    } else {
        for s in &shaders {
            record.shader(s);
        }
        created::note(host.key(), &record, &shaders);
        make::created(host)
    };
    let quad = OnceLock::new();
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        host,
        quad,
        builder,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(shaders, None, created::Record::new(false), iid, out)
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        None,
        created::Record::new(false),
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes before the next subobject.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Bytes of a subobject the reader uses, excluding its trailing alignment.
/// Blend and sample-description subobjects are padded to 8 bytes for the next
/// subobject, but the final subobject need not include that padding.
fn subobject_data_size(kind: u32, padded_size: usize) -> usize {
    let data_size = match kind {
        8 => std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_BLEND_DESC>(),
        17 => std::mem::size_of::<windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC>(),
        _ => return padded_size,
    };
    4 + data_size
}

/// The exclusive end of a subobject. A missing alignment tail is allowed
/// only when the subobject's data ends exactly at the end of the stream.
fn subobject_end(at: usize, padded_size: usize, data_size: usize, total: usize) -> Option<usize> {
    let data_end = at.checked_add(data_size)?;
    let padded_end = at.checked_add(padded_size)?;
    if padded_end <= total {
        Some(padded_end)
    } else {
        (data_end == total).then_some(data_end)
    }
}
/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    let mut graphics = host::GraphicsState::default();
    let mut record = created::Record::new(true);
    let mut at = 0;
    while desc
        .size
        .checked_sub(at)
        .is_some_and(|remaining| remaining >= 8)
    {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject: of unknown size, the rest of the description is ignored"
            );
            break;
        };
        let data_size = subobject_data_size(kind, size);
        let Some(end) = subobject_end(at, size, data_size, desc.size) else {
            tracing::warn!(
                kind,
                at,
                size,
                data_size,
                total = desc.size,
                "pipeline subobject: truncated, the description is rejected"
            );
            return E_INVALIDARG;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8.
            let code = unsafe { &*desc.stream.add(at + 8).cast::<Bytecode>() };
            shaders.extend(copy(stage, code));
        }
        // SAFETY: the subobject's data bytes, `data_size`, were checked above.
        unsafe {
            if graphics.read(kind, desc.stream.add(at)) {
                record.subobject(kind, desc.stream.add(at), data_size);
            }
        }
        at = end;
    }
    hand_out(shaders, Some(Arc::new(graphics)), record, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

mod blobs;
pub(crate) use blobs::{WindowsIdentity, set_windows_identity};
mod catalog;
mod created;
pub(crate) mod host;
mod known;
mod make;
mod manifest;
pub(crate) mod samplers;

/// Has the blobs' writer append to the lists of the title's creations
/// (`blobs::save_soon`); called by the host's sweep.
pub(crate) fn save_lists_soon() {
    blobs::save_soon();
}

/// The pipelines' part of the report when the host device is removed
/// (`blobs::removal_note`).
pub(crate) fn removal_note() -> String {
    blobs::removal_note()
}

/// `dump` prints every thread's stack (`natezee_loader::dump_stacks`); the
/// stall observer calls it once a run, at its second report of a stall
/// (`crate::stall`).
pub fn stacks_at_stall(dump: fn()) {
    crate::stall::stacks_with(dump);
}

pub use make::configure_graphics_pipeline_residency;

/// Keeps compiled host pipelines, and the list of the pipelines the title
/// creates, in `dir` (a folder of the cache) across runs.
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    blobs::use_pipeline_cache(dir);
}

/// The title's watchdog heartbeat is at `at` (`natezee_loader::watchdog_heartbeat`):
/// while the title's threads wait for pipelines it is fed ([`make`]).
pub fn feed_watchdog_at(at: usize) {
    make::feed_watchdog_at(at);
}

/// Set once, before title code starts, only for builds with a verified loading
/// barrier (`render_phases_hooked`). Unknown builds retain the menu input hold.
static PHASE_WAIT_INSTALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn gate_menu_input(startup: bool, phase_wait_installed: bool) -> bool {
    startup && !phase_wait_installed
}

/// Whether the title is kept at its menu while its pipelines are made
/// (`make::holding_input`). When the verified render-phase loading barrier is
/// installed, menu navigation is allowed immediately while startup workers
/// keep running in burst mode until the queue drains.
pub fn holding_input() -> bool {
    gate_menu_input(make::holding_input(), PHASE_WAIT_INSTALLED.load(std::sync::atomic::Ordering::Acquire))
}

#[test]
fn only_a_working_render_phase_barrier_allows_input_during_startup() {
    assert!(gate_menu_input(true, false));
    assert!(!gate_menu_input(true, true));
    for installed in [false, true] {
        assert!(!gate_menu_input(false, installed));
    }
}

/// Holds the calling title thread until every queued pipeline is made
/// (`make::wait_until_all_made`).
pub fn wait_until_all_made() {
    make::wait_until_all_made();
}

/// The detour that calls [`wait_until_all_made`] is placed
/// (`make::render_phases_hooked`).
pub fn render_phases_hooked() {
    PHASE_WAIT_INSTALLED.store(true, std::sync::atomic::Ordering::Release);
    tracing::info!("pipelines: menu input enabled during startup, waiting at render phases");
    make::render_phases_hooked();
}

/// Before the host device is made (`blobs::prepare_host`).
pub(crate) fn prepare_host() {
    blobs::prepare_host();
}

/// At the end of a run: the pipelines' blobs still queued are written
/// (`blobs::end`), and the title's creations the lists on disk lack
/// (`created::save`).
pub fn save_pipeline_cache() {
    blobs::end();
    blobs::save_created();
}

/// The diagnostics report's line of the pipeline blobs (`blobs::report`).
#[cfg(feature = "diagnostics")]
pub(crate) fn blobs_report() {
    blobs::report();
}

/// Pixel programs translated (or taken from the cache) whose killed lanes go on with their
/// quad, and their kills (`natezee_shader::emit::live_quad_kills`).
#[cfg(feature = "diagnostics")]
static LIVE_QUADS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Compute programs translated (or taken from the cache), not replaced, whose console waves run
/// as two host waves that meet around their LDS accesses, with their meetings made and left out
/// (`natezee_shader::emit::HostShader::lds_meetings`).
#[cfg(feature = "diagnostics")]
static LDS_MEETINGS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The diagnostics report's line of [`LDS_MEETINGS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn lds_meetings_report() {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "compute programs whose console waves are two host waves meeting around their LDS accesses: {} \
         translated since the start, {} meetings made in them and {} left out where no LDS write lies since \
         they met (each named in a line \"console waves in two host waves\")",
        LDS_MEETINGS[0].load(Relaxed),
        LDS_MEETINGS[1].load(Relaxed),
        LDS_MEETINGS[2].load(Relaxed)
    );
}

/// Programs translated (or taken from the cache) that read other lanes as the console's lanes, and
/// those instructions, by kind (`natezee_shader::emit::lane_reads`): pixel reads within a quad,
/// compute samples with implicit derivatives, `ds_bpermute_b32` in a compute wave of 64.
#[cfg(feature = "diagnostics")]
static LANE_READS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The diagnostics report's line of [`LANE_READS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn lane_reads_report() {
    use std::sync::atomic::Ordering::Relaxed;
    let n = |k: usize| LANE_READS[k].load(Relaxed);
    tracing::debug!(
        "cross-lane reads as the console's, translated since the start: pixel programs reading within their \
         quads through quad operations (helper lanes included) {} ({} reads); compute programs sampling by \
         gradients from their quads {} ({} samples); compute programs permuting within each half of a wave of \
         64 {} ({} permutes)",
        n(0),
        n(1),
        n(2),
        n(3),
        n(4),
        n(5)
    );
}

/// The diagnostics report's line of [`LIVE_QUADS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn live_quads_report() {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "pixel programs whose killed lanes go on with their quad (structure::live_quad_sources): {} \
         translated since the start, {} kills in them (each named in a line \"killed lanes go on \
         with their quad\")",
        LIVE_QUADS[0].load(Relaxed),
        LIVE_QUADS[1].load(Relaxed)
    );
}

/// Inspects a DXIL container's `PSV0` resource table for promoted Direct Root
/// CBV slots (`b128..b135, space1`) and table-list SRV slots (`t252`/`t253, space1`).
/// Returns `(bound_direct_cbvs, binds_tables, binds_shifts)`.
fn psv0_direct_bindings(dxil: &[u8]) -> (Vec<u8>, bool, bool) {
    use natezee_shader::emit::{ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_TABLES, is_direct_constant_slot};
    use natezee_shader::{Container, FourCC};

    let Ok(c) = Container::parse(dxil) else {
        return (Vec::new(), false, false);
    };
    let Some(psv) = c.part(FourCC::PSV0).map(|p| p.data) else {
        return (Vec::new(), false, false);
    };
    let word = |at: usize| -> Option<u32> {
        psv.get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
    };
    let Some(info) = word(0).map(|v| v as usize) else {
        return (Vec::new(), false, false);
    };
    let Some(count) = word(4 + info).map(|v| v as usize) else {
        return (Vec::new(), false, false);
    };
    if count == 0 {
        return (Vec::new(), false, false);
    }
    let Some(stride) = word(8 + info).map(|v| v as usize) else {
        return (Vec::new(), false, false);
    };
    if stride < 16 {
        return (Vec::new(), false, false);
    }
    let mut direct_cbvs = Vec::new();
    let mut binds_tables = false;
    let mut binds_shifts = false;
    for i in 0..count {
        let at = 12 + info + i * stride;
        let (Some(kind), Some(space), Some(lower), Some(upper)) =
            (word(at), word(at + 4), word(at + 8), word(at + 12))
        else {
            break;
        };
        if space != ROOT_CBV_SPACE || upper < lower || upper - lower >= 256 {
            continue;
        }
        if kind == 2 {
            for reg in lower..=upper {
                if let Ok(slot) = u8::try_from(reg)
                    && is_direct_constant_slot(slot)
                    && !direct_cbvs.contains(&slot)
                {
                    direct_cbvs.push(slot);
                }
            }
        } else if kind == 4 {
            if (lower..=upper).contains(&u32::from(SLOT_TABLES)) {
                binds_tables = true;
            }
            if (lower..=upper).contains(&u32::from(SLOT_SHIFTS)) {
                binds_shifts = true;
            }
        }
    }
    (direct_cbvs, binds_tables, binds_shifts)
}

/// Restores uncompacted sparse console `b0` (`user_data`) dword indices from `lists_base`
/// onto `host` before `shader_replace::apply`, while preserving any extra `lists = false`
/// host words (`USER_DIRECT_SHIFTS`, `USER_VIEW_BIAS`, etc.) at the end of `lists_base`.
/// Hand-written replacement HLSLs hardcode original sparse console indices (`ud[1]`, `ud[2]`).
fn restore_sparse_user_data(
    host: &mut natezee_shader::emit::HostShader,
    lists_base: &natezee_shader::emit::HostShader,
) {
    let mut sparse = lists_base.user_data.clone();
    for u in &host.user_data {
        if !sparse
            .iter()
            .any(|e| e.root == u.root && e.slot == u.slot && e.dword == u.dword)
        {
            let index = sparse.iter().map(|e| e.index + 1).max().unwrap_or(0);
            sparse.push(natezee_shader::emit::UserData {
                index,
                slot: u.slot,
                root: u.root,
                dword: u.dword,
            });
        }
    }
    host.user_data = sparse;
}

/// Reconciles a replaced shader's `HostShader` interface after `shader_replace::apply`:
/// - If the replacement binds NO `cb128..cb135, space1` slots (all legacy replacements),
///   restores the exact `lists = true` interface (`lists_base`) while preserving the
///   replacement DXIL and any `.views` additions (`USER_RTAS` re-indexed onto `lists_base`).
/// - If the replacement DOES bind `cb128+` slots, retains ONLY the bound Direct Root CBVs
///   and trims any `SLOT_TABLES`/`SLOT_SHIFTS` SRVs temporarily injected for probing that
///   are not actually bound by the replacement DXIL.
fn reconcile_replaced_host(
    host: &mut natezee_shader::emit::HostShader,
    direct_orig_srvs: &[u8],
    direct_orig_user_len: usize,
    lists_base: Option<natezee_shader::emit::HostShader>,
    bound_direct: &[u8],
    binds_tables: bool,
    binds_shifts: bool,
) {
    use natezee_shader::emit::{SLOT_SHIFTS, SLOT_TABLES, is_direct_constant_slot, sites};

    if bound_direct.is_empty() {
        if let Some(mut lb) = lists_base {
            lb.dxil = std::mem::take(&mut host.dxil);
            lb.half_views = std::mem::take(&mut host.half_views);
            lb.half_accesses = host.half_accesses;
            lb.slot_views = std::mem::take(&mut host.slot_views);
            lb.lds_meetings = host.lds_meetings;
            // Re-apply any `.views` additions (`USER_RTAS`, `SLOT_RTAS`, RT UAVs)
            // appended by `shader_replace::apply` past `direct_orig_user_len`,
            // indexed cleanly against `lb.user_data` (without `USER_DIRECT_SHIFTS`).
            for u in host.user_data.iter().skip(direct_orig_user_len) {
                if !lb.user_data.iter().any(|e| e.root == u.root) {
                    let index = lb.user_data.iter().map(|e| e.index + 1).max().unwrap_or(0);
                    lb.user_data.push(natezee_shader::emit::UserData {
                        index,
                        slot: u.slot,
                        root: u.root,
                        dword: u.dword,
                    });
                }
            }
            for &s in &host.root_srvs {
                if sites::is_rtas_slot(s) && !lb.root_srvs.contains(&s) {
                    lb.root_srvs.push(s);
                }
            }
            for &u in &host.root_uavs {
                if !lb.root_uavs.contains(&u) {
                    lb.root_uavs.push(u);
                }
            }
            *host = lb;
        }
        return;
    }

    host.direct_constants.retain(|d| bound_direct.contains(&d.root_slot));
    host.root_cbvs
        .retain(|&s| !is_direct_constant_slot(s) || bound_direct.contains(&s));
    host.root_srvs.retain(|&s| {
        if s == SLOT_TABLES && !direct_orig_srvs.contains(&s) && !binds_tables {
            return false;
        }
        if s == SLOT_SHIFTS && !direct_orig_srvs.contains(&s) && !binds_shifts {
            return false;
        }
        true
    });
}

#[cfg(test)]
mod stream_tests {
    use super::{reconcile_replaced_host, subobject_data_size, subobject_end};

    #[test]
    fn stream_subobject_bounds_allow_only_missing_final_padding() {
        // Blend (336 padded, 332 read) and sample description (16 padded,
        // 12 read) may omit their final 4-byte alignment tail.
        assert_eq!(subobject_data_size(8, 336), 332);
        assert_eq!(subobject_data_size(17, 16), 12);
        assert_eq!(subobject_end(0, 336, 332, 336), Some(336));
        assert_eq!(subobject_end(0, 336, 332, 332), Some(332));
        assert_eq!(subobject_end(0, 16, 12, 12), Some(12));

        // Rasterizer's 48 bytes are its 4-byte type plus 44-byte data, not
        // trailing padding; other subobjects have no optional tail either.
        assert_eq!(subobject_data_size(10, 48), 48);
        assert_eq!(subobject_data_size(9, 8), 8);
        assert_eq!(subobject_end(0, 48, 48, 48), Some(48));
        assert_eq!(subobject_end(0, 8, 8, 8), Some(8));
        assert_eq!(subobject_end(8, 8, 8, 16), Some(16));

        // Partial padding is not enough to start another subobject.
        assert_eq!(subobject_end(0, 336, 332, 333), None);
        assert_eq!(subobject_end(0, 336, 332, 335), None);
        assert_eq!(subobject_end(0, 336, 332, 331), None);
        assert_eq!(subobject_end(0, 16, 12, 13), None);
        assert_eq!(subobject_end(0, 16, 12, 15), None);

        // Checked arithmetic still rejects wrapped offsets and ends.
        assert_eq!(subobject_end(usize::MAX, 8, 4, usize::MAX), None);
        assert_eq!(subobject_end(usize::MAX - 3, 8, 4, usize::MAX), None);
    }

    #[test]
    fn reconcile_replaced_host_preserves_legacy_and_enables_direct_cbvs() {
        use natezee_shader::emit::{
            DirectConstant, HostShader, SLOT_DIRECT_BASE, SLOT_SHIFTS, SLOT_TABLES, USER_DIRECT_SHIFTS, UserData,
            sites,
        };
        use natezee_shader::RootType;

        let make_host = |direct: bool| HostShader {
            stage: natezee_shader::HwStage::Ps,
            dxil: vec![1, 2, 3],
            user_data: if direct {
                vec![
                    UserData { index: 8, slot: 0, root: RootType::Table, dword: 0 },
                    UserData { index: 9, slot: 1, root: RootType::Table, dword: 0 },
                    UserData { index: 11, slot: 0, root: RootType::Other(USER_DIRECT_SHIFTS), dword: 0 },
                ]
            } else {
                vec![
                    UserData { index: 8, slot: 0, root: RootType::Table, dword: 0 },
                    UserData { index: 9, slot: 1, root: RootType::Table, dword: 0 },
                ]
            },
            root_cbvs: if direct {
                vec![SLOT_DIRECT_BASE, SLOT_DIRECT_BASE + 1, SLOT_DIRECT_BASE + 2]
            } else {
                Vec::new()
            },
            root_srvs: vec![SLOT_TABLES, SLOT_SHIFTS],
            root_uavs: Vec::new(),
            static_samplers: Vec::new(),
            samplers: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            slot_views: vec![(0, natezee_shader::emit::EVERY_ENTRY), (1, natezee_shader::emit::EVERY_ENTRY)],
            direct_constants: if direct {
                vec![
                    DirectConstant { table_param: 1, entry: 42, root_slot: SLOT_DIRECT_BASE, end: 1360 },
                    DirectConstant { table_param: 1, entry: 40, root_slot: SLOT_DIRECT_BASE + 1, end: 64 },
                    DirectConstant { table_param: 1, entry: 41, root_slot: SLOT_DIRECT_BASE + 2, end: 80 },
                ]
            } else {
                Vec::new()
            },
            constant_reads: Vec::new(),
            lds_meetings: [0; 2],
        };

        // Case A: Legacy replacement with `.views` added (binds no cb128+).
        let mut legacy = make_host(true);
        let orig_srvs = legacy.root_srvs.clone();
        let orig_user_len = legacy.user_data.len();
        legacy.dxil = vec![9, 9, 9];
        legacy.user_data.push(UserData {
            index: 12,
            slot: 1,
            root: RootType::Other(sites::USER_RTAS),
            dword: 16,
        });
        legacy.root_srvs.push(sites::SLOT_RTAS);
        reconcile_replaced_host(&mut legacy, &orig_srvs, orig_user_len, Some(make_host(false)), &[], true, true);
        assert_eq!(legacy.dxil, vec![9, 9, 9]);
        assert!(legacy.direct_constants.is_empty());
        assert!(legacy.root_cbvs.is_empty());
        assert!(legacy.root_srvs.contains(&sites::SLOT_RTAS));
        // `USER_RTAS` re-indexed to 10 (immediately after index 9 in `lists_base`, NOT 12).
        let rtas_ud = legacy
            .user_data
            .iter()
            .find(|u| u.root == RootType::Other(sites::USER_RTAS))
            .expect("USER_RTAS preserved");
        assert_eq!(rtas_ud.index, 10);

        // Case B: Direct Root CBV replacement binding cb128 & cb130 (drops unused cb129 + unrequested t253).
        let mut direct_rep = make_host(true);
        let orig_srvs_no_shifts = vec![SLOT_TABLES];
        let orig_user_len = direct_rep.user_data.len();
        reconcile_replaced_host(
            &mut direct_rep,
            &orig_srvs_no_shifts,
            orig_user_len,
            Some(make_host(false)),
            &[SLOT_DIRECT_BASE, SLOT_DIRECT_BASE + 2],
            true,
            false,
        );
        assert_eq!(direct_rep.root_cbvs, vec![SLOT_DIRECT_BASE, SLOT_DIRECT_BASE + 2]);
        assert_eq!(direct_rep.direct_constants.len(), 2);
        assert_eq!(direct_rep.direct_constants[0].root_slot, SLOT_DIRECT_BASE);
        assert_eq!(direct_rep.direct_constants[1].root_slot, SLOT_DIRECT_BASE + 2);
        assert_eq!(direct_rep.root_srvs, vec![SLOT_TABLES]);
        assert!(direct_rep.user_data.iter().any(|u| u.root == RootType::Other(USER_DIRECT_SHIFTS)));
    }

    #[test]
    fn restore_sparse_user_data_uncompacts_v54_for_replacements() {
        use super::restore_sparse_user_data;
        use natezee_shader::emit::{HostShader, USER_DIRECT_SHIFTS, USER_ZERO, UserData};
        use natezee_shader::RootType;

        let empty = || HostShader {
            stage: natezee_shader::HwStage::Ps,
            dxil: Vec::new(),
            user_data: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            static_samplers: Vec::new(),
            samplers: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            slot_views: Vec::new(),
            direct_constants: Vec::new(),
            constant_reads: Vec::new(),
            lds_meetings: [0; 2],
        };
        let mut lists_base = empty();
        lists_base.user_data = vec![
            UserData { index: 8, slot: 0, root: RootType::Table, dword: 0 },
            UserData { index: 9, slot: 1, root: RootType::Table, dword: 0 },
            UserData { index: 10, slot: 0, root: RootType::Other(USER_ZERO), dword: 0 },
        ];
        // Simulated V5-4 compacted `lists = false` user_data (0..3 instead of 8..11).
        let mut compacted = empty();
        compacted.user_data = vec![
            UserData { index: 0, slot: 0, root: RootType::Table, dword: 0 },
            UserData { index: 1, slot: 1, root: RootType::Table, dword: 0 },
            UserData { index: 2, slot: 0, root: RootType::Other(USER_DIRECT_SHIFTS), dword: 0 },
            UserData { index: 3, slot: 0, root: RootType::Other(USER_ZERO), dword: 0 },
        ];
        restore_sparse_user_data(&mut compacted, &lists_base);
        let mapped: Vec<(u32, RootType, u8, u32)> = compacted
            .user_data
            .iter()
            .map(|u| (u.index, u.root, u.slot, u.dword))
            .collect();
        assert_eq!(
            mapped,
            vec![
                (8, RootType::Table, 0, 0),
                (9, RootType::Table, 1, 0),
                (10, RootType::Other(USER_ZERO), 0, 0),
                (11, RootType::Other(USER_DIRECT_SHIFTS), 0, 0),
            ]
        );
    }

    #[test]
    fn shed_dxil_flag_parser_defaults_on_and_honors_opt_out() {
        use super::parse_shed_dxil;
        assert!(parse_shed_dxil(None));
        assert!(parse_shed_dxil(Some("1")));
        assert!(parse_shed_dxil(Some("true")));
        assert!(!parse_shed_dxil(Some("0")));
        assert!(!parse_shed_dxil(Some("false")));
        assert!(!parse_shed_dxil(Some("OFF")));
        assert!(!parse_shed_dxil(Some("no")));
    }

    #[test]
    fn store_dxil_moves_host_dxil_and_clears_vec() {
        use super::{DxilVariant, Translated};
        use std::sync::Mutex;

        let mut host = natezee_shader::emit::host::stub_ps();
        host.dxil = vec![1, 2, 3, 4];
        let mut t = Translated {
            host,
            dxil: Mutex::new(None),
            variant: DxilVariant::Base,
            used: Vec::new(),
            stores: false,
            stores_by_address: false,
            stores_images: false,
            threads: None,
            replaced: false,
        };
        t.store_dxil();
        assert!(t.host.dxil.is_empty());
        assert_eq!(t.dxil_len(), 4);
        assert_eq!(t.held_dxil().as_deref(), Some(&[1, 2, 3, 4][..]));
    }

    #[test]
    fn shed_and_reload_round_trip_without_repinning() {
        use super::{DxilVariant, Shader, Translated, shed_slot_with};
        use std::collections::HashMap;
        use std::sync::{Mutex, OnceLock};

        let expected = vec![0x44, 0x58, 0x42, 0x43, 42, 99];
        let mut host = natezee_shader::emit::host::stub_ps();
        host.dxil = expected.clone();
        let mut t = Translated {
            host,
            dxil: Mutex::new(None),
            variant: DxilVariant::Base,
            used: Vec::new(),
            stores: false,
            stores_by_address: false,
            stores_images: false,
            threads: None,
            replaced: false,
        };
        t.store_dxil();
        let cell = OnceLock::new();
        let _ = cell.set(Some(t));
        let shader = Shader {
            stage: "pixel",
            hash: "0123456789abcdef".to_owned(),
            container: vec![0xAA, 0xBB],
            translated: cell,
            unreplaced: OnceLock::new(),
            quad: OnceLock::new(),
            lists: OnceLock::new(),
            pruned: Mutex::new(HashMap::new()),
        };

        let t_ref = shader.translated().unwrap();
        let freed = shed_slot_with(&shader.container, t_ref, &|_, _| Ok(expected.clone()));
        assert_eq!(freed, expected.len());
        assert!(t_ref.held_dxil().is_none());
        assert_eq!(t_ref.dxil_len(), 0);
        // Repeating shed returns 0 and leaves slot None.
        assert_eq!(shed_slot_with(&shader.container, t_ref, &|_, _| Ok(expected.clone())), 0);
    }

    #[test]
    fn shed_dxil_opt_out_replaced_and_unpersisted_are_not_shed() {
        use super::{DxilVariant, Translated, shed_slot_with};
        use std::sync::Mutex;

        let make = |replaced: bool, variant: DxilVariant| {
            let mut host = natezee_shader::emit::host::stub_ps();
            host.dxil = vec![7, 8, 9];
            let mut t = Translated {
                host,
                dxil: Mutex::new(None),
                variant,
                used: Vec::new(),
                stores: false,
                stores_by_address: false,
                stores_images: false,
                threads: None,
                replaced,
            };
            t.store_dxil();
            t
        };

        let replaced_t = make(true, DxilVariant::Base);
        assert_eq!(shed_slot_with(&[1, 2], &replaced_t, &|_, _| Ok(vec![7, 8, 9])), 0);
        assert!(replaced_t.held_dxil().is_some());

        let empty_container_t = make(false, DxilVariant::Base);
        assert_eq!(shed_slot_with(&[], &empty_container_t, &|_, _| Ok(vec![7, 8, 9])), 0);
        assert!(empty_container_t.held_dxil().is_some());

        let synth_t = make(false, DxilVariant::Synthetic);
        assert_eq!(shed_slot_with(&[1, 2], &synth_t, &|_, _| Ok(vec![7, 8, 9])), 0);
        assert!(synth_t.held_dxil().is_some());

        let uncached_t = make(false, DxilVariant::Base);
        assert_eq!(shed_slot_with(&[1, 2], &uncached_t, &|_, _| Err("missing".to_owned())), 0);
        assert!(uncached_t.held_dxil().is_some());

        let mismatch_t = make(false, DxilVariant::Base);
        assert_eq!(shed_slot_with(&[1, 2], &mismatch_t, &|_, _| Ok(vec![7, 8, 0])), 0);
        assert!(mismatch_t.held_dxil().is_some());
    }
}
