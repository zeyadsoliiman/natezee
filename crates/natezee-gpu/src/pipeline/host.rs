//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`natezee_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::sync::{Arc, LazyLock, OnceLock, RwLock};

use natezee_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR};

use super::{Shader, Translated};
use crate::host::host;

#[cfg(test)]
#[path = "host/tests.rs"]
mod tests;

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
}

// SAFETY: `inputs`'s `SemanticName` pointers reference the `CString` heap buffers owned by
// `names`; after construction the state is only read.
unsafe impl Send for GraphicsState {}
// SAFETY: as above.
unsafe impl Sync for GraphicsState {}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        }
    }
}

/// Integer render target formats: D3D12 cannot blend into them.
fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// The title's blend state as the host takes it: blending off on integer
/// render targets. The console ignores blending there, and titles leave it
/// on (the world sets it on an `R8_UINT` target), but D3D12 does not allow
/// it: vkd3d-proton refuses such a pipeline with `E_INVALIDARG` ("using
/// integer format is not supported"), and its draws are lost. With one
/// description for every target, each target gets its own copy so the
/// others keep theirs.
fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let per_target = blend.IndependentBlendEnable.as_bool();
    let blends = |i: usize| {
        blend.RenderTarget[if per_target { i } else { 0 }]
            .BlendEnable
            .as_bool()
    };
    if !(0..count).any(|i| integer_format(targets.RTFormats[i]) && blends(i)) {
        return *blend;
    }
    let mut host = *blend;
    if !per_target {
        host.IndependentBlendEnable = true.into();
        host.RenderTarget = [blend.RenderTarget[0]; 8];
    }
    for i in 0..count {
        if integer_format(targets.RTFormats[i]) {
            host.RenderTarget[i].BlendEnable = false.into();
        }
    }
    host
}

impl GraphicsState {
    /// Whether a draw can set the quad sample mask with this pipeline (the
    /// title's dithered fade-in, `super::quad_pipeline`): depth-tested,
    /// depth format 20, triangles, one sample. Every quad mask variant seen
    /// in a catalog was of such a pipeline, but most pipelines of that kind
    /// never get one asked for.
    pub(crate) fn takes_quad_mask(&self) -> bool {
        self.depth.DepthEnable.as_bool() && self.depth_format.0 == 20 && self.topology.0 == 3 && self.samples.Count == 1
    }

    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers). Whether it took anything from it.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) -> bool {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return false;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(
                            f.0 as u32,
                        )) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => return false,
            }
        }
        true
    }

    /// Installs input layout elements directly from owned semantic names and
    /// `[semantic_index, format, input_slot, aligned_byte_offset, input_slot_class, instance_data_step_rate]`
    /// records (matching `read(12, ...)` without an intermediate copy).
    pub(crate) fn set_input_layout(
        &mut self,
        names: Vec<CString>,
        fields: impl IntoIterator<Item = [u32; 6]>,
    ) {
        self.names = names;
        self.inputs = self
            .names
            .iter()
            .zip(fields)
            .map(|(name, f)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: f[0],
                Format: DXGI_FORMAT(crate::resource::pc_format(f[1]) as i32),
                InputSlot: f[2],
                AlignedByteOffset: f[3],
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(f[4] as i32),
                InstanceDataStepRate: f[5],
            })
            .collect();
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// its blob on disk and of the key a title pipeline has across runs.
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: d.DepthEnable,
            DepthWriteMask: d.DepthWriteMask,
            DepthFunc: d.DepthFunc,
            StencilEnable: d.StencilEnable,
            StencilReadMask: d.StencilReadMask,
            StencilWriteMask: d.StencilWriteMask,
            FrontFace: d.FrontFace,
            BackFace: d.BackFace,
            DepthBoundsTestEnable: self.depth_bounds.into(),
        }
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                } else {
                    e.AlignedByteOffset
                };
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                // Saturating: a catalog record can name an offset near
                // u32::MAX, which wrapped (or panicked in debug) here.
                next[slot] = offset.saturating_add(bytes);
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

/// How a `RECTANGLES` (`TOPO(19)`) pipeline turns each 3-vertex console
/// rectangle into two triangles on the host.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RectMode {
    /// Not a rectangle pipeline, or falls back to CPU vertex-buffer expansion.
    None,
    /// Completed in a host geometry stage (`natezee_shader::emit::rect_list_gs`):
    /// draws go out as 3 vertices per rectangle.
    GeometryShader,
    /// Completed directly in a zero-GS vertex shader replacement: no GS stage
    /// is attached and `draw` / `indirect` expand counts `3 -> 6` vertices per
    /// rectangle into a native `TRIANGLELIST`.
    ExpandTriangles,
}

/// Vertex shader hashes whose replacement (`shaders/replace/<hash>.vertex.hlsl`)
/// expands each console 3-vertex rectangle into 6 triangle-list vertices without
/// a geometry shader, reading only system values (`SV_VertexID`/`SV_InstanceID`).
/// Sorted for binary search.
const ZERO_GS_RECT_VS: &[&str] = &[
    "1d7b30217b395cd8", // tiled-lighting TOPO(19) VS
    "23f70fe3863757dc", // tiled-lighting TOPO(19) VS
    "25ebc92075b62822", // tiled-lighting TOPO(19) VS
    "72c739b61097456d", // tiled-lighting TOPO(19) VS
    "e732a8b4bea4c0dd", // VS_TileGridDefaultPass (DoF composite)
];

/// Parsed DXBC `ISG1`/`OSG1` signature element for zero-GS compatibility checks.
struct DxbcSigElem<'a> {
    name: &'a [u8],
    index: u32,
    sys_val: u32,
    mask: u8,
    rw_mask: u8,
}

/// Parses a DXBC `ISG1`/`OSG1` part into its signature elements.
fn parse_dxbc_sig(part: &[u8]) -> Option<Vec<DxbcSigElem<'_>>> {
    let u32_at = |at: usize| -> Option<u32> {
        let bytes: [u8; 4] = part.get(at..at + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(bytes))
    };
    let count = u32_at(0)? as usize;
    let base = u32_at(4)? as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = base.checked_add(32usize.checked_mul(i)?)?;
        let name_at = u32_at(at + 4)? as usize;
        let name = part.get(name_at..)?.split(|&b| b == 0).next()?;
        out.push(DxbcSigElem {
            name,
            index: u32_at(at + 8)?,
            sys_val: u32_at(at + 12)?,
            mask: *part.get(at + 24)?,
            rw_mask: *part.get(at + 25)?,
        });
    }
    Some(out)
}

/// Whether a `RECTANGLES` (`TOPO(19)`) pipeline can bypass `rect_list_gs` and
/// run in `RectMode::ExpandTriangles`:
/// - the vertex shader is in [`ZERO_GS_RECT_VS`] and its replacement is active;
/// - the replacement VS reads zero vertex-buffer inputs (`ISG1` has only
///   system values) and exports `SV_Position`;
/// - the pixel shader (if present) does not require `SV_PrimitiveID`,
///   `SV_Barycentrics`, or `AttributeAtVertex` (`SFI0` bit 17 = `0x2_0000`),
///   and every non-system-value input it reads is exported by the VS.
fn zero_gs_rect_eligible(vs_hash: &str, vs_replaced: bool, vs_dxil: &[u8], ps_dxil: Option<&[u8]>) -> bool {
    if !vs_replaced || ZERO_GS_RECT_VS.binary_search(&vs_hash).is_err() {
        return false;
    }
    let Ok(vs) = natezee_shader::Container::parse(vs_dxil) else {
        return false;
    };
    // Confirm the replacement VS reads no IA vertex buffer inputs.
    if let Some(isg) = vs.part(natezee_shader::FourCC::ISG1) {
        let Some(inputs) = parse_dxbc_sig(isg.data) else {
            return false;
        };
        if inputs.iter().any(|e| e.sys_val == 0) {
            return false;
        }
    }
    let Some(osg) = vs.part(natezee_shader::FourCC::OSG1).and_then(|p| parse_dxbc_sig(p.data)) else {
        return false;
    };
    // D3D_NAME_POSITION == 1.
    if !osg.iter().any(|e| e.sys_val == 1) {
        return false;
    }
    let Some(ps_bytes) = ps_dxil else {
        return true;
    };
    let Ok(ps) = natezee_shader::Container::parse(ps_bytes) else {
        return false;
    };
    // D3D_SHADER_REQUIRES_BARYCENTRICS (covers SV_Barycentrics and AttributeAtVertex).
    const D3D_SHADER_REQUIRES_BARYCENTRICS: u32 = 0x2_0000;
    if let Some(sfi) = ps.part(natezee_shader::FourCC::SFI0) {
        let Some(flags) = sfi.data.get(0..4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes) else {
            return false;
        };
        if flags & D3D_SHADER_REQUIRES_BARYCENTRICS != 0 {
            return false;
        }
    }
    if let Some(isg) = ps.part(natezee_shader::FourCC::ISG1) {
        let Some(inputs) = parse_dxbc_sig(isg.data) else {
            return false;
        };
        for inp in inputs {
            // Reject SV_PrimitiveID (7) and SV_Barycentrics (23): splitting one
            // rectangle into two triangles changes primitive ID and barycentrics.
            if inp.sys_val == 7 || inp.sys_val == 23 {
                return false;
            }
            if inp.sys_val == 0 && inp.rw_mask != 0 {
                let matched = osg.iter().any(|o| {
                    o.sys_val == 0
                        && o.index == inp.index
                        && o.name.eq_ignore_ascii_case(inp.name)
                        && (o.mask & inp.mask) == inp.mask
                });
                if !matched {
                    return false;
                }
            }
        }
    }
    true
}

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Root UAVs: one-view tables.
    pub(crate) root_uavs: Vec<(u8, u32)>,
    /// The program walks structures by the sites table
    /// (`natezee_shader::emit::sites::listed`) and binds no host structure
    /// view: what `crate::rt::walks_bound` is told of at each bind.
    pub(crate) walks_listed: bool,
    /// Its replacement picks structures from the view heap
    /// (`crate::shader_replace::heap_structures`): each bind keeps what the
    /// heap's structure slots show (`crate::rt::heap_structures`).
    pub(crate) heap_structures: bool,
    /// The stage runs its program's quad mask variant (`Shader::quad_translated`).
    pub(crate) quad: bool,
    /// It runs the translation that reads every table constant view through the
    /// lists (`Shader::lists_translated`): its pipeline's root SRVs of them passed 64 dwords.
    pub(crate) lists: bool,
    /// The stage fell back to the unreplaced translation after D3D12 refused
    /// a pipeline that used a shader replacement (`Shader::unreplaced_translated`).
    pub(crate) fallback: bool,
    /// Optional PSO-specialized dead-output-pruned translation (`Shader::pruned_translated`).
    pub(crate) specialized: Option<Arc<Translated>>,
    /// What a bind reads of the stage's program ([`Plan`]).
    pub(crate) plan: Plan,
}

/// What a bind of a stage reads of its program alone, laid out once when
/// the host pipeline is made (`crate::draw`'s `bind` and `table_lists`).
pub(crate) struct Plan {
    /// It reads its view tables through lists (`t<SLOT_TABLES>`).
    pub(crate) lists: bool,
    /// It reads title memory by address (`t<SLOT_MEMORY>`); it traces a
    /// host structure (a structure view's root SRV).
    pub(crate) memory: bool,
    pub(crate) structures: bool,
    /// The root SRV slots whose raw view's early bytes the shader adds
    /// (`USER_VIEW_BIAS`), one bit per slot.
    pub(crate) biased: [u64; 4],
    /// The user-data entry that holds structure view k's title address:
    /// (root parameter, dword).
    pub(crate) structure_user: [Option<(u8, u32)>; natezee_shader::emit::sites::RTAS_VIEWS as usize],
    /// The used-resource entries read through tables.
    pub(crate) table_used: Vec<natezee_shader::UsedResource>,
    /// The tables whose user-data dword the stage reads or whose entries it
    /// names, by root parameter in order.
    pub(crate) tables: Vec<TablePlan>,
    /// The table constant views it reads through root SRVs of their own
    /// (`direct_constants`): their entries are in no list of `tables`.
    pub(crate) direct: Vec<natezee_shader::emit::DirectConstant>,
}

/// One table of a [`Plan`].
pub(crate) struct TablePlan {
    pub(crate) slot: u8,
    /// Its used-resource entries.
    pub(crate) used: Vec<natezee_shader::UsedResource>,
    /// The kind the stage names entry k as (its first used-resource entry
    /// there), for k up to the highest entry it names.
    pub(crate) named: Vec<Option<natezee_shader::ResourceType>>,
    /// The entries it names, a bit each (entry k: bit k % 64 of word
    /// k / 64): what a bind tests a list's owed entries against.
    pub(crate) named_bits: Vec<u64>,
    /// The views it picks by a root constant (`root_indexed_views`).
    pub(crate) indexed: Vec<natezee_shader::resource::RootIndexedView>,
    /// The entries the shader moves halves through (`half_views`), in order,
    /// each once; and their dwords as the shader gives them.
    pub(crate) halves: Vec<u32>,
    pub(crate) half_dwords: Vec<u32>,
    /// The entries whose dword the shader takes as a view's slot alone
    /// (`slot_views`), as bits (entry k is bit k % 64 of word k / 64);
    /// `every_slot`: every entry of the table. At the others a buffer
    /// view's bytes may be named by their place.
    pub(crate) slot_bits: Vec<u64>,
    pub(crate) every_slot: bool,
    /// Table entries promoted to root SRVs (`direct_constants`) for this stage:
    /// bit `entry % 64` of word `entry / 64`. This stage never reads them from
    /// `SLOT_TABLES`, so `State::stand` may defer resolving them unless another
    /// stage binds the table without promoting them.
    pub(crate) direct_bits: Vec<u64>,
    /// The constant views in the table the shader reads (`constant_reads`):
    /// dword of the view, end of its reads at fixed offsets, reads at
    /// computed ones. Diagnostics builds.
    #[cfg(feature = "diagnostics")]
    pub(crate) constant_reads: Vec<(u32, u32, u32)>,
}

impl Plan {
    fn of(t: &Translated) -> Plan {
        use natezee_shader::RootType;
        use natezee_shader::emit::{SLOT_MEMORY, SLOT_TABLES, USER_VIEW_BIAS, sites};
        let host = &t.host;
        let mut biased = [0u64; 4];
        for u in host.user_data.iter().filter(|u| u.root == RootType::Other(USER_VIEW_BIAS)) {
            biased[usize::from(u.slot / 64)] |= 1 << (u.slot % 64);
        }
        let mut structure_user = [None; sites::RTAS_VIEWS as usize];
        for (k, user) in structure_user.iter_mut().enumerate() {
            *user = host
                .user_data
                .iter()
                .find(|u| u.root == RootType::Other(sites::USER_RTAS + k as u32))
                .map(|u| (u.slot, u.dword));
        }
        // (A constant view read through a root SRV of its own is no list's.)
        let direct = |u: &natezee_shader::UsedResource| {
            u.kind == natezee_shader::ResourceType::Cbv
                && host.direct_constants.iter().any(|d| (d.table_param, d.entry) == (u.slot, u.table_offset_dwords / 8))
        };
        let table_used: Vec<_> = t.used.iter().filter(|u| u.root == RootType::Table && !direct(u)).copied().collect();
        let mut slots: Vec<u8> = host
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .chain(table_used.iter().map(|u| u.slot))
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let tables = slots
            .into_iter()
            .map(|slot| {
                let used: Vec<_> = table_used.iter().filter(|u| u.slot == slot).copied().collect();
                let mut named = Vec::new();
                for u in &used {
                    let k = (u.table_offset_dwords / 8) as usize;
                    if named.len() <= k {
                        named.resize(k + 1, None);
                    }
                    named[k].get_or_insert(u.kind);
                }
                let mut named_bits = vec![0u64; named.len().div_ceil(64)];
                for (k, _) in named.iter().enumerate().filter(|(_, kind)| kind.is_some()) {
                    named_bits[k / 64] |= 1 << (k % 64);
                }
                let half_dwords: Vec<u32> = host.half_views.iter().filter(|h| h.0 == slot).map(|h| h.1).collect();
                let mut halves: Vec<u32> = half_dwords.iter().map(|d| d / 8).collect();
                halves.sort_unstable();
                halves.dedup();
                TablePlan {
                    slot,
                    used,
                    named,
                    named_bits,
                    indexed: host.root_indexed_views.iter().filter(|v| v.table_slot == slot).copied().collect(),
                    halves,
                    half_dwords,
                    slot_bits: {
                        let mut bits = Vec::new();
                        for v in host.slot_views.iter().filter(|v| v.0 == slot && v.1 != natezee_shader::emit::EVERY_ENTRY) {
                            let at = v.1 as usize / 64;
                            if bits.len() <= at {
                                bits.resize(at + 1, 0u64);
                            }
                            bits[at] |= 1 << (v.1 % 64);
                        }
                        bits
                    },
                    every_slot: host.slot_views.contains(&(slot, natezee_shader::emit::EVERY_ENTRY)),
                    direct_bits: {
                        let mut bits = Vec::new();
                        for d in host.direct_constants.iter().filter(|d| d.table_param == slot) {
                            let at = d.entry as usize / 64;
                            if bits.len() <= at {
                                bits.resize(at + 1, 0u64);
                            }
                            bits[at] |= 1 << (d.entry % 64);
                        }
                        bits
                    },
                    #[cfg(feature = "diagnostics")]
                    constant_reads: host
                        .constant_reads
                        .iter()
                        .filter(|r| r.0 == slot)
                        .map(|&(_, dword, end, computed)| (dword, end, computed))
                        .collect(),
                }
            })
            .collect();
        Plan {
            lists: host.root_srvs.contains(&SLOT_TABLES),
            memory: host.root_srvs.contains(&SLOT_MEMORY),
            structures: host.root_srvs.iter().any(|&s| sites::is_rtas_slot(s)),
            biased,
            structure_user,
            table_used,
            tables,
            direct: host.direct_constants.clone(),
        }
    }

    /// Whether the shader adds the early bytes of root SRV `slot`'s raw view.
    pub(crate) fn biased(&self, slot: u8) -> bool {
        self.biased[usize::from(slot / 64)] & 1 << (slot % 64) != 0
    }
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        if let Some(t) = &self.specialized {
            return t;
        }
        translation(&self.shader, self.quad, self.lists, self.fallback)
            .expect("host pipelines are made from translated shaders")
    }

    pub(crate) fn dxil_bytes(&self) -> Arc<[u8]> {
        self.shader
            .dxil_bytes(self.translated())
            .expect("host pipelines have translated DXIL bytes")
    }
}

/// Channels physically present in a render-target format (bits 0..4 = RGBA).
/// Conservative `0xF` for any 4-channel, alpha-only, or unlisted format.
fn format_channel_mask(f: DXGI_FORMAT) -> u8 {
    match f {
        DXGI_FORMAT_UNKNOWN => 0,
        DXGI_FORMAT_R32_TYPELESS
        | DXGI_FORMAT_R32_FLOAT
        | DXGI_FORMAT_R32_UINT
        | DXGI_FORMAT_R32_SINT
        | DXGI_FORMAT_R16_TYPELESS
        | DXGI_FORMAT_R16_FLOAT
        | DXGI_FORMAT_R16_UNORM
        | DXGI_FORMAT_R16_UINT
        | DXGI_FORMAT_R16_SNORM
        | DXGI_FORMAT_R16_SINT
        | DXGI_FORMAT_R8_TYPELESS
        | DXGI_FORMAT_R8_UNORM
        | DXGI_FORMAT_R8_UINT
        | DXGI_FORMAT_R8_SNORM
        | DXGI_FORMAT_R8_SINT => 0x1,
        DXGI_FORMAT_R32G32_TYPELESS
        | DXGI_FORMAT_R32G32_FLOAT
        | DXGI_FORMAT_R32G32_UINT
        | DXGI_FORMAT_R32G32_SINT
        | DXGI_FORMAT_R16G16_TYPELESS
        | DXGI_FORMAT_R16G16_FLOAT
        | DXGI_FORMAT_R16G16_UNORM
        | DXGI_FORMAT_R16G16_UINT
        | DXGI_FORMAT_R16G16_SNORM
        | DXGI_FORMAT_R16G16_SINT
        | DXGI_FORMAT_R8G8_TYPELESS
        | DXGI_FORMAT_R8G8_UNORM
        | DXGI_FORMAT_R8G8_UINT
        | DXGI_FORMAT_R8G8_SNORM
        | DXGI_FORMAT_R8G8_SINT => 0x3,
        DXGI_FORMAT_R11G11B10_FLOAT
        | DXGI_FORMAT_R32G32B32_TYPELESS
        | DXGI_FORMAT_R32G32B32_FLOAT
        | DXGI_FORMAT_R32G32B32_UINT
        | DXGI_FORMAT_R32G32B32_SINT
        | DXGI_FORMAT_R9G9B9E5_SHAREDEXP => 0x7,
        _ => 0xF,
    }
}

/// Computes the per-RT 4-bit live channel mask (RT0 bits 0..4 .. RT7 bits 28..32)
/// actually observable by the PSO's RTVs, write masks, blend factors, and
/// alpha-to-coverage. Returns `None` if `LogicOpEnable` is active.
fn live_rt_mask(g: &GraphicsState) -> Option<u32> {
    let blend = host_blend(&g.blend, &g.targets);
    let count = (g.targets.NumRenderTargets as usize).min(8);
    let independent = blend.IndependentBlendEnable.as_bool();
    let mut live = 0u32;
    for i in 0..count {
        let rt = &blend.RenderTarget[if independent { i } else { 0 }];
        if rt.LogicOpEnable.as_bool() {
            return None;
        }
        let fmt_mask = format_channel_mask(g.targets.RTFormats[i]);
        if fmt_mask == 0 {
            continue;
        }
        let write_mask = rt.RenderTargetWriteMask & 0xF;
        let mut chan = fmt_mask & write_mask;
        if rt.BlendEnable.as_bool() && chan != 0 {
            for (is_alpha_op, factor) in [
                (false, rt.SrcBlend),
                (false, rt.DestBlend),
                (true, rt.SrcBlendAlpha),
                (true, rt.DestBlendAlpha),
            ] {
                match factor {
                    D3D12_BLEND_SRC_ALPHA
                    | D3D12_BLEND_INV_SRC_ALPHA
                    | D3D12_BLEND_SRC_ALPHA_SAT => {
                        chan |= 0x8;
                    }
                    D3D12_BLEND_SRC_COLOR | D3D12_BLEND_INV_SRC_COLOR => {
                        chan |= if is_alpha_op { 0xF } else { 0x7 };
                    }
                    D3D12_BLEND_SRC1_COLOR | D3D12_BLEND_INV_SRC1_COLOR => {
                        live |= 0xF << 4;
                    }
                    D3D12_BLEND_SRC1_ALPHA | D3D12_BLEND_INV_SRC1_ALPHA => {
                        live |= 0x8 << 4;
                    }
                    _ => {}
                }
            }
        }
        live |= u32::from(chan) << (4 * i);
    }
    if blend.AlphaToCoverageEnable.as_bool() {
        live |= 0x8;
    }
    Some(live)
}

/// Returns a canonical `PruneKey::Ps` if `base_ps` writes at least one `SV_Target`
/// channel that is dead under `g`'s RTV/blend/write-mask state.
fn ps_prune_key(ps_shader: &Shader, base_ps: &Translated, g: &GraphicsState) -> Option<super::PruneKey> {
    if base_ps.replaced {
        return None;
    }
    let live_rt = live_rt_mask(g)?;
    let dxil = ps_shader.dxil_bytes(base_ps)?;
    let sig = natezee_shader::emit::parse_sig_usage(&dxil, false);
    let mut decl_mask = 0u32;
    let mut written_mask = 0u32;
    for &(row, kind, decl, used) in &sig {
        if kind == 16 && row < 8 {
            decl_mask |= u32::from(decl & 0xF) << (4 * row);
            written_mask |= u32::from(used & 0xF) << (4 * row);
        }
    }
    let canonical = live_rt & decl_mask;
    if (written_mask & !canonical) != 0 {
        Some(super::PruneKey::Ps { live_rt_mask: canonical, lists: false })
    } else {
        None
    }
}

/// Returns a canonical `PruneKey::Geo` for MS/VS if at least one `kind == 0`
/// arbitrary varying output is undeclared or unread by `paired_ps` (or any exists
/// when `paired_ps` is `None` for depth-only pipelines).
fn geo_prune_key(
    geo_shader: &Shader,
    base_geo: &Translated,
    paired_ps: Option<(&Shader, &Translated)>,
) -> Option<super::PruneKey> {
    if base_geo.replaced {
        return None;
    }
    if let Some((_, ps)) = paired_ps
        && ps.replaced
    {
        return None;
    }
    let geo_dxil = geo_shader.dxil_bytes(base_geo)?;
    let geo_out = natezee_shader::emit::parse_sig_usage(&geo_dxil, false);
    let mut geo_rows: Vec<(u32, u8, u8)> = Vec::new();
    for &(row, kind, decl, used) in &geo_out {
        if kind != 0 {
            continue;
        }
        if let Some(entry) = geo_rows.iter_mut().find(|e| e.0 == row) {
            entry.1 |= decl & 0xF;
            entry.2 |= used & 0xF;
        } else {
            geo_rows.push((row, decl & 0xF, used & 0xF));
        }
    }
    if geo_rows.is_empty() {
        return None;
    }
    geo_rows.sort_unstable_by_key(|e| e.0);
    let Some((ps_shader, ps)) = paired_ps else {
        // Depth-only pipeline (`PS == None`): every arbitrary varying is dead!
        return Some(super::PruneKey::Geo { live_rows: Vec::new(), lists: false });
    };
    let ps_dxil = ps_shader.dxil_bytes(ps)?;
    let ps_in = natezee_shader::emit::parse_sig_usage(&ps_dxil, true);
    let mut ps_rows: Vec<(u32, u8)> = Vec::new();
    for &(row, kind, _decl, used) in &ps_in {
        if kind != 0 {
            continue;
        }
        if let Some(entry) = ps_rows.iter_mut().find(|e| e.0 == row) {
            entry.1 |= used & 0xF;
        } else {
            ps_rows.push((row, used & 0xF));
        }
    }
    let mut live_rows = Vec::with_capacity(geo_rows.len());
    let mut has_dead = false;
    for &(row, geo_decl, geo_used) in &geo_rows {
        if let Some(&(_, ps_read)) = ps_rows.iter().find(|&&(r, _)| r == row) {
            let eff = ps_read & geo_decl;
            if (geo_used & !eff) != 0 {
                has_dead = true;
            }
            live_rows.push((row, eff));
        } else {
            // Whole row absent from PS `ISG1` — will be removed from `OSG1`.
            has_dead = true;
        }
    }
    if has_dead {
        Some(super::PruneKey::Geo { live_rows, lists: false })
    } else {
        None
    }
}

pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Pre-cast `IUnknown` handles so `State::bind` skips COM `QueryInterface` per switch (`larpcity/larp#4234`).
    pub(crate) pso_unk: Option<windows::core::IUnknown>,
    pub(crate) root_unk: Option<windows::core::IUnknown>,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// How the pipeline completes `RECTANGLES` (`TOPO(19)`): geometry stage
    /// (`GeometryShader`), zero-GS vertex expansion (`ExpandTriangles`), or
    /// CPU fallback (`None`).
    pub(crate) rects: RectMode,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: Arc<str>,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing (empty for compute).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
    /// The title's sample count and sample mask for it (1 and all enabled for
    /// compute): what the quad sample mask is compared with
    /// (`crate::draw::State::quad_class`).
    pub(crate) samples: u32,
    pub(crate) sample_mask: u32,
    /// A quad mask variant (`super::quad_pipeline`) of a title pipeline with
    /// no pixel stage, which it was given (`super::quad_mask_stage`).
    pub(crate) quad_stage: bool,
    /// What the card's time spent in it goes under (`crate::cardzones::pipeline`): made at its
    /// first mark and kept for the run.
    pub(crate) card_name: std::sync::OnceLock<&'static str>,
}

/// How [`with_rect_fallback`] ended.
#[derive(Debug)]
enum Fallback<T> {
    /// Made, with the rectangle geometry stage if the `bool`.
    Made(T, bool),
    /// Its blob is on disk: not made now (`super::blobs::unless_on_disk`),
    /// and not refused.
    PassedOver,
    /// The host refused it.
    Refused(windows::core::Error),
}

/// A graphics pipeline by `make(with_gs)`: with the rectangle geometry
/// stage if `gs`, once more without it (after `retrying`) if the host
/// refused that. A creation `passed_over` says was passed over, the first
/// or the one without the geometry stage, is neither tried again nor
/// refused.
fn with_rect_fallback<T>(
    gs: bool,
    mut make: impl FnMut(bool) -> windows::core::Result<T>,
    passed_over: impl Fn() -> bool,
    retrying: impl FnOnce(),
) -> Fallback<T> {
    let made = make(gs);
    if made.is_err() && passed_over() {
        return Fallback::PassedOver;
    }
    let (made, gs) = match made {
        Err(_) if gs => {
            retrying();
            (make(false), false)
        }
        made => (made, gs),
    };
    match made {
        Ok(pso) => Fallback::Made(pso, gs),
        Err(_) if passed_over() => Fallback::PassedOver,
        Err(e) => Fallback::Refused(e),
    }
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "host pipeline: none for this pipeline, {reason}");
    }
    None
}

impl HostPipeline {
    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader. With `quad`, the quad mask
    /// variant of the graphics one (`super::quad_pipeline`).
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool) -> Option<HostPipeline> {
        Self::build(shaders, g, quad, false)
    }

    fn build(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool, fallback: bool) -> Option<HostPipeline> {
        let _zone = natezee_tracy::zone!("host pipeline", "{shaders:?}");
        // For the report when the host device is removed: what this thread
        // has on disk from here on.
        super::blobs::label(format!("{shaders:?}"));
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        if quad && compute.is_some() {
            return refuse("a quad mask variant of a compute pipeline", shaders);
        }
        // The variant's pixel stage where the pipeline has none.
        let quad_stage = match (quad, find("pixel"), mesh.or(find("vertex"))) {
            (true, None, Some(first)) => Some(super::quad_mask_stage(first)?),
            _ => None,
        };
        // Each stage, and whether it runs its program's quad mask variant.
        let stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL, false)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH, false),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX, false),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, quad)));
            stages.extend(quad_stage.as_ref().map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, false)));
            stages
        };
        if mesh.is_some() && !host()?.mesh_shaders() {
            return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
        }
        let can_fallback =
            !fallback && stages.iter().any(|&(s, _, q)| !q && s.translated().is_some_and(|t| t.replaced));
        for &(s, _, quad) in &stages {
            translation(s, quad, false, fallback)?;
        }
        let host = host()?;

        // PSO-specialized dead output pruning (N2): prune dead PS `SV_Target` channels
        // first (so any resulting dead PS `loadInput` drops from `ISG1`), then prune
        // MS/VS `OSG1` varyings unread/undeclared by the specialized PS (or depth-only).
        // Skip compute, quad-mask variants, fallback retries, and rectangle-list pipelines (`rect_list_gs`).
        let mut prune_keys: Vec<Option<super::PruneKey>> = vec![None; stages.len()];
        if compute.is_none()
            && !quad
            && !fallback
            && let Some(gs) = g
            && gs.topology.0 != RECTANGLES
        {
            let mut specialized_ps: Option<Arc<Translated>> = None;
            if stages.len() >= 2 && stages[1].1 == D3D12_SHADER_VISIBILITY_PIXEL {
                if let Some(base_ps) = stages[1].0.translated()
                    && let Some(key) = ps_prune_key(stages[1].0, base_ps, gs)
                    && let Some(spec) = stages[1].0.pruned_translated(&key)
                {
                    specialized_ps = Some(spec);
                    prune_keys[1] = Some(key);
                }
            }
            if let Some(base_geo) = stages[0].0.translated() {
                let effective_ps: Option<(&Shader, &Translated)> = if let Some(ref spec) = specialized_ps {
                    Some((stages[1].0.as_ref(), spec.as_ref()))
                } else if stages.len() >= 2 && stages[1].1 == D3D12_SHADER_VISIBILITY_PIXEL {
                    stages[1].0.translated().map(|t| (stages[1].0.as_ref(), t))
                } else {
                    None
                };
                if let Some(key) = geo_prune_key(stages[0].0, base_geo, effective_ps) {
                    prune_keys[0] = Some(key);
                }
            }
        }
        let stages_pruned: Vec<(&Arc<Shader>, D3D12_SHADER_VISIBILITY, bool, Option<super::PruneKey>)> = stages
            .iter()
            .zip(prune_keys)
            .map(|(&(s, vis, q), pk)| (s, vis, q, pk))
            .collect();

        let (params, _ranges, bound) = bindings_with_prune(&stages_pruned, fallback)?;
        // The translation each stage runs (matching `bound`, including specialized variants)
        // and its DXIL bytes kept alive until pipeline creation finishes.
        let picked: Vec<&Translated> = bound.iter().map(Stage::translated).collect();
        let stage_dxil: Vec<Arc<[u8]>> = bound.iter().map(Stage::dxil_bytes).collect();
        let mut samplers = Vec::new();
        // Where the driver keeps the static samplers (`super::samplers`).
        let mut places = Vec::new();
        for (translated, &(_, visibility, _)) in picked.iter().zip(&stages) {
            let t = &translated.host;
            places.extend(super::samplers::places(&host.device, &t.static_samplers));
            for (n, s) in t.static_samplers.iter().enumerate() {
                samplers.push(D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER(s.filter as i32),
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                    MipLODBias: s.mip_lod_bias,
                    MaxAnisotropy: super::samplers::effective_anisotropy(s.filter, s.max_anisotropy),
                    ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                    MinLOD: s.min_lod,
                    MaxLOD: s.max_lod,
                    ShaderRegister: n as u32,
                    RegisterSpace: SAMPLER_SPACE,
                    ShaderVisibility: visibility,
                });
            }
        }
        // (Each stage keeps its root SRVs of table constant views within its share,
        // `natezee_shader::emit::DirectConstant`; past 64 `bindings` read them through the lists,
        // so only stages that passed 64 before they had them still pass.)
        let dwords = root_dwords(&params);
        if dwords > 64 {
            let direct = bound.iter().map(|s| s.plan.direct.len()).sum::<usize>();
            tracing::warn!(dwords, direct, ?shaders, "host root signature: refused, its stages' bindings pass 64 dwords");
            return None;
        }
        let has_ps = stages.iter().any(|&(_, vis, _)| vis == D3D12_SHADER_VISIBILITY_PIXEL);
        let zero_gs_rect = compute.is_none()
            && mesh.is_none()
            && g.is_some_and(|gs| gs.topology.0 == RECTANGLES)
            && stages.first().is_some_and(|&(vs_shader, _, _)| {
                let (Some(vs_t), Some(vs_dxil)) = (picked.first(), stage_dxil.first()) else {
                    return false;
                };
                let ps_dxil = stage_dxil.get(1).map(|b| &b[..]);
                zero_gs_rect_eligible(&vs_shader.hash, vs_t.replaced, vs_dxil, ps_dxil)
            });
        let may_have_gs = mesh.is_none() && !zero_gs_rect && g.is_some_and(|gs| gs.topology.0 == RECTANGLES);
        let (root, mut root_blob) = match root_signature(
            &host.device,
            &params,
            &samplers,
            compute.is_some(),
            mesh.is_some(),
            has_ps,
            may_have_gs,
        ) {
            Ok(root) => root,
            Err(e) if can_fallback => {
                tracing::warn!(
                    error = %e,
                    ?shaders,
                    "host root signature: refused with a shader replacement, retrying with the translation"
                );
                return Self::build(shaders, g, quad, true);
            }
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host root signature: refused");
                return None;
            }
        };
        // Only names the cached blobs from here on.
        root_blob.extend(places);
        let code = |i: usize| {
            stage_dxil.get(i).map_or(
                D3D12_SHADER_BYTECODE::default(),
                |b| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: b.as_ptr().cast(),
                    BytecodeLength: b.len(),
                },
            )
        };
        // The same code as bytes for the pipeline's name on disk, borrowed
        // (a stage's DXIL runs to hundreds of kilobytes).
        let dxil = |i: usize| code_slice(stage_dxil.get(i));
        if compute.is_some() {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: code(0),
                ..Default::default()
            };
            let name = super::blobs::name("compute", &root_blob, &[dxil(0)], "");
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            let made = super::blobs::pipeline(
                &name,
                "compute",
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |cached| unsafe {
                    host.device.CreateComputePipelineState(&*with_cached(&desc, cached, |d, c| d.CachedPSO = c))
                },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(_) if super::blobs::passed_over() => return None,
                Err(e) if can_fallback => {
                    tracing::warn!(
                        error = %e,
                        ?shaders,
                        "host compute pipeline: refused with a shader replacement, retrying with the translation"
                    );
                    host.log_messages();
                    return Self::build(shaders, g, quad, true);
                }
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::trace!(?shaders, "host pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            let pso_unk = pso.cast::<windows::core::IUnknown>().ok();
            let root_unk = root.cast::<windows::core::IUnknown>().ok();
            return Some(HostPipeline {
                compute: true,
                mesh: false,
                pso,
                root,
                pso_unk,
                root_unk,
                stages: bound,
                name: format!("{shaders:?}").into(),
                slots: 0,
                inputs: Vec::new(),
                rects: RectMode::None,
                state: String::new(),
                samples: 1,
                sample_mask: u32::MAX,
                quad_stage: false,
                card_name: std::sync::OnceLock::new(),
            });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = if g.depth_bounds {
            if host.depth_bounds() {
                true
            } else {
                static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        "depth bounds test: a pipeline enables it and the host GPU does not support it, its draws pass \
                         at every depth"
                    );
                }
                false
            }
        } else {
            false
        };
        // The variant's sample mask: all enabled, the quad mask in its place.
        let sample_mask = if quad { u32::MAX } else { g.sample_mask };
        let state = if quad { format!("{} quad mask", g.describe()) } else { g.describe() };
        if mesh.is_some() {
            // "triangles": the stream names its topology (`mesh_pipeline`).
            let name = super::blobs::name("mesh triangles", &root_blob, &[dxil(0), dxil(1)], &state);
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            let pso = match mesh_pipeline(&host.device, &root, code(0), code(1), g, sample_mask, depth_bounds, &name) {
                Ok(pso) => pso,
                // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
                Err(_) if super::blobs::passed_over() => return None,
                Err(e) if can_fallback => {
                    tracing::warn!(
                        error = %e,
                        ?shaders,
                        "host mesh pipeline: refused with a shader replacement, retrying with the translation"
                    );
                    host.log_messages();
                    return Self::build(shaders, Some(g), quad, true);
                }
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline: refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::trace!(?shaders, "host mesh pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            let pso_unk = pso.cast::<windows::core::IUnknown>().ok();
            let root_unk = root.cast::<windows::core::IUnknown>().ok();
            return Some(HostPipeline {
                compute: false,
                mesh: true,
                pso,
                root,
                pso_unk,
                root_unk,
                stages: bound,
                name: format!("{shaders:?}").into(),
                slots: 0,
                inputs: Vec::new(),
                rects: RectMode::None,
                state: String::new(),
                samples: g.samples.Count.max(1),
                sample_mask: g.sample_mask,
                quad_stage: quad_stage.is_some(),
                card_name: std::sync::OnceLock::new(),
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made — unless a zero-GS vertex replacement is active and
        // expands each rectangle directly into two CCW triangles (`3 -> 6`
        // vertices), eliminating GS VPC/serializer overhead.
        let mut rect_gs = None;
        if g.topology.0 == RECTANGLES && !zero_gs_rect {
            let ps = stage_dxil.get(1);
            let vs = &stage_dxil[0];
            match natezee_shader::emit::rect_list_gs(vs, ps.map(|b| &b[..])) {
                Ok(gs) => rect_gs = Some(gs),
                Err(e) => tracing::warn!(error = %e, ?shaders, "rectangle geometry stage: not made, the draws fall back"),
            }
        } else if zero_gs_rect {
            tracing::debug!(?shaders, "host pipeline: zero-GS TOPO(19) rectangle expansion active");
        }
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(1),
            GS: rect_gs.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), |gs| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gs.as_ptr().cast(),
                    BytecodeLength: gs.len(),
                }
            }),
            BlendState: host_blend(&g.blend, &g.targets),
            SampleMask: sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            InputLayout: if zero_gs_rect {
                D3D12_INPUT_LAYOUT_DESC::default()
            } else {
                D3D12_INPUT_LAYOUT_DESC {
                    pInputElementDescs: g.inputs.as_ptr(),
                    NumElements: g.inputs.len() as u32,
                }
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        // A pipeline with the geometry stage or zero-GS rectangle expansion
        // has a name of its own on disk; the others keep theirs.
        let name = |gs: Option<&Vec<u8>>| match gs {
            Some(gs) => super::blobs::name("graphics rectangles", &root_blob, &[dxil(0), dxil(1), &gs[..]], &state),
            None if zero_gs_rect => super::blobs::name("graphics rectangles zero-gs", &root_blob, &[dxil(0), dxil(1)], &state),
            None => super::blobs::name("graphics", &root_blob, &[dxil(0), dxil(1)], &state),
        };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            if depth_bounds {
                return graphics_depth_bounds_pipeline(&host.device, &root, desc, g.depth1(), name);
            }
            super::blobs::pipeline(
                name,
                "graphics",
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |cached| unsafe {
                    host.device.CreateGraphicsPipelineState(&*with_cached(desc, cached, |d, c| d.CachedPSO = c))
                },
            )
        };
        // Before the host compiles it: a crash in the driver's compiler
        // leaves this line without the "made" line after it.
        tracing::trace!(?shaders, "host pipeline: creating");
        let made = with_rect_fallback(
            rect_gs.is_some(),
            |with_gs| {
                if !with_gs {
                    desc.GS = D3D12_SHADER_BYTECODE::default();
                }
                make(&desc, &name(rect_gs.as_ref().filter(|_| with_gs)))
            },
            super::blobs::passed_over,
            || {
                tracing::warn!(?shaders, "host pipeline: refused with the rectangle geometry stage, made again without it");
                host.log_messages();
            },
        );
        let pso = match made {
            Fallback::Made(pso, with_gs) => {
                if !with_gs {
                    rect_gs = None;
                }
                pso
            }
            // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
            Fallback::PassedOver => return None,
            Fallback::Refused(e) if can_fallback => {
                tracing::warn!(
                    error = %e,
                    ?shaders,
                    "host pipeline: refused with a shader replacement, retrying with the translation"
                );
                host.log_messages();
                return Self::build(shaders, Some(g), quad, true);
            }
            Fallback::Refused(e) => {
                tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                host.log_messages();
                return None;
            }
        };
        tracing::trace!(?shaders, "host pipeline: made");
        crate::host::name(&pso, || format!("{shaders:?}"));
        tracing::trace!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host pipeline: graphics state"
        );
        let pso_unk = pso.cast::<windows::core::IUnknown>().ok();
        let root_unk = root.cast::<windows::core::IUnknown>().ok();
        Some(HostPipeline {
            compute: false,
            mesh: false,
            pso,
            root,
            pso_unk,
            root_unk,
            stages: bound,
            name: format!("{shaders:?}").into(),
            slots: if zero_gs_rect { 0 } else { g.slots() },
            inputs: if zero_gs_rect { Vec::new() } else { g.elements() },
            rects: if zero_gs_rect {
                RectMode::ExpandTriangles
            } else if rect_gs.is_some() {
                RectMode::GeometryShader
            } else {
                RectMode::None
            },
            samples: g.samples.Count.max(1),
            sample_mask: g.sample_mask,
            quad_stage: quad_stage.is_some(),
            card_name: std::sync::OnceLock::new(),
            state: {
                let (d, r, b) = (&g.depth, &g.rasterizer, &g.blend.RenderTarget[0]);
                let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
                    format!(
                        "fail {} depth-fail {} pass {} func {}",
                        f.StencilFailOp.0, f.StencilDepthFailOp.0, f.StencilPassOp.0, f.StencilFunc.0
                    )
                };
                let bounds = if depth_bounds { " bounds true" } else { "" };
                format!(
                    "depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; blend {} src {} dst {} op {} mask {:#x}",
                    d.DepthEnable.as_bool(),
                    d.DepthWriteMask.0,
                    d.DepthFunc.0,
                    d.StencilEnable.as_bool(),
                    d.StencilReadMask,
                    d.StencilWriteMask,
                    face(&d.FrontFace),
                    face(&d.BackFace),
                    r.CullMode.0,
                    r.FrontCounterClockwise.as_bool(),
                    b.BlendEnable.as_bool(),
                    b.SrcBlend.0,
                    b.DestBlend.0,
                    b.BlendOp.0,
                    b.RenderTargetWriteMask
                )
            },
        })
    }
}

/// The host's cached pipeline in `cached` (none: an empty one), as a
/// description or a stream gives it at creation (`pipeline::blobs`).
fn cached_pso(cached: Option<&[u8]>) -> D3D12_CACHED_PIPELINE_STATE {
    cached.map_or(D3D12_CACHED_PIPELINE_STATE::default(), |bytes| D3D12_CACHED_PIPELINE_STATE {
        pCachedBlob: bytes.as_ptr().cast(),
        CachedBlobSizeInBytes: bytes.len(),
    })
}

/// A copy of `desc` with `cached` set in it by `set` (`pipeline::blobs`).
/// Bit for bit, and never dropped: the description's root signature is a
/// borrowed pointer that neither copy releases.
fn with_cached<D>(
    desc: &D,
    cached: Option<&[u8]>,
    set: impl FnOnce(&mut D, D3D12_CACHED_PIPELINE_STATE),
) -> std::mem::ManuallyDrop<D> {
    // SAFETY: a plain description; the copy is never dropped (above).
    let mut copy = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(desc) });
    set(&mut copy, cached_pso(cached));
    copy
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

fn stream_pipeline<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: &str,
    kind: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    /// The stream with a cached pipeline after its subobjects
    /// (`pipeline::blobs`).
    #[repr(C)]
    struct Cached<S> {
        stream: std::mem::ManuallyDrop<S>,
        cached: Sub<D3D12_CACHED_PIPELINE_STATE>,
    }
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let cast;
    let device = match device2(device) {
        Some(device) => device,
        None => {
            cast = device.cast::<ID3D12Device2>()?;
            &cast
        }
    };
    super::blobs::pipeline(
        name,
        kind,
        |cached| match cached {
            // SAFETY: the stream holds whole subobjects pointing at live data.
            None => unsafe { device.CreatePipelineState(&desc) },
            Some(_) => {
                let mut with = Cached {
                    // SAFETY: subobjects of plain data and borrowed
                    // pointers, copied bit for bit and never dropped.
                    stream: std::mem::ManuallyDrop::new(unsafe { std::ptr::read(&*stream) }),
                    cached: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, cached_pso(cached)),
                };
                let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                    SizeInBytes: size_of::<Cached<S>>(),
                    pPipelineStateSubobjectStream: std::ptr::from_mut(&mut with).cast(),
                };
                // SAFETY: as above; the cached blob outlives the call.
                unsafe { device.CreatePipelineState(&desc) }
            }
        },
    )
}

/// The host device's `ID3D12Device2`, asked of it once rather than at each
/// stream pipeline (mesh pipelines and those with the depth bounds test).
/// Shared between threads: D3D12 devices are free-threaded (as `make`'s
/// `Pending` relies on), and the binding marks the interface `Send + Sync`.
struct Device2(ID3D12Device2);

/// The `ID3D12Device2` of `device` if it is the device the first stream
/// pipeline was made on and has one; `None` for any other (a test's second
/// device), whose caller asks it afresh. The kept interface holds a
/// reference on that device, so its address is never reused by another.
fn device2(device: &ID3D12Device) -> Option<&'static ID3D12Device2> {
    use windows::core::Interface;
    static DEVICE2: OnceLock<(usize, Option<Device2>)> = OnceLock::new();
    let raw = device.as_raw() as usize;
    let (saved, device2) = DEVICE2.get_or_init(|| (raw, device.cast::<ID3D12Device2>().ok().map(Device2)));
    if *saved == raw { device2.as_ref().map(|d| &d.0) } else { None }
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
fn graphics_depth_bounds_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline(device, &mut stream, name, "graphics")
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline(device, &mut stream, name, "graphics")
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader but the debug layer wants to agree with the shader (1323).
/// The translation makes triangle mesh shaders only (`mesh_prologue`
/// refuses others).
fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    sample_mask: u32,
    depth_bounds: bool,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream<D> {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    let build = |depth: Sub<_>| {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth,
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name, "mesh")
    };
    if depth_bounds {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name, "mesh")
    } else {
        build(Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth))
    }
}

/// The bytes of a stage's shader code (none for an absent stage): what
/// [`HostPipeline::new`]'s blob naming and cache checks borrow from.
fn code_slice(b: Option<&Arc<[u8]>>) -> &[u8] {
    b.map_or(&[], |b| &b[..])
}

/// A stage's translation: its program's quad mask variant, the one that reads
/// every table constant view through the lists, its unreplaced fallback, or its own.
fn translation(s: &Shader, quad: bool, lists: bool, fallback: bool) -> Option<&Translated> {
    if quad {
        s.quad_translated()
    } else if lists {
        s.lists_translated()
    } else if fallback && s.translated().is_some_and(|t| t.replaced) {
        s.unreplaced_translated()
    } else {
        s.translated()
    }
}

/// The root parameters of `stages`' bindings, the ranges their tables point at
/// (alive until the root signature is made) and the stages bound. Past 64 dwords
/// the stages with root SRVs of table constant views read those through the
/// lists instead, as before they had them: a pipeline that fit then still fits.
#[cfg_attr(not(test), allow(dead_code))]
fn bindings(
    stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY, bool)],
) -> Option<(Vec<D3D12_ROOT_PARAMETER1>, Vec<Box<D3D12_DESCRIPTOR_RANGE1>>, Vec<Stage>)> {
    let with_none: Vec<_> = stages.iter().map(|&(s, v, q)| (s, v, q, None)).collect();
    bindings_with_prune(&with_none, false)
}

fn bindings_with_prune(
    stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY, bool, Option<super::PruneKey>)],
    fallback: bool,
) -> Option<(Vec<D3D12_ROOT_PARAMETER1>, Vec<Box<D3D12_DESCRIPTOR_RANGE1>>, Vec<Stage>)> {
    let made = bindings_as(stages, &vec![false; stages.len()], fallback)?;
    let promoted: Vec<bool> = made.2.iter().map(|s| !s.plan.direct.is_empty() && !s.translated().replaced).collect();
    if root_dwords(&made.0) <= 64 || !promoted.contains(&true) {
        return Some(made);
    }
    bindings_as(stages, &promoted, fallback).or(Some(made))
}

/// [`bindings_with_prune`] with the stages `lists` names reading through the lists.
fn bindings_as(
    stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY, bool, Option<super::PruneKey>)],
    lists: &[bool],
    fallback: bool,
) -> Option<(Vec<D3D12_ROOT_PARAMETER1>, Vec<Box<D3D12_DESCRIPTOR_RANGE1>>, Vec<Stage>)> {
    // The root signature the translated shaders' bindings define.
    let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
    let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
    let mut bound = Vec::new();
    // Deduplicate stage-independent global host descriptors (`t253`, `t255`, `t254`, `u253`)
    // into one `VISIBILITY_ALL` root parameter across multi-stage graphics pipelines
    // (NEVER `b0`, `t252`, or `DirectConstant` Root CBVs).
    let mut shared_globals: Vec<(D3D12_ROOT_PARAMETER_TYPE, u8, u32)> = Vec::new();
    let multi_stage = stages.len() >= 2;
    for ((shader, visibility, quad, prune_key), &lists) in stages.iter().zip(lists) {
        let (visibility, quad) = (*visibility, *quad);
        let stage_fallback = fallback && !quad && !lists && shader.translated().is_some_and(|t| t.replaced);
        let specialized = if stage_fallback {
            None
        } else {
            prune_key
                .as_ref()
                .and_then(|pk| shader.pruned_translated(&pk.with_lists(lists)))
        };
        let translated: &Translated = match &specialized {
            Some(spec) => spec.as_ref(),
            None => translation(shader, quad, lists, stage_fallback)?,
        };
        let t = &translated.host;
        let mut stage = Stage {
            shader: (*shader).clone(),
            user_data: None,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            walks_listed: !t.root_srvs.iter().any(|&s| natezee_shader::emit::sites::is_rtas_slot(s))
                && u64::from_str_radix(&shader.hash, 16).is_ok_and(natezee_shader::emit::sites::listed),
            heap_structures: !stage_fallback && crate::shader_replace::heap_structures(&shader.hash),
            quad,
            lists,
            fallback: stage_fallback,
            plan: Plan::of(translated),
            specialized: None,
        };
        let dwords = t.user_data_dwords();
        if dwords > 0 {
            stage.user_data = Some((params.len() as u32, dwords));
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: USER_DATA_SPACE,
                        Num32BitValues: dwords,
                    },
                },
                ShaderVisibility: visibility,
            });
        }
        for (slots, kind, out) in [
            (
                &t.root_cbvs,
                D3D12_ROOT_PARAMETER_TYPE_CBV,
                &mut stage.root_cbvs,
            ),
            (
                &t.root_srvs,
                D3D12_ROOT_PARAMETER_TYPE_SRV,
                &mut stage.root_srvs,
            ),
            (
                &t.root_uavs,
                D3D12_ROOT_PARAMETER_TYPE_UAV,
                &mut stage.root_uavs,
            ),
        ] {
            for &slot in slots {
                let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                // A one-view table: the title's root UAVs, a view of
                // the buffer's host copy whose size bounds the shader's
                // writes, and our table lists (`SLOT_TABLES`), which the
                // view of the scratch chunk bounds. Everything else is a
                // root descriptor: the title's root SRVs and constant
                // views, at their bytes in the host copy
                // (`crate::draw`), and ours (the tables of strides and
                // of raw view shifts, the directory of title memory by
                // address and its fault notes, ray tracing's).
                let tabled = if uav {
                    !(slot == natezee_shader::emit::SLOT_FAULTS
                        || slot == natezee_shader::emit::sites::SLOT_RT_COUNTS
                        || crate::rt::is_positions_slot(slot))
                } else {
                    kind == D3D12_ROOT_PARAMETER_TYPE_SRV && slot == natezee_shader::emit::SLOT_TABLES
                };
                if tabled {
                    ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                        RangeType: if uav {
                            D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                        } else {
                            D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                        },
                        NumDescriptors: 1,
                        BaseShaderRegister: u32::from(slot),
                        RegisterSpace: ROOT_CBV_SPACE,
                        Flags: if uav {
                            D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                                | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                        } else {
                            D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                                | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                        },
                        OffsetInDescriptorsFromTableStart: 0,
                    }));
                    let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last()?;
                    out.push((slot, params.len() as u32));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                NumDescriptorRanges: 1,
                                pDescriptorRanges: range,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                    continue;
                }
                let is_global_shared = multi_stage
                    && ((kind == D3D12_ROOT_PARAMETER_TYPE_SRV
                        && matches!(
                            slot,
                            natezee_shader::emit::SLOT_SHIFTS
                                | natezee_shader::emit::SLOT_STRIDES
                                | natezee_shader::emit::SLOT_MEMORY
                        ))
                        || (kind == D3D12_ROOT_PARAMETER_TYPE_UAV
                            && slot == natezee_shader::emit::SLOT_FAULTS));
                if is_global_shared
                    && let Some(&(_, _, existing)) =
                        shared_globals.iter().find(|&&(k, s, _)| k == kind && s == slot)
                {
                    out.push((slot, existing));
                    continue;
                }
                let param_idx = params.len() as u32;
                let desc_flags = if (kind == D3D12_ROOT_PARAMETER_TYPE_SRV
                    && matches!(
                        slot,
                        natezee_shader::emit::SLOT_SHIFTS | natezee_shader::emit::SLOT_STRIDES
                    ))
                    || (kind == D3D12_ROOT_PARAMETER_TYPE_CBV
                        && natezee_shader::emit::is_direct_constant_slot(slot))
                {
                    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                } else {
                    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
                };
                if is_global_shared {
                    shared_globals.push((kind, slot, param_idx));
                }
                out.push((slot, param_idx));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: kind,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: u32::from(slot),
                            RegisterSpace: ROOT_CBV_SPACE,
                            Flags: desc_flags,
                        },
                    },
                    ShaderVisibility: if is_global_shared {
                        D3D12_SHADER_VISIBILITY_ALL
                    } else {
                        visibility
                    },
                });
            }
        }
        stage.specialized = specialized;
        bound.push(stage);
    }
    Some((params, ranges, bound))
}

/// The dwords `params` take of a root signature (D3D12 allows 64): a table
/// one, a root view two, root constants their count.
fn root_dwords(params: &[D3D12_ROOT_PARAMETER1]) -> u32 {
    params
        .iter()
        .map(|p| match p.ParameterType {
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => 1,
            // SAFETY: the member of the union a parameter of that type has.
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => unsafe { p.Anonymous.Constants.Num32BitValues },
            _ => 2,
        })
        .sum()
}

/// Computes root-signature flags denying root access only to shader stages
/// provably absent from the exact PSO being created (HS/DS are never used;
/// GS is absent outside rectangle-list VS pipelines; VS/IA/AS are absent on
/// mesh pipelines; PS is absent on depth-only pipelines).
fn root_signature_flags(
    compute: bool,
    mesh: bool,
    has_ps: bool,
    may_have_gs: bool,
) -> D3D12_ROOT_SIGNATURE_FLAGS {
    let base = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
    if compute {
        return base;
    }
    let mut flags = base
        | D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS
        | D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS;
    if mesh {
        flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS
            | D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS
            | D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS;
    } else {
        flags |= D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
        if !may_have_gs {
            flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS;
        }
    }
    if !has_ps {
        flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS;
    }
    flags
}

fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
    mesh: bool,
    has_ps: bool,
    may_have_gs: bool,
) -> windows::core::Result<(ID3D12RootSignature, Vec<u8>)> {
    let flags = root_signature_flags(compute, mesh, has_ps, may_have_gs);
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: flags,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("host root signature: not serialized: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        Ok((cached_root(device, bytes)?, bytes.to_vec()))
    }
}

/// A root signature shared by every host pipeline whose serialized root
/// signature is the same. Made once, never changed after, and only read:
/// D3D12 root signatures are free-threaded immutable objects (as `make`'s
/// `Pending` relies on), and the binding marks the interface `Send + Sync`.
struct SharedRoot(ID3D12RootSignature);

/// The root signature `device` makes of the serialized `bytes`, made once
/// per device and bytes: many title pipelines translate to the same few
/// root signatures, and the host makes each anew otherwise. A failure is
/// not kept. Keyed by the device's address as well, so a second device (a
/// test's) never gets the first one's; the host itself makes one device for
/// the run (`crate::host::host`).
///
/// Keying by the raw address is sound although the map holds no reference
/// to the device itself: every root signature kept under an address is a
/// child of that device, and a D3D12 device child holds a reference on the
/// device that made it (`ID3D12DeviceChild::GetDevice` hands it back). The
/// entries are never removed, so a device with an entry here stays alive
/// for the process, and its address can never be freed and reused by
/// another device that would then be served the first one's root signatures.
fn cached_root(device: &ID3D12Device, bytes: &[u8]) -> windows::core::Result<ID3D12RootSignature> {
    use windows::core::Interface;
    type Roots = HashMap<usize, HashMap<Vec<u8>, SharedRoot>>;
    static ROOTS: LazyLock<RwLock<Roots>> = LazyLock::new(Default::default);
    let raw = device.as_raw() as usize;
    if let Some(root) = ROOTS.read().unwrap_or_else(|e| e.into_inner()).get(&raw).and_then(|roots| roots.get(bytes)) {
        return Ok(root.0.clone());
    }
    // Made outside the lock: the driver may take a while.
    // SAFETY: `bytes` is a whole serialized root signature.
    let made: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, bytes)? };
    let mut roots = ROOTS.write().unwrap_or_else(|e| e.into_inner());
    // Another thread may have made the same one meanwhile: every caller
    // takes the one kept first.
    let kept = roots.entry(raw).or_default().entry(bytes.to_vec()).or_insert(SharedRoot(made));
    Ok(kept.0.clone())
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn borrowed_code_names_blobs_as_copied_code_did() {
        let vs: Vec<u8> = (0..4096u32).map(|i| (i * 31 % 251) as u8).collect();
        let ps: Vec<u8> = (0..777u32).map(|i| (i * 7 % 13) as u8).collect();
        // The copies the names were made of before: a stage's bytes out of
        // its description, none for an absent stage.
        let copied = |code: Option<&[u8]>| -> Vec<u8> {
            let desc = code.map_or(D3D12_SHADER_BYTECODE::default(), |c| D3D12_SHADER_BYTECODE {
                pShaderBytecode: c.as_ptr().cast(),
                BytecodeLength: c.len(),
            });
            if desc.pShaderBytecode.is_null() {
                return Vec::new();
            }
            // SAFETY: points at `code`, alive here.
            unsafe { std::slice::from_raw_parts(desc.pShaderBytecode.cast::<u8>(), desc.BytecodeLength) }.to_vec()
        };
        let root = [9u8, 8, 7];
        let gs = [5u8; 33];
        for (kind, code, state) in [
            ("compute", vec![Some(&vs[..])], ""),
            ("graphics", vec![Some(&vs[..]), Some(&ps[..])], "state"),
            ("graphics", vec![Some(&vs[..]), None], "state"),
            ("mesh triangles", vec![Some(&ps[..]), Some(&vs[..])], "mesh state"),
        ] {
            let borrowed: Vec<&[u8]> = code.iter().map(|c| c.unwrap_or(&[])).collect();
            let copies: Vec<Vec<u8>> = code.iter().map(|&c| copied(c)).collect();
            let copies: Vec<&[u8]> = copies.iter().map(|c| &c[..]).collect();
            assert_eq!(
                super::super::blobs::name(kind, &root, &borrowed, state),
                super::super::blobs::name(kind, &root, &copies, state),
                "{kind}"
            );
            let mut with_gs = borrowed.clone();
            with_gs.push(&gs);
            let mut copies_gs = copies.clone();
            copies_gs.push(&gs);
            assert_eq!(
                super::super::blobs::name(kind, &root, &with_gs, state),
                super::super::blobs::name(kind, &root, &copies_gs, state),
            );
        }
        assert!(code_slice(None).is_empty());
    }

    /// A serialized root signature with `constants` root constants.
    fn serialized_root(constants: u32) -> Vec<u8> {
        let param = D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: constants },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 { NumParameters: 1, pParameters: &param, ..Default::default() },
            },
        };
        let mut blob: Option<ID3DBlob> = None;
        // SAFETY: the description points at `param`, alive here.
        unsafe {
            D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).expect("serialized");
            let blob = blob.expect("blob");
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec()
        }
    }

    #[test]
    #[ignore = "requires a D3D12 hardware adapter and WARP"]
    fn root_signatures_and_device2_are_kept_per_device() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
        use windows::core::Interface;
        let device = |adapter: Option<&windows::core::IUnknown>| {
            let mut device: Option<ID3D12Device> = None;
            // SAFETY: a plain device creation.
            unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &mut device) }.expect("device");
            device.expect("device")
        };
        let hardware = device(None);
        // SAFETY: plain DXGI calls.
        let warp: IDXGIAdapter = unsafe { CreateDXGIFactory1::<IDXGIFactory4>().expect("factory").EnumWarpAdapter() }
            .expect("WARP");
        let warp = device(Some(&warp.cast().expect("IUnknown")));
        // vkd3d-proton (natezee under Wine) hands back the hardware device for
        // the WARP adapter, so there is no second device to compare with.
        let two_devices = hardware.as_raw() != warp.as_raw();
        if !two_devices {
            eprintln!("WARP gave the hardware device itself; the cross-device checks are skipped");
        }

        let (four, eight) = (serialized_root(4), serialized_root(8));
        let a = cached_root(&hardware, &four).expect("made");
        let b = cached_root(&hardware, &four).expect("kept");
        assert_eq!(a.as_raw(), b.as_raw(), "one root signature per device and bytes");
        assert_ne!(a.as_raw(), cached_root(&hardware, &eight).expect("made").as_raw());
        if two_devices {
            let w = cached_root(&warp, &four).expect("made on WARP");
            assert_ne!(a.as_raw(), w.as_raw(), "another device makes its own");
            assert_eq!(
                w.as_raw(),
                cached_root(&warp, &four).expect("kept").as_raw()
            );
        }
        assert!(cached_root(&hardware, b"not a root signature").is_err());
        assert!(cached_root(&hardware, b"not a root signature").is_err(), "a failure is not kept");

        let first = device2(&hardware).expect("ID3D12Device2");
        assert!(std::ptr::eq(first, device2(&hardware).expect("kept")));
        if two_devices {
            assert!(device2(&warp).is_none(), "another device asks afresh");
        }
    }

    #[test]
    fn root_signature_deny_flags_serialize_cleanly_for_every_pipeline_kind() {
        let cases = [
            // (name, compute, mesh, has_ps, may_have_gs, vis)
            ("compute", true, false, false, false, D3D12_SHADER_VISIBILITY_ALL),
            ("graphics_vs_ps", false, false, true, false, D3D12_SHADER_VISIBILITY_VERTEX),
            ("graphics_vs_depth_only", false, false, false, false, D3D12_SHADER_VISIBILITY_VERTEX),
            ("graphics_vs_rect_gs_ps", false, false, true, true, D3D12_SHADER_VISIBILITY_VERTEX),
            ("mesh_ms_ps", false, true, true, false, D3D12_SHADER_VISIBILITY_MESH),
            ("mesh_ms_depth_only", false, true, false, false, D3D12_SHADER_VISIBILITY_MESH),
        ];
        for (label, compute, mesh, has_ps, may_have_gs, vis) in cases {
            let flags = root_signature_flags(compute, mesh, has_ps, may_have_gs);
            let mut params = vec![D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 4 },
                },
                ShaderVisibility: vis,
            }];
            if has_ps {
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 1, RegisterSpace: 0, Num32BitValues: 2 },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
                });
            }
            let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
                Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
                Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                    Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                        NumParameters: params.len() as u32,
                        pParameters: params.as_ptr(),
                        Flags: flags,
                        ..Default::default()
                    },
                },
            };
            let mut blob: Option<ID3DBlob> = None;
            let mut err: Option<ID3DBlob> = None;
            // SAFETY: valid versioned root signature description pointing to live `params`.
            let res = unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut err)) };
            assert!(res.is_ok(), "{label}: D3D12SerializeVersionedRootSignature failed: {res:?}");
            assert!(blob.is_some(), "{label}: missing serialized root blob");
        }
    }
}

#[cfg(test)]
mod quad_mask_tests {
    use super::*;

    /// A state that takes the quad mask: depth test on, depth format 20
    /// (`DXGI_FORMAT_D32_FLOAT_S8X24_UINT`), triangles, one sample.
    fn eligible() -> GraphicsState {
        let mut g = GraphicsState::default();
        g.depth.DepthEnable = true.into();
        g.depth_format = DXGI_FORMAT(20);
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(3);
        g.samples.Count = 1;
        g
    }

    #[test]
    fn takes_quad_mask_accepts_depth_tested_single_sample_triangles() {
        assert!(eligible().takes_quad_mask());
    }

    #[test]
    fn takes_quad_mask_rejects_each_other_case() {
        let mut g = eligible();
        g.depth.DepthEnable = false.into();
        assert!(!g.takes_quad_mask(), "depth test off");

        let mut g = eligible();
        g.depth_format = DXGI_FORMAT(40); // D32_FLOAT
        assert!(!g.takes_quad_mask(), "other depth format");
        g.depth_format = DXGI_FORMAT(0);
        assert!(!g.takes_quad_mask(), "no depth format");

        for topology in [0, 1, 2, 4] {
            let mut g = eligible();
            g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(topology);
            assert!(!g.takes_quad_mask(), "topology type {topology}");
        }

        for count in [2, 4, 8] {
            let mut g = eligible();
            g.samples.Count = count;
            assert!(!g.takes_quad_mask(), "{count} samples");
        }
    }

    #[test]
    fn the_default_state_does_not_take_the_quad_mask() {
        // Topology undefined and no depth format: not prewarmed.
        assert!(!GraphicsState::default().takes_quad_mask());
    }
}

#[cfg(test)]
mod direct_tests {
    use super::*;
    use natezee_shader::emit::{DirectConstant, SLOT_DIRECT_BASE, SLOT_TABLES};
    use natezee_shader::{ResourceType, UsedResource};

    #[test]
    fn root_dwords_count_constants_tables_and_root_views() {
        let param = |kind, values| D3D12_ROOT_PARAMETER1 {
            ParameterType: kind,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: values },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let params = [
            param(D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, 8),
            param(D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, 0),
            param(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            param(D3D12_ROOT_PARAMETER_TYPE_CBV, 0),
            param(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ];
        assert_eq!(root_dwords(&params), 8 + 1 + 2 + 2 + 2);
    }

    /// A stage's plan keeps its root SRVs of table constant views, and names
    /// their entries in no table's list: a table read only so has none.
    #[test]
    fn a_plan_lists_no_entry_read_through_a_root_srv_of_its_own() {
        let used = |slot, dwords, kind| UsedResource {
            kind,
            root: natezee_shader::RootType::Table,
            table_offset_dwords: dwords,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: slot,
            slot,
        };
        let mut host = natezee_shader::emit::host::stub_ps();
        let d = DirectConstant { root_slot: SLOT_DIRECT_BASE, table_param: 1, entry: 2, end: 48 };
        host.root_srvs = vec![SLOT_TABLES];
        host.root_cbvs = vec![SLOT_DIRECT_BASE];
        host.direct_constants = vec![d];
        let t = Translated {
            host,
            dxil: std::sync::Mutex::new(None),
            variant: crate::pipeline::DxilVariant::Base,
            used: vec![used(1, 0, ResourceType::Srv), used(1, 16, ResourceType::Cbv), used(2, 16, ResourceType::Cbv)],
            stores: false,
            stores_by_address: false,
            stores_images: false,
            threads: None,
            replaced: false,
        };
        let plan = Plan::of(&t);
        assert_eq!(plan.direct, [d]);
        assert!(plan.lists);
        assert_eq!(plan.tables.iter().map(|t| t.slot).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(plan.tables[0].named, [Some(ResourceType::Srv)]);
        assert_eq!(plan.tables[1].named, [None, None, Some(ResourceType::Cbv)]);
        // Read through its root CBV alone: no table to list.
        let mut t = t;
        t.used.retain(|u| u.slot == 1 && u.kind == ResourceType::Cbv);
        t.host.root_srvs.clear();
        t.host.root_cbvs = vec![SLOT_DIRECT_BASE];
        let plan = Plan::of(&t);
        assert!(!plan.lists && plan.tables.is_empty() && plan.table_used.is_empty());
        assert_eq!(plan.direct, [d]);
    }

    /// A stage of 40 dwords beside one whose root SRVs of table constant views
    /// take 30 passes 64: that one reads them through the lists instead, as
    /// before they had root SRVs, and the pipeline fits. One that fits keeps them.
    #[test]
    fn stages_past_64_dwords_read_their_constant_views_through_the_lists() {
        let translated = |host| {
            let cell = OnceLock::new();
            let _ = cell.set(Some(Translated {
                host,
                dxil: std::sync::Mutex::new(None),
                variant: crate::pipeline::DxilVariant::Base,
                used: Vec::new(),
                stores: false,
                stores_by_address: false,
                stores_images: false,
                threads: None,
                replaced: false,
            }));
            cell
        };
        let shader = |stage, host, lists| {
            Arc::new(Shader {
                stage,
                hash: stage.to_owned(),
                container: Vec::new(),
                translated: translated(host),
                unreplaced: OnceLock::new(),
                quad: OnceLock::new(),
                lists: translated(lists),
                pruned: std::sync::Mutex::new(HashMap::new()),
            })
        };
        let user_data = |dwords: u32| {
            let mut s = natezee_shader::emit::host::stub_ps();
            s.user_data = vec![natezee_shader::emit::UserData {
                index: dwords - 1,
                slot: 0,
                root: natezee_shader::RootType::Constants,
                dword: dwords - 1,
            }];
            s
        };
        let mut promoted = natezee_shader::emit::host::stub_ps();
        promoted.root_cbvs = (0..8).map(|k| SLOT_DIRECT_BASE + k).collect();
        promoted.direct_constants = (0..8)
            .map(|k| DirectConstant { root_slot: SLOT_DIRECT_BASE + k, table_param: 0, entry: u32::from(k), end: 16 })
            .collect();
        let mut lists = natezee_shader::emit::host::stub_ps();
        lists.root_srvs = vec![SLOT_TABLES];
        let ps = shader("pixel", promoted, lists);

        let vs = shader("vertex", user_data(52), natezee_shader::emit::host::stub_ps());
        let (params, _ranges, bound) =
            bindings(&[(&vs, D3D12_SHADER_VISIBILITY_VERTEX, false), (&ps, D3D12_SHADER_VISIBILITY_PIXEL, false)]).expect("translated");
        assert_eq!(root_dwords(&params), 52 + 1);
        assert_eq!(bound.iter().map(|s| s.lists).collect::<Vec<_>>(), [false, true]);
        assert!(bound[1].plan.direct.is_empty() && bound[1].translated().host.root_srvs == [SLOT_TABLES]);

        let vs = shader("vertex", user_data(48), natezee_shader::emit::host::stub_ps());
        let (params, _ranges, bound) =
            bindings(&[(&vs, D3D12_SHADER_VISIBILITY_VERTEX, false), (&ps, D3D12_SHADER_VISIBILITY_PIXEL, false)]).expect("translated");
        assert_eq!(root_dwords(&params), 48 + 16);
        assert!(!bound[1].lists && bound[1].plan.direct.len() == 8);
    }

    #[test]
    fn live_rt_mask_respects_format_blend_alpha_to_coverage_and_dual_source() {
        // 1. Opaque R11G11B10_FLOAT -> RGB only (0x7), alpha dead!
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R11G11B10_FLOAT;
        assert_eq!(live_rt_mask(&g), Some(0x0000_0007));

        // 2. Alpha-blended R11G11B10_FLOAT (SRC_ALPHA) -> keeps RT0.a live (0xF)!
        g.blend.RenderTarget[0].BlendEnable = true.into();
        g.blend.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
        assert_eq!(live_rt_mask(&g), Some(0x0000_000F));

        // 3. Dual-source SRC1_COLOR on RT0 -> keeps RT1 live even with NumRenderTargets=1!
        g.blend.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC1_COLOR;
        assert_eq!(live_rt_mask(&g), Some(0x0000_00F7));

        // 4. Depth-only + AlphaToCoverageEnable -> keeps RT0.a live (0x8)!
        let mut g2 = GraphicsState::default();
        g2.targets.NumRenderTargets = 0;
        g2.blend.AlphaToCoverageEnable = true.into();
        assert_eq!(live_rt_mask(&g2), Some(0x0000_0008));

        // 5. LogicOpEnable -> refuses pruning (`None`)!
        let mut g3 = GraphicsState::default();
        g3.targets.NumRenderTargets = 1;
        g3.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g3.blend.RenderTarget[0].LogicOpEnable = true.into();
        assert_eq!(live_rt_mask(&g3), None);
    }

    fn dxbc_container(parts: &[([u8; 4], Vec<u8>)]) -> Vec<u8> {
        let header_len = 32 + 4 * parts.len();
        let mut offsets = Vec::with_capacity(parts.len());
        let mut body = Vec::new();
        for (fourcc, data) in parts {
            offsets.push((header_len + body.len()) as u32);
            body.extend_from_slice(fourcc);
            body.extend_from_slice(&(data.len() as u32).to_le_bytes());
            body.extend_from_slice(data);
        }
        let total = (header_len + body.len()) as u32;
        let mut out = Vec::with_capacity(total as usize);
        out.extend_from_slice(b"DXBC");
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&total.to_le_bytes());
        out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
        for off in offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        out.extend_from_slice(&body);
        out
    }

    fn sig_part(elems: &[(&[u8], u32, u32, u8, u8)]) -> Vec<u8> {
        let base = 8u32;
        let strings_off = base + 32 * elems.len() as u32;
        let mut out = Vec::new();
        out.extend_from_slice(&(elems.len() as u32).to_le_bytes());
        out.extend_from_slice(&base.to_le_bytes());
        let mut string_buf = Vec::new();
        for (i, &(name, index, sys_val, mask, rw_mask)) in elems.iter().enumerate() {
            let name_at = strings_off + string_buf.len() as u32;
            string_buf.extend_from_slice(name);
            string_buf.push(0);
            out.extend_from_slice(&0u32.to_le_bytes()); // stream
            out.extend_from_slice(&name_at.to_le_bytes());
            out.extend_from_slice(&index.to_le_bytes());
            out.extend_from_slice(&sys_val.to_le_bytes());
            out.extend_from_slice(&3u32.to_le_bytes()); // float32
            out.extend_from_slice(&(i as u32).to_le_bytes()); // register
            out.push(mask);
            out.push(rw_mask);
            out.extend_from_slice(&[0u8; 2]);
            out.extend_from_slice(&0u32.to_le_bytes()); // min precision
        }
        out.extend_from_slice(&string_buf);
        out
    }

    #[test]
    fn zero_gs_rect_vs_table_is_sorted() {
        assert!(ZERO_GS_RECT_VS.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn zero_gs_rect_eligibility_and_ps_incompatibility_checks() {
        let vs_tile = dxbc_container(&[
            (*b"ISG1", sig_part(&[(b"SV_VertexID", 0, 6, 1, 1), (b"SV_InstanceID", 0, 8, 1, 1)])),
            (*b"OSG1", sig_part(&[(b"SV_Position", 0, 1, 0xf, 0xf), (b"TEXCOORD", 0, 0, 0x3, 0x3)])),
        ]);
        let vs_with_vb = dxbc_container(&[
            (*b"ISG1", sig_part(&[(b"POSITION", 0, 0, 0x7, 0x3), (b"SV_VertexID", 0, 6, 1, 1)])),
            (*b"OSG1", sig_part(&[(b"SV_Position", 0, 1, 0xf, 0xf), (b"TEXCOORD", 0, 0, 0x3, 0x3)])),
        ]);
        let ps_uv = dxbc_container(&[(
            *b"ISG1",
            sig_part(&[(b"SV_Position", 0, 1, 0xf, 0xf), (b"TEXCOORD", 0, 0, 0x3, 0x3)]),
        )]);
        let ps_pos_only = dxbc_container(&[(*b"ISG1", sig_part(&[(b"SV_Position", 0, 1, 0xf, 0xf)]))]);
        let ps_prim_id = dxbc_container(&[(
            *b"ISG1",
            sig_part(&[(b"SV_Position", 0, 1, 0xf, 0xf), (b"SV_PrimitiveID", 0, 7, 1, 1)]),
        )]);
        let ps_bary = dxbc_container(&[(
            *b"ISG1",
            sig_part(&[(b"SV_Position", 0, 1, 0xf, 0xf), (b"SV_Barycentrics", 0, 23, 0x7, 0x7)]),
        )]);
        let ps_attr_at_vert = dxbc_container(&[
            (*b"ISG1", sig_part(&[(b"SV_Position", 0, 1, 0xf, 0xf)])),
            (*b"SFI0", 0x2_0000u64.to_le_bytes().to_vec()),
        ]);
        let ps_missing_attr = dxbc_container(&[(
            *b"ISG1",
            sig_part(&[(b"SV_Position", 0, 1, 0xf, 0xf), (b"TEXCOORD", 1, 0, 0x3, 0x3)]),
        )]);

        assert!(zero_gs_rect_eligible("e732a8b4bea4c0dd", true, &vs_tile, Some(&ps_uv)));
        assert!(zero_gs_rect_eligible("25ebc92075b62822", true, &vs_tile, Some(&ps_pos_only)));
        assert!(zero_gs_rect_eligible("1d7b30217b395cd8", true, &vs_tile, None));
        assert!(!zero_gs_rect_eligible("e732a8b4bea4c0dd", false, &vs_tile, Some(&ps_uv)));
        assert!(!zero_gs_rect_eligible("0000000000000000", true, &vs_tile, Some(&ps_uv)));
        assert!(!zero_gs_rect_eligible("e732a8b4bea4c0dd", true, &vs_with_vb, Some(&ps_uv)));
        assert!(!zero_gs_rect_eligible("e732a8b4bea4c0dd", true, &vs_tile, Some(&ps_prim_id)));
        assert!(!zero_gs_rect_eligible("e732a8b4bea4c0dd", true, &vs_tile, Some(&ps_bary)));
        assert!(!zero_gs_rect_eligible("e732a8b4bea4c0dd", true, &vs_tile, Some(&ps_attr_at_vert)));
        assert!(!zero_gs_rect_eligible("e732a8b4bea4c0dd", true, &vs_tile, Some(&ps_missing_attr)));
    }
}
