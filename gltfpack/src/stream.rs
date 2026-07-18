//! Quantizes and encodes mesh and animation streams into binary buffers,
//! choosing accessor formats and applying meshopt decode filters. The actual
//! quantization and filter math comes from the [`optimesh`] crate.

use crate::cgltf::{AnimationPathType, AttributeType, ComponentType, Type};
use crate::data::{
    Attr, Filter, Mesh, QuantizationPosition, QuantizationTexture, Settings, Stream, StreamFormat,
};
use optimesh::indexcodec::{
    encode_index_buffer, encode_index_buffer_bound, encode_index_sequence,
    encode_index_sequence_bound,
};
use optimesh::quantization::{quantize_float, quantize_snorm, quantize_unorm};
use optimesh::vertexcodec::{encode_vertex_buffer_bound, encode_vertex_buffer_level};
use optimesh::vertexfilter::{
    encode_filter_color16, encode_filter_color8, encode_filter_exp, encode_filter_oct16,
    encode_filter_oct8, encode_filter_quat, ExpMode,
};

/// An axis-aligned bound over up to four attribute components.
#[derive(Clone, Copy)]
pub struct Bounds {
    /// Per-component minimum.
    pub min: Attr,
    /// Per-component maximum.
    pub max: Attr,
}

impl Default for Bounds {
    /// An empty bound with min at `+MAX` and max at `-MAX`, so the first value
    /// merged in replaces both extremes; `is_valid` reads it as empty until then.
    fn default() -> Self {
        Bounds {
            min: Attr { f: [f32::MAX; 4] },
            max: Attr { f: [-f32::MAX; 4] },
        }
    }
}

impl Bounds {
    /// Whether the bound is non-empty on every component.
    pub fn is_valid(&self) -> bool {
        (0..4).all(|k| self.min.f[k] <= self.max.f[k])
    }

    /// The largest extent across the first three components.
    pub fn extent(&self) -> f32 {
        (self.max.f[0] - self.min.f[0])
            .max((self.max.f[1] - self.min.f[1]).max(self.max.f[2] - self.min.f[2]))
    }

    /// Expands to include `other`.
    pub fn merge(&mut self, other: &Bounds) {
        for k in 0..4 {
            self.min.f[k] = self.min.f[k].min(other.min.f[k]);
            self.max.f[k] = self.max.f[k].max(other.max.f[k]);
        }
    }
}

/// Computes the bound of a mesh's attribute of the given type, padding by the
/// largest magnitude found across morph targets.
pub fn compute_bounds(mesh: &Mesh, ty: AttributeType) -> Bounds {
    let mut b = Bounds::default();
    let mut pad = Attr::default();

    for s in &mesh.streams {
        if s.ty != ty {
            continue;
        }
        if s.target == 0 {
            for a in &s.data {
                for k in 0..4 {
                    b.min.f[k] = b.min.f[k].min(a.f[k]);
                    b.max.f[k] = b.max.f[k].max(a.f[k]);
                }
            }
        } else {
            for a in &s.data {
                for k in 0..4 {
                    pad.f[k] = pad.f[k].max(a.f[k].abs());
                }
            }
        }
    }

    for k in 0..4 {
        b.min.f[k] -= pad.f[k];
        b.max.f[k] += pad.f[k];
    }
    b
}

/// Computes the position quantization grid from the union of all mesh position
/// bounds.
pub fn prepare_quantization_position(meshes: &[Mesh], settings: &Settings) -> QuantizationPosition {
    let mut result = QuantizationPosition {
        bits: settings.pos_bits,
        normalized: settings.pos_normalized,
        ..Default::default()
    };

    let mut b = Bounds::default();
    for mesh in meshes {
        b.merge(&compute_bounds(mesh, AttributeType::Position));
    }

    if b.is_valid() {
        result.offset = [b.min.f[0], b.min.f[1], b.min.f[2]];
        result.scale = b.extent();
    }

    result.node_scale = result.scale / ((1i32 << result.bits) - 1) as f32
        * if result.normalized { 65535.0 } else { 1.0 };
    result
}

/// Union-find with path halving over the material parent array.
fn follow(parents: &mut [usize], mut index: usize) -> usize {
    while index != parents[index] {
        let parent = parents[index];
        parents[index] = parents[parent];
        index = parent;
    }
    index
}

/// Computes per-material texture quantization grids. Materials sharing a mesh
/// are unioned so they share a grid, and each grid covers the texcoord bounds of
/// every mesh that uses it. Returns the per-material grids and, for each mesh,
/// the canonical material index it maps to (or `usize::MAX`).
pub fn prepare_quantization_texture(
    meshes: &[Mesh],
    num_materials: usize,
    settings: &Settings,
) -> (Vec<QuantizationTexture>, Vec<usize>) {
    let mut result = vec![QuantizationTexture::default(); num_materials];
    let mut indices = vec![usize::MAX; meshes.len()];
    let mut parents: Vec<usize> = (0..num_materials).collect();

    for (i, mesh) in meshes.iter().enumerate() {
        if mesh.material.is_none() && mesh.variants.is_empty() {
            continue;
        }
        let first = mesh
            .material
            .unwrap_or_else(|| mesh.variants[0].material.unwrap());
        let root = follow(&mut parents, first);
        for variant in &mesh.variants {
            let var = follow(&mut parents, variant.material.unwrap());
            parents[var] = root;
        }
        indices[i] = root;
    }

    let mut bounds = vec![Bounds::default(); num_materials];
    for (i, mesh) in meshes.iter().enumerate() {
        if mesh.material.is_none() && mesh.variants.is_empty() {
            continue;
        }
        indices[i] = follow(&mut parents, indices[i]);
        bounds[indices[i]].merge(&compute_bounds(mesh, AttributeType::Texcoord));
    }

    for (i, qt) in result.iter_mut().enumerate() {
        qt.bits = settings.tex_bits;
        qt.normalized = true;

        let r = follow(&mut parents, i);
        let b = &bounds[r];
        if b.is_valid() {
            qt.offset = [b.min.f[0], b.min.f[1]];
            qt.scale = [b.max.f[0] - b.min.f[0], b.max.f[1] - b.min.f[1]];
        }
    }

    (result, indices)
}

/// Renormalizes 8-bit skin weights so they sum to exactly 255.
fn renormalize_weights(w: &mut [u8; 4]) {
    let sum = w[0] as i32 + w[1] as i32 + w[2] as i32 + w[3] as i32;
    if sum == 255 {
        return;
    }
    let mut max = 0;
    for k in 1..4 {
        if w[k] > w[max] {
            max = k;
        }
    }
    w[max] = w[max].wrapping_add((255 - sum) as u8);
}

/// Appends snorm-quantized 4-vectors (1 or 2 bytes per component) to `bin`.
fn encode_snorm(bin: &mut Vec<u8>, count: usize, stride: usize, bits: i32, data: &[f32]) {
    for i in 0..count {
        let q = [
            quantize_snorm(data[i * 4], bits as u32),
            quantize_snorm(data[i * 4 + 1], bits as u32),
            quantize_snorm(data[i * 4 + 2], bits as u32),
            quantize_snorm(data[i * 4 + 3], bits as u32),
        ];
        if stride == 4 {
            for v in q {
                bin.push(v as i8 as u8);
            }
        } else {
            for v in q {
                bin.extend_from_slice(&(v as i16).to_le_bytes());
            }
        }
    }
}

/// Quantizes a color channel, then fills the dropped low bits with copies of
/// the value's top bit.
fn quantize_color(v: f32, bytebits: i32, bits: i32) -> i32 {
    let result = quantize_unorm(v, bytebits as u32);
    let mask = (1 << (bytebits - bits)) - 1;
    (result & !mask) | (mask & -(result >> (bytebits - 1)))
}

/// Appends quantized colors (1 or 2 bytes per component) to `bin`.
fn encode_color(bin: &mut Vec<u8>, count: usize, stride: usize, bits: i32, data: &[f32]) {
    for i in 0..count {
        if stride == 4 {
            for k in 0..4 {
                bin.push(quantize_color(data[i * 4 + k], 8, bits) as u8);
            }
        } else {
            for k in 0..4 {
                bin.extend_from_slice(
                    &(quantize_color(data[i * 4 + k], 16, bits) as u16).to_le_bytes(),
                );
            }
        }
    }
}

/// The first four floats of each attribute, flattened.
fn flatten(stream: &Stream) -> Vec<f32> {
    stream.data.iter().flat_map(|a| a.f).collect()
}

/// Octahedral-filters and appends `count` 4-vectors to `bin`.
fn append_oct(bin: &mut Vec<u8>, count: usize, stride: usize, bits: i32, data: &[f32]) {
    if stride == 4 {
        let mut dest = vec![0i8; count * 4];
        encode_filter_oct8(&mut dest, bits as u32, &data[..count * 4]);
        bin.extend(dest.iter().map(|&x| x as u8));
    } else {
        let mut dest = vec![0i16; count * 4];
        encode_filter_oct16(&mut dest, bits as u32, &data[..count * 4]);
        for x in dest {
            bin.extend_from_slice(&x.to_le_bytes());
        }
    }
}

/// Color-filters and appends `count` 4-vectors to `bin`.
fn append_color(bin: &mut Vec<u8>, count: usize, stride: usize, bits: i32, data: &[f32]) {
    if stride == 4 {
        let mut dest = vec![0u8; count * 4];
        encode_filter_color8(&mut dest, bits as u32, &data[..count * 4]);
        bin.extend_from_slice(&dest);
    } else {
        let mut dest = vec![0u16; count * 4];
        encode_filter_color16(&mut dest, bits as u32, &data[..count * 4]);
        for x in dest {
            bin.extend_from_slice(&x.to_le_bytes());
        }
    }
}

/// Exp-filters and appends `count` vectors of `components` floats to `bin`.
/// `bits` is passed to the filter directly (callers add any precision offset).
fn append_exp(
    bin: &mut Vec<u8>,
    count: usize,
    components: usize,
    bits: i32,
    data: &[f32],
    mode: ExpMode,
) {
    let mut dest = vec![0u32; count * components];
    encode_filter_exp(
        &mut dest,
        4 * components,
        bits as u32,
        &data[..count * components],
        mode,
    );
    for x in dest {
        bin.extend_from_slice(&x.to_le_bytes());
    }
}

/// Appends raw (unquantized) float vectors and returns the format.
fn write_vertex_stream_raw(
    bin: &mut Vec<u8>,
    stream: &Stream,
    ty: Type,
    components: usize,
) -> StreamFormat {
    for a in &stream.data {
        for k in 0..components {
            bin.extend_from_slice(&a.f[k].to_le_bytes());
        }
    }
    StreamFormat {
        ty,
        component_type: ComponentType::R32f,
        normalized: false,
        stride: 4 * components,
        filter: Filter::None,
    }
}

/// Appends float vectors, either exp-filtered or rounded to `bits`, returning
/// the format.
fn write_vertex_stream_float(
    bin: &mut Vec<u8>,
    stream: &Stream,
    ty: Type,
    components: usize,
    expf: bool,
    bits: i32,
    mode: ExpMode,
) -> StreamFormat {
    let filter = if expf { Filter::Exp } else { Filter::None };

    if expf {
        let floats: Vec<f32> = stream
            .data
            .iter()
            .flat_map(|a| a.f[..components].iter().copied())
            .collect();
        append_exp(bin, stream.data.len(), components, bits + 1, &floats, mode);
    } else {
        for a in &stream.data {
            for k in 0..components {
                bin.extend_from_slice(&quantize_float(a.f[k], bits as u32).to_le_bytes());
            }
        }
    }

    StreamFormat {
        ty,
        component_type: ComponentType::R32f,
        normalized: false,
        stride: 4 * components,
        filter,
    }
}

/// Quantizes and encodes a vertex attribute stream, returning its format.
pub fn write_vertex_stream(
    bin: &mut Vec<u8>,
    stream: &Stream,
    qp: &QuantizationPosition,
    qt: &QuantizationTexture,
    settings: &Settings,
    filters: bool,
) -> StreamFormat {
    let count = stream.data.len();

    match stream.ty {
        AttributeType::Position => {
            if !settings.quantize {
                return write_vertex_stream_raw(bin, stream, Type::Vec3, 3);
            }
            if settings.pos_float {
                let mode = if settings.compressmore {
                    ExpMode::SharedComponent
                } else {
                    ExpMode::Separate
                };
                return write_vertex_stream_float(
                    bin,
                    stream,
                    Type::Vec3,
                    3,
                    settings.compress && filters,
                    qp.bits,
                    mode,
                );
            }

            if stream.target == 0 {
                let pos_rscale = if qp.scale == 0.0 { 0.0 } else { 1.0 / qp.scale };
                for a in &stream.data {
                    for k in 0..3 {
                        let v = quantize_unorm((a.f[k] - qp.offset[k]) * pos_rscale, qp.bits as u32)
                            as u16;
                        bin.extend_from_slice(&v.to_le_bytes());
                    }
                    bin.extend_from_slice(&0u16.to_le_bytes());
                }
                return StreamFormat {
                    ty: Type::Vec3,
                    component_type: ComponentType::R16u,
                    normalized: qp.normalized,
                    stride: 8,
                    filter: Filter::None,
                };
            }

            let pos_rscale = if qp.scale == 0.0 {
                0.0
            } else {
                1.0 / qp.scale
                    * if qp.normalized {
                        32767.0 / 65535.0
                    } else {
                        1.0
                    }
            };
            let mut maxv = 0;
            for a in &stream.data {
                for k in 0..3 {
                    maxv = maxv.max(quantize_unorm(a.f[k].abs() * pos_rscale, qp.bits as u32));
                }
            }

            if maxv <= 127 && !qp.normalized {
                for a in &stream.data {
                    for k in 0..3 {
                        let sign = if a.f[k] >= 0.0 { 1 } else { -1 };
                        bin.push(
                            (sign * quantize_unorm(a.f[k].abs() * pos_rscale, qp.bits as u32)) as i8
                                as u8,
                        );
                    }
                    bin.push(0);
                }
                StreamFormat {
                    ty: Type::Vec3,
                    component_type: ComponentType::R8,
                    normalized: false,
                    stride: 4,
                    filter: Filter::None,
                }
            } else {
                for a in &stream.data {
                    for k in 0..3 {
                        let sign = if a.f[k] >= 0.0 { 1 } else { -1 };
                        bin.extend_from_slice(
                            &((sign * quantize_unorm(a.f[k].abs() * pos_rscale, qp.bits as u32))
                                as i16)
                                .to_le_bytes(),
                        );
                    }
                    bin.extend_from_slice(&0i16.to_le_bytes());
                }
                StreamFormat {
                    ty: Type::Vec3,
                    component_type: ComponentType::R16,
                    normalized: qp.normalized,
                    stride: 8,
                    filter: Filter::None,
                }
            }
        }
        AttributeType::Texcoord => {
            if !settings.quantize {
                return write_vertex_stream_raw(bin, stream, Type::Vec2, 2);
            }
            if settings.tex_float {
                return write_vertex_stream_float(
                    bin,
                    stream,
                    Type::Vec2,
                    2,
                    settings.compress && filters,
                    qt.bits,
                    ExpMode::Clamped,
                );
            }
            let uv_rscale = [
                if qt.scale[0] == 0.0 {
                    0.0
                } else {
                    1.0 / qt.scale[0]
                },
                if qt.scale[1] == 0.0 {
                    0.0
                } else {
                    1.0 / qt.scale[1]
                },
            ];
            for a in &stream.data {
                for (k, &rscale) in uv_rscale.iter().enumerate() {
                    let v = quantize_unorm((a.f[k] - qt.offset[k]) * rscale, qt.bits as u32) as u16;
                    bin.extend_from_slice(&v.to_le_bytes());
                }
            }
            StreamFormat {
                ty: Type::Vec2,
                component_type: ComponentType::R16u,
                normalized: qt.normalized,
                stride: 4,
                filter: Filter::None,
            }
        }
        AttributeType::Normal => {
            if !settings.quantize {
                return write_vertex_stream_raw(bin, stream, Type::Vec3, 3);
            }
            if settings.nrm_float {
                let mode = if settings.compressmore && stream.target == 0 {
                    ExpMode::SharedComponent
                } else {
                    ExpMode::Clamped
                };
                return write_vertex_stream_float(
                    bin,
                    stream,
                    Type::Vec3,
                    3,
                    settings.compress && filters,
                    settings.nrm_bits,
                    mode,
                );
            }
            let oct = filters && settings.compressmore && stream.target == 0;
            let bits = settings.nrm_bits;
            let stride = if bits > 8 { 8 } else { 4 };
            let floats = flatten(stream);
            if oct {
                append_oct(bin, count, stride, bits, &floats);
            } else {
                encode_snorm(bin, count, stride, bits, &floats);
            }
            let component_type = if bits > 8 {
                ComponentType::R16
            } else {
                ComponentType::R8
            };
            StreamFormat {
                ty: Type::Vec3,
                component_type,
                normalized: true,
                stride,
                filter: if oct { Filter::Oct } else { Filter::None },
            }
        }
        AttributeType::Tangent => {
            if !settings.quantize {
                return write_vertex_stream_raw(bin, stream, Type::Vec4, 4);
            }
            let oct = filters && settings.compressmore && stream.target == 0;
            let bits = if settings.nrm_bits > 8 {
                8
            } else {
                settings.nrm_bits
            };
            let floats = flatten(stream);
            if oct {
                append_oct(bin, count, 4, bits, &floats);
            } else {
                encode_snorm(bin, count, 4, bits, &floats);
            }
            let ty = if stream.target == 0 {
                Type::Vec4
            } else {
                Type::Vec3
            };
            StreamFormat {
                ty,
                component_type: ComponentType::R8,
                normalized: true,
                stride: 4,
                filter: if oct { Filter::Oct } else { Filter::None },
            }
        }
        AttributeType::Color => {
            let col = filters && settings.compresskhr && settings.compressmore;
            let bits = settings.col_bits;
            let stride = if bits > 8 { 8 } else { 4 };
            let floats = flatten(stream);
            if col {
                append_color(bin, count, stride, bits, &floats);
            } else {
                encode_color(bin, count, stride, bits, &floats);
            }
            let component_type = if bits > 8 {
                ComponentType::R16u
            } else {
                ComponentType::R8u
            };
            StreamFormat {
                ty: Type::Vec4,
                component_type,
                normalized: true,
                stride,
                filter: if col { Filter::Color } else { Filter::None },
            }
        }
        AttributeType::Weights => {
            for a in &stream.data {
                let ws = a.f[0] + a.f[1] + a.f[2] + a.f[3];
                let wsi = if ws == 0.0 { 0.0 } else { 1.0 / ws };
                let mut v = [
                    quantize_unorm(a.f[0] * wsi, 8) as u8,
                    quantize_unorm(a.f[1] * wsi, 8) as u8,
                    quantize_unorm(a.f[2] * wsi, 8) as u8,
                    quantize_unorm(a.f[3] * wsi, 8) as u8,
                ];
                if wsi != 0.0 {
                    renormalize_weights(&mut v);
                }
                bin.extend_from_slice(&v);
            }
            StreamFormat {
                ty: Type::Vec4,
                component_type: ComponentType::R8u,
                normalized: true,
                stride: 4,
                filter: Filter::None,
            }
        }
        AttributeType::Joints => {
            let mut maxj = 0u32;
            for a in &stream.data {
                for k in 0..4 {
                    maxj = maxj.max(a.f[k] as i32 as u32);
                }
            }
            if maxj <= 255 {
                for a in &stream.data {
                    for k in 0..4 {
                        bin.push(a.f[k] as u8);
                    }
                }
                StreamFormat {
                    ty: Type::Vec4,
                    component_type: ComponentType::R8u,
                    normalized: false,
                    stride: 4,
                    filter: Filter::None,
                }
            } else {
                for a in &stream.data {
                    for k in 0..4 {
                        bin.extend_from_slice(&(a.f[k] as u16).to_le_bytes());
                    }
                }
                StreamFormat {
                    ty: Type::Vec4,
                    component_type: ComponentType::R16u,
                    normalized: false,
                    stride: 8,
                    filter: Filter::None,
                }
            }
        }
        AttributeType::Custom => {
            if !settings.compressmore || !filters {
                return write_vertex_stream_raw(bin, stream, Type::Scalar, 1);
            }
            let mut maxv = 0u32;
            for a in &stream.data {
                maxv = maxv.max(a.f[0] as i32 as u32);
            }
            if maxv >= (1 << 23) {
                return write_vertex_stream_raw(bin, stream, Type::Scalar, 1);
            }
            for a in &stream.data {
                let id = a.f[0] as u32;
                bin.extend_from_slice(&id.to_le_bytes());
            }
            StreamFormat {
                ty: Type::Scalar,
                component_type: ComponentType::R32f,
                normalized: false,
                stride: 4,
                filter: Filter::Exp,
            }
        }
        _ => write_vertex_stream_raw(bin, stream, Type::Vec4, 4),
    }
}

/// Computes the position accessor's min/max bounds, quantized to match the
/// encoded vertex data so the bounds stay tight after quantization.
pub fn get_position_bounds(
    stream: &Stream,
    qp: &QuantizationPosition,
    settings: &Settings,
) -> ([f32; 3], [f32; 3]) {
    let mut min = [f32::MAX; 3];
    let mut max = [-f32::MAX; 3];

    for a in &stream.data {
        for k in 0..3 {
            min[k] = min[k].min(a.f[k]);
            max[k] = max[k].max(a.f[k]);
        }
    }

    if !settings.quantize {
        return (min, max);
    }

    if settings.pos_float {
        for k in 0..3 {
            min[k] = quantize_float(min[k], qp.bits as u32);
            max[k] = quantize_float(max[k], qp.bits as u32);
        }
    } else {
        let pos_rscale = if qp.scale == 0.0 {
            0.0
        } else {
            1.0 / qp.scale
                * if stream.target > 0 && qp.normalized {
                    32767.0 / 65535.0
                } else {
                    1.0
                }
        };

        for k in 0..3 {
            if stream.target == 0 {
                min[k] =
                    quantize_unorm((min[k] - qp.offset[k]) * pos_rscale, qp.bits as u32) as f32;
                max[k] =
                    quantize_unorm((max[k] - qp.offset[k]) * pos_rscale, qp.bits as u32) as f32;
            } else {
                let smin = if min[k] >= 0.0 { 1.0 } else { -1.0 };
                let smax = if max[k] >= 0.0 { 1.0 } else { -1.0 };
                min[k] = smin * quantize_unorm(min[k].abs() * pos_rscale, qp.bits as u32) as f32;
                max[k] = smax * quantize_unorm(max[k].abs() * pos_rscale, qp.bits as u32) as f32;
            }
        }
    }

    (min, max)
}

/// Writes an index buffer as 16-bit indices when possible, else 32-bit.
pub fn write_index_stream(bin: &mut Vec<u8>, stream: &[u32]) -> StreamFormat {
    let maxi = stream.iter().copied().max().unwrap_or(0);
    if maxi < 65535 {
        for &v in stream {
            bin.extend_from_slice(&(v as u16).to_le_bytes());
        }
        StreamFormat {
            ty: Type::Scalar,
            component_type: ComponentType::R16u,
            normalized: false,
            stride: 2,
            filter: Filter::None,
        }
    } else {
        for &v in stream {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        StreamFormat {
            ty: Type::Scalar,
            component_type: ComponentType::R32u,
            normalized: false,
            stride: 4,
            filter: Filter::None,
        }
    }
}

/// Writes an animation time stream as raw floats.
pub fn write_time_stream(bin: &mut Vec<u8>, data: &[f32]) -> StreamFormat {
    for &v in data {
        bin.extend_from_slice(&v.to_le_bytes());
    }
    StreamFormat {
        ty: Type::Scalar,
        component_type: ComponentType::R32f,
        normalized: false,
        stride: 4,
        filter: Filter::None,
    }
}

/// Writes an animation keyframe value stream, quantized per target path.
pub fn write_keyframe_stream(
    bin: &mut Vec<u8>,
    ty: AnimationPathType,
    data: &[Attr],
    settings: &Settings,
    has_tangents: bool,
) -> StreamFormat {
    match ty {
        AnimationPathType::Rotation => {
            let filter = if settings.compressmore && !has_tangents {
                Filter::Quat
            } else {
                Filter::None
            };
            let floats: Vec<f32> = data.iter().flat_map(|a| a.f).collect();
            if filter == Filter::Quat {
                let mut dest = vec![0i16; data.len() * 4];
                encode_filter_quat(&mut dest, settings.rot_bits as u32, &floats);
                for x in dest {
                    bin.extend_from_slice(&x.to_le_bytes());
                }
            } else {
                encode_snorm(bin, data.len(), 8, 16, &floats);
            }
            StreamFormat {
                ty: Type::Vec4,
                component_type: ComponentType::R16,
                normalized: true,
                stride: 8,
                filter,
            }
        }
        AnimationPathType::Weights => {
            for a in data {
                bin.push(quantize_unorm(a.f[0], 8) as u8);
            }
            StreamFormat {
                ty: Type::Scalar,
                component_type: ComponentType::R8u,
                normalized: true,
                stride: 1,
                filter: Filter::None,
            }
        }
        AnimationPathType::Translation | AnimationPathType::Scale => {
            let filter = if settings.compressmore {
                Filter::Exp
            } else {
                Filter::None
            };
            let bits = if ty == AnimationPathType::Translation {
                settings.trn_bits
            } else {
                settings.scl_bits
            };
            if filter == Filter::Exp {
                let floats: Vec<f32> = data.iter().flat_map(|a| a.f[..3].iter().copied()).collect();
                append_exp(bin, data.len(), 3, bits, &floats, ExpMode::SharedVector);
            } else {
                for a in data {
                    for k in 0..3 {
                        bin.extend_from_slice(&a.f[k].to_le_bytes());
                    }
                }
            }
            StreamFormat {
                ty: Type::Vec3,
                component_type: ComponentType::R32f,
                normalized: false,
                stride: 12,
                filter,
            }
        }
        _ => {
            for a in data {
                for k in 0..4 {
                    bin.extend_from_slice(&a.f[k].to_le_bytes());
                }
            }
            StreamFormat {
                ty: Type::Vec4,
                component_type: ComponentType::R32f,
                normalized: false,
                stride: 16,
                filter: Filter::None,
            }
        }
    }
}

/// Compresses a vertex buffer with the meshopt vertex codec, appending it.
pub fn compress_vertex_stream(
    bin: &mut Vec<u8>,
    data: &[u8],
    count: usize,
    stride: usize,
    level: i32,
) {
    let mut compressed = vec![0u8; encode_vertex_buffer_bound(count, stride)];
    let size = encode_vertex_buffer_level(
        &mut compressed,
        data,
        count,
        stride,
        level,
        (level > 0) as i32,
    );
    bin.extend_from_slice(&compressed[..size]);
}

/// Reinterprets a byte buffer of `stride`-wide indices as `u32`s.
fn indices_from_bytes(data: &[u8], count: usize, stride: usize) -> Vec<u32> {
    if stride == 2 {
        (0..count)
            .map(|i| u16::from_le_bytes([data[i * 2], data[i * 2 + 1]]) as u32)
            .collect()
    } else {
        (0..count)
            .map(|i| {
                u32::from_le_bytes([
                    data[i * 4],
                    data[i * 4 + 1],
                    data[i * 4 + 2],
                    data[i * 4 + 3],
                ])
            })
            .collect()
    }
}

/// Compresses a triangle index buffer with the meshopt index codec.
pub fn compress_index_stream(bin: &mut Vec<u8>, data: &[u8], count: usize, stride: usize) {
    let indices = indices_from_bytes(data, count, stride);
    let mut compressed = vec![0u8; encode_index_buffer_bound(count, count)];
    let size = encode_index_buffer(&mut compressed, &indices);
    bin.extend_from_slice(&compressed[..size]);
}

/// Compresses an index sequence with the meshopt index-sequence codec.
pub fn compress_index_sequence(bin: &mut Vec<u8>, data: &[u8], count: usize, stride: usize) {
    let indices = indices_from_bytes(data, count, stride);
    let mut compressed = vec![0u8; encode_index_sequence_bound(count, count)];
    let size = encode_index_sequence(&mut compressed, &indices);
    bin.extend_from_slice(&compressed[..size]);
}

#[cfg(all(test, feature = "oracle"))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::cgltf::PrimitiveType;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn gp_write_vertex_stream(
            ty: i32,
            index: i32,
            target: i32,
            data: *const f32,
            count: i32,
            qp_offset: *const f32,
            qp_scale: f32,
            qp_bits: i32,
            qp_norm: i32,
            qt_offset: *const f32,
            qt_scale: *const f32,
            qt_bits: i32,
            qt_norm: i32,
            flags: *const i32,
            filters: i32,
            out: *mut u8,
            out_format: *mut i32,
        ) -> i32;
        fn gp_write_index_stream(
            data: *const u32,
            count: i32,
            out: *mut u8,
            out_format: *mut i32,
        ) -> i32;
        fn gp_write_keyframe_stream(
            ty: i32,
            data: *const f32,
            count: i32,
            flags: *const i32,
            has_tangents: i32,
            out: *mut u8,
            out_format: *mut i32,
        ) -> i32;
        fn gp_compress_vertex_stream(
            data: *const u8,
            count: i32,
            stride: i32,
            level: i32,
            out: *mut u8,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_get_position_bounds(
            data: *const f32,
            count: i32,
            target: i32,
            qp_offset: *const f32,
            qp_scale: f32,
            qp_bits: i32,
            qp_norm: i32,
            quantize: i32,
            pos_float: i32,
            out_min: *mut f32,
            out_max: *mut f32,
        );
        #[allow(clippy::too_many_arguments)]
        fn gp_prepare_quantization_position(
            num_meshes: i32,
            vertex_counts: *const i32,
            num_streams_per: *const i32,
            stream_targets: *const i32,
            pos_data: *const f32,
            pos_bits: i32,
            pos_normalized: i32,
            quantize: i32,
            pos_float: i32,
            out: *mut f32,
        );
        #[allow(clippy::too_many_arguments)]
        fn gp_prepare_quantization_texture(
            num_materials: i32,
            num_meshes: i32,
            mesh_material: *const i32,
            variant_counts: *const i32,
            variant_data: *const i32,
            vertex_counts: *const i32,
            uv_data: *const f32,
            tex_bits: i32,
            quantize: i32,
            tex_float: i32,
            out_result: *mut f32,
            out_indices: *mut i32,
        );
    }

    /// Checks `prepare_quantization_texture`'s per-material texcoord grids and each
    /// mesh's unioned canonical material index against the oracle, bit for bit.
    #[test]
    fn prepare_quantization_texture_matches_oracle() {
        use crate::cgltf::MaterialMapping;
        let mut rng = ChaCha8Rng::seed_from_u64(305);

        for _ in 0..20000 {
            let num_materials = rng.gen_range(1..5);
            let num_meshes = rng.gen_range(1..6);
            let mut mesh_material = Vec::new();
            let mut variant_counts = Vec::new();
            let mut variant_data = Vec::new();
            let mut vertex_counts = Vec::new();
            let mut uv_data = Vec::new();
            let mut meshes = Vec::new();

            for _ in 0..num_meshes {
                let mat: i32 = rng.gen_range(-1..num_materials as i32);
                mesh_material.push(mat);
                let vcount = rng.gen_range(0..3);
                let variants: Vec<usize> = (0..vcount)
                    .map(|_| rng.gen_range(0..num_materials))
                    .collect();
                variant_counts.push(variants.len() as i32);
                variant_data.extend(variants.iter().map(|&x| x as i32));

                let vc: usize = rng.gen_range(0..10);
                vertex_counts.push(vc as i32);
                let data: Vec<Attr> = (0..vc)
                    .map(|_| Attr {
                        f: [rng.gen_range(-3.0..3.0), rng.gen_range(-3.0..3.0), 0.0, 0.0],
                    })
                    .collect();
                for a in &data {
                    uv_data.extend_from_slice(&a.f);
                }

                meshes.push(Mesh {
                    ty: PrimitiveType::Triangles,
                    material: if mat < 0 { None } else { Some(mat as usize) },
                    variants: variants
                        .iter()
                        .map(|&m| MaterialMapping {
                            material: Some(m),
                            ..Default::default()
                        })
                        .collect(),
                    streams: vec![Stream {
                        ty: AttributeType::Texcoord,
                        index: 0,
                        target: 0,
                        custom_name: None,
                        data,
                    }],
                    ..Default::default()
                });
            }

            let settings = Settings {
                tex_bits: rng.gen_range(1..16),
                quantize: rng.gen_bool(0.7),
                tex_float: rng.gen_bool(0.3),
                ..Default::default()
            };
            let (result, indices) =
                super::prepare_quantization_texture(&meshes, num_materials, &settings);

            let mut out_result = vec![0.0f32; num_materials * 4];
            let mut out_indices = vec![0i32; num_meshes];
            unsafe {
                gp_prepare_quantization_texture(
                    num_materials as i32,
                    num_meshes as i32,
                    mesh_material.as_ptr(),
                    variant_counts.as_ptr(),
                    variant_data.as_ptr(),
                    vertex_counts.as_ptr(),
                    uv_data.as_ptr(),
                    settings.tex_bits,
                    settings.quantize as i32,
                    settings.tex_float as i32,
                    out_result.as_mut_ptr(),
                    out_indices.as_mut_ptr(),
                );
            }

            for i in 0..num_materials {
                assert_eq!(
                    result[i].offset[0].to_bits(),
                    out_result[i * 4].to_bits(),
                    "mat {i} offset0"
                );
                assert_eq!(
                    result[i].offset[1].to_bits(),
                    out_result[i * 4 + 1].to_bits(),
                    "mat {i} offset1"
                );
                assert_eq!(
                    result[i].scale[0].to_bits(),
                    out_result[i * 4 + 2].to_bits(),
                    "mat {i} scale0"
                );
                assert_eq!(
                    result[i].scale[1].to_bits(),
                    out_result[i * 4 + 3].to_bits(),
                    "mat {i} scale1"
                );
            }
            for m in 0..num_meshes {
                assert_eq!(indices[m] as i32, out_indices[m], "mesh {m} index");
            }
        }
    }

    /// Checks `prepare_quantization_position`'s grid offset, scale, and node scale
    /// against the oracle, bit for bit, over meshes with base and morph-target
    /// position streams.
    #[test]
    fn prepare_quantization_position_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(304);
        for _ in 0..30000 {
            let num_meshes: usize = rng.gen_range(1..5);
            let mut vertex_counts = Vec::new();
            let mut num_streams_per = Vec::new();
            let mut stream_targets = Vec::new();
            let mut pos_data = Vec::new();
            let mut meshes = Vec::new();

            for _ in 0..num_meshes {
                let vc: usize = rng.gen_range(0..12);
                let ns: usize = rng.gen_range(1..3);
                vertex_counts.push(vc as i32);
                num_streams_per.push(ns as i32);
                let mut streams = Vec::new();
                for s in 0..ns {
                    let target = if s == 0 { 0 } else { 1 };
                    stream_targets.push(target);
                    let data: Vec<Attr> = (0..vc)
                        .map(|_| Attr {
                            f: [
                                rng.gen_range(-5.0..5.0),
                                rng.gen_range(-5.0..5.0),
                                rng.gen_range(-5.0..5.0),
                                0.0,
                            ],
                        })
                        .collect();
                    for a in &data {
                        pos_data.extend_from_slice(&a.f);
                    }
                    streams.push(Stream {
                        ty: AttributeType::Position,
                        index: 0,
                        target,
                        custom_name: None,
                        data,
                    });
                }
                meshes.push(Mesh {
                    ty: PrimitiveType::Triangles,
                    streams,
                    ..Default::default()
                });
            }

            let settings = Settings {
                pos_bits: rng.gen_range(1..16),
                pos_normalized: rng.gen_bool(0.5),
                quantize: rng.gen_bool(0.7),
                pos_float: rng.gen_bool(0.3),
                ..Default::default()
            };

            let qp = get_position_quant(&meshes, &settings);

            let mut out = [0.0f32; 5];
            unsafe {
                gp_prepare_quantization_position(
                    num_meshes as i32,
                    vertex_counts.as_ptr(),
                    num_streams_per.as_ptr(),
                    stream_targets.as_ptr(),
                    pos_data.as_ptr(),
                    settings.pos_bits,
                    settings.pos_normalized as i32,
                    settings.quantize as i32,
                    settings.pos_float as i32,
                    out.as_mut_ptr(),
                );
            }
            assert_eq!(qp.offset[0].to_bits(), out[0].to_bits(), "offset0");
            assert_eq!(qp.offset[1].to_bits(), out[1].to_bits(), "offset1");
            assert_eq!(qp.offset[2].to_bits(), out[2].to_bits(), "offset2");
            assert_eq!(qp.scale.to_bits(), out[3].to_bits(), "scale");
            assert_eq!(qp.node_scale.to_bits(), out[4].to_bits(), "node_scale");
        }
    }

    /// Forwards to `prepare_quantization_position` for the built meshes.
    fn get_position_quant(meshes: &[Mesh], settings: &Settings) -> QuantizationPosition {
        super::prepare_quantization_position(meshes, settings)
    }

    /// Checks `get_position_bounds`'s quantized min/max against the oracle, bit for
    /// bit, across base and morph-target streams and the zero-scale and normalized
    /// paths.
    #[test]
    fn get_position_bounds_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(303);
        for _ in 0..50000 {
            let n = rng.gen_range(1..16);
            let data = random_attrs(&mut rng, n, -5.0, 5.0);
            let target = if rng.gen_bool(0.5) { 0 } else { 1 };
            let qp = QuantizationPosition {
                offset: [
                    rng.gen_range(-5.0..5.0),
                    rng.gen_range(-5.0..5.0),
                    rng.gen_range(-5.0..5.0),
                ],
                scale: if rng.gen_bool(0.2) {
                    0.0
                } else {
                    rng.gen_range(0.1..8.0)
                },
                bits: rng.gen_range(1..16),
                normalized: rng.gen_bool(0.5),
                node_scale: 0.0,
            };
            let settings = Settings {
                quantize: rng.gen_bool(0.7),
                pos_float: rng.gen_bool(0.5),
                ..Default::default()
            };

            let stream = Stream {
                ty: AttributeType::Position,
                index: 0,
                target,
                custom_name: None,
                data: data.clone(),
            };
            let (min, max) = get_position_bounds(&stream, &qp, &settings);

            let floats: Vec<f32> = data.iter().flat_map(|a| a.f).collect();
            let mut omin = [0.0f32; 3];
            let mut omax = [0.0f32; 3];
            unsafe {
                gp_get_position_bounds(
                    floats.as_ptr(),
                    n as i32,
                    target,
                    qp.offset.as_ptr(),
                    qp.scale,
                    qp.bits,
                    qp.normalized as i32,
                    settings.quantize as i32,
                    settings.pos_float as i32,
                    omin.as_mut_ptr(),
                    omax.as_mut_ptr(),
                );
            }
            for k in 0..3 {
                assert_eq!(min[k].to_bits(), omin[k].to_bits(), "min {k}");
                assert_eq!(max[k].to_bits(), omax[k].to_bits(), "max {k}");
            }
        }
    }

    /// A `StreamFormat` flattened to the five ints (type, component type,
    /// normalized, stride, filter) the oracle returns.
    fn format_tuple(f: &StreamFormat) -> [i32; 5] {
        [
            f.ty as i32,
            f.component_type as i32,
            f.normalized as i32,
            f.stride as i32,
            f.filter as i32,
        ]
    }

    /// Encodes one attribute stream with `write_vertex_stream` and asserts its bytes
    /// and format match the oracle for the given type, target, and settings.
    #[allow(clippy::too_many_arguments)]
    fn check_vertex(
        ty: AttributeType,
        target: i32,
        data: &[Attr],
        qp: &QuantizationPosition,
        qt: &QuantizationTexture,
        settings: &Settings,
        filters: bool,
    ) {
        let mut bin = Vec::new();
        let stream = Stream {
            ty,
            index: 0,
            target,
            custom_name: None,
            data: data.to_vec(),
        };
        let format = write_vertex_stream(&mut bin, &stream, qp, qt, settings, filters);

        let floats: Vec<f32> = data.iter().flat_map(|a| a.f).collect();
        let flags = [
            settings.quantize as i32,
            settings.pos_float as i32,
            settings.tex_float as i32,
            settings.nrm_float as i32,
            settings.compress as i32,
            settings.compressmore as i32,
            settings.compresskhr as i32,
            settings.nrm_bits,
            settings.col_bits,
        ];
        let mut out = vec![0u8; data.len() * 32 + 64];
        let mut out_format = [0i32; 5];
        let n = unsafe {
            gp_write_vertex_stream(
                ty as i32,
                0,
                target,
                floats.as_ptr(),
                data.len() as i32,
                qp.offset.as_ptr(),
                qp.scale,
                qp.bits,
                qp.normalized as i32,
                qt.offset.as_ptr(),
                qt.scale.as_ptr(),
                qt.bits,
                qt.normalized as i32,
                flags.as_ptr(),
                filters as i32,
                out.as_mut_ptr(),
                out_format.as_mut_ptr(),
            )
        };
        out.truncate(n as usize);
        assert_eq!(
            bin, out,
            "vertex bytes {ty:?} target={target} filters={filters}"
        );
        assert_eq!(format_tuple(&format), out_format, "vertex format {ty:?}");
    }

    /// `n` random attributes with all four components drawn from [lo, hi).
    fn random_attrs(rng: &mut ChaCha8Rng, n: usize, lo: f32, hi: f32) -> Vec<Attr> {
        (0..n)
            .map(|_| Attr {
                f: std::array::from_fn(|_| rng.gen_range(lo..hi)),
            })
            .collect()
    }

    /// Checks `write_vertex_stream`'s bytes and format against the oracle for
    /// position, texcoord, normal, tangent, color, weights, and joints streams,
    /// over base and morph-target positions and plain and compressed settings.
    #[test]
    fn vertex_streams_match_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(300);
        let qp = QuantizationPosition {
            offset: [-1.0, -2.0, -0.5],
            scale: 4.0,
            bits: 14,
            normalized: false,
            node_scale: 0.0,
        };
        let qp_norm = QuantizationPosition {
            normalized: true,
            ..qp
        };
        let qt = QuantizationTexture {
            offset: [0.0, 0.0],
            scale: [1.0, 1.0],
            bits: 12,
            normalized: false,
        };

        let base = Settings {
            quantize: true,
            nrm_bits: 8,
            col_bits: 8,
            ..Default::default()
        };
        let more = Settings {
            quantize: true,
            compress: true,
            compressmore: true,
            compresskhr: true,
            nrm_bits: 10,
            col_bits: 8,
            ..Default::default()
        };

        for _ in 0..3000 {
            let n = rng.gen_range(1..8);
            let pos = random_attrs(&mut rng, n, -5.0, 5.0);
            check_vertex(AttributeType::Position, 0, &pos, &qp, &qt, &base, true);
            check_vertex(AttributeType::Position, 0, &pos, &qp_norm, &qt, &base, true);
            check_vertex(AttributeType::Position, 1, &pos, &qp, &qt, &base, true);
            check_vertex(AttributeType::Position, 1, &pos, &qp_norm, &qt, &base, true);

            let uv = random_attrs(&mut rng, n, 0.0, 1.0);
            check_vertex(AttributeType::Texcoord, 0, &uv, &qp, &qt, &base, true);

            let nrm = random_attrs(&mut rng, n, -1.0, 1.0);
            check_vertex(AttributeType::Normal, 0, &nrm, &qp, &qt, &base, true);
            check_vertex(AttributeType::Normal, 0, &nrm, &qp, &qt, &more, true);

            let tan = random_attrs(&mut rng, n, -1.0, 1.0);
            check_vertex(AttributeType::Tangent, 0, &tan, &qp, &qt, &more, true);

            let col = random_attrs(&mut rng, n, 0.0, 1.0);
            check_vertex(AttributeType::Color, 0, &col, &qp, &qt, &base, true);
            check_vertex(AttributeType::Color, 0, &col, &qp, &qt, &more, true);

            let wt = random_attrs(&mut rng, n, 0.0, 1.0);
            check_vertex(AttributeType::Weights, 0, &wt, &qp, &qt, &base, true);

            let joints: Vec<Attr> = (0..n)
                .map(|_| Attr {
                    f: std::array::from_fn(|_| rng.gen_range(0..400) as f32),
                })
                .collect();
            check_vertex(AttributeType::Joints, 0, &joints, &qp, &qt, &base, true);
        }
    }

    /// Checks `write_index_stream`'s 16 or 32-bit selection and
    /// `write_keyframe_stream`'s per-path quantization (with and without compression
    /// and tangents) against the oracle.
    #[test]
    fn index_and_keyframe_streams_match_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(301);
        for _ in 0..2000 {
            // index stream (16 vs 32 bit)
            let n = rng.gen_range(3..30);
            let big = rng.gen_bool(0.3);
            let indices: Vec<u32> = (0..n)
                .map(|_| {
                    if big {
                        rng.gen_range(0..200000)
                    } else {
                        rng.gen_range(0..1000)
                    }
                })
                .collect();
            let mut bin = Vec::new();
            let f = write_index_stream(&mut bin, &indices);
            let mut out = vec![0u8; n * 4 + 16];
            let mut fmt = [0i32; 5];
            let m = unsafe {
                gp_write_index_stream(
                    indices.as_ptr(),
                    n as i32,
                    out.as_mut_ptr(),
                    fmt.as_mut_ptr(),
                )
            };
            out.truncate(m as usize);
            assert_eq!(bin, out, "index bytes");
            assert_eq!(format_tuple(&f), fmt, "index format");

            // keyframe streams
            let settings = Settings {
                compressmore: rng.gen_bool(0.5),
                rot_bits: 12,
                trn_bits: 16,
                scl_bits: 16,
                ..Default::default()
            };
            let flags = [
                settings.compressmore as i32,
                settings.rot_bits,
                settings.trn_bits,
                settings.scl_bits,
            ];
            for ty in [
                AnimationPathType::Rotation,
                AnimationPathType::Translation,
                AnimationPathType::Scale,
                AnimationPathType::Weights,
            ] {
                let data = random_attrs(&mut rng, n, -1.0, 1.0);
                let has_tangents = rng.gen_bool(0.5);
                let mut bin = Vec::new();
                let f = write_keyframe_stream(&mut bin, ty, &data, &settings, has_tangents);
                let floats: Vec<f32> = data.iter().flat_map(|a| a.f).collect();
                let mut out = vec![0u8; n * 16 + 16];
                let mut fmt = [0i32; 5];
                let m = unsafe {
                    gp_write_keyframe_stream(
                        ty as i32,
                        floats.as_ptr(),
                        n as i32,
                        flags.as_ptr(),
                        has_tangents as i32,
                        out.as_mut_ptr(),
                        fmt.as_mut_ptr(),
                    )
                };
                out.truncate(m as usize);
                assert_eq!(bin, out, "keyframe bytes {ty:?}");
                assert_eq!(format_tuple(&f), fmt, "keyframe format {ty:?}");
            }
        }
    }

    /// Checks `compress_vertex_stream`'s meshopt-compressed bytes against the oracle
    /// over random data, strides, and levels.
    #[test]
    fn compress_vertex_stream_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(302);
        for _ in 0..2000 {
            let count = rng.gen_range(1..40);
            let stride = 4 * rng.gen_range(1..8);
            let data: Vec<u8> = (0..count * stride).map(|_| rng.gen()).collect();
            let level = rng.gen_range(0..4);

            let mut bin = Vec::new();
            compress_vertex_stream(&mut bin, &data, count, stride, level);

            let mut out = vec![0u8; encode_vertex_buffer_bound(count, stride) + 16];
            let n = unsafe {
                gp_compress_vertex_stream(
                    data.as_ptr(),
                    count as i32,
                    stride as i32,
                    level,
                    out.as_mut_ptr(),
                )
            };
            out.truncate(n as usize);
            assert_eq!(
                bin, out,
                "compress vertex count={count} stride={stride} level={level}"
            );
        }
    }
}
