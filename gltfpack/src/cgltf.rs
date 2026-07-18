//! The glTF data model and parser that gltfpack reads its input through.
//!
//! The module is built up bottom to top: the element-data model and the
//! byte-level accessor readers first, then the container and JSON parsers.

/// The scalar storage type of an accessor component.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(i32)]
pub enum ComponentType {
    /// No component type.
    #[default]
    Invalid = 0,
    /// Signed byte (glTF `BYTE`).
    R8 = 1,
    /// Unsigned byte (glTF `UNSIGNED_BYTE`).
    R8u = 2,
    /// Signed short (glTF `SHORT`).
    R16 = 3,
    /// Unsigned short (glTF `UNSIGNED_SHORT`).
    R16u = 4,
    /// Unsigned int (glTF `UNSIGNED_INT`).
    R32u = 5,
    /// 32-bit float (glTF `FLOAT`).
    R32f = 6,
}

/// The shape of an accessor element.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(i32)]
pub enum Type {
    /// No type.
    #[default]
    Invalid = 0,
    /// A single component.
    Scalar = 1,
    /// Two components.
    Vec2 = 2,
    /// Three components.
    Vec3 = 3,
    /// Four components.
    Vec4 = 4,
    /// A 2x2 matrix.
    Mat2 = 5,
    /// A 3x3 matrix.
    Mat3 = 6,
    /// A 4x4 matrix.
    Mat4 = 7,
}

/// The number of scalar components a [`Type`] holds.
pub fn num_components(ty: Type) -> usize {
    match ty {
        Type::Vec2 => 2,
        Type::Vec3 => 3,
        Type::Vec4 => 4,
        Type::Mat2 => 4,
        Type::Mat3 => 9,
        Type::Mat4 => 16,
        Type::Invalid | Type::Scalar => 1,
    }
}

/// The size in bytes of one [`ComponentType`] value (0 if invalid).
pub fn component_size(component_type: ComponentType) -> usize {
    match component_type {
        ComponentType::R8 | ComponentType::R8u => 1,
        ComponentType::R16 | ComponentType::R16u => 2,
        ComponentType::R32u | ComponentType::R32f => 4,
        ComponentType::Invalid => 0,
    }
}

/// The size in bytes of one accessor element, honoring the matrix component
/// alignment rules from the glTF data-alignment spec.
pub fn calc_size(ty: Type, component_type: ComponentType) -> usize {
    let size = component_size(component_type);
    if ty == Type::Mat2 && size == 1 {
        8 * size
    } else if ty == Type::Mat3 && (size == 1 || size == 2) {
        12 * size
    } else {
        size * num_components(ty)
    }
}

/// Reads one little-endian integer component as a signed value.
fn component_read_integer(input: &[u8], component_type: ComponentType) -> i64 {
    match component_type {
        ComponentType::R16 => i16::from_le_bytes([input[0], input[1]]) as i64,
        ComponentType::R16u => u16::from_le_bytes([input[0], input[1]]) as i64,
        ComponentType::R32u => u32::from_le_bytes([input[0], input[1], input[2], input[3]]) as i64,
        ComponentType::R8 => (input[0] as i8) as i64,
        ComponentType::R8u => input[0] as i64,
        _ => 0,
    }
}

/// Reads one component as a float, applying the spec's normalized conversions
/// for integer types when requested.
fn component_read_float(input: &[u8], component_type: ComponentType, normalized: bool) -> f32 {
    if component_type == ComponentType::R32f {
        return f32::from_le_bytes([input[0], input[1], input[2], input[3]]);
    }

    if normalized {
        return match component_type {
            ComponentType::R16 => i16::from_le_bytes([input[0], input[1]]) as f32 / 32767.0,
            ComponentType::R16u => u16::from_le_bytes([input[0], input[1]]) as f32 / 65535.0,
            ComponentType::R8 => (input[0] as i8) as f32 / 127.0,
            ComponentType::R8u => input[0] as f32 / 255.0,
            _ => 0.0,
        };
    }

    component_read_integer(input, component_type) as f32
}

/// Reads one accessor element into `out` as floats, handling the three special
/// matrix-alignment layouts. Returns whether `out` was large enough.
pub fn element_read_float(
    element: &[u8],
    ty: Type,
    component_type: ComponentType,
    normalized: bool,
    out: &mut [f32],
) -> bool {
    let components = num_components(ty);
    if out.len() < components {
        return false;
    }

    let size = component_size(component_type);
    let read = |offset: usize| component_read_float(&element[offset..], component_type, normalized);

    if ty == Type::Mat2 && size == 1 {
        out[0] = read(0);
        out[1] = read(1);
        out[2] = read(4);
        out[3] = read(5);
        return true;
    }

    if ty == Type::Mat3 && size == 1 {
        for (slot, &offset) in out.iter_mut().zip(&[0, 1, 2, 4, 5, 6, 8, 9, 10]) {
            *slot = read(offset);
        }
        return true;
    }

    if ty == Type::Mat3 && size == 2 {
        for (slot, &offset) in out.iter_mut().zip(&[0, 2, 4, 8, 10, 12, 16, 18, 20]) {
            *slot = read(offset);
        }
        return true;
    }

    for (i, slot) in out.iter_mut().enumerate().take(components) {
        *slot = read(size * i);
    }
    true
}

/// A vertex attribute semantic. Variants are cast to their integer discriminant
/// when hashing streams, so the declaration order is deliberate.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum AttributeType {
    /// Unknown semantic.
    #[default]
    Invalid,
    /// `POSITION`.
    Position,
    /// `NORMAL`.
    Normal,
    /// `TANGENT`.
    Tangent,
    /// `TEXCOORD_n`.
    Texcoord,
    /// `COLOR_n`.
    Color,
    /// `JOINTS_n`.
    Joints,
    /// `WEIGHTS_n`.
    Weights,
    /// A custom (`_`-prefixed) attribute.
    Custom,
}

/// Primitive topology. Variants are cast to their integer discriminant when
/// hashing meshes, so the declaration order is deliberate.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum PrimitiveType {
    /// Unknown topology.
    #[default]
    Invalid,
    /// Point list.
    Points,
    /// Line list.
    Lines,
    /// Line loop.
    LineLoop,
    /// Line strip.
    LineStrip,
    /// Triangle list.
    Triangles,
    /// Triangle strip.
    TriangleStrip,
    /// Triangle fan.
    TriangleFan,
}

/// Material alpha handling.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum AlphaMode {
    /// Fully opaque.
    #[default]
    Opaque,
    /// Alpha-tested against a cutoff.
    Mask,
    /// Alpha-blended.
    Blend,
}

/// Animation target channel.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum AnimationPathType {
    /// Unknown target.
    #[default]
    Invalid,
    /// Node translation.
    Translation,
    /// Node rotation.
    Rotation,
    /// Node scale.
    Scale,
    /// Morph target weights.
    Weights,
}

/// Animation keyframe interpolation.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum InterpolationType {
    /// Linear interpolation.
    #[default]
    Linear,
    /// Step (no interpolation).
    Step,
    /// Cubic spline.
    CubicSpline,
}

/// Camera projection.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CameraType {
    /// Unknown projection.
    #[default]
    Invalid,
    /// Perspective.
    Perspective,
    /// Orthographic.
    Orthographic,
}

/// Punctual light type.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum LightType {
    /// Unknown light.
    #[default]
    Invalid,
    /// Directional.
    Directional,
    /// Point.
    Point,
    /// Spot.
    Spot,
}

/// Sampler magnification/minification filter (glTF GL enum values).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(i32)]
pub enum FilterType {
    /// Unspecified.
    #[default]
    Undefined = 0,
    /// `NEAREST`.
    Nearest = 9728,
    /// `LINEAR`.
    Linear = 9729,
    /// `NEAREST_MIPMAP_NEAREST`.
    NearestMipmapNearest = 9984,
    /// `LINEAR_MIPMAP_NEAREST`.
    LinearMipmapNearest = 9985,
    /// `NEAREST_MIPMAP_LINEAR`.
    NearestMipmapLinear = 9986,
    /// `LINEAR_MIPMAP_LINEAR`.
    LinearMipmapLinear = 9987,
}

/// Sampler wrap mode (glTF GL enum values).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(i32)]
pub enum WrapMode {
    /// `CLAMP_TO_EDGE`.
    ClampToEdge = 33071,
    /// `MIRRORED_REPEAT`.
    MirroredRepeat = 33648,
    /// `REPEAT` (the glTF default).
    #[default]
    Repeat = 10497,
}

/// Inferred role of a buffer view.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BufferViewType {
    /// Unknown role.
    #[default]
    Invalid,
    /// Index data.
    Indices,
    /// Vertex data.
    Vertices,
}

/// `EXT_meshopt_compression` mode.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum MeshoptCompressionMode {
    /// No compression.
    #[default]
    Invalid,
    /// Vertex attribute stream.
    Attributes,
    /// Triangle index stream.
    Triangles,
    /// Generic index stream.
    Indices,
}

/// `EXT_meshopt_compression` filter.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum MeshoptCompressionFilter {
    /// No filter.
    #[default]
    None,
    /// Octahedral normal/tangent filter.
    Octahedral,
    /// Quaternion filter.
    Quaternion,
    /// Exponential filter.
    Exponential,
    /// Color filter.
    Color,
}

/// The container format a document was parsed from.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum FileType {
    /// Not determined.
    #[default]
    Invalid,
    /// Text `.gltf`.
    Gltf,
    /// Binary `.glb`.
    Glb,
}

/// A loaded glTF buffer: its declared size and (once loaded) its bytes.
#[derive(Clone, Default)]
pub struct Buffer {
    /// Optional name.
    pub name: Option<String>,
    /// Declared byte length.
    pub size: usize,
    /// Source URI (absent for the GLB binary chunk).
    pub uri: Option<String>,
    /// Loaded bytes (empty until `load_buffers`).
    pub data: Vec<u8>,
    /// Free-form extras.
    pub extras: Extras,
    /// Unrecognized extensions.
    pub extensions: Vec<Extension>,
}

/// A view into a [`Buffer`], or extension-provided bytes that override it.
#[derive(Clone, Default)]
pub struct BufferView {
    /// Optional name.
    pub name: Option<String>,
    /// Index of the source buffer.
    pub buffer: usize,
    /// Byte offset into the buffer.
    pub offset: usize,
    /// Byte length of the view.
    pub size: usize,
    /// Byte stride between elements (0 means tightly packed).
    pub stride: usize,
    /// Inferred role.
    pub ty: BufferViewType,
    /// Bytes that override the buffer's data (filled by extensions).
    pub data: Option<Vec<u8>>,
    /// Whether meshopt compression applies.
    pub has_meshopt_compression: bool,
    /// Meshopt compression description.
    pub meshopt_compression: MeshoptCompression,
    /// Free-form extras.
    pub extras: Extras,
    /// Unrecognized extensions.
    pub extensions: Vec<Extension>,
}

/// Sparse-accessor override description.
#[derive(Clone, Default)]
pub struct AccessorSparse {
    /// Number of sparse entries.
    pub count: usize,
    /// Buffer view holding the sparse indices.
    pub indices_buffer_view: Option<usize>,
    /// Byte offset into the index view.
    pub indices_byte_offset: usize,
    /// Component type of the indices.
    pub indices_component_type: ComponentType,
    /// Buffer view holding the sparse values.
    pub values_buffer_view: Option<usize>,
    /// Byte offset into the value view.
    pub values_byte_offset: usize,
}

/// A typed view of buffer data: how to read each element and where it lives.
#[derive(Clone, Default)]
pub struct Accessor {
    /// Optional name.
    pub name: Option<String>,
    /// Component scalar type.
    pub component_type: ComponentType,
    /// Whether integer components are normalized.
    pub normalized: bool,
    /// Element shape.
    pub ty: Type,
    /// Byte offset within the buffer view.
    pub offset: usize,
    /// Number of elements.
    pub count: usize,
    /// Byte stride between elements.
    pub stride: usize,
    /// Source buffer view, if any.
    pub buffer_view: Option<usize>,
    /// Whether a minimum was given.
    pub has_min: bool,
    /// Per-component minimum.
    pub min: [f32; 16],
    /// Whether a maximum was given.
    pub has_max: bool,
    /// Per-component maximum.
    pub max: [f32; 16],
    /// Whether sparse overrides apply.
    pub is_sparse: bool,
    /// Sparse override description.
    pub sparse: AccessorSparse,
    /// Free-form extras.
    pub extras: Extras,
    /// Unrecognized extensions.
    pub extensions: Vec<Extension>,
}

/// Returns the bytes a buffer view exposes, or `None` if the buffer is unloaded.
fn buffer_view_data<'a>(
    views: &'a [BufferView],
    buffers: &'a [Buffer],
    view: usize,
) -> Option<&'a [u8]> {
    let v = &views[view];
    if let Some(data) = &v.data {
        return Some(data);
    }
    let buffer = &buffers[v.buffer];
    if buffer.data.is_empty() {
        return None;
    }
    Some(&buffer.data[v.offset..])
}

/// Reads one little-endian unsigned index component.
fn component_read_index(input: &[u8], component_type: ComponentType) -> u64 {
    match component_type {
        ComponentType::R16u => u16::from_le_bytes([input[0], input[1]]) as u64,
        ComponentType::R32u => u32::from_le_bytes([input[0], input[1], input[2], input[3]]) as u64,
        ComponentType::R8u => input[0] as u64,
        _ => 0,
    }
}

/// Reads one component as an unsigned integer, sign-extending signed types.
fn component_read_uint(input: &[u8], component_type: ComponentType) -> u32 {
    match component_type {
        ComponentType::R8 => (input[0] as i8) as u32,
        ComponentType::R8u => input[0] as u32,
        ComponentType::R16 => i16::from_le_bytes([input[0], input[1]]) as u32,
        ComponentType::R16u => u16::from_le_bytes([input[0], input[1]]) as u32,
        ComponentType::R32u => u32::from_le_bytes([input[0], input[1], input[2], input[3]]),
        _ => 0,
    }
}

/// Reads one accessor element into `out` as unsigned integers; matrices and an
/// undersized `out` are rejected.
fn element_read_uint(
    element: &[u8],
    ty: Type,
    component_type: ComponentType,
    out: &mut [u32],
) -> bool {
    let components = num_components(ty);
    if out.len() < components {
        return false;
    }
    if matches!(ty, Type::Mat2 | Type::Mat3 | Type::Mat4) {
        return false;
    }
    let size = component_size(component_type);
    for (i, slot) in out.iter_mut().enumerate().take(components) {
        *slot = component_read_uint(&element[size * i..], component_type);
    }
    true
}

/// Binary-searches the sparse index list for `needle`, returning the value bytes.
fn find_sparse_index<'a>(
    accessor: &Accessor,
    views: &'a [BufferView],
    buffers: &'a [Buffer],
    needle: usize,
) -> Option<&'a [u8]> {
    let sparse = &accessor.sparse;
    let index_data = buffer_view_data(views, buffers, sparse.indices_buffer_view?)?;
    let value_data = buffer_view_data(views, buffers, sparse.values_buffer_view?)?;
    let index_data = &index_data[sparse.indices_byte_offset..];
    let value_data = &value_data[sparse.values_byte_offset..];
    let index_stride = component_size(sparse.indices_component_type);

    // branchless lower_bound: shrink the window until offset is the first entry
    // whose index is >= needle
    let mut offset = 0usize;
    let mut length = sparse.count;
    while length != 0 {
        let rem = length % 2;
        length /= 2;
        let idx = component_read_index(
            &index_data[(offset + length) * index_stride..],
            sparse.indices_component_type,
        ) as usize;
        offset += if idx < needle { length + rem } else { 0 };
    }

    if offset == sparse.count {
        return None;
    }
    let idx = component_read_index(
        &index_data[offset * index_stride..],
        sparse.indices_component_type,
    ) as usize;
    if idx == needle {
        Some(&value_data[offset * accessor.stride..])
    } else {
        None
    }
}

/// Reads element `index` of an accessor as floats. Returns whether `out` was
/// large enough (and was filled).
pub fn accessor_read_float(
    accessor: &Accessor,
    views: &[BufferView],
    buffers: &[Buffer],
    index: usize,
    out: &mut [f32],
) -> bool {
    if accessor.is_sparse {
        if let Some(element) = find_sparse_index(accessor, views, buffers, index) {
            return element_read_float(
                element,
                accessor.ty,
                accessor.component_type,
                accessor.normalized,
                out,
            );
        }
    }
    let Some(view) = accessor.buffer_view else {
        out.fill(0.0);
        return true;
    };
    let Some(data) = buffer_view_data(views, buffers, view) else {
        return false;
    };
    let offset = accessor.offset + accessor.stride * index;
    element_read_float(
        &data[offset..],
        accessor.ty,
        accessor.component_type,
        accessor.normalized,
        out,
    )
}

/// Reads element `index` of an accessor as unsigned integers.
pub fn accessor_read_uint(
    accessor: &Accessor,
    views: &[BufferView],
    buffers: &[Buffer],
    index: usize,
    out: &mut [u32],
) -> bool {
    if accessor.is_sparse {
        if let Some(element) = find_sparse_index(accessor, views, buffers, index) {
            return element_read_uint(element, accessor.ty, accessor.component_type, out);
        }
    }
    let Some(view) = accessor.buffer_view else {
        out.fill(0);
        return true;
    };
    let Some(data) = buffer_view_data(views, buffers, view) else {
        return false;
    };
    let offset = accessor.offset + accessor.stride * index;
    element_read_uint(&data[offset..], accessor.ty, accessor.component_type, out)
}

/// Reads element `index` of an accessor as a single index value.
pub fn accessor_read_index(
    accessor: &Accessor,
    views: &[BufferView],
    buffers: &[Buffer],
    index: usize,
) -> u64 {
    if accessor.is_sparse {
        if let Some(element) = find_sparse_index(accessor, views, buffers, index) {
            return component_read_index(element, accessor.component_type);
        }
    }
    let Some(view) = accessor.buffer_view else {
        return 0;
    };
    let Some(data) = buffer_view_data(views, buffers, view) else {
        return 0;
    };
    let offset = accessor.offset + accessor.stride * index;
    component_read_index(&data[offset..], accessor.component_type)
}

/// Unpacks all accessor elements into `out` as floats, applying sparse
/// overrides; with `out` empty, returns the number of floats available.
pub fn accessor_unpack_floats(
    accessor: &Accessor,
    views: &[BufferView],
    buffers: &[Buffer],
    out: Option<&mut [f32]>,
    float_count: usize,
) -> usize {
    let floats_per_element = num_components(accessor.ty);
    let available = accessor.count * floats_per_element;
    let Some(out) = out else {
        return available;
    };

    let float_count = available.min(float_count);
    let element_count = float_count / floats_per_element;

    // first pass: the base (dense) accessor
    if let Some(view) = accessor.buffer_view {
        let Some(data) = buffer_view_data(views, buffers, view) else {
            return 0;
        };
        let base = &data[accessor.offset..];

        if accessor.component_type == ComponentType::R32f
            && accessor.stride == floats_per_element * 4
        {
            for i in 0..element_count * floats_per_element {
                out[i] = f32::from_le_bytes([
                    base[i * 4],
                    base[i * 4 + 1],
                    base[i * 4 + 2],
                    base[i * 4 + 3],
                ]);
            }
        } else {
            for element in 0..element_count {
                let src = &base[element * accessor.stride..];
                let dest = &mut out[element * floats_per_element
                    ..element * floats_per_element + floats_per_element];
                if !element_read_float(
                    src,
                    accessor.ty,
                    accessor.component_type,
                    accessor.normalized,
                    dest,
                ) {
                    return 0;
                }
            }
        }
    } else {
        for slot in out.iter_mut().take(element_count * floats_per_element) {
            *slot = 0.0;
        }
    }

    // second pass: sparse overrides
    if accessor.is_sparse {
        let sparse = &accessor.sparse;
        let (Some(iv), Some(vv)) = (sparse.indices_buffer_view, sparse.values_buffer_view) else {
            return 0;
        };
        let (Some(index_data), Some(value_data)) = (
            buffer_view_data(views, buffers, iv),
            buffer_view_data(views, buffers, vv),
        ) else {
            return 0;
        };
        let index_data = &index_data[sparse.indices_byte_offset..];
        let value_data = &value_data[sparse.values_byte_offset..];
        let index_stride = component_size(sparse.indices_component_type);

        for reader in 0..sparse.count {
            let writer_index = component_read_index(
                &index_data[reader * index_stride..],
                sparse.indices_component_type,
            ) as usize;
            let src = &value_data[reader * accessor.stride..];
            let dest = &mut out[writer_index * floats_per_element
                ..writer_index * floats_per_element + floats_per_element];
            if !element_read_float(
                src,
                accessor.ty,
                accessor.component_type,
                accessor.normalized,
                dest,
            ) {
                return 0;
            }
        }
    }

    element_count * floats_per_element
}

/// Unpacks accessor indices into `out`, where each output value is
/// `out_component_size` bytes wide. Returns the number of indices written (with
/// `out` empty, returns the element count).
pub fn accessor_unpack_indices(
    accessor: &Accessor,
    views: &[BufferView],
    buffers: &[Buffer],
    out: Option<&mut [u8]>,
    out_component_size: usize,
    index_count: usize,
) -> usize {
    let Some(out) = out else {
        return accessor.count;
    };

    let numbers_per_element = num_components(accessor.ty);
    let available = accessor.count * numbers_per_element;
    let index_count = available.min(index_count);
    let index_component_size = component_size(accessor.component_type);

    if accessor.is_sparse {
        return 0;
    }
    let Some(view) = accessor.buffer_view else {
        return 0;
    };
    if index_component_size > out_component_size {
        return 0;
    }
    let Some(data) = buffer_view_data(views, buffers, view) else {
        return 0;
    };
    let base = &data[accessor.offset..];

    if index_component_size == out_component_size
        && accessor.stride == out_component_size * numbers_per_element
    {
        out[..index_count * index_component_size]
            .copy_from_slice(&base[..index_count * index_component_size]);
        return index_count;
    }

    match out_component_size {
        1 => {
            for index in 0..index_count {
                out[index] =
                    component_read_index(&base[index * accessor.stride..], accessor.component_type)
                        as u8;
            }
        }
        2 => {
            for index in 0..index_count {
                let v =
                    component_read_index(&base[index * accessor.stride..], accessor.component_type)
                        as u16;
                out[index * 2..index * 2 + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
        4 => {
            for index in 0..index_count {
                let v =
                    component_read_index(&base[index * accessor.stride..], accessor.component_type)
                        as u32;
                out[index * 4..index * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        _ => return 0,
    }

    index_count
}

/// Free-form `extras` JSON attached to an object (the raw JSON text).
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct Extras {
    /// Byte span of the extras JSON within the source chunk.
    pub start_offset: usize,
    /// End of the byte span.
    pub end_offset: usize,
    /// The extracted JSON text, if any.
    pub data: Option<String>,
}

/// A single unrecognized extension object, stored as raw JSON.
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct Extension {
    /// Extension name.
    pub name: Option<String>,
    /// Raw JSON value text.
    pub data: Option<String>,
}

/// `EXT_meshopt_compression` description for a buffer view.
#[derive(Clone, Default)]
pub struct MeshoptCompression {
    /// Source buffer index.
    pub buffer: usize,
    /// Byte offset into the buffer.
    pub offset: usize,
    /// Compressed byte length.
    pub size: usize,
    /// Decompressed element stride.
    pub stride: usize,
    /// Element count.
    pub count: usize,
    /// Compression mode.
    pub mode: MeshoptCompressionMode,
    /// Post-decode filter.
    pub filter: MeshoptCompressionFilter,
    /// Whether the `KHR_` variant was used.
    pub is_khr: bool,
}

/// A named attribute with its accessor.
#[derive(Clone, Default)]
pub struct Attribute {
    /// Raw attribute name (e.g. `TEXCOORD_0`).
    pub name: Option<String>,
    /// Parsed semantic.
    pub ty: AttributeType,
    /// Set index (e.g. the `0` in `TEXCOORD_0`).
    pub index: i32,
    /// Source accessor index.
    pub data: usize,
}

/// An image: a URI, a buffer view, or embedded data with a MIME type.
#[derive(Clone, Default)]
pub struct Image {
    /// Optional name.
    pub name: Option<String>,
    /// Source URI.
    pub uri: Option<String>,
    /// Source buffer view index.
    pub buffer_view: Option<usize>,
    /// MIME type.
    pub mime_type: Option<String>,
    /// Free-form extras.
    pub extras: Extras,
    /// Unrecognized extensions.
    pub extensions: Vec<Extension>,
}

/// A texture sampler. Filter and wrap fields hold the raw glTF GL enum values
/// (see [`FilterType`] and [`WrapMode`]); 0 means unspecified.
#[derive(Clone, Default)]
pub struct Sampler {
    /// Optional name.
    pub name: Option<String>,
    /// Magnification filter GL value.
    pub mag_filter: i32,
    /// Minification filter GL value.
    pub min_filter: i32,
    /// Wrap mode on S.
    pub wrap_s: i32,
    /// Wrap mode on T.
    pub wrap_t: i32,
    /// Free-form extras.
    pub extras: Extras,
    /// Unrecognized extensions.
    pub extensions: Vec<Extension>,
}

/// A texture, possibly with BasisU/WebP alternates.
#[derive(Clone, Default)]
pub struct Texture {
    /// Optional name.
    pub name: Option<String>,
    /// Source image index.
    pub image: Option<usize>,
    /// Sampler index.
    pub sampler: Option<usize>,
    /// Whether a BasisU image is present.
    pub has_basisu: bool,
    /// BasisU image index.
    pub basisu_image: Option<usize>,
    /// Whether a WebP image is present.
    pub has_webp: bool,
    /// WebP image index.
    pub webp_image: Option<usize>,
    /// Free-form extras.
    pub extras: Extras,
    /// Unrecognized extensions.
    pub extensions: Vec<Extension>,
}

/// `KHR_texture_transform` data.
#[derive(Clone, Default)]
pub struct TextureTransform {
    /// UV offset.
    pub offset: [f32; 2],
    /// UV rotation.
    pub rotation: f32,
    /// UV scale.
    pub scale: [f32; 2],
    /// Whether a texcoord override is present.
    pub has_texcoord: bool,
    /// Overridden texcoord set.
    pub texcoord: i32,
}

/// A reference to a texture from a material slot.
#[derive(Clone, Default)]
pub struct TextureView {
    /// Texture index.
    pub texture: Option<usize>,
    /// Texcoord set.
    pub texcoord: i32,
    /// Scale (or occlusion strength).
    pub scale: f32,
    /// Whether a transform is present.
    pub has_transform: bool,
    /// The texture transform.
    pub transform: TextureTransform,
}

/// Metallic-roughness PBR inputs.
#[derive(Clone, Default)]
pub struct PbrMetallicRoughness {
    /// Base color texture.
    pub base_color_texture: TextureView,
    /// Metallic-roughness texture.
    pub metallic_roughness_texture: TextureView,
    /// Base color factor (RGBA).
    pub base_color_factor: [f32; 4],
    /// Metallic factor.
    pub metallic_factor: f32,
    /// Roughness factor.
    pub roughness_factor: f32,
}

/// `KHR_materials_pbrSpecularGlossiness` inputs.
#[derive(Clone, Default)]
pub struct PbrSpecularGlossiness {
    /// Diffuse texture.
    pub diffuse_texture: TextureView,
    /// Specular-glossiness texture.
    pub specular_glossiness_texture: TextureView,
    /// Diffuse factor (RGBA).
    pub diffuse_factor: [f32; 4],
    /// Specular factor (RGB).
    pub specular_factor: [f32; 3],
    /// Glossiness factor.
    pub glossiness_factor: f32,
}

/// `KHR_materials_clearcoat` inputs.
#[derive(Clone, Default)]
pub struct Clearcoat {
    /// Clearcoat texture.
    pub clearcoat_texture: TextureView,
    /// Clearcoat roughness texture.
    pub clearcoat_roughness_texture: TextureView,
    /// Clearcoat normal texture.
    pub clearcoat_normal_texture: TextureView,
    /// Clearcoat factor.
    pub clearcoat_factor: f32,
    /// Clearcoat roughness factor.
    pub clearcoat_roughness_factor: f32,
}

/// `KHR_materials_transmission` inputs.
#[derive(Clone, Default)]
pub struct Transmission {
    /// Transmission texture.
    pub transmission_texture: TextureView,
    /// Transmission factor.
    pub transmission_factor: f32,
}

/// `KHR_materials_ior` inputs.
#[derive(Clone, Default)]
pub struct Ior {
    /// Index of refraction.
    pub ior: f32,
}

/// `KHR_materials_specular` inputs.
#[derive(Clone, Default)]
pub struct Specular {
    /// Specular texture.
    pub specular_texture: TextureView,
    /// Specular color texture.
    pub specular_color_texture: TextureView,
    /// Specular color factor (RGB).
    pub specular_color_factor: [f32; 3],
    /// Specular factor.
    pub specular_factor: f32,
}

/// `KHR_materials_volume` inputs.
#[derive(Clone, Default)]
pub struct Volume {
    /// Thickness texture.
    pub thickness_texture: TextureView,
    /// Thickness factor.
    pub thickness_factor: f32,
    /// Attenuation color (RGB).
    pub attenuation_color: [f32; 3],
    /// Attenuation distance.
    pub attenuation_distance: f32,
}

/// `KHR_materials_sheen` inputs.
#[derive(Clone, Default)]
pub struct Sheen {
    /// Sheen color texture.
    pub sheen_color_texture: TextureView,
    /// Sheen color factor (RGB).
    pub sheen_color_factor: [f32; 3],
    /// Sheen roughness texture.
    pub sheen_roughness_texture: TextureView,
    /// Sheen roughness factor.
    pub sheen_roughness_factor: f32,
}

/// `KHR_materials_emissive_strength` inputs.
#[derive(Clone, Default)]
pub struct EmissiveStrength {
    /// Emissive strength multiplier.
    pub emissive_strength: f32,
}

/// `KHR_materials_iridescence` inputs.
#[derive(Clone, Default)]
pub struct Iridescence {
    /// Iridescence factor.
    pub iridescence_factor: f32,
    /// Iridescence texture.
    pub iridescence_texture: TextureView,
    /// Iridescence index of refraction.
    pub iridescence_ior: f32,
    /// Minimum thickness.
    pub iridescence_thickness_min: f32,
    /// Maximum thickness.
    pub iridescence_thickness_max: f32,
    /// Thickness texture.
    pub iridescence_thickness_texture: TextureView,
}

/// `KHR_materials_diffuse_transmission` inputs.
#[derive(Clone, Default)]
pub struct DiffuseTransmission {
    /// Diffuse transmission texture.
    pub diffuse_transmission_texture: TextureView,
    /// Diffuse transmission factor.
    pub diffuse_transmission_factor: f32,
    /// Diffuse transmission color factor (RGB).
    pub diffuse_transmission_color_factor: [f32; 3],
    /// Diffuse transmission color texture.
    pub diffuse_transmission_color_texture: TextureView,
}

/// `KHR_materials_anisotropy` inputs.
#[derive(Clone, Default)]
pub struct Anisotropy {
    /// Anisotropy strength.
    pub anisotropy_strength: f32,
    /// Anisotropy rotation.
    pub anisotropy_rotation: f32,
    /// Anisotropy texture.
    pub anisotropy_texture: TextureView,
}

/// `KHR_materials_dispersion` inputs.
#[derive(Clone, Default)]
pub struct Dispersion {
    /// Dispersion amount.
    pub dispersion: f32,
}

/// A material with its PBR model and optional extension blocks.
#[derive(Clone, Default)]
pub struct Material {
    /// Optional name.
    pub name: Option<String>,
    /// Presence flags, one per optional material block below.
    pub has_pbr_metallic_roughness: bool,
    pub has_pbr_specular_glossiness: bool,
    pub has_clearcoat: bool,
    pub has_transmission: bool,
    pub has_volume: bool,
    pub has_ior: bool,
    pub has_specular: bool,
    pub has_sheen: bool,
    pub has_emissive_strength: bool,
    pub has_iridescence: bool,
    pub has_diffuse_transmission: bool,
    pub has_anisotropy: bool,
    pub has_dispersion: bool,
    /// Metallic-roughness block.
    pub pbr_metallic_roughness: PbrMetallicRoughness,
    /// Specular-glossiness block.
    pub pbr_specular_glossiness: PbrSpecularGlossiness,
    /// Clearcoat block.
    pub clearcoat: Clearcoat,
    /// IOR block.
    pub ior: Ior,
    /// Specular block.
    pub specular: Specular,
    /// Sheen block.
    pub sheen: Sheen,
    /// Transmission block.
    pub transmission: Transmission,
    /// Volume block.
    pub volume: Volume,
    /// Emissive strength block.
    pub emissive_strength: EmissiveStrength,
    /// Iridescence block.
    pub iridescence: Iridescence,
    /// Diffuse transmission block.
    pub diffuse_transmission: DiffuseTransmission,
    /// Anisotropy block.
    pub anisotropy: Anisotropy,
    /// Dispersion block.
    pub dispersion: Dispersion,
    /// Normal texture.
    pub normal_texture: TextureView,
    /// Occlusion texture.
    pub occlusion_texture: TextureView,
    /// Emissive texture.
    pub emissive_texture: TextureView,
    /// Emissive factor (RGB).
    pub emissive_factor: [f32; 3],
    /// Alpha mode.
    pub alpha_mode: AlphaMode,
    /// Alpha cutoff.
    pub alpha_cutoff: f32,
    /// Double-sided flag.
    pub double_sided: bool,
    /// Unlit flag (`KHR_materials_unlit`).
    pub unlit: bool,
    /// Free-form extras.
    pub extras: Extras,
    /// Unrecognized extensions.
    pub extensions: Vec<Extension>,
}

/// A `KHR_materials_variants` mapping on a primitive.
#[derive(Clone, Default)]
pub struct MaterialMapping {
    /// Variant index.
    pub variant: usize,
    /// Material index.
    pub material: Option<usize>,
    /// Free-form extras.
    pub extras: Extras,
}

/// A morph target's attribute set.
#[derive(Clone, Default)]
pub struct MorphTarget {
    /// Target attributes.
    pub attributes: Vec<Attribute>,
}

/// `KHR_draco_mesh_compression` description.
#[derive(Clone, Default)]
pub struct DracoMeshCompression {
    /// Compressed buffer view index.
    pub buffer_view: Option<usize>,
    /// Attribute mapping.
    pub attributes: Vec<Attribute>,
}

/// `EXT_mesh_gpu_instancing` attribute set.
#[derive(Clone, Default)]
pub struct MeshGpuInstancing {
    /// Instancing attributes.
    pub attributes: Vec<Attribute>,
}

/// A mesh primitive.
#[derive(Clone, Default)]
pub struct Primitive {
    /// Topology.
    pub ty: PrimitiveType,
    /// Index accessor.
    pub indices: Option<usize>,
    /// Material index.
    pub material: Option<usize>,
    /// Vertex attributes.
    pub attributes: Vec<Attribute>,
    /// Morph targets.
    pub targets: Vec<MorphTarget>,
    /// Free-form extras.
    pub extras: Extras,
    /// Whether Draco compression is present.
    pub has_draco_mesh_compression: bool,
    /// Draco compression block.
    pub draco_mesh_compression: DracoMeshCompression,
    /// Material variant mappings.
    pub mappings: Vec<MaterialMapping>,
    /// Unrecognized extensions.
    pub extensions: Vec<Extension>,
}

/// A mesh: a set of primitives plus morph weights and names.
#[derive(Clone, Default)]
pub struct Mesh {
    /// Optional name.
    pub name: Option<String>,
    /// Primitives.
    pub primitives: Vec<Primitive>,
    /// Default morph weights.
    pub weights: Vec<f32>,
    /// Morph target names.
    pub target_names: Vec<String>,
    /// Free-form extras.
    pub extras: Extras,
    /// Unrecognized extensions.
    pub extensions: Vec<Extension>,
}

/// A skin: joints and inverse bind matrices.
#[derive(Clone, Default)]
pub struct Skin {
    /// Optional name.
    pub name: Option<String>,
    /// Joint node indices.
    pub joints: Vec<usize>,
    /// Skeleton root node index.
    pub skeleton: Option<usize>,
    /// Inverse bind matrices accessor index.
    pub inverse_bind_matrices: Option<usize>,
    /// Free-form extras.
    pub extras: Extras,
    /// Unrecognized extensions.
    pub extensions: Vec<Extension>,
}

/// Perspective camera parameters.
#[derive(Clone, Default)]
pub struct CameraPerspective {
    /// Whether an aspect ratio was given.
    pub has_aspect_ratio: bool,
    /// Aspect ratio.
    pub aspect_ratio: f32,
    /// Vertical field of view.
    pub yfov: f32,
    /// Whether a far plane was given.
    pub has_zfar: bool,
    /// Far plane.
    pub zfar: f32,
    /// Near plane.
    pub znear: f32,
    /// Free-form extras.
    pub extras: Extras,
}

/// Orthographic camera parameters.
#[derive(Clone, Default)]
pub struct CameraOrthographic {
    /// Horizontal magnification.
    pub xmag: f32,
    /// Vertical magnification.
    pub ymag: f32,
    /// Far plane.
    pub zfar: f32,
    /// Near plane.
    pub znear: f32,
    /// Free-form extras.
    pub extras: Extras,
}

/// A camera, perspective or orthographic.
#[derive(Clone, Default)]
pub struct Camera {
    /// Optional name.
    pub name: Option<String>,
    /// Projection kind.
    pub ty: CameraType,
    /// Perspective data (valid when `ty` is perspective).
    pub perspective: CameraPerspective,
    /// Orthographic data (valid when `ty` is orthographic).
    pub orthographic: CameraOrthographic,
    /// Free-form extras.
    pub extras: Extras,
    /// Unrecognized extensions.
    pub extensions: Vec<Extension>,
}

/// A punctual light (`KHR_lights_punctual`).
#[derive(Clone, Default)]
pub struct Light {
    /// Optional name.
    pub name: Option<String>,
    /// Color (RGB).
    pub color: [f32; 3],
    /// Intensity.
    pub intensity: f32,
    /// Light type.
    pub ty: LightType,
    /// Range.
    pub range: f32,
    /// Spot inner cone angle.
    pub spot_inner_cone_angle: f32,
    /// Spot outer cone angle.
    pub spot_outer_cone_angle: f32,
    /// Free-form extras.
    pub extras: Extras,
}

/// A scene: a set of root node indices.
#[derive(Clone, Default)]
pub struct Scene {
    /// Optional name.
    pub name: Option<String>,
    /// Root node indices.
    pub nodes: Vec<usize>,
    /// Free-form extras.
    pub extras: Extras,
    /// Unrecognized extensions.
    pub extensions: Vec<Extension>,
}

/// An animation sampler: input/output accessors and interpolation.
#[derive(Clone, Default)]
pub struct AnimationSampler {
    /// Input (time) accessor index.
    pub input: Option<usize>,
    /// Output (value) accessor index.
    pub output: Option<usize>,
    /// Interpolation mode.
    pub interpolation: InterpolationType,
    /// Free-form extras.
    pub extras: Extras,
    /// Unrecognized extensions.
    pub extensions: Vec<Extension>,
}

/// An animation channel: which sampler drives which node path.
#[derive(Clone, Default)]
pub struct AnimationChannel {
    /// Sampler index within the animation.
    pub sampler: Option<usize>,
    /// Target node index.
    pub target_node: Option<usize>,
    /// Target path.
    pub target_path: AnimationPathType,
    /// Free-form extras.
    pub extras: Extras,
    /// Unrecognized extensions.
    pub extensions: Vec<Extension>,
}

/// An animation: samplers and channels.
#[derive(Clone, Default)]
pub struct Animation {
    /// Optional name.
    pub name: Option<String>,
    /// Samplers.
    pub samplers: Vec<AnimationSampler>,
    /// Channels.
    pub channels: Vec<AnimationChannel>,
    /// Free-form extras.
    pub extras: Extras,
    /// Unrecognized extensions.
    pub extensions: Vec<Extension>,
}

/// A `KHR_materials_variants` variant declaration.
#[derive(Clone, Default)]
pub struct MaterialVariant {
    /// Variant name.
    pub name: Option<String>,
    /// Free-form extras.
    pub extras: Extras,
}

/// The asset block: generator and version metadata.
#[derive(Clone, Default)]
pub struct Asset {
    /// Copyright string.
    pub copyright: Option<String>,
    /// Generator string.
    pub generator: Option<String>,
    /// glTF version.
    pub version: Option<String>,
    /// Minimum required version.
    pub min_version: Option<String>,
    /// Free-form extras.
    pub extras: Extras,
    /// Unrecognized extensions.
    pub extensions: Vec<Extension>,
}

/// A scene-graph node. References are stored as arena indices.
#[derive(Clone, Default)]
pub struct Node {
    /// Optional name.
    pub name: Option<String>,
    /// Parent node index, if any.
    pub parent: Option<usize>,
    /// Child node indices.
    pub children: Vec<usize>,
    /// Skin index.
    pub skin: Option<usize>,
    /// Mesh index.
    pub mesh: Option<usize>,
    /// Camera index.
    pub camera: Option<usize>,
    /// Light index.
    pub light: Option<usize>,
    /// Per-node morph weights.
    pub weights: Vec<f32>,
    /// Whether a translation was given.
    pub has_translation: bool,
    /// Whether a rotation was given.
    pub has_rotation: bool,
    /// Whether a scale was given.
    pub has_scale: bool,
    /// Whether `matrix` was given explicitly.
    pub has_matrix: bool,
    /// Local translation (defaults to zero).
    pub translation: [f32; 3],
    /// Local rotation quaternion (defaults to identity).
    pub rotation: [f32; 4],
    /// Local scale (defaults to one).
    pub scale: [f32; 3],
    /// Column-major local matrix (used when `has_matrix`).
    pub matrix: [f32; 16],
    /// Free-form extras.
    pub extras: Extras,
    /// Whether GPU instancing data is present.
    pub has_mesh_gpu_instancing: bool,
    /// GPU instancing block.
    pub mesh_gpu_instancing: MeshGpuInstancing,
    /// Unrecognized extensions.
    pub extensions: Vec<Extension>,
}

/// A parsed glTF document: every object list lives in an arena and references
/// between objects are arena indices.
#[derive(Clone, Default)]
pub struct Document {
    /// Container format.
    pub file_type: FileType,
    /// Asset metadata.
    pub asset: Asset,
    /// Meshes.
    pub meshes: Vec<Mesh>,
    /// Materials.
    pub materials: Vec<Material>,
    /// Accessors.
    pub accessors: Vec<Accessor>,
    /// Buffer views.
    pub buffer_views: Vec<BufferView>,
    /// Buffers.
    pub buffers: Vec<Buffer>,
    /// Images.
    pub images: Vec<Image>,
    /// Textures.
    pub textures: Vec<Texture>,
    /// Samplers.
    pub samplers: Vec<Sampler>,
    /// Skins.
    pub skins: Vec<Skin>,
    /// Cameras.
    pub cameras: Vec<Camera>,
    /// Lights.
    pub lights: Vec<Light>,
    /// Nodes.
    pub nodes: Vec<Node>,
    /// Scenes.
    pub scenes: Vec<Scene>,
    /// Default scene index.
    pub scene: Option<usize>,
    /// Animations.
    pub animations: Vec<Animation>,
    /// Material variants.
    pub variants: Vec<MaterialVariant>,
    /// Free-form extras.
    pub extras: Extras,
    /// Document-level extensions.
    pub data_extensions: Vec<Extension>,
    /// Declared used extensions.
    pub extensions_used: Vec<String>,
    /// Declared required extensions.
    pub extensions_required: Vec<String>,
    /// Embedded GLB binary chunk, if any.
    pub bin: Vec<u8>,
}

/// Computes a node's local transform matrix, either the explicit matrix or the
/// composition of its translation, rotation, and scale.
pub fn node_transform_local(node: &Node, out: &mut [f32; 16]) {
    if node.has_matrix {
        *out = node.matrix;
        return;
    }

    let [tx, ty, tz] = node.translation;
    let [qx, qy, qz, qw] = node.rotation;
    let [sx, sy, sz] = node.scale;

    out[0] = (1.0 - 2.0 * qy * qy - 2.0 * qz * qz) * sx;
    out[1] = (2.0 * qx * qy + 2.0 * qz * qw) * sx;
    out[2] = (2.0 * qx * qz - 2.0 * qy * qw) * sx;
    out[3] = 0.0;

    out[4] = (2.0 * qx * qy - 2.0 * qz * qw) * sy;
    out[5] = (1.0 - 2.0 * qx * qx - 2.0 * qz * qz) * sy;
    out[6] = (2.0 * qy * qz + 2.0 * qx * qw) * sy;
    out[7] = 0.0;

    out[8] = (2.0 * qx * qz + 2.0 * qy * qw) * sz;
    out[9] = (2.0 * qy * qz - 2.0 * qx * qw) * sz;
    out[10] = (1.0 - 2.0 * qx * qx - 2.0 * qy * qy) * sz;
    out[11] = 0.0;

    out[12] = tx;
    out[13] = ty;
    out[14] = tz;
    out[15] = 1.0;
}

/// Computes a node's world transform by folding in each ancestor's local
/// transform up the parent chain.
pub fn node_transform_world(nodes: &[Node], index: usize, out: &mut [f32; 16]) {
    node_transform_world_of(&nodes[index], nodes, out);
}

/// Computes the world transform of `node`, whose parent chain lives in `nodes`.
///
/// Unlike [`node_transform_world`], `node` need not be a member of `nodes`; this
/// supports synthetic nodes (such as instancing nodes) parented to a real node.
pub fn node_transform_world_of(node: &Node, nodes: &[Node], out: &mut [f32; 16]) {
    node_transform_local(node, out);

    let mut parent = node.parent;
    while let Some(p) = parent {
        let mut pm = [0.0f32; 16];
        node_transform_local(&nodes[p], &mut pm);

        for i in 0..4 {
            let l0 = out[i * 4];
            let l1 = out[i * 4 + 1];
            let l2 = out[i * 4 + 2];

            out[i * 4] = l0 * pm[0] + l1 * pm[4] + l2 * pm[8];
            out[i * 4 + 1] = l0 * pm[1] + l1 * pm[5] + l2 * pm[9];
            out[i * 4 + 2] = l0 * pm[2] + l1 * pm[6] + l2 * pm[10];
        }

        out[12] += pm[12];
        out[13] += pm[13];
        out[14] += pm[14];

        parent = nodes[p].parent;
    }
}

/// The kind of a jsmn token.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(i32)]
pub enum JsmnType {
    /// Unfilled placeholder.
    #[default]
    Undefined = 0,
    /// A `{ ... }` object.
    Object = 1,
    /// A `[ ... ]` array.
    Array = 2,
    /// A quoted string (span excludes the quotes).
    String = 3,
    /// A bare value: number, `true`, `false`, or `null`.
    Primitive = 4,
}

/// A jsmn token: a typed `[start, end)` byte span with a child count and a link
/// to its enclosing token.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct JsmnToken {
    /// Token kind.
    pub kind: JsmnType,
    /// Start byte offset.
    pub start: isize,
    /// End byte offset (exclusive).
    pub end: isize,
    /// Number of child tokens (object keys, array elements, or 1 for a key).
    pub size: i32,
    /// Index of the enclosing token, or -1 at the root.
    pub parent: i64,
}

/// The token array was exhausted.
pub const JSMN_ERROR_NOMEM: i32 = -1;
/// An invalid character was found inside a string.
pub const JSMN_ERROR_INVAL: i32 = -2;
/// The JSON ended mid-structure.
pub const JSMN_ERROR_PART: i32 = -3;

/// Cursor state for the jsmn tokenizer.
struct JsmnParser {
    pos: usize,
    toknext: usize,
    toksuper: i64,
}

/// Tokenizes a JSON byte string in two passes: a counting pass to size the
/// token array, then a filling pass. Returns the tokens or a JSMN error code.
pub fn jsmn_tokenize(js: &[u8]) -> Result<Vec<JsmnToken>, i32> {
    let mut parser = JsmnParser {
        pos: 0,
        toknext: 0,
        toksuper: -1,
    };
    let count = jsmn_parse(&mut parser, js, None);
    if count < 0 {
        return Err(count);
    }

    let mut tokens = vec![JsmnToken::default(); count as usize];
    let mut parser = JsmnParser {
        pos: 0,
        toknext: 0,
        toksuper: -1,
    };
    let result = jsmn_parse(&mut parser, js, Some(&mut tokens));
    if result < 0 {
        return Err(result);
    }
    Ok(tokens)
}

/// Scans a bare primitive value, appending a token when `tokens` is present.
fn jsmn_parse_primitive(
    parser: &mut JsmnParser,
    js: &[u8],
    tokens: Option<&mut [JsmnToken]>,
) -> i32 {
    let len = js.len();
    let start = parser.pos as isize;

    let mut found = false;
    while parser.pos < len && js[parser.pos] != 0 {
        // strict mode: a primitive must be followed by a comma, brace, bracket,
        // or whitespace (not a colon)
        match js[parser.pos] {
            b'\t' | b'\r' | b'\n' | b' ' | b',' | b']' | b'}' => {
                found = true;
                break;
            }
            _ => {}
        }
        if js[parser.pos] < 32 || js[parser.pos] >= 127 {
            parser.pos = start as usize;
            return JSMN_ERROR_INVAL;
        }
        parser.pos += 1;
    }

    if !found {
        // strict mode rejects a primitive that runs to the end of input
        parser.pos = start as usize;
        return JSMN_ERROR_PART;
    }

    if let Some(toks) = tokens {
        if parser.toknext >= toks.len() {
            parser.pos = start as usize;
            return JSMN_ERROR_NOMEM;
        }
        let idx = parser.toknext;
        parser.toknext += 1;
        toks[idx] = JsmnToken {
            kind: JsmnType::Primitive,
            start,
            end: parser.pos as isize,
            size: 0,
            parent: parser.toksuper,
        };
    }

    parser.pos -= 1;
    0
}

/// Scans a quoted string, appending a token when `tokens` is present.
fn jsmn_parse_string(parser: &mut JsmnParser, js: &[u8], tokens: Option<&mut [JsmnToken]>) -> i32 {
    let len = js.len();
    let start = parser.pos as isize;

    parser.pos += 1;
    while parser.pos < len && js[parser.pos] != 0 {
        let c = js[parser.pos];

        if c == b'"' {
            if let Some(toks) = tokens {
                if parser.toknext >= toks.len() {
                    parser.pos = start as usize;
                    return JSMN_ERROR_NOMEM;
                }
                let idx = parser.toknext;
                parser.toknext += 1;
                toks[idx] = JsmnToken {
                    kind: JsmnType::String,
                    start: start + 1,
                    end: parser.pos as isize,
                    size: 0,
                    parent: parser.toksuper,
                };
            }
            return 0;
        }

        if c == b'\\' && parser.pos + 1 < len {
            parser.pos += 1;
            match js[parser.pos] {
                b'"' | b'/' | b'\\' | b'b' | b'f' | b'r' | b'n' | b't' => {}
                b'u' => {
                    parser.pos += 1;
                    let mut digits = 0;
                    while digits < 4 && parser.pos < len && js[parser.pos] != 0 {
                        let h = js[parser.pos];
                        let is_hex = (48..=57).contains(&h)
                            || (65..=70).contains(&h)
                            || (97..=102).contains(&h);
                        if !is_hex {
                            parser.pos = start as usize;
                            return JSMN_ERROR_INVAL;
                        }
                        parser.pos += 1;
                        digits += 1;
                    }
                    parser.pos -= 1;
                }
                _ => {
                    parser.pos = start as usize;
                    return JSMN_ERROR_INVAL;
                }
            }
        }

        parser.pos += 1;
    }

    parser.pos = start as usize;
    JSMN_ERROR_PART
}

/// The core tokenizer loop; returns the token count or a negative error. With
/// `tokens` as `None` it only counts, skipping the token writes so the counting
/// pass and the filling pass arrive at the same total.
fn jsmn_parse(parser: &mut JsmnParser, js: &[u8], mut tokens: Option<&mut [JsmnToken]>) -> i32 {
    let len = js.len();
    let mut count = parser.toknext as i32;

    while parser.pos < len && js[parser.pos] != 0 {
        let c = js[parser.pos];
        match c {
            b'{' | b'[' => {
                count += 1;
                if let Some(toks) = tokens.as_deref_mut() {
                    if parser.toknext >= toks.len() {
                        return JSMN_ERROR_NOMEM;
                    }
                    let idx = parser.toknext;
                    parser.toknext += 1;
                    toks[idx] = JsmnToken {
                        kind: JsmnType::Undefined,
                        start: -1,
                        end: -1,
                        size: 0,
                        parent: -1,
                    };
                    if parser.toksuper != -1 {
                        toks[parser.toksuper as usize].size += 1;
                        toks[idx].parent = parser.toksuper;
                    }
                    toks[idx].kind = if c == b'{' {
                        JsmnType::Object
                    } else {
                        JsmnType::Array
                    };
                    toks[idx].start = parser.pos as isize;
                    parser.toksuper = parser.toknext as i64 - 1;
                }
            }
            b'}' | b']' => {
                if let Some(toks) = tokens.as_deref_mut() {
                    let ty = if c == b'}' {
                        JsmnType::Object
                    } else {
                        JsmnType::Array
                    };
                    if parser.toknext < 1 {
                        return JSMN_ERROR_INVAL;
                    }
                    // walk parent links from the most recent token to the open one
                    let mut ti = parser.toknext as i64 - 1;
                    loop {
                        if toks[ti as usize].start != -1 && toks[ti as usize].end == -1 {
                            if toks[ti as usize].kind != ty {
                                return JSMN_ERROR_INVAL;
                            }
                            toks[ti as usize].end = parser.pos as isize + 1;
                            parser.toksuper = toks[ti as usize].parent;
                            break;
                        }
                        if toks[ti as usize].parent == -1 {
                            if toks[ti as usize].kind != ty || parser.toksuper == -1 {
                                return JSMN_ERROR_INVAL;
                            }
                            break;
                        }
                        ti = toks[ti as usize].parent;
                    }
                }
            }
            b'"' => {
                let r = jsmn_parse_string(parser, js, tokens.as_deref_mut());
                if r < 0 {
                    return r;
                }
                count += 1;
                if parser.toksuper != -1 {
                    if let Some(toks) = tokens.as_deref_mut() {
                        toks[parser.toksuper as usize].size += 1;
                    }
                }
            }
            b'\t' | b'\r' | b'\n' | b' ' => {}
            b':' => {
                parser.toksuper = parser.toknext as i64 - 1;
            }
            b',' => {
                if let Some(toks) = tokens.as_deref_mut() {
                    if parser.toksuper != -1
                        && toks[parser.toksuper as usize].kind != JsmnType::Array
                        && toks[parser.toksuper as usize].kind != JsmnType::Object
                    {
                        parser.toksuper = toks[parser.toksuper as usize].parent;
                    }
                }
            }
            b'-' | b'0'..=b'9' | b't' | b'f' | b'n' => {
                // strict mode: bare values may not stand in as object keys
                if let Some(toks) = tokens.as_deref() {
                    if parser.toksuper != -1 {
                        let t = &toks[parser.toksuper as usize];
                        if t.kind == JsmnType::Object || (t.kind == JsmnType::String && t.size != 0)
                        {
                            return JSMN_ERROR_INVAL;
                        }
                    }
                }
                let r = jsmn_parse_primitive(parser, js, tokens.as_deref_mut());
                if r < 0 {
                    return r;
                }
                count += 1;
                if parser.toksuper != -1 {
                    if let Some(toks) = tokens.as_deref_mut() {
                        toks[parser.toksuper as usize].size += 1;
                    }
                }
            }
            _ => {
                // strict mode: any other character is invalid
                return JSMN_ERROR_INVAL;
            }
        }
        parser.pos += 1;
    }

    if let Some(toks) = tokens {
        let mut i = parser.toknext as i64 - 1;
        while i >= 0 {
            if toks[i as usize].start != -1 && toks[i as usize].end == -1 {
                return JSMN_ERROR_PART;
            }
            i -= 1;
        }
    }

    count
}

/// A token did not match the expected JSON shape.
pub const CGLTF_ERROR_JSON: i32 = -1;
/// Out of memory while parsing.
pub const CGLTF_ERROR_NOMEM: i32 = -2;
/// A legacy (glTF 1.0) construct was encountered.
pub const CGLTF_ERROR_LEGACY: i32 = -3;

/// Whether `ch` is whitespace per C's `isspace` in the default locale.
fn is_c_space(ch: u8) -> bool {
    matches!(ch, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

/// Parses a leading optional-sign decimal integer like C `atoi` (zero when no
/// digits are present).
fn atoi(s: &[u8]) -> i32 {
    let mut i = 0;
    while i < s.len() && is_c_space(s[i]) {
        i += 1;
    }
    let negative = if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        let neg = s[i] == b'-';
        i += 1;
        neg
    } else {
        false
    };
    let mut value: i32 = 0;
    while i < s.len() && s[i].is_ascii_digit() {
        value = value.wrapping_mul(10).wrapping_add((s[i] - b'0') as i32);
        i += 1;
    }
    if negative {
        value.wrapping_neg()
    } else {
        value
    }
}

/// Parses a leading optional-sign decimal integer like C `atoll`.
fn atoll(s: &[u8]) -> i64 {
    let mut i = 0;
    while i < s.len() && is_c_space(s[i]) {
        i += 1;
    }
    let negative = if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        let neg = s[i] == b'-';
        i += 1;
        neg
    } else {
        false
    };
    let mut value: i64 = 0;
    while i < s.len() && s[i].is_ascii_digit() {
        value = value.wrapping_mul(10).wrapping_add((s[i] - b'0') as i64);
        i += 1;
    }
    if negative {
        value.wrapping_neg()
    } else {
        value
    }
}

/// Parses the leading decimal floating-point prefix like C `atof`/`strtod`,
/// returning 0 when there is no numeric prefix.
fn atof(s: &[u8]) -> f64 {
    let mut i = 0;
    while i < s.len() && is_c_space(s[i]) {
        i += 1;
    }
    let start = i;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        i += 1;
    }

    let mut has_digits = false;
    while i < s.len() && s[i].is_ascii_digit() {
        i += 1;
        has_digits = true;
    }
    if i < s.len() && s[i] == b'.' {
        i += 1;
        while i < s.len() && s[i].is_ascii_digit() {
            i += 1;
            has_digits = true;
        }
    }
    if !has_digits {
        return 0.0;
    }

    // an exponent is only taken when it has at least one digit, like strtod
    if i < s.len() && (s[i] == b'e' || s[i] == b'E') {
        let mut j = i + 1;
        if j < s.len() && (s[j] == b'+' || s[j] == b'-') {
            j += 1;
        }
        if j < s.len() && s[j].is_ascii_digit() {
            while j < s.len() && s[j].is_ascii_digit() {
                j += 1;
            }
            i = j;
        }
    }

    std::str::from_utf8(&s[start..i])
        .ok()
        .and_then(|t| t.parse::<f64>().ok())
        .unwrap_or(0.0)
}

/// The text a token spans within the JSON chunk.
fn token_bytes<'a>(tok: &JsmnToken, json: &'a [u8]) -> &'a [u8] {
    &json[tok.start as usize..tok.end as usize]
}

/// Compares a string token to `s`: 0 if equal, nonzero otherwise (and the JSON
/// error code if the token is not a string).
pub fn json_strcmp(tok: &JsmnToken, json: &[u8], s: &str) -> i32 {
    if tok.kind != JsmnType::String {
        return CGLTF_ERROR_JSON;
    }
    let name = token_bytes(tok, json);
    let bytes = s.as_bytes();
    if bytes.len() == name.len() {
        for (a, b) in name.iter().zip(bytes) {
            if a != b {
                return *a as i32 - *b as i32;
            }
        }
        0
    } else {
        128
    }
}

/// Reads a primitive token as an `int` (the JSON error code if not a primitive).
pub fn json_to_int(tok: &JsmnToken, json: &[u8]) -> i32 {
    if tok.kind != JsmnType::Primitive {
        return CGLTF_ERROR_JSON;
    }
    let bytes = token_bytes(tok, json);
    atoi(&bytes[..bytes.len().min(127)])
}

/// Reads a primitive token as a size, clamping negatives to 0.
pub fn json_to_size(tok: &JsmnToken, json: &[u8]) -> u64 {
    if tok.kind != JsmnType::Primitive {
        return 0;
    }
    let bytes = token_bytes(tok, json);
    let res = atoll(&bytes[..bytes.len().min(127)]);
    if res < 0 {
        0
    } else {
        res as u64
    }
}

/// Reads a primitive token as a float, or -1 when the token is not a primitive.
pub fn json_to_float(tok: &JsmnToken, json: &[u8]) -> f32 {
    if tok.kind != JsmnType::Primitive {
        return -1.0;
    }
    let bytes = token_bytes(tok, json);
    atof(&bytes[..bytes.len().min(127)]) as f32
}

/// Reads a token as a bool: true only for the literal `true`.
pub fn json_to_bool(tok: &JsmnToken, json: &[u8]) -> i32 {
    let bytes = token_bytes(tok, json);
    (bytes == b"true") as i32
}

/// Returns the index just past the value subtree starting at token `i`, or -1 on
/// an unexpected token kind.
pub fn skip_json(tokens: &[JsmnToken], mut i: i32) -> i32 {
    let mut end = i + 1;
    while i < end {
        match tokens[i as usize].kind {
            JsmnType::Object => end += tokens[i as usize].size * 2,
            JsmnType::Array => end += tokens[i as usize].size,
            JsmnType::Primitive | JsmnType::String => {}
            JsmnType::Undefined => return -1,
        }
        i += 1;
    }
    i
}

/// Reads a fixed-size float array `[a, b, ...]` into `out`, returning the next
/// token index or a negative error code.
pub fn parse_json_float_array(
    tokens: &[JsmnToken],
    mut i: i32,
    json: &[u8],
    out: &mut [f32],
    size: i32,
) -> i32 {
    if tokens[i as usize].kind != JsmnType::Array {
        return CGLTF_ERROR_JSON;
    }
    if tokens[i as usize].size != size {
        return CGLTF_ERROR_JSON;
    }
    i += 1;
    for slot in out.iter_mut().take(size as usize) {
        if tokens[i as usize].kind != JsmnType::Primitive {
            return CGLTF_ERROR_JSON;
        }
        *slot = json_to_float(&tokens[i as usize], json);
        i += 1;
    }
    i
}

/// The value of a hexadecimal digit, or -1 if `ch` is not one.
fn unhex(ch: u8) -> i32 {
    if ch.wrapping_sub(b'0') < 10 {
        (ch - b'0') as i32
    } else if ch.wrapping_sub(b'A') < 6 {
        (ch - b'A') as i32 + 10
    } else if ch.wrapping_sub(b'a') < 6 {
        (ch - b'a') as i32 + 10
    } else {
        -1
    }
}

/// Decodes `size` bytes from a base64 string, or `None` on an invalid byte.
pub fn load_buffer_base64(size: usize, base64: &[u8]) -> Option<Vec<u8>> {
    let mut data = vec![0u8; size];
    let mut buffer: u32 = 0;
    let mut buffer_bits: u32 = 0;
    let mut read = 0usize;

    for byte in data.iter_mut() {
        while buffer_bits < 8 {
            let ch = base64[read];
            read += 1;

            let index = if ch.wrapping_sub(b'A') < 26 {
                (ch - b'A') as i32
            } else if ch.wrapping_sub(b'a') < 26 {
                (ch - b'a') as i32 + 26
            } else if ch.wrapping_sub(b'0') < 10 {
                (ch - b'0') as i32 + 52
            } else if ch == b'+' {
                62
            } else if ch == b'/' {
                63
            } else {
                -1
            };

            if index < 0 {
                return None;
            }

            buffer = (buffer << 6) | index as u32;
            buffer_bits += 6;
        }

        *byte = (buffer >> (buffer_bits - 8)) as u8;
        buffer_bits -= 8;
    }

    Some(data)
}

/// Percent-decodes a URI in place, returning the new length.
///
/// A `%` not followed by two hexadecimal digits is left as a literal.
pub fn decode_uri(uri: &mut Vec<u8>) -> usize {
    let len = uri.len();
    let mut write = 0usize;
    let mut read = 0usize;

    while read < len {
        if uri[read] == b'%' {
            let high = if read + 1 < len {
                unhex(uri[read + 1])
            } else {
                -1
            };
            if high >= 0 {
                let low = if read + 2 < len {
                    unhex(uri[read + 2])
                } else {
                    -1
                };
                if low >= 0 {
                    uri[write] = (high * 16 + low) as u8;
                    write += 1;
                    read += 3;
                    continue;
                }
            }
        }

        uri[write] = uri[read];
        write += 1;
        read += 1;
    }

    uri.truncate(write);
    write
}

/// Unescapes JSON string escapes in place, including `\uXXXX` to UTF-8, and
/// returns the new length. Assumes escapes are well-formed (jsmn validated them).
pub fn decode_string(s: &mut Vec<u8>) -> usize {
    let len = s.len();
    let mut read = s.iter().position(|&b| b == b'\\').unwrap_or(len);
    if read == len {
        return len;
    }

    let mut write = 0usize;
    let mut last = 0usize;
    loop {
        let run = read - last;
        s.copy_within(last..read, write);
        write += run;

        if read >= len {
            break;
        }
        // skip the backslash, then read the escape selector
        read += 1;
        let escape = s[read];
        read += 1;

        match escape {
            b'"' => {
                s[write] = b'"';
                write += 1;
            }
            b'/' => {
                s[write] = b'/';
                write += 1;
            }
            b'\\' => {
                s[write] = b'\\';
                write += 1;
            }
            b'b' => {
                s[write] = 0x08;
                write += 1;
            }
            b'f' => {
                s[write] = 0x0c;
                write += 1;
            }
            b'r' => {
                s[write] = b'\r';
                write += 1;
            }
            b'n' => {
                s[write] = b'\n';
                write += 1;
            }
            b't' => {
                s[write] = b'\t';
                write += 1;
            }
            b'u' => {
                // a UCS-2 code point \uXXXX encoded to UTF-8
                let mut ch: i32 = 0;
                for _ in 0..4 {
                    ch = (ch << 4) + unhex(s[read]);
                    read += 1;
                }
                if ch <= 0x7f {
                    s[write] = (ch & 0xff) as u8;
                    write += 1;
                } else if ch <= 0x7ff {
                    s[write] = (0xc0 | ((ch >> 6) & 0xff)) as u8;
                    s[write + 1] = (0x80 | (ch & 0x3f)) as u8;
                    write += 2;
                } else {
                    s[write] = (0xe0 | ((ch >> 12) & 0xff)) as u8;
                    s[write + 1] = (0x80 | ((ch >> 6) & 0x3f)) as u8;
                    s[write + 2] = (0x80 | (ch & 0x3f)) as u8;
                    write += 3;
                }
            }
            _ => {}
        }

        last = read;
        read = s[read..]
            .iter()
            .position(|&b| b == b'\\')
            .map(|p| read + p)
            .unwrap_or(len);
    }

    s.truncate(write);
    write
}

/// An error from parsing a glTF document.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Error {
    /// The input was shorter than a GLB header.
    DataTooShort,
    /// The container magic was not a recognized format.
    UnknownFormat,
    /// The JSON could not be tokenized.
    InvalidJson,
    /// The JSON did not match the glTF schema.
    InvalidGltf,
    /// A glTF 1.0 (legacy) document, which is not supported.
    Legacy,
    /// A referenced buffer file could not be read.
    Io,
}

/// Byte length of a GLB header (magic, version, total length).
const GLB_HEADER_SIZE: usize = 12;
/// Byte length of each GLB chunk header (chunk length and chunk type).
const GLB_CHUNK_HEADER_SIZE: usize = 8;
/// Container magic, the ASCII `glTF` read as a little-endian `u32`.
const GLB_MAGIC: u32 = 0x4654_6c67;
/// The only GLB container version this parser accepts.
const GLB_VERSION: u32 = 2;
/// Chunk-type tag for the JSON chunk (`JSON`).
const GLB_JSON_MAGIC: u32 = 0x4e4f_534a;
/// Chunk-type tag for the binary chunk (`BIN\0`).
const GLB_BIN_MAGIC: u32 = 0x004e_4942;

/// Maps a glTF `componentType` GL enum to a [`ComponentType`].
fn json_to_component_type(value: i32) -> ComponentType {
    match value {
        5120 => ComponentType::R8,
        5121 => ComponentType::R8u,
        5122 => ComponentType::R16,
        5123 => ComponentType::R16u,
        5125 => ComponentType::R32u,
        5126 => ComponentType::R32f,
        _ => ComponentType::Invalid,
    }
}

/// Turns a glTF array index (or -1) into an optional arena index.
fn index_of(value: i32) -> Option<usize> {
    if value < 0 {
        None
    } else {
        Some(value as usize)
    }
}

/// Splits an attribute name like `TEXCOORD_0` into its semantic and set index.
fn parse_attribute_type(name: &str) -> (AttributeType, i32) {
    let bytes = name.as_bytes();
    if bytes.first() == Some(&b'_') {
        return (AttributeType::Custom, 0);
    }

    let head = name.split('_').next().unwrap_or(name);
    let ty = match head {
        "POSITION" => AttributeType::Position,
        "NORMAL" => AttributeType::Normal,
        "TANGENT" => AttributeType::Tangent,
        "TEXCOORD" => AttributeType::Texcoord,
        "COLOR" => AttributeType::Color,
        "JOINTS" => AttributeType::Joints,
        "WEIGHTS" => AttributeType::Weights,
        _ => AttributeType::Invalid,
    };

    let mut index = 0;
    if ty != AttributeType::Invalid {
        if let Some(suffix) = name.find('_') {
            let n = atoi(&bytes[suffix + 1..]);
            if n < 0 {
                return (AttributeType::Invalid, 0);
            }
            index = n;
        }
    }
    (ty, index)
}

/// A cursor over the jsmn token stream that walks JSON into the data model.
struct Reader<'a> {
    tokens: &'a [JsmnToken],
    json: &'a [u8],
    pos: usize,
}

impl Reader<'_> {
    /// The token at the cursor.
    fn tok(&self) -> JsmnToken {
        self.tokens[self.pos]
    }

    /// Checks the current token opens an object and steps past it, returning the
    /// number of key/value pairs.
    fn enter_object(&mut self) -> Result<i32, Error> {
        let t = self.tok();
        if t.kind != JsmnType::Object {
            return Err(Error::InvalidGltf);
        }
        self.pos += 1;
        Ok(t.size)
    }

    /// Checks the current token opens an array and steps past it, returning the
    /// element count.
    fn enter_array(&mut self) -> Result<i32, Error> {
        let t = self.tok();
        if t.kind != JsmnType::Array {
            return Err(Error::InvalidGltf);
        }
        self.pos += 1;
        Ok(t.size)
    }

    /// Verifies the current token is an object key: a string that owns a value,
    /// so its `size` is nonzero (a bare string value has size 0).
    fn check_key(&self) -> Result<(), Error> {
        let t = self.tok();
        if t.kind != JsmnType::String || t.size == 0 {
            Err(Error::InvalidGltf)
        } else {
            Ok(())
        }
    }

    /// Whether the current token equals `name`.
    fn matches(&self, name: &str) -> bool {
        json_strcmp(&self.tok(), self.json, name) == 0
    }

    /// Skips the value subtree at the cursor.
    fn skip_value(&mut self) -> Result<(), Error> {
        let next = skip_json(self.tokens, self.pos as i32);
        if next < 0 {
            return Err(Error::InvalidGltf);
        }
        self.pos = next as usize;
        Ok(())
    }

    /// Skips an unrecognized key and its value.
    fn skip_entry(&mut self) -> Result<(), Error> {
        self.pos += 1;
        self.skip_value()
    }

    /// Steps past the current key token.
    fn skip_key(&mut self) {
        self.pos += 1;
    }

    /// Reads the current token as an `int` and advances the cursor.
    fn read_int(&mut self) -> i32 {
        let v = json_to_int(&self.tok(), self.json);
        self.pos += 1;
        v
    }

    /// Reads the current token as a size and advances the cursor.
    fn read_size(&mut self) -> usize {
        let v = json_to_size(&self.tok(), self.json) as usize;
        self.pos += 1;
        v
    }

    /// Reads the current token as a float and advances the cursor.
    fn read_float(&mut self) -> f32 {
        let v = json_to_float(&self.tok(), self.json);
        self.pos += 1;
        v
    }

    /// Reads the current token as a bool and advances the cursor.
    fn read_bool(&mut self) -> bool {
        let v = json_to_bool(&self.tok(), self.json) != 0;
        self.pos += 1;
        v
    }

    /// Reads a string token's raw text, with escape sequences left intact.
    fn read_string(&mut self) -> Result<String, Error> {
        let t = self.tok();
        if t.kind != JsmnType::String {
            return Err(Error::InvalidGltf);
        }
        let text = String::from_utf8(token_bytes(&t, self.json).to_vec())
            .map_err(|_| Error::InvalidGltf)?;
        self.pos += 1;
        Ok(text)
    }

    /// Reads a fixed-size float array into `out`.
    fn read_float_array(&mut self, out: &mut [f32], size: i32) -> Result<(), Error> {
        let next = parse_json_float_array(self.tokens, self.pos as i32, self.json, out, size);
        if next < 0 {
            return Err(Error::InvalidGltf);
        }
        self.pos = next as usize;
        Ok(())
    }

    /// Records an object's raw JSON span as free-form extras.
    fn read_extras(&mut self, out: &mut Extras) -> Result<(), Error> {
        let t = self.tok();
        out.start_offset = t.start as usize;
        out.end_offset = t.end as usize;
        out.data = Some(
            String::from_utf8_lossy(&self.json[t.start as usize..t.end as usize]).into_owned(),
        );
        self.skip_value()
    }

    /// Reads a `{ name: object }` map of unrecognized extensions into `out`.
    fn read_unprocessed_extensions(&mut self, out: &mut Vec<Extension>) -> Result<(), Error> {
        self.skip_key();
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            out.push(self.read_extension()?);
        }
        Ok(())
    }

    /// Reads one `name: object` extension entry as raw JSON.
    fn read_extension(&mut self) -> Result<Extension, Error> {
        let name_tok = self.tok();
        if name_tok.kind != JsmnType::String {
            return Err(Error::InvalidGltf);
        }
        let name = String::from_utf8_lossy(token_bytes(&name_tok, self.json)).into_owned();
        self.pos += 1;

        let value_tok = self.tok();
        if value_tok.kind != JsmnType::Object {
            return Err(Error::InvalidGltf);
        }
        let data =
            String::from_utf8_lossy(&self.json[value_tok.start as usize..value_tok.end as usize])
                .into_owned();
        self.skip_value()?;

        Ok(Extension {
            name: Some(name),
            data: Some(data),
        })
    }

    /// Reads a `{ name: accessorIndex }` attribute map.
    fn read_attribute_list(&mut self, out: &mut Vec<Attribute>) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            let name = self.read_string()?;
            let (ty, index) = parse_attribute_type(&name);
            let data = self.read_int().max(0) as usize;
            out.push(Attribute {
                name: Some(name),
                ty,
                index,
                data,
            });
        }
        Ok(())
    }

    /// Reads a string array (e.g. `extensionsUsed`).
    fn read_string_array(&mut self, out: &mut Vec<String>) -> Result<(), Error> {
        let size = self.enter_array()?;
        for _ in 0..size {
            out.push(self.read_string()?);
        }
        Ok(())
    }

    /// Parses an accessor's sparse override block.
    fn parse_accessor_sparse(&mut self, out: &mut AccessorSparse) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("count") {
                self.skip_key();
                out.count = self.read_size();
            } else if self.matches("indices") {
                self.skip_key();
                let isize_ = self.enter_object()?;
                for _ in 0..isize_ {
                    self.check_key()?;
                    if self.matches("bufferView") {
                        self.skip_key();
                        out.indices_buffer_view = index_of(self.read_int());
                    } else if self.matches("byteOffset") {
                        self.skip_key();
                        out.indices_byte_offset = self.read_size();
                    } else if self.matches("componentType") {
                        self.skip_key();
                        out.indices_component_type = json_to_component_type(self.read_int());
                    } else {
                        self.skip_entry()?;
                    }
                }
            } else if self.matches("values") {
                self.skip_key();
                let vsize = self.enter_object()?;
                for _ in 0..vsize {
                    self.check_key()?;
                    if self.matches("bufferView") {
                        self.skip_key();
                        out.values_buffer_view = index_of(self.read_int());
                    } else if self.matches("byteOffset") {
                        self.skip_key();
                        out.values_byte_offset = self.read_size();
                    } else {
                        self.skip_entry()?;
                    }
                }
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses one accessor object.
    fn parse_accessor(&mut self, out: &mut Accessor) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("name") {
                self.skip_key();
                out.name = Some(self.read_string()?);
            } else if self.matches("bufferView") {
                self.skip_key();
                out.buffer_view = index_of(self.read_int());
            } else if self.matches("byteOffset") {
                self.skip_key();
                out.offset = self.read_size();
            } else if self.matches("componentType") {
                self.skip_key();
                out.component_type = json_to_component_type(self.read_int());
            } else if self.matches("normalized") {
                self.skip_key();
                out.normalized = self.read_bool();
            } else if self.matches("count") {
                self.skip_key();
                out.count = self.read_size();
            } else if self.matches("type") {
                self.skip_key();
                out.ty = match () {
                    _ if self.matches("SCALAR") => Type::Scalar,
                    _ if self.matches("VEC2") => Type::Vec2,
                    _ if self.matches("VEC3") => Type::Vec3,
                    _ if self.matches("VEC4") => Type::Vec4,
                    _ if self.matches("MAT2") => Type::Mat2,
                    _ if self.matches("MAT3") => Type::Mat3,
                    _ if self.matches("MAT4") => Type::Mat4,
                    _ => out.ty,
                };
                self.pos += 1;
            } else if self.matches("min") {
                self.skip_key();
                out.has_min = true;
                let n = self.tok().size.min(16);
                self.read_float_array(&mut out.min, n)?;
            } else if self.matches("max") {
                self.skip_key();
                out.has_max = true;
                let n = self.tok().size.min(16);
                self.read_float_array(&mut out.max, n)?;
            } else if self.matches("sparse") {
                out.is_sparse = true;
                self.skip_key();
                self.parse_accessor_sparse(&mut out.sparse)?;
            } else if self.matches("extras") {
                self.skip_key();
                self.read_extras(&mut out.extras)?;
            } else if self.matches("extensions") {
                self.read_unprocessed_extensions(&mut out.extensions)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses one buffer view object.
    fn parse_buffer_view(&mut self, out: &mut BufferView) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("name") {
                self.skip_key();
                out.name = Some(self.read_string()?);
            } else if self.matches("buffer") {
                self.skip_key();
                out.buffer = self.read_int().max(0) as usize;
            } else if self.matches("byteOffset") {
                self.skip_key();
                out.offset = self.read_size();
            } else if self.matches("byteLength") {
                self.skip_key();
                out.size = self.read_size();
            } else if self.matches("byteStride") {
                self.skip_key();
                out.stride = self.read_size();
            } else if self.matches("target") {
                self.skip_key();
                out.ty = match self.read_int() {
                    34962 => BufferViewType::Vertices,
                    34963 => BufferViewType::Indices,
                    _ => BufferViewType::Invalid,
                };
            } else if self.matches("extras") {
                self.skip_key();
                self.read_extras(&mut out.extras)?;
            } else if self.matches("extensions") {
                self.skip_key();
                let ext_size = self.enter_object()?;
                for _ in 0..ext_size {
                    self.check_key()?;
                    if self.matches("EXT_meshopt_compression") {
                        out.has_meshopt_compression = true;
                        self.skip_key();
                        self.parse_meshopt_compression(&mut out.meshopt_compression)?;
                    } else if self.matches("KHR_meshopt_compression") {
                        out.has_meshopt_compression = true;
                        out.meshopt_compression.is_khr = true;
                        self.skip_key();
                        self.parse_meshopt_compression(&mut out.meshopt_compression)?;
                    } else {
                        out.extensions.push(self.read_extension()?);
                    }
                }
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses an `EXT_meshopt_compression` / `KHR_meshopt_compression` block.
    fn parse_meshopt_compression(&mut self, out: &mut MeshoptCompression) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("buffer") {
                self.skip_key();
                out.buffer = self.read_int().max(0) as usize;
            } else if self.matches("byteOffset") {
                self.skip_key();
                out.offset = self.read_size();
            } else if self.matches("byteLength") {
                self.skip_key();
                out.size = self.read_size();
            } else if self.matches("byteStride") {
                self.skip_key();
                out.stride = self.read_size();
            } else if self.matches("count") {
                self.skip_key();
                out.count = self.read_size();
            } else if self.matches("mode") {
                self.skip_key();
                out.mode = match () {
                    _ if self.matches("ATTRIBUTES") => MeshoptCompressionMode::Attributes,
                    _ if self.matches("TRIANGLES") => MeshoptCompressionMode::Triangles,
                    _ if self.matches("INDICES") => MeshoptCompressionMode::Indices,
                    _ => out.mode,
                };
                self.pos += 1;
            } else if self.matches("filter") {
                self.skip_key();
                out.filter = match () {
                    _ if self.matches("NONE") => MeshoptCompressionFilter::None,
                    _ if self.matches("OCTAHEDRAL") => MeshoptCompressionFilter::Octahedral,
                    _ if self.matches("QUATERNION") => MeshoptCompressionFilter::Quaternion,
                    _ if self.matches("EXPONENTIAL") => MeshoptCompressionFilter::Exponential,
                    _ if self.matches("COLOR") => MeshoptCompressionFilter::Color,
                    _ => out.filter,
                };
                self.pos += 1;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses one buffer object.
    fn parse_buffer(&mut self, out: &mut Buffer) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("name") {
                self.skip_key();
                out.name = Some(self.read_string()?);
            } else if self.matches("byteLength") {
                self.skip_key();
                out.size = self.read_size();
            } else if self.matches("uri") {
                self.skip_key();
                out.uri = Some(self.read_string()?);
            } else if self.matches("extras") {
                self.skip_key();
                self.read_extras(&mut out.extras)?;
            } else if self.matches("extensions") {
                self.read_unprocessed_extensions(&mut out.extensions)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses the asset block.
    fn parse_asset(&mut self, out: &mut Asset) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("copyright") {
                self.skip_key();
                out.copyright = Some(self.read_string()?);
            } else if self.matches("generator") {
                self.skip_key();
                out.generator = Some(self.read_string()?);
            } else if self.matches("version") {
                self.skip_key();
                out.version = Some(self.read_string()?);
            } else if self.matches("minVersion") {
                self.skip_key();
                out.min_version = Some(self.read_string()?);
            } else if self.matches("extras") {
                self.skip_key();
                self.read_extras(&mut out.extras)?;
            } else if self.matches("extensions") {
                self.read_unprocessed_extensions(&mut out.extensions)?;
            } else {
                self.skip_entry()?;
            }
        }
        if let Some(version) = &out.version {
            if atof(version.as_bytes()) < 2.0 {
                return Err(Error::Legacy);
            }
        }
        Ok(())
    }

    /// Reads an array of integer indices into `out`.
    fn read_index_array(&mut self, out: &mut Vec<usize>) -> Result<(), Error> {
        let size = self.enter_array()?;
        for _ in 0..size {
            out.push(self.read_int().max(0) as usize);
        }
        Ok(())
    }

    /// Reads a JSON number array into a float `Vec`.
    fn read_float_vec(&mut self, out: &mut Vec<f32>) -> Result<(), Error> {
        let t = self.tok();
        if t.kind != JsmnType::Array {
            return Err(Error::InvalidGltf);
        }
        out.clear();
        out.resize(t.size as usize, 0.0);
        self.read_float_array(out, t.size)
    }

    /// Maps a glTF `mode` to a [`PrimitiveType`].
    fn read_primitive_type(&mut self) -> PrimitiveType {
        match self.read_int() {
            0 => PrimitiveType::Points,
            1 => PrimitiveType::Lines,
            2 => PrimitiveType::LineLoop,
            3 => PrimitiveType::LineStrip,
            4 => PrimitiveType::Triangles,
            5 => PrimitiveType::TriangleStrip,
            6 => PrimitiveType::TriangleFan,
            _ => PrimitiveType::Invalid,
        }
    }

    /// Parses the `KHR_materials_variants` mappings on a primitive.
    fn parse_material_mappings(&mut self, out: &mut Vec<MaterialMapping>) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("mappings") {
                self.skip_key();
                let array_size = self.enter_array()?;
                for _ in 0..array_size {
                    let obj_size = self.enter_object()?;
                    let mut material = -1;
                    let mut variants: Vec<usize> = Vec::new();
                    let mut extras = Extras::default();
                    for _ in 0..obj_size {
                        self.check_key()?;
                        if self.matches("material") {
                            self.skip_key();
                            material = self.read_int();
                        } else if self.matches("variants") {
                            self.skip_key();
                            self.read_index_array(&mut variants)?;
                        } else if self.matches("extras") {
                            self.skip_key();
                            self.read_extras(&mut extras)?;
                        } else {
                            self.skip_entry()?;
                        }
                    }
                    if material < 0 {
                        return Err(Error::InvalidGltf);
                    }
                    for variant in variants {
                        out.push(MaterialMapping {
                            variant,
                            material: index_of(material),
                            extras: extras.clone(),
                        });
                    }
                }
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses one mesh primitive.
    fn parse_primitive(&mut self, out: &mut Primitive) -> Result<(), Error> {
        out.ty = PrimitiveType::Triangles;
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("mode") {
                self.skip_key();
                out.ty = self.read_primitive_type();
            } else if self.matches("indices") {
                self.skip_key();
                out.indices = index_of(self.read_int());
            } else if self.matches("material") {
                self.skip_key();
                out.material = index_of(self.read_int());
            } else if self.matches("attributes") {
                self.skip_key();
                self.read_attribute_list(&mut out.attributes)?;
            } else if self.matches("targets") {
                self.skip_key();
                let count = self.enter_array()?;
                for _ in 0..count {
                    let mut target = MorphTarget::default();
                    self.read_attribute_list(&mut target.attributes)?;
                    out.targets.push(target);
                }
            } else if self.matches("extras") {
                self.skip_key();
                self.read_extras(&mut out.extras)?;
            } else if self.matches("extensions") {
                self.skip_key();
                let ext_size = self.enter_object()?;
                for _ in 0..ext_size {
                    self.check_key()?;
                    if self.matches("KHR_draco_mesh_compression") {
                        out.has_draco_mesh_compression = true;
                        self.skip_key();
                        self.parse_draco(&mut out.draco_mesh_compression)?;
                    } else if self.matches("KHR_materials_variants") {
                        self.skip_key();
                        self.parse_material_mappings(&mut out.mappings)?;
                    } else {
                        out.extensions.push(self.read_extension()?);
                    }
                }
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses a `KHR_draco_mesh_compression` block.
    fn parse_draco(&mut self, out: &mut DracoMeshCompression) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("attributes") {
                self.skip_key();
                self.read_attribute_list(&mut out.attributes)?;
            } else if self.matches("bufferView") {
                self.skip_key();
                out.buffer_view = index_of(self.read_int());
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses one mesh object.
    fn parse_mesh(&mut self, out: &mut Mesh) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("name") {
                self.skip_key();
                out.name = Some(self.read_string()?);
            } else if self.matches("primitives") {
                self.skip_key();
                let count = self.enter_array()?;
                for _ in 0..count {
                    let mut prim = Primitive::default();
                    self.parse_primitive(&mut prim)?;
                    out.primitives.push(prim);
                }
            } else if self.matches("weights") {
                self.skip_key();
                self.read_float_vec(&mut out.weights)?;
            } else if self.matches("extras") {
                self.skip_key();
                self.parse_mesh_extras(out)?;
            } else if self.matches("extensions") {
                self.read_unprocessed_extensions(&mut out.extensions)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses a mesh's extras, extracting `targetNames` while recording the span.
    fn parse_mesh_extras(&mut self, out: &mut Mesh) -> Result<(), Error> {
        let t = self.tok();
        out.extras.start_offset = t.start as usize;
        out.extras.end_offset = t.end as usize;

        if t.kind == JsmnType::Object {
            let size = self.enter_object()?;
            for _ in 0..size {
                self.check_key()?;
                if self.matches("targetNames") && self.tokens[self.pos + 1].kind == JsmnType::Array
                {
                    self.skip_key();
                    self.read_string_array(&mut out.target_names)?;
                } else {
                    self.skip_entry()?;
                }
            }
        } else {
            self.skip_value()?;
        }
        Ok(())
    }

    /// Parses a `EXT_mesh_gpu_instancing` block.
    fn parse_gpu_instancing(&mut self, out: &mut MeshGpuInstancing) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("attributes") {
                self.skip_key();
                self.read_attribute_list(&mut out.attributes)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses one node object, applying the glTF transform defaults first.
    fn parse_node(&mut self, out: &mut Node) -> Result<(), Error> {
        out.rotation[3] = 1.0;
        out.scale = [1.0, 1.0, 1.0];
        out.matrix[0] = 1.0;
        out.matrix[5] = 1.0;
        out.matrix[10] = 1.0;
        out.matrix[15] = 1.0;

        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("name") {
                self.skip_key();
                out.name = Some(self.read_string()?);
            } else if self.matches("children") {
                self.skip_key();
                self.read_index_array(&mut out.children)?;
            } else if self.matches("mesh") {
                self.skip_key();
                out.mesh = index_of(self.read_int());
            } else if self.matches("skin") {
                self.skip_key();
                out.skin = index_of(self.read_int());
            } else if self.matches("camera") {
                self.skip_key();
                out.camera = index_of(self.read_int());
            } else if self.matches("translation") {
                self.skip_key();
                out.has_translation = true;
                self.read_float_array(&mut out.translation, 3)?;
            } else if self.matches("rotation") {
                self.skip_key();
                out.has_rotation = true;
                self.read_float_array(&mut out.rotation, 4)?;
            } else if self.matches("scale") {
                self.skip_key();
                out.has_scale = true;
                self.read_float_array(&mut out.scale, 3)?;
            } else if self.matches("matrix") {
                self.skip_key();
                out.has_matrix = true;
                self.read_float_array(&mut out.matrix, 16)?;
            } else if self.matches("weights") {
                self.skip_key();
                self.read_float_vec(&mut out.weights)?;
            } else if self.matches("extras") {
                self.skip_key();
                self.read_extras(&mut out.extras)?;
            } else if self.matches("extensions") {
                self.skip_key();
                let ext_size = self.enter_object()?;
                for _ in 0..ext_size {
                    self.check_key()?;
                    if self.matches("KHR_lights_punctual") {
                        self.skip_key();
                        let light_size = self.enter_object()?;
                        for _ in 0..light_size {
                            self.check_key()?;
                            if self.matches("light") {
                                self.skip_key();
                                out.light = index_of(self.read_int());
                            } else {
                                self.skip_entry()?;
                            }
                        }
                    } else if self.matches("EXT_mesh_gpu_instancing") {
                        out.has_mesh_gpu_instancing = true;
                        self.skip_key();
                        self.parse_gpu_instancing(&mut out.mesh_gpu_instancing)?;
                    } else {
                        out.extensions.push(self.read_extension()?);
                    }
                }
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses one scene object.
    fn parse_scene(&mut self, out: &mut Scene) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("name") {
                self.skip_key();
                out.name = Some(self.read_string()?);
            } else if self.matches("nodes") {
                self.skip_key();
                self.read_index_array(&mut out.nodes)?;
            } else if self.matches("extras") {
                self.skip_key();
                self.read_extras(&mut out.extras)?;
            } else if self.matches("extensions") {
                self.read_unprocessed_extensions(&mut out.extensions)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses a `KHR_texture_transform` block.
    fn parse_texture_transform(&mut self, out: &mut TextureTransform) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("offset") {
                self.skip_key();
                self.read_float_array(&mut out.offset, 2)?;
            } else if self.matches("rotation") {
                self.skip_key();
                out.rotation = self.read_float();
            } else if self.matches("scale") {
                self.skip_key();
                self.read_float_array(&mut out.scale, 2)?;
            } else if self.matches("texCoord") {
                self.skip_key();
                out.has_texcoord = true;
                out.texcoord = self.read_int();
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses a texture reference (a material texture slot).
    fn parse_texture_view(&mut self, out: &mut TextureView) -> Result<(), Error> {
        out.scale = 1.0;
        out.transform.scale = [1.0, 1.0];
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("index") {
                self.skip_key();
                out.texture = index_of(self.read_int());
            } else if self.matches("texCoord") {
                self.skip_key();
                out.texcoord = self.read_int();
            } else if self.matches("scale") || self.matches("strength") {
                self.skip_key();
                out.scale = self.read_float();
            } else if self.matches("extensions") {
                self.skip_key();
                let ext_size = self.enter_object()?;
                for _ in 0..ext_size {
                    self.check_key()?;
                    if self.matches("KHR_texture_transform") {
                        out.has_transform = true;
                        self.skip_key();
                        self.parse_texture_transform(&mut out.transform)?;
                    } else {
                        self.skip_entry()?;
                    }
                }
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses the metallic-roughness PBR block.
    fn parse_pbr_metallic_roughness(
        &mut self,
        out: &mut PbrMetallicRoughness,
    ) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("metallicFactor") {
                self.skip_key();
                out.metallic_factor = self.read_float();
            } else if self.matches("roughnessFactor") {
                self.skip_key();
                out.roughness_factor = self.read_float();
            } else if self.matches("baseColorFactor") {
                self.skip_key();
                self.read_float_array(&mut out.base_color_factor, 4)?;
            } else if self.matches("baseColorTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.base_color_texture)?;
            } else if self.matches("metallicRoughnessTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.metallic_roughness_texture)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses the specular-glossiness PBR block.
    fn parse_pbr_specular_glossiness(
        &mut self,
        out: &mut PbrSpecularGlossiness,
    ) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("diffuseFactor") {
                self.skip_key();
                self.read_float_array(&mut out.diffuse_factor, 4)?;
            } else if self.matches("specularFactor") {
                self.skip_key();
                self.read_float_array(&mut out.specular_factor, 3)?;
            } else if self.matches("glossinessFactor") {
                self.skip_key();
                out.glossiness_factor = self.read_float();
            } else if self.matches("diffuseTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.diffuse_texture)?;
            } else if self.matches("specularGlossinessTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.specular_glossiness_texture)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses the clearcoat block.
    fn parse_clearcoat(&mut self, out: &mut Clearcoat) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("clearcoatFactor") {
                self.skip_key();
                out.clearcoat_factor = self.read_float();
            } else if self.matches("clearcoatRoughnessFactor") {
                self.skip_key();
                out.clearcoat_roughness_factor = self.read_float();
            } else if self.matches("clearcoatTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.clearcoat_texture)?;
            } else if self.matches("clearcoatRoughnessTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.clearcoat_roughness_texture)?;
            } else if self.matches("clearcoatNormalTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.clearcoat_normal_texture)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses the specular block.
    fn parse_specular(&mut self, out: &mut Specular) -> Result<(), Error> {
        out.specular_factor = 1.0;
        out.specular_color_factor = [1.0, 1.0, 1.0];
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("specularFactor") {
                self.skip_key();
                out.specular_factor = self.read_float();
            } else if self.matches("specularColorFactor") {
                self.skip_key();
                self.read_float_array(&mut out.specular_color_factor, 3)?;
            } else if self.matches("specularTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.specular_texture)?;
            } else if self.matches("specularColorTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.specular_color_texture)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses the transmission block.
    fn parse_transmission(&mut self, out: &mut Transmission) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("transmissionFactor") {
                self.skip_key();
                out.transmission_factor = self.read_float();
            } else if self.matches("transmissionTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.transmission_texture)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses the volume block.
    fn parse_volume(&mut self, out: &mut Volume) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("thicknessFactor") {
                self.skip_key();
                out.thickness_factor = self.read_float();
            } else if self.matches("thicknessTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.thickness_texture)?;
            } else if self.matches("attenuationColor") {
                self.skip_key();
                self.read_float_array(&mut out.attenuation_color, 3)?;
            } else if self.matches("attenuationDistance") {
                self.skip_key();
                out.attenuation_distance = self.read_float();
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses the sheen block.
    fn parse_sheen(&mut self, out: &mut Sheen) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("sheenColorFactor") {
                self.skip_key();
                self.read_float_array(&mut out.sheen_color_factor, 3)?;
            } else if self.matches("sheenColorTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.sheen_color_texture)?;
            } else if self.matches("sheenRoughnessFactor") {
                self.skip_key();
                out.sheen_roughness_factor = self.read_float();
            } else if self.matches("sheenRoughnessTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.sheen_roughness_texture)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses the iridescence block.
    fn parse_iridescence(&mut self, out: &mut Iridescence) -> Result<(), Error> {
        out.iridescence_ior = 1.3;
        out.iridescence_thickness_min = 100.0;
        out.iridescence_thickness_max = 400.0;
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("iridescenceFactor") {
                self.skip_key();
                out.iridescence_factor = self.read_float();
            } else if self.matches("iridescenceTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.iridescence_texture)?;
            } else if self.matches("iridescenceIor") {
                self.skip_key();
                out.iridescence_ior = self.read_float();
            } else if self.matches("iridescenceThicknessMinimum") {
                self.skip_key();
                out.iridescence_thickness_min = self.read_float();
            } else if self.matches("iridescenceThicknessMaximum") {
                self.skip_key();
                out.iridescence_thickness_max = self.read_float();
            } else if self.matches("iridescenceThicknessTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.iridescence_thickness_texture)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses the diffuse-transmission block.
    fn parse_diffuse_transmission(&mut self, out: &mut DiffuseTransmission) -> Result<(), Error> {
        out.diffuse_transmission_color_factor = [1.0, 1.0, 1.0];
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("diffuseTransmissionFactor") {
                self.skip_key();
                out.diffuse_transmission_factor = self.read_float();
            } else if self.matches("diffuseTransmissionTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.diffuse_transmission_texture)?;
            } else if self.matches("diffuseTransmissionColorFactor") {
                self.skip_key();
                self.read_float_array(&mut out.diffuse_transmission_color_factor, 3)?;
            } else if self.matches("diffuseTransmissionColorTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.diffuse_transmission_color_texture)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses the anisotropy block.
    fn parse_anisotropy(&mut self, out: &mut Anisotropy) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("anisotropyStrength") {
                self.skip_key();
                out.anisotropy_strength = self.read_float();
            } else if self.matches("anisotropyRotation") {
                self.skip_key();
                out.anisotropy_rotation = self.read_float();
            } else if self.matches("anisotropyTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.anisotropy_texture)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses an extension object holding a single float under `key`, returning
    /// `default` when the key is absent (used for `ior`, `emissiveStrength`, and
    /// `dispersion`).
    fn parse_single_float(&mut self, key: &str, default: f32) -> Result<f32, Error> {
        let mut value = default;
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches(key) {
                self.skip_key();
                value = self.read_float();
            } else {
                self.skip_entry()?;
            }
        }
        Ok(value)
    }

    /// Parses an image object.
    fn parse_image(&mut self, out: &mut Image) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("uri") {
                self.skip_key();
                out.uri = Some(self.read_string()?);
            } else if self.matches("bufferView") {
                self.skip_key();
                out.buffer_view = index_of(self.read_int());
            } else if self.matches("mimeType") {
                self.skip_key();
                out.mime_type = Some(self.read_string()?);
            } else if self.matches("name") {
                self.skip_key();
                out.name = Some(self.read_string()?);
            } else if self.matches("extras") {
                self.skip_key();
                self.read_extras(&mut out.extras)?;
            } else if self.matches("extensions") {
                self.read_unprocessed_extensions(&mut out.extensions)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses a sampler object.
    fn parse_sampler(&mut self, out: &mut Sampler) -> Result<(), Error> {
        out.wrap_s = WrapMode::Repeat as i32;
        out.wrap_t = WrapMode::Repeat as i32;
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("name") {
                self.skip_key();
                out.name = Some(self.read_string()?);
            } else if self.matches("magFilter") {
                self.skip_key();
                out.mag_filter = self.read_int();
            } else if self.matches("minFilter") {
                self.skip_key();
                out.min_filter = self.read_int();
            } else if self.matches("wrapS") {
                self.skip_key();
                out.wrap_s = self.read_int();
            } else if self.matches("wrapT") {
                self.skip_key();
                out.wrap_t = self.read_int();
            } else if self.matches("extras") {
                self.skip_key();
                self.read_extras(&mut out.extras)?;
            } else if self.matches("extensions") {
                self.read_unprocessed_extensions(&mut out.extensions)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses a texture object, including BasisU/WebP image alternates.
    fn parse_texture(&mut self, out: &mut Texture) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("name") {
                self.skip_key();
                out.name = Some(self.read_string()?);
            } else if self.matches("sampler") {
                self.skip_key();
                out.sampler = index_of(self.read_int());
            } else if self.matches("source") {
                self.skip_key();
                out.image = index_of(self.read_int());
            } else if self.matches("extras") {
                self.skip_key();
                self.read_extras(&mut out.extras)?;
            } else if self.matches("extensions") {
                self.skip_key();
                let ext_size = self.enter_object()?;
                for _ in 0..ext_size {
                    self.check_key()?;
                    if self.matches("KHR_texture_basisu") {
                        out.has_basisu = true;
                        self.skip_key();
                        out.basisu_image = self.parse_source_image()?;
                    } else if self.matches("EXT_texture_webp") {
                        out.has_webp = true;
                        self.skip_key();
                        out.webp_image = self.parse_source_image()?;
                    } else {
                        out.extensions.push(self.read_extension()?);
                    }
                }
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses a `{ source: imageIndex }` object used by texture extensions.
    fn parse_source_image(&mut self) -> Result<Option<usize>, Error> {
        let mut image = None;
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("source") {
                self.skip_key();
                image = index_of(self.read_int());
            } else {
                self.skip_entry()?;
            }
        }
        Ok(image)
    }

    /// Parses a material object with all its extension blocks.
    fn parse_material(&mut self, out: &mut Material) -> Result<(), Error> {
        out.pbr_metallic_roughness.base_color_factor = [1.0, 1.0, 1.0, 1.0];
        out.pbr_metallic_roughness.metallic_factor = 1.0;
        out.pbr_metallic_roughness.roughness_factor = 1.0;
        out.pbr_specular_glossiness.diffuse_factor = [1.0, 1.0, 1.0, 1.0];
        out.pbr_specular_glossiness.specular_factor = [1.0, 1.0, 1.0];
        out.pbr_specular_glossiness.glossiness_factor = 1.0;
        out.volume.attenuation_color = [1.0, 1.0, 1.0];
        out.volume.attenuation_distance = f32::MAX;
        out.alpha_cutoff = 0.5;

        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("name") {
                self.skip_key();
                out.name = Some(self.read_string()?);
            } else if self.matches("pbrMetallicRoughness") {
                out.has_pbr_metallic_roughness = true;
                self.skip_key();
                self.parse_pbr_metallic_roughness(&mut out.pbr_metallic_roughness)?;
            } else if self.matches("emissiveFactor") {
                self.skip_key();
                self.read_float_array(&mut out.emissive_factor, 3)?;
            } else if self.matches("normalTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.normal_texture)?;
            } else if self.matches("occlusionTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.occlusion_texture)?;
            } else if self.matches("emissiveTexture") {
                self.skip_key();
                self.parse_texture_view(&mut out.emissive_texture)?;
            } else if self.matches("alphaMode") {
                self.skip_key();
                out.alpha_mode = match () {
                    _ if self.matches("OPAQUE") => AlphaMode::Opaque,
                    _ if self.matches("MASK") => AlphaMode::Mask,
                    _ if self.matches("BLEND") => AlphaMode::Blend,
                    _ => out.alpha_mode,
                };
                self.pos += 1;
            } else if self.matches("alphaCutoff") {
                self.skip_key();
                out.alpha_cutoff = self.read_float();
            } else if self.matches("doubleSided") {
                self.skip_key();
                out.double_sided = self.read_bool();
            } else if self.matches("extras") {
                self.skip_key();
                self.read_extras(&mut out.extras)?;
            } else if self.matches("extensions") {
                self.skip_key();
                self.parse_material_extensions(out)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses a material's `extensions` object.
    fn parse_material_extensions(&mut self, out: &mut Material) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("KHR_materials_pbrSpecularGlossiness") {
                out.has_pbr_specular_glossiness = true;
                self.skip_key();
                self.parse_pbr_specular_glossiness(&mut out.pbr_specular_glossiness)?;
            } else if self.matches("KHR_materials_unlit") {
                out.unlit = true;
                self.skip_entry()?;
            } else if self.matches("KHR_materials_clearcoat") {
                out.has_clearcoat = true;
                self.skip_key();
                self.parse_clearcoat(&mut out.clearcoat)?;
            } else if self.matches("KHR_materials_ior") {
                out.has_ior = true;
                self.skip_key();
                out.ior.ior = self.parse_single_float("ior", 1.5)?;
            } else if self.matches("KHR_materials_specular") {
                out.has_specular = true;
                self.skip_key();
                self.parse_specular(&mut out.specular)?;
            } else if self.matches("KHR_materials_transmission") {
                out.has_transmission = true;
                self.skip_key();
                self.parse_transmission(&mut out.transmission)?;
            } else if self.matches("KHR_materials_volume") {
                out.has_volume = true;
                self.skip_key();
                self.parse_volume(&mut out.volume)?;
            } else if self.matches("KHR_materials_sheen") {
                out.has_sheen = true;
                self.skip_key();
                self.parse_sheen(&mut out.sheen)?;
            } else if self.matches("KHR_materials_emissive_strength") {
                out.has_emissive_strength = true;
                self.skip_key();
                out.emissive_strength.emissive_strength =
                    self.parse_single_float("emissiveStrength", 1.0)?;
            } else if self.matches("KHR_materials_iridescence") {
                out.has_iridescence = true;
                self.skip_key();
                self.parse_iridescence(&mut out.iridescence)?;
            } else if self.matches("KHR_materials_diffuse_transmission") {
                out.has_diffuse_transmission = true;
                self.skip_key();
                self.parse_diffuse_transmission(&mut out.diffuse_transmission)?;
            } else if self.matches("KHR_materials_anisotropy") {
                out.has_anisotropy = true;
                self.skip_key();
                self.parse_anisotropy(&mut out.anisotropy)?;
            } else if self.matches("KHR_materials_dispersion") {
                out.has_dispersion = true;
                self.skip_key();
                out.dispersion.dispersion = self.parse_single_float("dispersion", 0.0)?;
            } else {
                out.extensions.push(self.read_extension()?);
            }
        }
        Ok(())
    }

    /// Parses one skin object.
    fn parse_skin(&mut self, out: &mut Skin) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("name") {
                self.skip_key();
                out.name = Some(self.read_string()?);
            } else if self.matches("joints") {
                self.skip_key();
                self.read_index_array(&mut out.joints)?;
            } else if self.matches("skeleton") {
                self.skip_key();
                out.skeleton = index_of(self.read_int());
            } else if self.matches("inverseBindMatrices") {
                self.skip_key();
                out.inverse_bind_matrices = index_of(self.read_int());
            } else if self.matches("extras") {
                self.skip_key();
                self.read_extras(&mut out.extras)?;
            } else if self.matches("extensions") {
                self.read_unprocessed_extensions(&mut out.extensions)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses one camera object (perspective or orthographic).
    fn parse_camera(&mut self, out: &mut Camera) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("name") {
                self.skip_key();
                out.name = Some(self.read_string()?);
            } else if self.matches("perspective") {
                self.skip_key();
                if out.ty != CameraType::Invalid {
                    return Err(Error::InvalidGltf);
                }
                out.ty = CameraType::Perspective;
                let data_size = self.enter_object()?;
                for _ in 0..data_size {
                    self.check_key()?;
                    if self.matches("aspectRatio") {
                        self.skip_key();
                        out.perspective.has_aspect_ratio = true;
                        out.perspective.aspect_ratio = self.read_float();
                    } else if self.matches("yfov") {
                        self.skip_key();
                        out.perspective.yfov = self.read_float();
                    } else if self.matches("zfar") {
                        self.skip_key();
                        out.perspective.has_zfar = true;
                        out.perspective.zfar = self.read_float();
                    } else if self.matches("znear") {
                        self.skip_key();
                        out.perspective.znear = self.read_float();
                    } else if self.matches("extras") {
                        self.skip_key();
                        self.read_extras(&mut out.perspective.extras)?;
                    } else {
                        self.skip_entry()?;
                    }
                }
            } else if self.matches("orthographic") {
                self.skip_key();
                if out.ty != CameraType::Invalid {
                    return Err(Error::InvalidGltf);
                }
                out.ty = CameraType::Orthographic;
                let data_size = self.enter_object()?;
                for _ in 0..data_size {
                    self.check_key()?;
                    if self.matches("xmag") {
                        self.skip_key();
                        out.orthographic.xmag = self.read_float();
                    } else if self.matches("ymag") {
                        self.skip_key();
                        out.orthographic.ymag = self.read_float();
                    } else if self.matches("zfar") {
                        self.skip_key();
                        out.orthographic.zfar = self.read_float();
                    } else if self.matches("znear") {
                        self.skip_key();
                        out.orthographic.znear = self.read_float();
                    } else if self.matches("extras") {
                        self.skip_key();
                        self.read_extras(&mut out.orthographic.extras)?;
                    } else {
                        self.skip_entry()?;
                    }
                }
            } else if self.matches("extras") {
                self.skip_key();
                self.read_extras(&mut out.extras)?;
            } else if self.matches("extensions") {
                self.read_unprocessed_extensions(&mut out.extensions)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses one punctual light object.
    fn parse_light(&mut self, out: &mut Light) -> Result<(), Error> {
        out.color = [1.0, 1.0, 1.0];
        out.intensity = 1.0;
        out.spot_inner_cone_angle = 0.0;
        // the glTF default outer cone angle is PI/4; FRAC_PI_4 is the same f32 as 3.1415926535 / 4.0
        out.spot_outer_cone_angle = std::f32::consts::FRAC_PI_4;

        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("name") {
                self.skip_key();
                out.name = Some(self.read_string()?);
            } else if self.matches("color") {
                self.skip_key();
                self.read_float_array(&mut out.color, 3)?;
            } else if self.matches("intensity") {
                self.skip_key();
                out.intensity = self.read_float();
            } else if self.matches("type") {
                self.skip_key();
                out.ty = match () {
                    _ if self.matches("directional") => LightType::Directional,
                    _ if self.matches("point") => LightType::Point,
                    _ if self.matches("spot") => LightType::Spot,
                    _ => out.ty,
                };
                self.pos += 1;
            } else if self.matches("range") {
                self.skip_key();
                out.range = self.read_float();
            } else if self.matches("spot") {
                self.skip_key();
                let data_size = self.enter_object()?;
                for _ in 0..data_size {
                    self.check_key()?;
                    if self.matches("innerConeAngle") {
                        self.skip_key();
                        out.spot_inner_cone_angle = self.read_float();
                    } else if self.matches("outerConeAngle") {
                        self.skip_key();
                        out.spot_outer_cone_angle = self.read_float();
                    } else {
                        self.skip_entry()?;
                    }
                }
            } else if self.matches("extras") {
                self.skip_key();
                self.read_extras(&mut out.extras)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses one animation sampler.
    fn parse_animation_sampler(&mut self, out: &mut AnimationSampler) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("input") {
                self.skip_key();
                out.input = index_of(self.read_int());
            } else if self.matches("output") {
                self.skip_key();
                out.output = index_of(self.read_int());
            } else if self.matches("interpolation") {
                self.skip_key();
                out.interpolation = match () {
                    _ if self.matches("LINEAR") => InterpolationType::Linear,
                    _ if self.matches("STEP") => InterpolationType::Step,
                    _ if self.matches("CUBICSPLINE") => InterpolationType::CubicSpline,
                    _ => out.interpolation,
                };
                self.pos += 1;
            } else if self.matches("extras") {
                self.skip_key();
                self.read_extras(&mut out.extras)?;
            } else if self.matches("extensions") {
                self.read_unprocessed_extensions(&mut out.extensions)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses one animation channel.
    fn parse_animation_channel(&mut self, out: &mut AnimationChannel) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("sampler") {
                self.skip_key();
                out.sampler = index_of(self.read_int());
            } else if self.matches("target") {
                self.skip_key();
                let target_size = self.enter_object()?;
                for _ in 0..target_size {
                    self.check_key()?;
                    if self.matches("node") {
                        self.skip_key();
                        out.target_node = index_of(self.read_int());
                    } else if self.matches("path") {
                        self.skip_key();
                        out.target_path = match () {
                            _ if self.matches("translation") => AnimationPathType::Translation,
                            _ if self.matches("rotation") => AnimationPathType::Rotation,
                            _ if self.matches("scale") => AnimationPathType::Scale,
                            _ if self.matches("weights") => AnimationPathType::Weights,
                            _ => out.target_path,
                        };
                        self.pos += 1;
                    } else if self.matches("extras") {
                        self.skip_key();
                        self.read_extras(&mut out.extras)?;
                    } else if self.matches("extensions") {
                        self.read_unprocessed_extensions(&mut out.extensions)?;
                    } else {
                        self.skip_entry()?;
                    }
                }
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses one animation object.
    fn parse_animation(&mut self, out: &mut Animation) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("name") {
                self.skip_key();
                out.name = Some(self.read_string()?);
            } else if self.matches("samplers") {
                self.skip_key();
                let count = self.enter_array()?;
                for _ in 0..count {
                    let mut sampler = AnimationSampler::default();
                    self.parse_animation_sampler(&mut sampler)?;
                    out.samplers.push(sampler);
                }
            } else if self.matches("channels") {
                self.skip_key();
                let count = self.enter_array()?;
                for _ in 0..count {
                    let mut channel = AnimationChannel::default();
                    self.parse_animation_channel(&mut channel)?;
                    out.channels.push(channel);
                }
            } else if self.matches("extras") {
                self.skip_key();
                self.read_extras(&mut out.extras)?;
            } else if self.matches("extensions") {
                self.read_unprocessed_extensions(&mut out.extensions)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses an array of objects into `out` via `parse_one`.
    fn parse_object_array<T: Default>(
        &mut self,
        out: &mut Vec<T>,
        mut parse_one: impl FnMut(&mut Self, &mut T) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if !out.is_empty() {
            return Err(Error::InvalidGltf);
        }
        let count = self.enter_array()?;
        out.reserve(count as usize);
        for _ in 0..count {
            let mut item = T::default();
            parse_one(self, &mut item)?;
            out.push(item);
        }
        Ok(())
    }

    /// Parses the root glTF object into `doc`, dispatching each recognized
    /// top-level key (asset, meshes, nodes, accessors, buffer views, buffers,
    /// materials, textures, animations, and the rest) to its section parser and
    /// skipping unknown keys.
    fn parse_root(&mut self, doc: &mut Document) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("asset") {
                self.skip_key();
                self.parse_asset(&mut doc.asset)?;
            } else if self.matches("meshes") {
                self.skip_key();
                let mut meshes = std::mem::take(&mut doc.meshes);
                let r = self.parse_object_array(&mut meshes, Self::parse_mesh);
                doc.meshes = meshes;
                r?;
            } else if self.matches("nodes") {
                self.skip_key();
                let mut nodes = std::mem::take(&mut doc.nodes);
                let r = self.parse_object_array(&mut nodes, Self::parse_node);
                doc.nodes = nodes;
                r?;
            } else if self.matches("scenes") {
                self.skip_key();
                let mut scenes = std::mem::take(&mut doc.scenes);
                let r = self.parse_object_array(&mut scenes, Self::parse_scene);
                doc.scenes = scenes;
                r?;
            } else if self.matches("accessors") {
                self.skip_key();
                let mut accessors = std::mem::take(&mut doc.accessors);
                let r = self.parse_object_array(&mut accessors, Self::parse_accessor);
                doc.accessors = accessors;
                r?;
            } else if self.matches("bufferViews") {
                self.skip_key();
                let mut views = std::mem::take(&mut doc.buffer_views);
                let r = self.parse_object_array(&mut views, Self::parse_buffer_view);
                doc.buffer_views = views;
                r?;
            } else if self.matches("buffers") {
                self.skip_key();
                let mut buffers = std::mem::take(&mut doc.buffers);
                let r = self.parse_object_array(&mut buffers, Self::parse_buffer);
                doc.buffers = buffers;
                r?;
            } else if self.matches("materials") {
                self.skip_key();
                let mut materials = std::mem::take(&mut doc.materials);
                let r = self.parse_object_array(&mut materials, Self::parse_material);
                doc.materials = materials;
                r?;
            } else if self.matches("images") {
                self.skip_key();
                let mut images = std::mem::take(&mut doc.images);
                let r = self.parse_object_array(&mut images, Self::parse_image);
                doc.images = images;
                r?;
            } else if self.matches("textures") {
                self.skip_key();
                let mut textures = std::mem::take(&mut doc.textures);
                let r = self.parse_object_array(&mut textures, Self::parse_texture);
                doc.textures = textures;
                r?;
            } else if self.matches("samplers") {
                self.skip_key();
                let mut samplers = std::mem::take(&mut doc.samplers);
                let r = self.parse_object_array(&mut samplers, Self::parse_sampler);
                doc.samplers = samplers;
                r?;
            } else if self.matches("skins") {
                self.skip_key();
                let mut skins = std::mem::take(&mut doc.skins);
                let r = self.parse_object_array(&mut skins, Self::parse_skin);
                doc.skins = skins;
                r?;
            } else if self.matches("cameras") {
                self.skip_key();
                let mut cameras = std::mem::take(&mut doc.cameras);
                let r = self.parse_object_array(&mut cameras, Self::parse_camera);
                doc.cameras = cameras;
                r?;
            } else if self.matches("animations") {
                self.skip_key();
                let mut animations = std::mem::take(&mut doc.animations);
                let r = self.parse_object_array(&mut animations, Self::parse_animation);
                doc.animations = animations;
                r?;
            } else if self.matches("scene") {
                self.skip_key();
                doc.scene = index_of(self.read_int());
            } else if self.matches("extras") {
                self.skip_key();
                self.read_extras(&mut doc.extras)?;
            } else if self.matches("extensions") {
                self.skip_key();
                self.parse_root_extensions(doc)?;
            } else if self.matches("extensionsUsed") {
                self.skip_key();
                self.read_string_array(&mut doc.extensions_used)?;
            } else if self.matches("extensionsRequired") {
                self.skip_key();
                self.read_string_array(&mut doc.extensions_required)?;
            } else {
                self.skip_entry()?;
            }
        }
        Ok(())
    }

    /// Parses the document-level `extensions` object (lights, other extensions).
    fn parse_root_extensions(&mut self, doc: &mut Document) -> Result<(), Error> {
        let size = self.enter_object()?;
        for _ in 0..size {
            self.check_key()?;
            if self.matches("KHR_lights_punctual") {
                self.skip_key();
                let data_size = self.enter_object()?;
                for _ in 0..data_size {
                    self.check_key()?;
                    if self.matches("lights") {
                        self.skip_key();
                        let mut lights = std::mem::take(&mut doc.lights);
                        let r = self.parse_object_array(&mut lights, Self::parse_light);
                        doc.lights = lights;
                        r?;
                    } else {
                        self.skip_entry()?;
                    }
                }
            } else {
                doc.data_extensions.push(self.read_extension()?);
            }
        }
        Ok(())
    }
}

/// Validates index references and computes derived fields (accessor strides).
fn fixup(doc: &mut Document) -> Result<(), Error> {
    let in_range = |idx: Option<usize>, len: usize| idx.is_none_or(|i| i < len);

    for accessor in &doc.accessors {
        if !in_range(accessor.buffer_view, doc.buffer_views.len())
            || !in_range(accessor.sparse.indices_buffer_view, doc.buffer_views.len())
            || !in_range(accessor.sparse.values_buffer_view, doc.buffer_views.len())
        {
            return Err(Error::InvalidGltf);
        }
    }
    for view in &doc.buffer_views {
        if view.buffer >= doc.buffers.len() {
            return Err(Error::InvalidGltf);
        }
    }

    // derive each accessor's byte stride from its buffer view or element size
    for i in 0..doc.accessors.len() {
        if let Some(view) = doc.accessors[i].buffer_view {
            doc.accessors[i].stride = doc.buffer_views[view].stride;
        }
        if doc.accessors[i].stride == 0 {
            doc.accessors[i].stride =
                calc_size(doc.accessors[i].ty, doc.accessors[i].component_type);
        }
    }

    // validate cross-object references touched by the parsed sections
    let nodes = doc.nodes.len();
    for mesh in &doc.meshes {
        for prim in &mesh.primitives {
            if !in_range(prim.indices, doc.accessors.len())
                || !in_range(prim.material, doc.materials.len())
            {
                return Err(Error::InvalidGltf);
            }
            for attr in &prim.attributes {
                if attr.data >= doc.accessors.len() {
                    return Err(Error::InvalidGltf);
                }
            }
        }
    }
    for node in &doc.nodes {
        if !in_range(node.mesh, doc.meshes.len()) || node.children.iter().any(|&c| c >= nodes) {
            return Err(Error::InvalidGltf);
        }
    }
    for scene in &doc.scenes {
        if scene.nodes.iter().any(|&n| n >= nodes) {
            return Err(Error::InvalidGltf);
        }
    }
    if !in_range(doc.scene, doc.scenes.len()) {
        return Err(Error::InvalidGltf);
    }

    // set each node's parent from its children list
    let mut parents = vec![None; nodes];
    for n in 0..nodes {
        for &child in &doc.nodes[n].children {
            parents[child] = Some(n);
        }
    }
    for (n, parent) in parents.into_iter().enumerate() {
        doc.nodes[n].parent = parent;
    }

    Ok(())
}

/// Tokenizes and parses a JSON chunk into `doc`.
fn parse_json(json: &[u8], doc: &mut Document) -> Result<(), Error> {
    let tokens = jsmn_tokenize(json).map_err(|_| Error::InvalidJson)?;
    if tokens.is_empty() {
        return Err(Error::InvalidJson);
    }
    let mut reader = Reader {
        tokens: &tokens,
        json,
        pos: 0,
    };
    reader.parse_root(doc)?;
    fixup(doc)?;
    Ok(())
}

/// Reads a little-endian `u32` at `offset`.
fn read_u32(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ])
}

/// Parses a glTF document from raw bytes, auto-detecting text glTF vs binary GLB.
pub fn parse(data: &[u8]) -> Result<Document, Error> {
    if data.len() < GLB_HEADER_SIZE {
        return Err(Error::DataTooShort);
    }

    let mut doc = Document::default();

    if read_u32(data, 0) != GLB_MAGIC {
        parse_json(data, &mut doc)?;
        doc.file_type = FileType::Gltf;
        return Ok(doc);
    }

    let version = read_u32(data, 4);
    if version != GLB_VERSION {
        return Err(if version < GLB_VERSION {
            Error::Legacy
        } else {
            Error::UnknownFormat
        });
    }
    if read_u32(data, 8) as usize > data.len() {
        return Err(Error::DataTooShort);
    }
    if GLB_HEADER_SIZE + GLB_CHUNK_HEADER_SIZE > data.len() {
        return Err(Error::DataTooShort);
    }

    let json_length = read_u32(data, GLB_HEADER_SIZE) as usize;
    if json_length > data.len() - GLB_HEADER_SIZE - GLB_CHUNK_HEADER_SIZE {
        return Err(Error::DataTooShort);
    }
    if read_u32(data, GLB_HEADER_SIZE + 4) != GLB_JSON_MAGIC {
        return Err(Error::UnknownFormat);
    }

    let json_start = GLB_HEADER_SIZE + GLB_CHUNK_HEADER_SIZE;
    let json = &data[json_start..json_start + json_length];

    let mut bin = Vec::new();
    let remaining = data.len() - GLB_HEADER_SIZE - GLB_CHUNK_HEADER_SIZE - json_length;
    if GLB_CHUNK_HEADER_SIZE <= remaining {
        let bin_chunk = json_start + json_length;
        let bin_length = read_u32(data, bin_chunk) as usize;
        if bin_length > remaining - GLB_CHUNK_HEADER_SIZE {
            return Err(Error::DataTooShort);
        }
        if read_u32(data, bin_chunk + 4) != GLB_BIN_MAGIC {
            return Err(Error::UnknownFormat);
        }
        let bin_start = bin_chunk + GLB_CHUNK_HEADER_SIZE;
        bin = data[bin_start..bin_start + bin_length].to_vec();
    }

    parse_json(json, &mut doc)?;
    doc.file_type = FileType::Glb;
    doc.bin = bin;
    Ok(doc)
}

/// Loads each buffer's bytes into [`Buffer::data`]: the GLB binary chunk for the
/// first buffer, base64 data URIs, and external files relative to `gltf_path`.
pub fn load_buffers(doc: &mut Document, gltf_path: Option<&str>) -> Result<(), Error> {
    // the GLB binary chunk supplies the first buffer when it has no URI
    if let Some(first) = doc.buffers.first() {
        if first.data.is_empty() && first.uri.is_none() && !doc.bin.is_empty() {
            if doc.bin.len() < first.size {
                return Err(Error::DataTooShort);
            }
            let bin = std::mem::take(&mut doc.bin);
            doc.buffers[0].data = bin.clone();
            doc.bin = bin;
        }
    }

    for buffer in &mut doc.buffers {
        if !buffer.data.is_empty() {
            continue;
        }
        let Some(uri) = buffer.uri.clone() else {
            continue;
        };

        if uri.starts_with("data:") {
            let comma = uri.find(',').ok_or(Error::UnknownFormat)?;
            if comma >= 7 && &uri[comma - 7..comma] == ";base64" {
                buffer.data = load_buffer_base64(buffer.size, &uri.as_bytes()[comma + 1..])
                    .ok_or(Error::Io)?;
            } else {
                return Err(Error::UnknownFormat);
            }
        } else if !uri.contains("://") {
            let Some(base) = gltf_path else {
                return Err(Error::UnknownFormat);
            };
            // decode the URI, then resolve it against the document's directory
            let mut decoded = uri.into_bytes();
            decode_uri(&mut decoded);
            let relative = String::from_utf8(decoded).map_err(|_| Error::Io)?;
            let path = crate::fileio::full_path(&relative, base);
            buffer.data = crate::fileio::read_file(&path).ok_or(Error::Io)?;
        } else {
            return Err(Error::UnknownFormat);
        }
    }

    Ok(())
}

#[cfg(all(test, feature = "oracle"))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        fn gp_cgltf_num_components(ty: i32) -> usize;
        fn gp_cgltf_component_size(ct: i32) -> usize;
        fn gp_cgltf_calc_size(ty: i32, ct: i32) -> usize;
        fn gp_cgltf_element_read_float(
            element: *const u8,
            ty: i32,
            ct: i32,
            normalized: i32,
            out: *mut f32,
            out_count: usize,
        ) -> i32;
        fn gp_cgltf_decode_uri(uri: *mut u8) -> usize;
        fn gp_cgltf_load_buffer_base64(size: usize, base64: *const u8, out: *mut u8) -> i32;
        fn gp_jsmn_tokenize(
            js: *const u8,
            len: usize,
            types: *mut i32,
            starts: *mut isize,
            ends: *mut isize,
            sizes: *mut i32,
            parents: *mut isize,
            cap: usize,
        ) -> i32;
        fn gp_json_to_int(s: *const u8, len: usize) -> i32;
        fn gp_json_to_size(s: *const u8, len: usize) -> usize;
        fn gp_json_to_float(s: *const u8, len: usize) -> f32;
        fn gp_json_to_bool(s: *const u8, len: usize) -> i32;
        fn gp_json_strcmp(json: *const u8, len: usize, s: *const u8) -> i32;
        fn gp_skip_json(js: *const u8, len: usize, start: i32) -> i32;
        fn gp_parse_json_float_array(js: *const u8, len: usize, size: i32, out: *mut f32) -> i32;
        fn gp_accessor_read_float(
            ct: i32,
            ty: i32,
            norm: i32,
            offset: usize,
            count: usize,
            stride: usize,
            buf: *const u8,
            buf_size: usize,
            index: usize,
            out: *mut f32,
            out_count: usize,
        ) -> i32;
        fn gp_accessor_read_index(
            ct: i32,
            ty: i32,
            offset: usize,
            count: usize,
            stride: usize,
            buf: *const u8,
            buf_size: usize,
            index: usize,
        ) -> usize;
        fn gp_accessor_unpack_floats(
            ct: i32,
            ty: i32,
            norm: i32,
            offset: usize,
            count: usize,
            stride: usize,
            buf: *const u8,
            buf_size: usize,
            out: *mut f32,
            float_count: usize,
        ) -> usize;
        fn gp_accessor_unpack_indices(
            ct: i32,
            ty: i32,
            offset: usize,
            count: usize,
            stride: usize,
            buf: *const u8,
            buf_size: usize,
            out: *mut u8,
            ocs: usize,
            index_count: usize,
        ) -> usize;
        fn gp_node_transform_world(
            n: i32,
            has_matrix: *const i32,
            matrices: *const f32,
            translations: *const f32,
            rotations: *const f32,
            scales: *const f32,
            parents: *const i32,
            index: i32,
            out: *mut f32,
        );
        fn gp_decode_string(s: *mut u8) -> usize;
        #[allow(clippy::too_many_arguments)]
        fn gp_cgltf_parse_summary(
            data: *const u8,
            size: usize,
            file_type: *mut i32,
            counts: *mut usize,
            acc_ct: *mut i32,
            acc_type: *mut i32,
            acc_norm: *mut i32,
            acc_offset: *mut usize,
            acc_count: *mut usize,
            acc_stride: *mut usize,
            acc_bv: *mut i32,
            acc_sparse: *mut i32,
            acc_minmax: *mut i32,
            bv_buffer: *mut usize,
            bv_offset: *mut usize,
            bv_size: *mut usize,
            bv_stride: *mut usize,
            bv_target: *mut i32,
            buf_size: *mut usize,
            buf_uri: *mut i32,
            version: *mut u8,
            version_cap: usize,
        ) -> i32;
        fn gp_cgltf_parse_nodes(
            data: *const u8,
            size: usize,
            counts: *mut usize,
            node_mesh: *mut i32,
            node_children: *mut usize,
            node_parent: *mut i32,
            node_flags: *mut i32,
            node_trs: *mut f32,
            mesh_prims: *mut usize,
            mesh_p0_type: *mut i32,
            mesh_p0_attrs: *mut usize,
            mesh_p0_indices: *mut i32,
            mesh_p0_material: *mut i32,
            scene_nodes: *mut usize,
        ) -> i32;
        fn gp_cgltf_parse_materials(
            data: *const u8,
            size: usize,
            counts: *mut usize,
            mat_flags: *mut i32,
            mat_pbr: *mut f32,
            mat_alpha: *mut i32,
            mat_cutoff: *mut f32,
            mat_tex: *mut i32,
            tex_image: *mut i32,
            tex_sampler: *mut i32,
            tex_basisu: *mut i32,
            smp_filters: *mut i32,
        ) -> i32;
        fn gp_cgltf_parse_anim(
            data: *const u8,
            size: usize,
            counts: *mut usize,
            anim_samplers: *mut usize,
            anim_channels: *mut usize,
            anim_c0: *mut i32,
            anim_s0: *mut i32,
            skin_joints: *mut usize,
            skin_refs: *mut i32,
            cam_type: *mut i32,
            cam_data: *mut f32,
            light_type: *mut i32,
            light_data: *mut f32,
        ) -> i32;
        fn gp_cgltf_load_buffer0(data: *const u8, size: usize, out: *mut u8, cap: usize) -> i32;
        fn gp_cgltf_meshopt(
            data: *const u8,
            size: usize,
            fields: *mut i32,
            sizes: *mut usize,
        ) -> i32;
    }

    /// Parses `gltf` through the oracle and returns buffer 0's loaded bytes.
    fn oracle_load_buffer0(gltf: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; 4096];
        let n = unsafe {
            gp_cgltf_load_buffer0(gltf.as_ptr(), gltf.len(), out.as_mut_ptr(), out.len())
        };
        assert!(n >= 0, "oracle load_buffers failed: {n}");
        out.truncate(n as usize);
        out
    }

    /// Checks buffer loading for both a base64 data URI and a GLB binary chunk.
    #[test]
    fn load_buffers_matches_oracle() {
        // base64 data URI buffer
        let gltf = br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":12,"uri":"data:application/octet-stream;base64,AAECAwQFBgcICQoL"}]}"#;
        let mut doc = parse(gltf).unwrap();
        load_buffers(&mut doc, None).unwrap();
        assert_eq!(doc.buffers[0].data, oracle_load_buffer0(gltf));
        assert_eq!(doc.buffers[0].data, (0u8..12).collect::<Vec<_>>());

        // GLB with a BIN chunk feeding buffer 0
        let json = br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":8}]}"#;
        let mut json_padded = json.to_vec();
        while !json_padded.len().is_multiple_of(4) {
            json_padded.push(b' ');
        }
        let bin = [10u8, 20, 30, 40, 50, 60, 70, 80];
        let mut glb = Vec::new();
        glb.extend_from_slice(&0x4654_6c67u32.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        let total = 12 + 8 + json_padded.len() + 8 + bin.len();
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(json_padded.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4e4f_534au32.to_le_bytes());
        glb.extend_from_slice(&json_padded);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004e_4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);

        let mut doc = parse(&glb).unwrap();
        load_buffers(&mut doc, None).unwrap();
        assert_eq!(doc.buffers[0].data, bin.to_vec());
        assert_eq!(doc.buffers[0].data, oracle_load_buffer0(&glb));
    }

    /// Checks the `EXT_meshopt_compression` buffer-view fields against the oracle.
    #[test]
    fn meshopt_compression_matches_oracle() {
        let gltf = br#"{
            "asset": { "version": "2.0" },
            "buffers": [ { "byteLength": 100 } ],
            "bufferViews": [ {
                "buffer": 0, "byteLength": 48,
                "extensions": { "EXT_meshopt_compression": {
                    "buffer": 0, "byteOffset": 4, "byteLength": 40, "byteStride": 12, "count": 24,
                    "mode": "ATTRIBUTES", "filter": "OCTAHEDRAL"
                } }
            } ]
        }"#;
        let doc = parse(gltf).unwrap();
        let v = &doc.buffer_views[0];

        let mut fields = [0i32; 5];
        let mut sizes = [0usize; 4];
        let rc = unsafe {
            gp_cgltf_meshopt(
                gltf.as_ptr(),
                gltf.len(),
                fields.as_mut_ptr(),
                sizes.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(v.has_meshopt_compression as i32, fields[0], "has");
        assert_eq!(v.meshopt_compression.mode as i32, fields[1], "mode");
        assert_eq!(v.meshopt_compression.filter as i32, fields[2], "filter");
        assert_eq!(v.meshopt_compression.is_khr as i32, fields[3], "khr");
        assert_eq!(v.meshopt_compression.buffer as i32, fields[4], "buffer");
        assert_eq!(v.meshopt_compression.offset, sizes[0], "offset");
        assert_eq!(v.meshopt_compression.size, sizes[1], "size");
        assert_eq!(v.meshopt_compression.stride, sizes[2], "stride");
        assert_eq!(v.meshopt_compression.count, sizes[3], "count");
    }

    /// Asserts animation, skin, camera, and light parsing matches the oracle for `gltf`.
    fn check_parse_anim(gltf: &[u8]) {
        let doc = parse(gltf).expect("rust parse");
        const CAP: usize = 64;
        let mut counts = [0usize; 4];
        let mut anim_samplers = [0usize; CAP];
        let mut anim_channels = [0usize; CAP];
        let mut anim_c0 = [0i32; CAP * 3];
        let mut anim_s0 = [0i32; CAP * 3];
        let mut skin_joints = [0usize; CAP];
        let mut skin_refs = [0i32; CAP * 2];
        let mut cam_type = [0i32; CAP];
        let mut cam_data = [0f32; CAP * 2];
        let mut light_type = [0i32; CAP];
        let mut light_data = [0f32; CAP * 4];

        let rc = unsafe {
            gp_cgltf_parse_anim(
                gltf.as_ptr(),
                gltf.len(),
                counts.as_mut_ptr(),
                anim_samplers.as_mut_ptr(),
                anim_channels.as_mut_ptr(),
                anim_c0.as_mut_ptr(),
                anim_s0.as_mut_ptr(),
                skin_joints.as_mut_ptr(),
                skin_refs.as_mut_ptr(),
                cam_type.as_mut_ptr(),
                cam_data.as_mut_ptr(),
                light_type.as_mut_ptr(),
                light_data.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "oracle parse failed");
        assert_eq!(doc.animations.len(), counts[0], "animations");
        assert_eq!(doc.skins.len(), counts[1], "skins");
        assert_eq!(doc.cameras.len(), counts[2], "cameras");
        assert_eq!(doc.lights.len(), counts[3], "lights");

        for (i, a) in doc.animations.iter().enumerate() {
            assert_eq!(a.samplers.len(), anim_samplers[i], "anim {i} samplers");
            assert_eq!(a.channels.len(), anim_channels[i], "anim {i} channels");
            if let Some(c) = a.channels.first() {
                assert_eq!(
                    c.sampler.map_or(-1, |s| s as i32),
                    anim_c0[i * 3],
                    "anim {i} c0 sampler"
                );
                assert_eq!(
                    c.target_node.map_or(-1, |n| n as i32),
                    anim_c0[i * 3 + 1],
                    "anim {i} c0 node"
                );
                assert_eq!(c.target_path as i32, anim_c0[i * 3 + 2], "anim {i} c0 path");
            }
            if let Some(s) = a.samplers.first() {
                assert_eq!(
                    s.input.map_or(-1, |x| x as i32),
                    anim_s0[i * 3],
                    "anim {i} s0 input"
                );
                assert_eq!(
                    s.output.map_or(-1, |x| x as i32),
                    anim_s0[i * 3 + 1],
                    "anim {i} s0 output"
                );
                assert_eq!(
                    s.interpolation as i32,
                    anim_s0[i * 3 + 2],
                    "anim {i} s0 interp"
                );
            }
        }
        for (i, s) in doc.skins.iter().enumerate() {
            assert_eq!(s.joints.len(), skin_joints[i], "skin {i} joints");
            assert_eq!(
                s.skeleton.map_or(-1, |n| n as i32),
                skin_refs[i * 2],
                "skin {i} skeleton"
            );
            assert_eq!(
                s.inverse_bind_matrices.map_or(-1, |a| a as i32),
                skin_refs[i * 2 + 1],
                "skin {i} ibm"
            );
        }
        for (i, c) in doc.cameras.iter().enumerate() {
            assert_eq!(c.ty as i32, cam_type[i], "cam {i} type");
            let (d0, d1) = match c.ty {
                CameraType::Perspective => (c.perspective.yfov, c.perspective.znear),
                CameraType::Orthographic => (c.orthographic.xmag, c.orthographic.znear),
                CameraType::Invalid => (0.0, 0.0),
            };
            assert_eq!(d0.to_bits(), cam_data[i * 2].to_bits(), "cam {i} d0");
            assert_eq!(d1.to_bits(), cam_data[i * 2 + 1].to_bits(), "cam {i} d1");
        }
        for (i, l) in doc.lights.iter().enumerate() {
            assert_eq!(l.ty as i32, light_type[i], "light {i} type");
            assert_eq!(
                l.color[0].to_bits(),
                light_data[i * 4].to_bits(),
                "light {i} color"
            );
            assert_eq!(
                l.intensity.to_bits(),
                light_data[i * 4 + 1].to_bits(),
                "light {i} intensity"
            );
            assert_eq!(
                l.spot_inner_cone_angle.to_bits(),
                light_data[i * 4 + 2].to_bits(),
                "light {i} inner"
            );
            assert_eq!(
                l.spot_outer_cone_angle.to_bits(),
                light_data[i * 4 + 3].to_bits(),
                "light {i} outer"
            );
        }
    }

    /// Exercises animations, skins, cameras, and punctual lights through `check_parse_anim`.
    #[test]
    fn parse_stage4_matches_oracle() {
        let gltf = br#"{
            "asset": { "version": "2.0" },
            "buffers": [ { "byteLength": 64 } ],
            "bufferViews": [ { "buffer": 0, "byteLength": 64 } ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR" },
                { "bufferView": 0, "componentType": 5126, "count": 2, "type": "VEC3" },
                { "bufferView": 0, "componentType": 5126, "count": 1, "type": "MAT4" }
            ],
            "nodes": [ {}, {} ],
            "skins": [ { "joints": [0, 1], "skeleton": 0, "inverseBindMatrices": 2 } ],
            "cameras": [
                { "type": "perspective", "perspective": { "yfov": 0.8, "znear": 0.1, "zfar": 100 } },
                { "type": "orthographic", "orthographic": { "xmag": 2.0, "ymag": 2.0, "znear": 0.1, "zfar": 10 } }
            ],
            "animations": [
                {
                    "samplers": [ { "input": 0, "output": 1, "interpolation": "STEP" } ],
                    "channels": [ { "sampler": 0, "target": { "node": 1, "path": "translation" } } ]
                }
            ],
            "extensions": {
                "KHR_lights_punctual": {
                    "lights": [
                        { "type": "directional", "color": [1, 0.5, 0.2], "intensity": 3.0 },
                        { "type": "spot", "spot": { "innerConeAngle": 0.1, "outerConeAngle": 0.5 } }
                    ]
                }
            },
            "extensionsUsed": [ "KHR_lights_punctual" ]
        }"#;
        check_parse_anim(gltf);
    }

    /// Asserts material, texture, sampler, and image parsing matches the oracle for `gltf`.
    fn check_parse_materials(gltf: &[u8]) {
        let doc = parse(gltf).expect("rust parse");
        const CAP: usize = 64;
        let mut counts = [0usize; 4];
        let mut mat_flags = [0i32; CAP];
        let mut mat_pbr = [0f32; CAP * 6];
        let mut mat_alpha = [0i32; CAP];
        let mut mat_cutoff = [0f32; CAP];
        let mut mat_tex = [0i32; CAP * 4];
        let mut tex_image = [0i32; CAP];
        let mut tex_sampler = [0i32; CAP];
        let mut tex_basisu = [0i32; CAP];
        let mut smp_filters = [0i32; CAP * 4];

        let rc = unsafe {
            gp_cgltf_parse_materials(
                gltf.as_ptr(),
                gltf.len(),
                counts.as_mut_ptr(),
                mat_flags.as_mut_ptr(),
                mat_pbr.as_mut_ptr(),
                mat_alpha.as_mut_ptr(),
                mat_cutoff.as_mut_ptr(),
                mat_tex.as_mut_ptr(),
                tex_image.as_mut_ptr(),
                tex_sampler.as_mut_ptr(),
                tex_basisu.as_mut_ptr(),
                smp_filters.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "oracle parse failed");
        assert_eq!(doc.materials.len(), counts[0], "materials");
        assert_eq!(doc.textures.len(), counts[1], "textures");
        assert_eq!(doc.samplers.len(), counts[2], "samplers");
        assert_eq!(doc.images.len(), counts[3], "images");

        for (i, m) in doc.materials.iter().enumerate() {
            let flags = (m.has_pbr_metallic_roughness as i32)
                | ((m.has_pbr_specular_glossiness as i32) << 1)
                | ((m.has_clearcoat as i32) << 2)
                | ((m.has_transmission as i32) << 3)
                | ((m.has_volume as i32) << 4)
                | ((m.has_ior as i32) << 5)
                | ((m.has_specular as i32) << 6)
                | ((m.has_sheen as i32) << 7)
                | ((m.has_emissive_strength as i32) << 8)
                | ((m.unlit as i32) << 9)
                | ((m.double_sided as i32) << 10);
            assert_eq!(flags, mat_flags[i], "mat {i} flags");
            let pbr = &m.pbr_metallic_roughness;
            for k in 0..4 {
                assert_eq!(
                    pbr.base_color_factor[k].to_bits(),
                    mat_pbr[i * 6 + k].to_bits(),
                    "mat {i} bcf{k}"
                );
            }
            assert_eq!(
                pbr.metallic_factor.to_bits(),
                mat_pbr[i * 6 + 4].to_bits(),
                "mat {i} metallic"
            );
            assert_eq!(
                pbr.roughness_factor.to_bits(),
                mat_pbr[i * 6 + 5].to_bits(),
                "mat {i} rough"
            );
            assert_eq!(m.alpha_mode as i32, mat_alpha[i], "mat {i} alpha");
            assert_eq!(
                m.alpha_cutoff.to_bits(),
                mat_cutoff[i].to_bits(),
                "mat {i} cutoff"
            );
            assert_eq!(
                pbr.base_color_texture.texture.map_or(-1, |t| t as i32),
                mat_tex[i * 4],
                "mat {i} bct"
            );
            assert_eq!(
                m.normal_texture.texture.map_or(-1, |t| t as i32),
                mat_tex[i * 4 + 1],
                "mat {i} nt"
            );
            assert_eq!(
                m.occlusion_texture.texture.map_or(-1, |t| t as i32),
                mat_tex[i * 4 + 2],
                "mat {i} ot"
            );
            assert_eq!(
                m.emissive_texture.texture.map_or(-1, |t| t as i32),
                mat_tex[i * 4 + 3],
                "mat {i} et"
            );
        }
        for (i, t) in doc.textures.iter().enumerate() {
            assert_eq!(
                t.image.map_or(-1, |x| x as i32),
                tex_image[i],
                "tex {i} image"
            );
            assert_eq!(
                t.sampler.map_or(-1, |x| x as i32),
                tex_sampler[i],
                "tex {i} sampler"
            );
            assert_eq!(t.has_basisu as i32, tex_basisu[i], "tex {i} basisu");
        }
        for (i, s) in doc.samplers.iter().enumerate() {
            assert_eq!(s.mag_filter, smp_filters[i * 4], "smp {i} mag");
            assert_eq!(s.min_filter, smp_filters[i * 4 + 1], "smp {i} min");
            assert_eq!(s.wrap_s, smp_filters[i * 4 + 2], "smp {i} wrapS");
            assert_eq!(s.wrap_t, smp_filters[i * 4 + 3], "smp {i} wrapT");
        }
    }

    /// Exercises materials, their extension blocks, textures, and samplers through
    /// `check_parse_materials`.
    #[test]
    fn parse_stage3_matches_oracle() {
        let gltf = br#"{
            "asset": { "version": "2.0" },
            "images": [ { "uri": "tex.png" }, { "mimeType": "image/png", "bufferView": 0 } ],
            "samplers": [ { "magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 10497 }, {} ],
            "textures": [
                { "source": 0, "sampler": 0 },
                { "source": 1, "extensions": { "KHR_texture_basisu": { "source": 0 } } }
            ],
            "buffers": [ { "byteLength": 4 } ],
            "bufferViews": [ { "buffer": 0, "byteLength": 4 } ],
            "materials": [
                {
                    "name": "m0",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [0.5, 0.6, 0.7, 1.0],
                        "metallicFactor": 0.2, "roughnessFactor": 0.8,
                        "baseColorTexture": { "index": 0 }
                    },
                    "normalTexture": { "index": 1, "scale": 0.9 },
                    "emissiveFactor": [1, 0, 0],
                    "alphaMode": "MASK", "alphaCutoff": 0.3, "doubleSided": true
                },
                {
                    "extensions": {
                        "KHR_materials_clearcoat": { "clearcoatFactor": 0.5 },
                        "KHR_materials_ior": { "ior": 1.7 },
                        "KHR_materials_emissive_strength": { "emissiveStrength": 3.0 },
                        "KHR_materials_unlit": {}
                    }
                },
                {}
            ]
        }"#;
        check_parse_materials(gltf);
    }

    /// Asserts mesh, node, and scene parsing matches the oracle for `gltf`.
    fn check_parse_nodes(gltf: &[u8]) {
        let doc = parse(gltf).expect("rust parse");
        const CAP: usize = 64;
        let mut counts = [0usize; 3];
        let mut node_mesh = [0i32; CAP];
        let mut node_children = [0usize; CAP];
        let mut node_parent = [0i32; CAP];
        let mut node_flags = [0i32; CAP];
        let mut node_trs = [0f32; CAP * 3];
        let mut mesh_prims = [0usize; CAP];
        let mut mesh_p0_type = [0i32; CAP];
        let mut mesh_p0_attrs = [0usize; CAP];
        let mut mesh_p0_indices = [0i32; CAP];
        let mut mesh_p0_material = [0i32; CAP];
        let mut scene_nodes = [0usize; CAP];

        let rc = unsafe {
            gp_cgltf_parse_nodes(
                gltf.as_ptr(),
                gltf.len(),
                counts.as_mut_ptr(),
                node_mesh.as_mut_ptr(),
                node_children.as_mut_ptr(),
                node_parent.as_mut_ptr(),
                node_flags.as_mut_ptr(),
                node_trs.as_mut_ptr(),
                mesh_prims.as_mut_ptr(),
                mesh_p0_type.as_mut_ptr(),
                mesh_p0_attrs.as_mut_ptr(),
                mesh_p0_indices.as_mut_ptr(),
                mesh_p0_material.as_mut_ptr(),
                scene_nodes.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "oracle parse failed");
        assert_eq!(doc.meshes.len(), counts[0], "meshes");
        assert_eq!(doc.nodes.len(), counts[1], "nodes");
        assert_eq!(doc.scenes.len(), counts[2], "scenes");

        for (i, n) in doc.nodes.iter().enumerate() {
            assert_eq!(
                n.mesh.map_or(-1, |m| m as i32),
                node_mesh[i],
                "node {i} mesh"
            );
            assert_eq!(n.children.len(), node_children[i], "node {i} children");
            assert_eq!(
                n.parent.map_or(-1, |p| p as i32),
                node_parent[i],
                "node {i} parent"
            );
            let flags = (n.has_translation as i32)
                | ((n.has_rotation as i32) << 1)
                | ((n.has_scale as i32) << 2)
                | ((n.has_matrix as i32) << 3);
            assert_eq!(flags, node_flags[i], "node {i} flags");
            assert_eq!(
                n.translation[0].to_bits(),
                node_trs[i * 3].to_bits(),
                "node {i} tx"
            );
            assert_eq!(
                n.rotation[3].to_bits(),
                node_trs[i * 3 + 1].to_bits(),
                "node {i} qw"
            );
            assert_eq!(
                n.scale[0].to_bits(),
                node_trs[i * 3 + 2].to_bits(),
                "node {i} sx"
            );
        }
        for (i, m) in doc.meshes.iter().enumerate() {
            assert_eq!(m.primitives.len(), mesh_prims[i], "mesh {i} prims");
            if let Some(p) = m.primitives.first() {
                assert_eq!(p.ty as i32, mesh_p0_type[i], "mesh {i} p0 type");
                assert_eq!(p.attributes.len(), mesh_p0_attrs[i], "mesh {i} p0 attrs");
                assert_eq!(
                    p.indices.map_or(-1, |a| a as i32),
                    mesh_p0_indices[i],
                    "mesh {i} p0 indices"
                );
                assert_eq!(
                    p.material.map_or(-1, |a| a as i32),
                    mesh_p0_material[i],
                    "mesh {i} p0 material"
                );
            }
        }
        for (i, s) in doc.scenes.iter().enumerate() {
            assert_eq!(s.nodes.len(), scene_nodes[i], "scene {i} nodes");
        }
    }

    /// Exercises meshes, node transforms (TRS and matrix), and scenes through
    /// `check_parse_nodes`.
    #[test]
    fn parse_stage2_matches_oracle() {
        let gltf = br#"{
            "asset": { "version": "2.0" },
            "buffers": [ { "byteLength": 36 } ],
            "bufferViews": [ { "buffer": 0, "byteLength": 36 } ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 0, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ],
            "meshes": [
                { "name": "tri", "primitives": [ { "attributes": { "POSITION": 0 }, "indices": 1, "mode": 4 } ] },
                { "primitives": [ { "attributes": { "POSITION": 0, "NORMAL": 0 } } ] }
            ],
            "nodes": [
                { "name": "root", "children": [1, 2], "translation": [1, 2, 3] },
                { "mesh": 0, "rotation": [0, 0, 0, 1] },
                { "mesh": 1, "scale": [2, 2, 2], "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1] }
            ],
            "scenes": [ { "nodes": [0] } ],
            "scene": 0
        }"#;
        check_parse_nodes(gltf);
    }

    /// Asserts accessor, buffer-view, and buffer parsing (and the version string)
    /// matches the oracle for `gltf`.
    fn check_parse(gltf: &[u8]) {
        let doc = parse(gltf).expect("rust parse");

        const CAP: usize = 64;
        let mut file_type = 0i32;
        let mut counts = [0usize; 4];
        let mut acc_ct = [0i32; CAP];
        let mut acc_type = [0i32; CAP];
        let mut acc_norm = [0i32; CAP];
        let mut acc_offset = [0usize; CAP];
        let mut acc_count = [0usize; CAP];
        let mut acc_stride = [0usize; CAP];
        let mut acc_bv = [0i32; CAP];
        let mut acc_sparse = [0i32; CAP];
        let mut acc_minmax = [0i32; CAP];
        let mut bv_buffer = [0usize; CAP];
        let mut bv_offset = [0usize; CAP];
        let mut bv_size = [0usize; CAP];
        let mut bv_stride = [0usize; CAP];
        let mut bv_target = [0i32; CAP];
        let mut buf_size = [0usize; CAP];
        let mut buf_uri = [0i32; CAP];
        let mut version = [0u8; 32];

        let rc = unsafe {
            gp_cgltf_parse_summary(
                gltf.as_ptr(),
                gltf.len(),
                &mut file_type,
                counts.as_mut_ptr(),
                acc_ct.as_mut_ptr(),
                acc_type.as_mut_ptr(),
                acc_norm.as_mut_ptr(),
                acc_offset.as_mut_ptr(),
                acc_count.as_mut_ptr(),
                acc_stride.as_mut_ptr(),
                acc_bv.as_mut_ptr(),
                acc_sparse.as_mut_ptr(),
                acc_minmax.as_mut_ptr(),
                bv_buffer.as_mut_ptr(),
                bv_offset.as_mut_ptr(),
                bv_size.as_mut_ptr(),
                bv_stride.as_mut_ptr(),
                bv_target.as_mut_ptr(),
                buf_size.as_mut_ptr(),
                buf_uri.as_mut_ptr(),
                version.as_mut_ptr(),
                version.len(),
            )
        };
        assert_eq!(rc, 0, "oracle parse failed");

        assert_eq!(doc.file_type as i32, file_type, "file_type");
        assert_eq!(doc.accessors.len(), counts[0], "accessors count");
        assert_eq!(doc.buffer_views.len(), counts[1], "buffer_views count");
        assert_eq!(doc.buffers.len(), counts[2], "buffers count");

        for (i, a) in doc.accessors.iter().enumerate() {
            assert_eq!(a.component_type as i32, acc_ct[i], "acc {i} ct");
            assert_eq!(a.ty as i32, acc_type[i], "acc {i} type");
            assert_eq!(a.normalized as i32, acc_norm[i], "acc {i} norm");
            assert_eq!(a.offset, acc_offset[i], "acc {i} offset");
            assert_eq!(a.count, acc_count[i], "acc {i} count");
            assert_eq!(a.stride, acc_stride[i], "acc {i} stride");
            assert_eq!(
                a.buffer_view.map_or(-1, |v| v as i32),
                acc_bv[i],
                "acc {i} bv"
            );
            assert_eq!(a.is_sparse as i32, acc_sparse[i], "acc {i} sparse");
            assert_eq!(
                (a.has_min as i32) | ((a.has_max as i32) << 1),
                acc_minmax[i],
                "acc {i} minmax"
            );
        }
        for (i, v) in doc.buffer_views.iter().enumerate() {
            assert_eq!(v.buffer, bv_buffer[i], "bv {i} buffer");
            assert_eq!(v.offset, bv_offset[i], "bv {i} offset");
            assert_eq!(v.size, bv_size[i], "bv {i} size");
            assert_eq!(v.stride, bv_stride[i], "bv {i} stride");
            assert_eq!(v.ty as i32, bv_target[i], "bv {i} target");
        }
        for (i, b) in doc.buffers.iter().enumerate() {
            assert_eq!(b.size, buf_size[i], "buf {i} size");
            assert_eq!(b.uri.is_some() as i32, buf_uri[i], "buf {i} uri");
        }

        let vn = version
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(version.len());
        let want_version = std::str::from_utf8(&version[..vn]).unwrap();
        assert_eq!(
            doc.asset.version.as_deref().unwrap_or(""),
            want_version,
            "version"
        );
    }

    /// Exercises the accessor, buffer-view, and buffer summary for both a glTF
    /// text document and a GLB wrapper.
    #[test]
    fn parse_stage1_matches_oracle() {
        let gltf = br#"{
            "asset": { "version": "2.0", "generator": "test" },
            "buffers": [ { "byteLength": 96, "uri": "data:application/octet-stream;base64,AAAA" } ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 48, "target": 34962 },
                { "buffer": 0, "byteOffset": 48, "byteLength": 48, "byteStride": 12, "target": 34963 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0,0,0], "max": [1,1,1] },
                { "bufferView": 1, "byteOffset": 0, "componentType": 5123, "normalized": true, "count": 6, "type": "SCALAR" }
            ],
            "scene": 0,
            "scenes": [ { "nodes": [] } ],
            "extensionsUsed": [ "KHR_materials_unlit" ]
        }"#;
        check_parse(gltf);

        // a GLB-wrapped version of a minimal document
        let json = br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":4}],"accessors":[{"componentType":5126,"count":1,"type":"SCALAR"}]}"#;
        let mut glb = Vec::new();
        glb.extend_from_slice(&0x4654_6c67u32.to_le_bytes()); // magic
        glb.extend_from_slice(&2u32.to_le_bytes()); // version
        let mut json_padded = json.to_vec();
        while !json_padded.len().is_multiple_of(4) {
            json_padded.push(b' ');
        }
        let total = 12 + 8 + json_padded.len();
        glb.extend_from_slice(&(total as u32).to_le_bytes()); // total length
        glb.extend_from_slice(&(json_padded.len() as u32).to_le_bytes()); // chunk length
        glb.extend_from_slice(&0x4e4f_534au32.to_le_bytes()); // JSON chunk magic
        glb.extend_from_slice(&json_padded);
        check_parse(&glb);
    }

    /// Checks `decode_string` against the oracle over the fixed escape forms and
    /// random escape sequences.
    #[test]
    fn decode_string_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(230);
        let fixed: &[&str] = &[
            "no escapes",
            "tab\\tnewline\\n",
            "quote\\\"slash\\/back\\\\",
            "unicode\\u00e9\\u4e2d\\u6587",
            "\\u0041\\u0042",
            "",
            "trailing\\ttext",
            "\\b\\f\\r\\n\\t",
        ];
        let mut cases: Vec<Vec<u8>> = fixed.iter().map(|s| s.as_bytes().to_vec()).collect();

        for _ in 0..100_000 {
            let len = rng.gen_range(0..20);
            let mut s = Vec::new();
            for _ in 0..len {
                match rng.gen_range(0..10) {
                    0 => s.extend_from_slice(b"\\\\"),
                    1 => s.extend_from_slice(b"\\\""),
                    2 => s.extend_from_slice(b"\\/"),
                    3 => s.extend_from_slice(b"\\n"),
                    4 => s.extend_from_slice(b"\\t"),
                    5 => {
                        // a random \uXXXX escape
                        let cp: u16 = rng.gen();
                        s.extend_from_slice(format!("\\u{cp:04x}").as_bytes());
                    }
                    _ => s.push(b'a' + rng.gen_range(0..26)),
                }
            }
            cases.push(s);
        }

        for case in cases {
            let mut mine = case.clone();
            let mine_len = decode_string(&mut mine);
            assert_eq!(mine_len, mine.len());

            let mut buf = case.clone();
            buf.push(0);
            let want_len = unsafe { gp_decode_string(buf.as_mut_ptr()) };
            assert_eq!(mine_len, want_len, "decode_string len {case:?}");
            assert_eq!(mine, buf[..want_len], "decode_string bytes {case:?}");
        }
    }

    /// Checks `node_transform_world` against the oracle over random node forests.
    #[test]
    fn node_transform_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(229);
        for _ in 0..100_000 {
            let n = rng.gen_range(1..6);
            let mut nodes = Vec::with_capacity(n);
            let mut has_matrix = Vec::new();
            let mut matrices = Vec::new();
            let mut translations = Vec::new();
            let mut rotations = Vec::new();
            let mut scales = Vec::new();
            let mut parents = Vec::new();

            for i in 0..n {
                let hm = rng.gen_bool(0.4);
                let matrix: [f32; 16] = std::array::from_fn(|_| rng.gen_range(-3.0f32..3.0));
                let translation: [f32; 3] = std::array::from_fn(|_| rng.gen_range(-5.0f32..5.0));
                let rotation: [f32; 4] = std::array::from_fn(|_| rng.gen_range(-1.0f32..1.0));
                let scale: [f32; 3] = std::array::from_fn(|_| rng.gen_range(-2.0f32..2.0));
                // parent is a strictly lower index (a forest), or none
                let parent = if i == 0 || rng.gen_bool(0.3) {
                    -1i32
                } else {
                    rng.gen_range(0..i as i32)
                };

                has_matrix.push(hm as i32);
                matrices.extend_from_slice(&matrix);
                translations.extend_from_slice(&translation);
                rotations.extend_from_slice(&rotation);
                scales.extend_from_slice(&scale);
                parents.push(parent);

                nodes.push(Node {
                    parent: if parent < 0 {
                        None
                    } else {
                        Some(parent as usize)
                    },
                    has_matrix: hm,
                    matrix,
                    translation,
                    rotation,
                    scale,
                    ..Default::default()
                });
            }

            for index in 0..n {
                let mut mine = [0.0f32; 16];
                node_transform_world(&nodes, index, &mut mine);

                let mut want = [0.0f32; 16];
                unsafe {
                    gp_node_transform_world(
                        n as i32,
                        has_matrix.as_ptr(),
                        matrices.as_ptr(),
                        translations.as_ptr(),
                        rotations.as_ptr(),
                        scales.as_ptr(),
                        parents.as_ptr(),
                        index as i32,
                        want.as_mut_ptr(),
                    );
                }

                let mine_bits: Vec<u32> = mine.iter().map(|f| f.to_bits()).collect();
                let want_bits: Vec<u32> = want.iter().map(|f| f.to_bits()).collect();
                assert_eq!(mine_bits, want_bits, "node_transform_world index {index}");
            }
        }
    }

    /// Builds a non-sparse accessor over a single dense buffer.
    fn dense(
        ct: ComponentType,
        ty: Type,
        normalized: bool,
        offset: usize,
        count: usize,
        stride: usize,
        buf: Vec<u8>,
    ) -> (Accessor, Vec<BufferView>, Vec<Buffer>) {
        let buffers = vec![Buffer {
            size: buf.len(),
            data: buf,
            ..Default::default()
        }];
        let views = vec![BufferView {
            buffer: 0,
            offset: 0,
            size: buffers[0].size,
            ..Default::default()
        }];
        let accessor = Accessor {
            component_type: ct,
            normalized,
            ty,
            offset,
            count,
            stride,
            buffer_view: Some(0),
            ..Default::default()
        };
        (accessor, views, buffers)
    }

    /// Checks the accessor read and unpack paths against the oracle over random
    /// dense accessors of varied component type and shape.
    #[test]
    fn accessor_read_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(228);
        let cts = [
            ComponentType::R8,
            ComponentType::R8u,
            ComponentType::R16,
            ComponentType::R16u,
            ComponentType::R32u,
            ComponentType::R32f,
        ];
        let tys = [
            Type::Scalar,
            Type::Vec2,
            Type::Vec3,
            Type::Vec4,
            Type::Mat2,
            Type::Mat3,
            Type::Mat4,
        ];

        for _ in 0..200_000 {
            let ct = cts[rng.gen_range(0..cts.len())];
            let ty = tys[rng.gen_range(0..tys.len())];
            let normalized = rng.gen_bool(0.5);
            let count = rng.gen_range(1..6);
            let elem = calc_size(ty, ct);
            let stride = elem + 4 * rng.gen_range(0..2); // tight or padded
            let offset = 4 * rng.gen_range(0..2);
            let buf_len = offset + stride * count + 32;
            let buf: Vec<u8> = (0..buf_len).map(|_| rng.gen()).collect();

            let (acc, views, buffers) =
                dense(ct, ty, normalized, offset, count, stride, buf.clone());
            let index = rng.gen_range(0..count);

            // read_float
            let mut mine = [0.0f32; 16];
            let got = accessor_read_float(&acc, &views, &buffers, index, &mut mine);
            let mut want = [0.0f32; 16];
            let wr = unsafe {
                gp_accessor_read_float(
                    ct as i32,
                    ty as i32,
                    normalized as i32,
                    offset,
                    count,
                    stride,
                    buf.as_ptr(),
                    buf.len(),
                    index,
                    want.as_mut_ptr(),
                    16,
                )
            };
            assert_eq!(got as i32, wr, "read_float ret {ct:?} {ty:?}");
            let n = num_components(ty);
            assert_eq!(
                mine[..n].iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                want[..n].iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                "read_float {ct:?} {ty:?}"
            );

            // read_index (scalar-ish, but cgltf reads regardless of type)
            let mi = accessor_read_index(&acc, &views, &buffers, index);
            let wi = unsafe {
                gp_accessor_read_index(
                    ct as i32,
                    ty as i32,
                    offset,
                    count,
                    stride,
                    buf.as_ptr(),
                    buf.len(),
                    index,
                )
            };
            assert_eq!(mi as usize, wi, "read_index {ct:?} {ty:?}");

            // unpack_floats
            let avail = count * n;
            let mut mf = vec![0.0f32; avail];
            let mr = accessor_unpack_floats(&acc, &views, &buffers, Some(&mut mf), avail);
            let mut wf = vec![0.0f32; avail];
            let wur = unsafe {
                gp_accessor_unpack_floats(
                    ct as i32,
                    ty as i32,
                    normalized as i32,
                    offset,
                    count,
                    stride,
                    buf.as_ptr(),
                    buf.len(),
                    wf.as_mut_ptr(),
                    avail,
                )
            };
            assert_eq!(mr, wur, "unpack_floats ret {ct:?} {ty:?}");
            assert_eq!(
                mf.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                wf.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                "unpack_floats {ct:?} {ty:?}"
            );

            // unpack_indices is only valid for scalar accessors (indices are
            // always scalar); for wider types cgltf reads past the buffer
            if ty != Type::Scalar {
                continue;
            }
            for ocs in [1usize, 2, 4] {
                let mut mo = vec![0u8; count * n * ocs];
                let mret =
                    accessor_unpack_indices(&acc, &views, &buffers, Some(&mut mo), ocs, count * n);
                let mut wo = vec![0u8; count * n * ocs];
                let wret = unsafe {
                    gp_accessor_unpack_indices(
                        ct as i32,
                        ty as i32,
                        offset,
                        count,
                        stride,
                        buf.as_ptr(),
                        buf.len(),
                        wo.as_mut_ptr(),
                        ocs,
                        count * n,
                    )
                };
                assert_eq!(mret, wret, "unpack_indices ret {ct:?} {ty:?} ocs={ocs}");
                assert_eq!(mo, wo, "unpack_indices {ct:?} {ty:?} ocs={ocs}");
            }
        }
    }

    /// Checks `skip_json` from every token index against the oracle over random JSON.
    #[test]
    fn skip_json_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(226);
        for _ in 0..50_000 {
            let mut s = String::from("[");
            random_json(&mut rng, 4, &mut s);
            s.push(']');
            let bytes = s.as_bytes();
            let tokens = jsmn_tokenize(bytes).unwrap();
            // skipping from every token index must agree with the oracle
            for start in 0..tokens.len() as i32 {
                let mine = skip_json(&tokens, start);
                let want = unsafe { gp_skip_json(bytes.as_ptr(), bytes.len(), start) };
                assert_eq!(mine, want, "skip_json {s:?} from {start}");
            }
        }
    }

    /// Checks `parse_json_float_array` against the oracle for random fixed-size arrays.
    #[test]
    fn parse_json_float_array_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(227);
        for _ in 0..50_000 {
            let size = rng.gen_range(1..8);
            let values: Vec<f64> = (0..size).map(|_| rng.gen_range(-1e4..1e4)).collect();
            let s = format!(
                "[{}]",
                values
                    .iter()
                    .map(|v| v.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            );
            let bytes = s.as_bytes();
            let tokens = jsmn_tokenize(bytes).unwrap();

            let mut mine = vec![0.0f32; size];
            let ret = parse_json_float_array(&tokens, 0, bytes, &mut mine, size as i32);

            let mut want = vec![0.0f32; size];
            let wret = unsafe {
                gp_parse_json_float_array(
                    bytes.as_ptr(),
                    bytes.len(),
                    size as i32,
                    want.as_mut_ptr(),
                )
            };

            assert_eq!(ret, wret, "parse_json_float_array ret {s:?}");
            let mine_bits: Vec<u32> = mine.iter().map(|f| f.to_bits()).collect();
            let want_bits: Vec<u32> = want.iter().map(|f| f.to_bits()).collect();
            assert_eq!(mine_bits, want_bits, "parse_json_float_array values {s:?}");
        }
    }

    /// Wraps `s` as a primitive token spanning the whole string, with its bytes.
    fn prim(s: &str) -> (JsmnToken, Vec<u8>) {
        let bytes = s.as_bytes().to_vec();
        (
            JsmnToken {
                kind: JsmnType::Primitive,
                start: 0,
                end: bytes.len() as isize,
                size: 0,
                parent: -1,
            },
            bytes,
        )
    }

    /// Checks `json_to_int`, `json_to_size`, `json_to_float`, and `json_to_bool`
    /// against the oracle over integer, float, and scientific-notation samples.
    #[test]
    fn json_value_helpers_match_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(224);

        let mut samples: Vec<String> = vec![
            "0",
            "1",
            "-1",
            "42",
            "-42",
            "2147483647",
            "-2147483648",
            "true",
            "false",
            "null",
            "3.14",
            "-3.14",
            "0.5",
            "1e10",
            "1.5e-5",
            "-2.5E+3",
            "100000",
            "0.0001",
            "6.022e23",
            "1",
            "9999999999",
            "-9999999999",
            "3",
            "0",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        for _ in 0..100_000 {
            let kind = rng.gen_range(0..3);
            let s = match kind {
                0 => format!("{}", rng.gen_range(-1_000_000_000i64..1_000_000_000)),
                1 => {
                    let v: f64 = rng.gen_range(-1e6..1e6);
                    format!("{v}")
                }
                _ => {
                    let mantissa: f64 = rng.gen_range(-9.999..9.999);
                    let exp = rng.gen_range(-20..20);
                    format!("{mantissa}e{exp}")
                }
            };
            samples.push(s);
        }

        for s in &samples {
            let (tok, json) = prim(s);
            let li = json_to_int(&tok, &json);
            let ri = unsafe { gp_json_to_int(json.as_ptr(), json.len()) };
            assert_eq!(li, ri, "json_to_int {s:?}");

            let ls = json_to_size(&tok, &json);
            let rs = unsafe { gp_json_to_size(json.as_ptr(), json.len()) };
            assert_eq!(ls as usize, rs, "json_to_size {s:?}");

            let lf = json_to_float(&tok, &json);
            let rf = unsafe { gp_json_to_float(json.as_ptr(), json.len()) };
            assert_eq!(
                lf.to_bits(),
                rf.to_bits(),
                "json_to_float {s:?} ({lf} vs {rf})"
            );

            let lb = json_to_bool(&tok, &json);
            let rb = unsafe { gp_json_to_bool(json.as_ptr(), json.len()) };
            assert_eq!(lb, rb, "json_to_bool {s:?}");
        }
    }

    /// Checks the sign and equality of `json_strcmp` against the oracle over a word list.
    #[test]
    fn json_strcmp_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(225);
        let words = [
            "POSITION", "NORMAL", "asset", "version", "mesh", "", "a", "abc", "abd",
        ];
        for _ in 0..50_000 {
            let a = words[rng.gen_range(0..words.len())];
            let b = words[rng.gen_range(0..words.len())];
            let json: Vec<u8> = a.as_bytes().to_vec();
            let tok = JsmnToken {
                kind: JsmnType::String,
                start: 0,
                end: json.len() as isize,
                size: 0,
                parent: -1,
            };
            let mine = json_strcmp(&tok, &json, b);
            let cb = std::ffi::CString::new(b).unwrap();
            let want =
                unsafe { gp_json_strcmp(json.as_ptr(), json.len(), cb.as_ptr() as *const u8) };
            assert_eq!(
                mine.signum(),
                want.signum(),
                "json_strcmp {a:?} {b:?} -> {mine} vs {want}"
            );
            assert_eq!(mine == 0, want == 0, "json_strcmp eq {a:?} {b:?}");
        }
    }

    /// Tokenizes `js` through the C oracle and rebuilds the token vector from its
    /// parallel output arrays.
    fn oracle_tokenize(js: &[u8]) -> Result<Vec<JsmnToken>, i32> {
        let cap = js.len() + 16;
        let mut types = vec![0i32; cap];
        let mut starts = vec![0isize; cap];
        let mut ends = vec![0isize; cap];
        let mut sizes = vec![0i32; cap];
        let mut parents = vec![0isize; cap];
        let r = unsafe {
            gp_jsmn_tokenize(
                js.as_ptr(),
                js.len(),
                types.as_mut_ptr(),
                starts.as_mut_ptr(),
                ends.as_mut_ptr(),
                sizes.as_mut_ptr(),
                parents.as_mut_ptr(),
                cap,
            )
        };
        if r < 0 {
            return Err(r);
        }
        let n = r as usize;
        let kinds = [
            JsmnType::Undefined,
            JsmnType::Object,
            JsmnType::Array,
            JsmnType::String,
            JsmnType::Primitive,
        ];
        Ok((0..n)
            .map(|i| JsmnToken {
                kind: kinds[types[i] as usize],
                start: starts[i],
                end: ends[i],
                size: sizes[i],
                parent: parents[i] as i64,
            })
            .collect())
    }

    /// Appends a random JSON value nested up to `depth` levels deep to `out`.
    fn random_json(rng: &mut ChaCha8Rng, depth: i32, out: &mut String) {
        let choice = if depth <= 0 {
            rng.gen_range(0..4)
        } else {
            rng.gen_range(0..6)
        };
        match choice {
            0 => out.push_str(if rng.gen_bool(0.5) { "true" } else { "false" }),
            1 => out.push_str("null"),
            2 => {
                let _ =
                    std::fmt::Write::write_fmt(out, format_args!("{}", rng.gen_range(-1000..1000)));
            }
            3 => {
                out.push('"');
                for _ in 0..rng.gen_range(0..6) {
                    out.push((b'a' + rng.gen_range(0..26)) as char);
                }
                out.push('"');
            }
            4 => {
                out.push('[');
                let n = rng.gen_range(0..4);
                for i in 0..n {
                    if i != 0 {
                        out.push(',');
                    }
                    random_json(rng, depth - 1, out);
                }
                out.push(']');
            }
            _ => {
                out.push('{');
                let n = rng.gen_range(0..4);
                for i in 0..n {
                    if i != 0 {
                        out.push(',');
                    }
                    let _ = std::fmt::Write::write_fmt(out, format_args!("\"k{i}\":"));
                    random_json(rng, depth - 1, out);
                }
                out.push('}');
            }
        }
    }

    /// Checks tokenization against the oracle for fixed, random, and malformed
    /// inputs, including agreement on the error code.
    #[test]
    fn jsmn_tokenize_matches_oracle() {
        let fixed: &[&str] = &[
            r#"{"asset":{"version":"2.0"},"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}"#,
            r#"[1,2,3,4.5,-6e10,true,false,null]"#,
            r#"{"a":"x\tyéz","b":[]}"#,
            r#"{}"#,
            r#"[]"#,
            r#""bare string""#,
            r#"42"#,
            r#"  {  "spaced"  :  [ 1 , 2 ]  }  "#,
        ];
        for s in fixed {
            assert_eq!(
                jsmn_tokenize(s.as_bytes()),
                oracle_tokenize(s.as_bytes()),
                "tokenize {s:?}"
            );
        }

        let mut rng = ChaCha8Rng::seed_from_u64(223);
        for _ in 0..200_000 {
            // wrap in an array so the top level is always a valid container
            let mut s = String::from("[");
            random_json(&mut rng, 4, &mut s);
            s.push(']');
            assert_eq!(
                jsmn_tokenize(s.as_bytes()),
                oracle_tokenize(s.as_bytes()),
                "tokenize {s:?}"
            );
        }

        // malformed inputs should agree on the error code too
        let bad: &[&str] = &[
            r#"{"a":}"#,
            r#"[1,2"#,
            r#"{"unterminated"#,
            r#"}"#,
            r#"]"#,
            "{\"x\":\"bad\\q\"}",
        ];
        for s in bad {
            assert_eq!(
                jsmn_tokenize(s.as_bytes()),
                oracle_tokenize(s.as_bytes()),
                "tokenize bad {s:?}"
            );
        }
    }

    /// Standard base64 encoding used to build the data URIs the test decodes.
    fn base64_encode(data: &[u8]) -> Vec<u8> {
        const ALPHABET: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = Vec::new();
        for chunk in data.chunks(3) {
            let b = [
                chunk[0],
                *chunk.get(1).unwrap_or(&0),
                *chunk.get(2).unwrap_or(&0),
            ];
            let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
            out.push(ALPHABET[(n >> 18 & 63) as usize]);
            out.push(ALPHABET[(n >> 12 & 63) as usize]);
            out.push(if chunk.len() > 1 {
                ALPHABET[(n >> 6 & 63) as usize]
            } else {
                b'='
            });
            out.push(if chunk.len() > 2 {
                ALPHABET[(n & 63) as usize]
            } else {
                b'='
            });
        }
        out
    }

    /// Checks `load_buffer_base64` against the oracle and round-trips random bytes.
    #[test]
    fn load_buffer_base64_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(221);
        for _ in 0..50_000 {
            let size = rng.gen_range(0..64);
            let bytes: Vec<u8> = (0..size).map(|_| rng.gen()).collect();
            let mut encoded = base64_encode(&bytes);
            encoded.push(0); // NUL-terminate for the C oracle

            let mine = load_buffer_base64(size, &encoded).unwrap();

            let mut want = vec![0u8; size];
            let rc =
                unsafe { gp_cgltf_load_buffer_base64(size, encoded.as_ptr(), want.as_mut_ptr()) };
            assert_eq!(rc, 0);
            assert_eq!(mine, want, "base64 decode of {bytes:?}");
            assert_eq!(mine, bytes, "base64 round-trip");
        }
    }

    /// A random URI mixing `%`, hex digits, a non-hex byte, and separators.
    fn random_uri(rng: &mut ChaCha8Rng) -> Vec<u8> {
        let len = rng.gen_range(0..24);
        let mut s = Vec::new();
        for _ in 0..len {
            s.push(match rng.gen_range(0..8) {
                0 => b'%',
                1 => b'0',
                2 => b'F',
                3 => b'a',
                4 => b'g', // not a hex digit
                5 => b'/',
                6 => b'.',
                _ => b'x',
            });
        }
        s
    }

    /// Checks `decode_uri` against the oracle, including malformed percent escapes.
    #[test]
    fn decode_uri_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(222);
        let fixed: &[&[u8]] = &[
            b"hello%20world",
            b"%2F%2f%41",
            b"no-escapes",
            b"trailing%",
            b"half%4",
            b"%zz",
            b"",
        ];
        let mut cases: Vec<Vec<u8>> = fixed.iter().map(|s| s.to_vec()).collect();
        for _ in 0..50_000 {
            cases.push(random_uri(&mut rng));
        }
        for case in cases {
            let mut mine = case.clone();
            let mine_len = decode_uri(&mut mine);
            assert_eq!(mine_len, mine.len());

            let mut buf = case.clone();
            buf.push(0);
            let want_len = unsafe { gp_cgltf_decode_uri(buf.as_mut_ptr()) };
            assert_eq!(mine_len, want_len, "decode_uri len {case:?}");
            assert_eq!(mine, buf[..want_len], "decode_uri bytes {case:?}");
        }
    }

    /// Every accessor element type, including the invalid one, for exhaustive sweeps.
    const TYPES: [Type; 8] = [
        Type::Invalid,
        Type::Scalar,
        Type::Vec2,
        Type::Vec3,
        Type::Vec4,
        Type::Mat2,
        Type::Mat3,
        Type::Mat4,
    ];
    /// Every accessor component type, including the invalid one, for exhaustive sweeps.
    const COMPONENT_TYPES: [ComponentType; 7] = [
        ComponentType::Invalid,
        ComponentType::R8,
        ComponentType::R8u,
        ComponentType::R16,
        ComponentType::R16u,
        ComponentType::R32u,
        ComponentType::R32f,
    ];

    /// Checks `num_components`, `component_size`, and `calc_size` against the
    /// oracle for every type and component-type pair.
    #[test]
    fn size_helpers_match_oracle() {
        for &ty in &TYPES {
            assert_eq!(
                num_components(ty),
                unsafe { gp_cgltf_num_components(ty as i32) },
                "num_components {ty:?}"
            );
            for &ct in &COMPONENT_TYPES {
                assert_eq!(
                    component_size(ct),
                    unsafe { gp_cgltf_component_size(ct as i32) },
                    "component_size {ct:?}"
                );
                assert_eq!(
                    calc_size(ty, ct),
                    unsafe { gp_cgltf_calc_size(ty as i32, ct as i32) },
                    "calc_size {ty:?} {ct:?}"
                );
            }
        }
    }

    /// Checks `element_read_float` against the oracle over random bytes for every
    /// type and component-type pair, covering the matrix-alignment over-reads.
    #[test]
    fn element_read_float_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(220);
        for _ in 0..200_000 {
            let ty = TYPES[rng.gen_range(0..TYPES.len())];
            let ct = COMPONENT_TYPES[rng.gen_range(0..COMPONENT_TYPES.len())];
            let normalized = rng.gen_bool(0.5);

            // enough bytes for any layout plus the matrix-alignment over-reads
            let mut element = [0u8; 96];
            rng.fill(&mut element[..]);

            let mut mine = [0.0f32; 16];
            let got = element_read_float(&element, ty, ct, normalized, &mut mine);

            let mut want_out = [0.0f32; 16];
            let want = unsafe {
                gp_cgltf_element_read_float(
                    element.as_ptr(),
                    ty as i32,
                    ct as i32,
                    normalized as i32,
                    want_out.as_mut_ptr(),
                    16,
                )
            };

            assert_eq!(got as i32, want, "return {ty:?} {ct:?} norm={normalized}");
            let n = num_components(ty);
            let mine_bits: Vec<u32> = mine[..n].iter().map(|f| f.to_bits()).collect();
            let want_bits: Vec<u32> = want_out[..n].iter().map(|f| f.to_bits()).collect();
            assert_eq!(
                mine_bits, want_bits,
                "values {ty:?} {ct:?} norm={normalized}"
            );
        }
    }
}
