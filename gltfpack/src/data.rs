//! The working data model the optimization pipeline operates on: the mesh,
//! stream, and animation structures, kept distinct from the parsed
//! [`crate::cgltf`] document.
//!
//! References into the parsed document (materials, nodes, skins) are stored as
//! arena indices, matching how [`crate::cgltf`] refers between its own objects.

use crate::cgltf::{
    AnimationPathType, AttributeType, ComponentType, Extras, InterpolationType, MaterialMapping,
    PrimitiveType, Type,
};

/// The number of [`TextureKind`] variants.
pub const TEXTURE_KIND_COUNT: usize = 4;

/// What a texture is used for, which drives its compression settings.
///
/// Ordering is significant: the derived `Ord` lets image analysis keep the
/// lowest-ranked (most color-like) role when one image is sampled in several.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
pub enum TextureKind {
    /// Unclassified.
    #[default]
    Generic,
    /// An sRGB color texture.
    Color,
    /// A tangent-space normal map.
    Normal,
    /// A linear data/attribute texture.
    Attrib,
}

/// Analysis results for one texture: whether it is referenced and where it
/// remaps to.
#[derive(Clone, Default)]
pub struct TextureInfo {
    /// Whether any kept material references the texture.
    pub keep: bool,
    /// Output index this texture remaps to, or -1 if dropped.
    pub remap: i32,
}

/// Analysis results for one image: how it is used and its channel count.
#[derive(Clone, Default)]
pub struct ImageInfo {
    /// The most specific usage classification seen.
    pub kind: TextureKind,
    /// Whether the image is used as a normal map.
    pub normal_map: bool,
    /// Whether the image is sampled in sRGB (color) space.
    pub srgb: bool,
    /// Decoded channel count.
    pub channels: i32,
}

/// How a texture is encoded on output.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum TextureMode {
    /// Passed through unchanged.
    #[default]
    Raw,
    /// Basis Universal ETC1S.
    Etc1s,
    /// Basis Universal UASTC.
    Uastc,
    /// WebP.
    WebP,
}

/// The encoded form of a written stream: its accessor type, component type,
/// normalization, byte stride, and any meshopt decode filter.
#[derive(Clone, Copy, Default)]
pub struct StreamFormat {
    /// Accessor element type.
    pub ty: Type,
    /// Component scalar type.
    pub component_type: ComponentType,
    /// Whether the accessor is normalized.
    pub normalized: bool,
    /// Byte stride per element.
    pub stride: usize,
    /// meshopt decode filter applied to the data.
    pub filter: Filter,
}

/// What kind of data a buffer view holds, which groups views for compression.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BufferViewKind {
    /// Vertex attributes.
    #[default]
    Vertex,
    /// Triangle indices.
    Index,
    /// Skin inverse-bind matrices.
    Skin,
    /// Animation sample times.
    Time,
    /// Animation keyframe values.
    Keyframe,
    /// GPU-instancing transforms.
    Instance,
    /// Encoded image bytes.
    Image,
}

/// One output buffer view: its classification, the bytes it accumulates, and
/// the deduplication key (kind/filter/compression/stride/variant).
#[derive(Clone, Default)]
pub struct BufferView {
    /// Data classification.
    pub kind: BufferViewKind,
    /// Decode filter.
    pub filter: Filter,
    /// Compression codec.
    pub compression: Compression,
    /// Byte stride per element.
    pub stride: usize,
    /// Sub-stream variant, or -1 if not shared.
    pub variant: i32,
    /// Accumulated bytes.
    pub data: Vec<u8>,
    /// Byte length reserved.
    pub bytes: usize,
}

/// The meshopt compression applied to a buffer view.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Compression {
    /// Not compressed.
    #[default]
    None,
    /// Vertex attribute codec.
    Attribute,
    /// Triangle index codec.
    Index,
    /// Index sequence codec.
    IndexSequence,
}

/// A meshopt decode filter applied to an encoded vertex stream.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Filter {
    /// No filter.
    #[default]
    None,
    /// Octahedral normal/tangent filter.
    Oct,
    /// Quaternion filter.
    Quat,
    /// Exponential filter.
    Exp,
    /// Color filter.
    Color,
}

/// Scene-graph analysis for one node: its scene, retention, animation status,
/// and output index.
#[derive(Clone, Default)]
pub struct NodeInfo {
    /// Scene index, -1 if unassigned, or -2 if shared across scenes.
    pub scene: i32,
    /// Whether the node survives into the output.
    pub keep: bool,
    /// Whether the node or any ancestor is animated.
    pub animated: bool,
    /// Bitmask of animation paths that drive this node.
    pub animated_path_mask: u32,
    /// Output index this node remaps to, or -1 if dropped.
    pub remap: i32,
    /// Synthetic mesh-instance nodes attached to this node.
    pub mesh_nodes: Vec<usize>,
    /// Whether a mesh is attached.
    pub has_mesh: bool,
    /// Attached mesh index.
    pub mesh_index: usize,
    /// Attached mesh's skin, if any.
    pub mesh_skin: Option<usize>,
}

/// Analysis results for one material: whether it is kept, what it samples, and
/// where it remaps to after deduplication.
#[derive(Clone, Default)]
pub struct MaterialInfo {
    /// Whether the material survives into the output.
    pub keep: bool,
    /// Whether any sampled texture carries a non-identity UV transform.
    pub uses_texture_transform: bool,
    /// Whether the material needs tangents (has a normal-style map).
    pub needs_tangents: bool,
    /// Whether the material is unlit.
    pub unlit: bool,
    /// Whether any mesh using this material has per-vertex alpha.
    pub mesh_alpha: bool,
    /// Bitmask of texture coordinate sets the material samples.
    pub texture_set_mask: u32,
    /// Output index this material remaps to, or -1 if dropped.
    pub remap: i32,
}

/// Quantization parameters for vertex positions.
#[derive(Clone, Copy, Default)]
pub struct QuantizationPosition {
    /// Per-axis offset (the bounding-box minimum).
    pub offset: [f32; 3],
    /// Uniform scale (the bounding-box extent).
    pub scale: f32,
    /// Bits of precision.
    pub bits: i32,
    /// Whether to emit normalized integers.
    pub normalized: bool,
    /// Dequantization node scale derived from scale/bits/normalized.
    pub node_scale: f32,
}

/// Quantization parameters for a texture coordinate set.
#[derive(Clone, Copy, Default)]
pub struct QuantizationTexture {
    /// Per-axis offset.
    pub offset: [f32; 2],
    /// Per-axis scale.
    pub scale: [f32; 2],
    /// Bits of precision.
    pub bits: i32,
    /// Whether to emit normalized integers.
    pub normalized: bool,
}

/// All the command-line controlled optimization options.
#[derive(Clone, Default)]
pub struct Settings {
    /// Quantization bits for vertex positions.
    pub pos_bits: i32,
    /// Quantization bits for texture coordinates.
    pub tex_bits: i32,
    /// Quantization bits for normals and tangents.
    pub nrm_bits: i32,
    /// Quantization bits for vertex colors.
    pub col_bits: i32,

    /// Emit quantized positions as normalized integers rather than raw integers.
    pub pos_normalized: bool,
    /// Keep positions as floats, skipping position quantization.
    pub pos_float: bool,
    /// Keep texture coordinates as floats, skipping their quantization.
    pub tex_float: bool,
    /// Keep normals as floats, skipping their quantization.
    pub nrm_float: bool,

    /// Quantization bits for translation, on node transforms and keyframes.
    pub trn_bits: i32,
    /// Quantization bits for rotation, on node transforms and keyframes.
    pub rot_bits: i32,
    /// Quantization bits for scale, on node transforms and keyframes.
    pub scl_bits: i32,

    /// Animation resampling rate in keyframes per second.
    pub anim_freq: i32,
    /// Keep tracks that stay constant over time instead of dropping them.
    pub anim_const: bool,

    /// Keep named nodes (and their place in the hierarchy) rather than pruning.
    pub keep_nodes: bool,
    /// Keep named materials out of deduplication.
    pub keep_materials: bool,
    /// Preserve each object's `extras` JSON.
    pub keep_extras: bool,
    /// Keep every vertex attribute, even ones no material samples.
    pub keep_attributes: bool,

    /// Deduplicate meshes with identical geometry.
    pub mesh_dedup: bool,
    /// Concatenate compatible meshes into one.
    pub mesh_merge: bool,
    /// Emit repeated meshes as GPU instances.
    pub mesh_instancing: bool,
    /// Interleave a mesh's vertex attributes into one buffer view.
    pub mesh_interleaved: bool,
    /// Generate tangents for meshes whose material needs them.
    pub mesh_tangents: bool,

    /// Target fraction of triangles to keep (1.0 disables simplification).
    pub simplify_ratio: f32,
    /// Maximum relative error allowed while simplifying.
    pub simplify_error: f32,
    /// Fall back to the sloppy simplifier to reach the target ratio.
    pub simplify_aggressive: bool,
    /// Lock mesh borders so they are not collapsed.
    pub simplify_lock_borders: bool,
    /// Weigh vertex attributes (normals, colors) during simplification.
    pub simplify_attributes: bool,
    /// Scale each mesh's error budget by its world-space size.
    pub simplify_scaled: bool,
    /// Allow the more permissive collapses of the attribute simplifier.
    pub simplify_permissive: bool,

    /// Encode textures as KTX2 / Basis Universal.
    pub texture_ktx2: bool,
    /// Encode textures as WebP.
    pub texture_webp: bool,
    /// Embed texture bytes in the output buffer.
    pub texture_embed: bool,
    /// Keep textures as external file references.
    pub texture_ref: bool,

    /// Round texture dimensions up to powers of two.
    pub texture_pow2: bool,
    /// Flip textures vertically on output.
    pub texture_flipy: bool,
    /// Per-kind dimension scale factor.
    pub texture_scale: [f32; TEXTURE_KIND_COUNT],
    /// Per-kind maximum dimension (0 for unlimited).
    pub texture_limit: [i32; TEXTURE_KIND_COUNT],

    /// Per-kind output encoding.
    pub texture_mode: [TextureMode; TEXTURE_KIND_COUNT],
    /// Per-kind encoder quality.
    pub texture_quality: [i32; TEXTURE_KIND_COUNT],

    /// Number of parallel texture-encoding jobs.
    pub texture_jobs: i32,

    /// Enable vertex quantization (`KHR_mesh_quantization`).
    pub quantize: bool,

    /// Enable meshopt buffer-view compression.
    pub compress: bool,
    /// Use the stronger compression settings.
    pub compressmore: bool,
    /// Use the `KHR_meshopt_compression` variant instead of `EXT_`.
    pub compresskhr: bool,
    /// Also write an uncompressed fallback buffer.
    pub fallback: bool,

    /// Diagnostic verbosity level.
    pub verbose: i32,
}

/// A vertex attribute value: up to four floats.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Attr {
    /// The four components (unused trailing components are 0, or 1 for alpha).
    pub f: [f32; 4],
}

/// One vertex attribute stream of a mesh (positions, normals, a UV set, ...).
#[derive(Clone, Default)]
pub struct Stream {
    /// Attribute semantic.
    pub ty: AttributeType,
    /// Set index (e.g. the 0 in `TEXCOORD_0`).
    pub index: i32,
    /// Morph target this belongs to: 0 = base mesh, 1+ = target.
    pub target: i32,
    /// Name for a custom attribute (only when `ty` is custom).
    pub custom_name: Option<String>,
    /// Per-vertex values.
    pub data: Vec<Attr>,
}

/// A GPU-instancing instance: a world transform and a color.
#[derive(Clone, Copy)]
pub struct Instance {
    /// Column-major world transform.
    pub transform: [f32; 16],
    /// Instance color (RGBA).
    pub color: [f32; 4],
}

impl Default for Instance {
    /// A zero transform with an opaque white (`[1, 1, 1, 1]`) color, which a
    /// derived default could not give since it would zero the color too.
    fn default() -> Self {
        Instance {
            transform: [0.0; 16],
            color: [1.0; 4],
        }
    }
}

/// A single primitive lifted into the pipeline's working form.
#[derive(Clone, Default)]
pub struct Mesh {
    /// Scene index this mesh is attached to, or -1 if unassigned.
    pub scene: i32,
    /// Nodes that reference this mesh (document node indices).
    pub nodes: Vec<usize>,
    /// GPU instances, if instanced.
    pub instances: Vec<Instance>,
    /// Material index, if any.
    pub material: Option<usize>,
    /// Skin index, if skinned.
    pub skin: Option<usize>,
    /// Free-form extras carried from the primitive.
    pub extras: Extras,
    /// Primitive topology.
    pub ty: PrimitiveType,
    /// Vertex attribute streams (base mesh and morph targets).
    pub streams: Vec<Stream>,
    /// Triangle/line indices.
    pub indices: Vec<u32>,
    /// Whether this mesh's geometry duplicates another's.
    pub geometry_duplicate: bool,
    /// 128-bit geometry hash used for deduplication.
    pub geometry_hash: [u64; 2],
    /// Number of morph targets.
    pub targets: usize,
    /// Default morph target weights.
    pub target_weights: Vec<f32>,
    /// Morph target names.
    pub target_names: Vec<String>,
    /// Material variant mappings.
    pub variants: Vec<MaterialMapping>,
    /// Simplification quality (set during processing).
    pub quality: f32,
}

/// One animation channel resampled into the pipeline's working form.
#[derive(Clone, Default)]
pub struct Track {
    /// Target node index.
    pub node: usize,
    /// Animated property.
    pub path: AnimationPathType,
    /// Whether the track is constant over time.
    pub constant: bool,
    /// Whether the track is a dummy (placeholder) track.
    pub dummy: bool,
    /// Component count (1 unless the path is morph weights).
    pub components: usize,
    /// Interpolation mode.
    pub interpolation: InterpolationType,
    /// Keyframe times (empty for resampled or constant tracks).
    pub time: Vec<f32>,
    /// Keyframe values.
    pub data: Vec<Attr>,
}

/// An animation lifted into the pipeline's working form.
#[derive(Clone, Default)]
pub struct Animation {
    /// Optional name.
    pub name: Option<String>,
    /// Start time of the animation.
    pub start: f32,
    /// Number of resampled frames.
    pub frames: i32,
    /// Animated channels.
    pub tracks: Vec<Track>,
}
