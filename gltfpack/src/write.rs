//! Serializes the processed scene back into glTF JSON. This module builds the
//! JSON text and accessor/buffer-view tables that the writer assembles into the
//! final document, delegating number formatting to [`crate::json`].

use crate::cgltf::{
    accessor_read_float, decode_uri as cgltf_decode_uri, Document, Image, Node, PrimitiveType,
    Skin, Texture,
};
use crate::cgltf::{
    AlphaMode, AnimationPathType, Anisotropy, AttributeType, Camera, CameraType, Clearcoat,
    ComponentType, DiffuseTransmission, Dispersion, EmissiveStrength, Extras, InterpolationType,
    Ior, Iridescence, Light, LightType, Material, PbrMetallicRoughness, PbrSpecularGlossiness,
    Sampler, Scene, Sheen, Specular, TextureTransform, TextureView, Transmission, Type, Volume,
};
use crate::data::{
    Animation, Attr, ImageInfo, Instance, NodeInfo, TextureKind, TextureMode, Track,
};
use crate::data::{
    BufferView, BufferViewKind, Compression, Filter, Mesh, QuantizationPosition,
    QuantizationTexture, Settings, Stream, StreamFormat, TextureInfo,
};
use crate::fileio::{file_name, full_path, write_file};
use crate::image::{mime_extension, read_image};
use crate::json::{comma, embed, float, floats, number};
use crate::material::is_valid_transform;
use crate::node::decompose_transform;
use crate::stream::{get_position_bounds, write_index_stream, write_vertex_stream};
use crate::stream::{write_keyframe_stream, write_time_stream};

/// Whether two factor arrays differ in their raw bit patterns.
fn ne_bits(a: &[f32], b: &[f32]) -> bool {
    a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits())
}

const WHITE4: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
const WHITE3: [f32; 3] = [1.0, 1.0, 1.0];
const BLACK3: [f32; 3] = [0.0, 0.0, 0.0];

/// One glTF extension's declared usage, as the writer tracks it.
pub struct ExtensionInfo<'a> {
    /// Extension name.
    pub name: &'a str,
    /// Whether the document uses it.
    pub used: bool,
    /// Whether decoding it is required.
    pub required: bool,
}

/// The glTF integer code for a component type.
pub fn component_type(ty: ComponentType) -> &'static str {
    match ty {
        ComponentType::R8 => "5120",
        ComponentType::R8u => "5121",
        ComponentType::R16 => "5122",
        ComponentType::R16u => "5123",
        ComponentType::R32u => "5125",
        ComponentType::R32f => "5126",
        _ => "0",
    }
}

/// The glTF accessor element type string.
pub fn shape_type(ty: Type) -> &'static str {
    match ty {
        Type::Scalar => "SCALAR",
        Type::Vec2 => "VEC2",
        Type::Vec3 => "VEC3",
        Type::Vec4 => "VEC4",
        Type::Mat2 => "MAT2",
        Type::Mat3 => "MAT3",
        Type::Mat4 => "MAT4",
        _ => "",
    }
}

/// The glTF attribute semantic prefix (set index is appended by the caller).
pub fn attribute_type(ty: AttributeType) -> &'static str {
    match ty {
        AttributeType::Position => "POSITION",
        AttributeType::Normal => "NORMAL",
        AttributeType::Tangent => "TANGENT",
        AttributeType::Texcoord => "TEXCOORD",
        AttributeType::Color => "COLOR",
        AttributeType::Joints => "JOINTS",
        AttributeType::Weights => "WEIGHTS",
        AttributeType::Custom => "CUSTOM",
        _ => "ATTRIBUTE",
    }
}

/// The glTF animation channel target path string.
pub fn animation_path(ty: AnimationPathType) -> &'static str {
    match ty {
        AnimationPathType::Translation => "translation",
        AnimationPathType::Rotation => "rotation",
        AnimationPathType::Scale => "scale",
        AnimationPathType::Weights => "weights",
        _ => "",
    }
}

/// The glTF light type string.
pub fn light_type(ty: LightType) -> &'static str {
    match ty {
        LightType::Directional => "directional",
        LightType::Point => "point",
        LightType::Spot => "spot",
        _ => "",
    }
}

/// The glTF material alpha mode string.
pub fn alpha_mode(mode: AlphaMode) -> &'static str {
    match mode {
        AlphaMode::Opaque => "OPAQUE",
        AlphaMode::Mask => "MASK",
        AlphaMode::Blend => "BLEND",
    }
}

/// The glTF animation sampler interpolation string.
pub fn interpolation_type(ty: InterpolationType) -> &'static str {
    match ty {
        InterpolationType::Linear => "LINEAR",
        InterpolationType::Step => "STEP",
        InterpolationType::CubicSpline => "CUBICSPLINE",
    }
}

/// The EXT_meshopt_compression mode string.
pub fn compression_mode(mode: Compression) -> &'static str {
    match mode {
        Compression::Attribute => "ATTRIBUTES",
        Compression::Index => "TRIANGLES",
        Compression::IndexSequence => "INDICES",
        _ => "",
    }
}

/// The EXT_meshopt_compression filter string.
pub fn compression_filter(filter: Filter) -> &'static str {
    match filter {
        Filter::None => "NONE",
        Filter::Oct => "OCTAHEDRAL",
        Filter::Quat => "QUATERNION",
        Filter::Exp => "EXPONENTIAL",
        Filter::Color => "COLOR",
    }
}

/// Writes one accessor JSON object: its buffer view, offset, element shape
/// (taken from the stream format), count, and optional min/max bounds.
pub fn write_accessor(
    json: &mut String,
    view: usize,
    offset: usize,
    format: StreamFormat,
    count: usize,
    bounds: Option<(&[f32], &[f32])>,
) {
    let StreamFormat {
        ty,
        component_type: comp,
        normalized,
        ..
    } = format;
    json.push_str("{\"bufferView\":");
    number(json, view);
    json.push_str(",\"byteOffset\":");
    number(json, offset);
    json.push_str(",\"componentType\":");
    json.push_str(component_type(comp));
    json.push_str(",\"count\":");
    number(json, count);
    json.push_str(",\"type\":\"");
    json.push_str(shape_type(ty));
    json.push('"');

    if normalized {
        json.push_str(",\"normalized\":true");
    }

    if let Some((min, max)) = bounds {
        json.push_str(",\"min\":");
        floats(json, min);
        json.push_str(",\"max\":");
        floats(json, max);
    }

    json.push('}');
}

/// Writes the placeholder error URI for an image that could not be processed
/// and prints a warning to stderr naming the failed `action` (`read`, `encode`,
/// or `save`), the image `index`, its `uri` (or `embedded` when it has none),
/// and the `reason` when one is known.
pub fn write_image_error(
    json: &mut String,
    action: &str,
    index: usize,
    uri: Option<&str>,
    reason: Option<&str>,
) {
    json.push_str("\"uri\":\"data:image/png;base64,ERR/\"");
    eprintln!("{}", image_error_warning(action, index, uri, reason));
}

/// Formats the warning line [`write_image_error`] prints:
/// `Warning: unable to {action} image {index} ({uri}), skipping`, with a
/// trailing ` ({reason})` only when a reason is supplied.
fn image_error_warning(
    action: &str,
    index: usize,
    uri: Option<&str>,
    reason: Option<&str>,
) -> String {
    let uri = uri.unwrap_or("embedded");
    match reason {
        Some(reason) => {
            format!("Warning: unable to {action} image {index} ({uri}), skipping ({reason})")
        }
        None => format!("Warning: unable to {action} image {index} ({uri}), skipping"),
    }
}

/// Percent-decodes a URI into a plain path.
fn decode_uri_string(uri: &str) -> String {
    if uri.is_empty() {
        return String::new();
    }
    let mut bytes = uri.as_bytes().to_vec();
    let len = cgltf_decode_uri(&mut bytes);
    String::from_utf8_lossy(&bytes[..len]).into_owned()
}

/// Stores image bytes in a fresh buffer view and writes the bufferView/mimeType
/// reference.
fn write_embedded_image(
    json: &mut String,
    views: &mut Vec<BufferView>,
    data: &[u8],
    mime_type: &str,
    kind: TextureKind,
) {
    let view = get_buffer_view(
        views,
        BufferViewKind::Image,
        Filter::None,
        Compression::None,
        1,
        -1 - kind as i32,
    );
    views[view].data = data.to_vec();

    json.push_str("\"bufferView\":");
    number(json, view);
    json.push_str(",\"mimeType\":\"");
    json.push_str(mime_type);
    json.push('"');
}

/// Where serialized images land: the image JSON being built, the buffer views
/// embedded payloads append to, and the destination for externally saved files.
pub struct ImageSink<'a> {
    /// Image JSON being built.
    pub json: &'a mut String,
    /// Buffer views embedded images append to.
    pub views: &'a mut Vec<BufferView>,
    /// Output path whose directory receives externally saved image files.
    pub output_path: Option<&'a str>,
}

/// Writes an image either as an external file reference (saving the file) or as
/// embedded buffer-view bytes.
fn write_image_data(
    sink: &mut ImageSink,
    uri: Option<&str>,
    mime_type: &str,
    contents: &[u8],
    kind: TextureKind,
    embed: bool,
    index: usize,
) {
    let data_uri = uri.is_some_and(|u| u.starts_with("data:"));

    if let (false, Some(uri), Some(output_path)) = (embed || data_uri, uri, sink.output_path) {
        let file = file_name(uri) + mime_extension(mime_type);
        let path = full_path(&decode_uri_string(&file), output_path);

        if write_file(&path, contents) {
            sink.json.push_str("\"uri\":\"");
            sink.json.push_str(&file);
            sink.json.push('"');
        } else {
            write_image_error(sink.json, "save", index, Some(uri), Some(path.as_str()));
        }
    } else {
        write_embedded_image(sink.json, sink.views, contents, mime_type, kind);
    }
}

/// Serializes one image: its name plus its data (pre-encoded, an external
/// reference, or read and re-embedded/saved).
#[allow(clippy::too_many_arguments)]
pub fn write_image(
    sink: &mut ImageSink,
    doc: &Document,
    image: &Image,
    info: &ImageInfo,
    encoded: Option<&[u8]>,
    index: usize,
    input_path: Option<&str>,
    settings: &Settings,
) {
    if let Some(name) = &image.name {
        if !name.is_empty() {
            sink.json.push_str("\"name\":\"");
            sink.json.push_str(name);
            sink.json.push_str("\",");
        }
    }

    if let Some(encoded) = encoded {
        let mime_type = if settings.texture_mode[info.kind as usize] == TextureMode::WebP {
            "image/webp"
        } else {
            "image/ktx2"
        };
        if encoded.starts_with(b"error") {
            let reason = String::from_utf8_lossy(encoded);
            write_image_error(
                sink.json,
                "encode",
                index,
                image.uri.as_deref(),
                Some(reason.as_ref()),
            );
        } else {
            write_image_data(
                sink,
                image.uri.as_deref(),
                mime_type,
                encoded,
                info.kind,
                settings.texture_embed,
                index,
            );
        }
        return;
    }

    let data_uri = image.uri.as_ref().is_some_and(|u| u.starts_with("data:"));
    if let Some(uri) = &image.uri {
        if !data_uri && settings.texture_ref {
            // Fast path: reference the image without reading it.
            sink.json.push_str("\"uri\":\"");
            sink.json.push_str(uri);
            sink.json.push('"');
            return;
        }
    }

    match read_image(doc, image, input_path) {
        Some((data, mime)) => write_image_data(
            sink,
            image.uri.as_deref(),
            &mime,
            &data,
            info.kind,
            settings.texture_embed,
            index,
        ),
        None => write_image_error(sink.json, "read", index, image.uri.as_deref(), None),
    }
}

/// Writes a texture: its sampler and image source, routing encoded images
/// through the KHR_texture_basisu / EXT_texture_webp extensions.
pub fn write_texture(
    json: &mut String,
    texture: &Texture,
    info: Option<&ImageInfo>,
    settings: &Settings,
) {
    if let Some(sampler) = texture.sampler {
        json.push_str("\"sampler\":");
        number(json, sampler);
    }

    if let Some(image) = texture.image {
        let encoded =
            info.is_some_and(|i| settings.texture_mode[i.kind as usize] != TextureMode::Raw);
        if encoded {
            let kind = info.unwrap().kind as usize;
            let texture_ext = if settings.texture_mode[kind] == TextureMode::WebP {
                "EXT_texture_webp"
            } else {
                "KHR_texture_basisu"
            };
            comma(json);
            json.push_str("\"extensions\":{\"");
            json.push_str(texture_ext);
            json.push_str("\":{\"source\":");
            number(json, image);
            json.push_str("}}");
            // The encoded image replaces any input Basis image.
            return;
        }

        comma(json);
        json.push_str("\"source\":");
        number(json, image);
    }

    if let Some(basisu) = texture.basisu_image {
        comma(json);
        json.push_str("\"extensions\":{\"KHR_texture_basisu\":{\"source\":");
        number(json, basisu);
        json.push_str("}}");
    } else if let Some(webp) = texture.webp_image {
        comma(json);
        json.push_str("\"extensions\":{\"EXT_texture_webp\":{\"source\":");
        number(json, webp);
        json.push_str("}}");
    }
}

/// Writes a sampler's non-default filter and wrap fields.
pub fn write_sampler(json: &mut String, sampler: &Sampler) {
    if sampler.mag_filter != 0 {
        comma(json);
        json.push_str("\"magFilter\":");
        number(json, sampler.mag_filter as usize);
    }
    if sampler.min_filter != 0 {
        comma(json);
        json.push_str("\"minFilter\":");
        number(json, sampler.min_filter as usize);
    }
    if sampler.wrap_s != 10497 {
        comma(json);
        json.push_str("\"wrapS\":");
        number(json, sampler.wrap_s as usize);
    }
    if sampler.wrap_t != 10497 {
        comma(json);
        json.push_str("\"wrapT\":");
        number(json, sampler.wrap_t as usize);
    }
}

/// Writes a camera object (perspective or orthographic).
pub fn write_camera(json: &mut String, camera: &Camera) {
    comma(json);
    json.push('{');

    match camera.ty {
        CameraType::Perspective => {
            let p = &camera.perspective;
            json.push_str("\"type\":\"perspective\",\"perspective\":{\"yfov\":");
            float(json, p.yfov);
            json.push_str(",\"znear\":");
            float(json, p.znear);
            if p.aspect_ratio != 0.0 {
                json.push_str(",\"aspectRatio\":");
                float(json, p.aspect_ratio);
            }
            if p.zfar != 0.0 {
                json.push_str(",\"zfar\":");
                float(json, p.zfar);
            }
            json.push('}');
        }
        CameraType::Orthographic => {
            let o = &camera.orthographic;
            json.push_str("\"type\":\"orthographic\",\"orthographic\":{\"xmag\":");
            float(json, o.xmag);
            json.push_str(",\"ymag\":");
            float(json, o.ymag);
            json.push_str(",\"znear\":");
            float(json, o.znear);
            json.push_str(",\"zfar\":");
            float(json, o.zfar);
            json.push('}');
        }
        // Unknown camera types are skipped.
        _ => {}
    }

    json.push('}');
}

/// Writes a punctual light, defaulting the spot outer cone angle to pi/4.
pub fn write_light(json: &mut String, light: &Light) {
    comma(json);
    json.push_str("{\"type\":\"");
    json.push_str(light_type(light.ty));
    json.push('"');

    if light
        .color
        .iter()
        .zip(&[1.0f32, 1.0, 1.0])
        .any(|(a, b)| a.to_bits() != b.to_bits())
    {
        comma(json);
        json.push_str("\"color\":");
        floats(json, &light.color);
    }
    if light.intensity != 1.0 {
        comma(json);
        json.push_str("\"intensity\":");
        float(json, light.intensity);
    }
    if light.range != 0.0 {
        comma(json);
        json.push_str("\"range\":");
        float(json, light.range);
    }
    if light.ty == LightType::Spot {
        comma(json);
        json.push_str("\"spot\":{\"innerConeAngle\":");
        float(json, light.spot_inner_cone_angle);
        json.push_str(",\"outerConeAngle\":");
        // glTF's default spot outer cone angle is pi/4, used when it is unset (0.0).
        let outer = if light.spot_outer_cone_angle == 0.0 {
            std::f32::consts::FRAC_PI_4
        } else {
            light.spot_outer_cone_angle
        };
        float(json, outer);
        json.push('}');
    }

    json.push('}');
}

/// The mutable output sinks and quantization context threaded through geometry
/// serialization: the accumulating buffer views, the accessor JSON, the running
/// accessor counter, and the position/texture quantization plus settings.
pub struct MeshGeom<'a> {
    /// Buffer views being accumulated.
    pub views: &'a mut Vec<BufferView>,
    /// Accessor JSON being built.
    pub accessors: &'a mut String,
    /// Next accessor index to assign.
    pub accr_offset: &'a mut usize,
    /// Position quantization.
    pub qp: &'a QuantizationPosition,
    /// Texture quantization.
    pub qt: &'a QuantizationTexture,
    /// Output settings.
    pub settings: &'a Settings,
}

/// Writes the accessor for one attribute stream, including quantized min/max
/// bounds for positions.
fn write_primitive_accessor(
    accessors: &mut String,
    stream: &Stream,
    view: usize,
    offset: usize,
    format: &StreamFormat,
    qp: &QuantizationPosition,
    settings: &Settings,
) {
    comma(accessors);
    if stream.ty == AttributeType::Position {
        let (min, max) = get_position_bounds(stream, qp, settings);
        write_accessor(
            accessors,
            view,
            offset,
            *format,
            stream.data.len(),
            Some((&min, &max)),
        );
    } else {
        write_accessor(accessors, view, offset, *format, stream.data.len(), None);
    }
}

/// Writes a `"SEMANTIC_n":accessor` attribute entry.
fn write_primitive_attribute(json: &mut String, stream: &Stream, accessor: usize) {
    comma(json);
    json.push('"');
    if let Some(name) = &stream.custom_name {
        json.push_str(name);
    } else {
        json.push_str(attribute_type(stream.ty));
        if stream.ty != AttributeType::Position
            && stream.ty != AttributeType::Normal
            && stream.ty != AttributeType::Tangent
        {
            json.push('_');
            number(json, stream.index as usize);
        }
    }
    json.push_str("\":");
    number(json, accessor);
}

/// Encodes each attribute stream of one morph target into a shared interleaved
/// buffer view, emitting its accessors and attribute entries.
fn write_mesh_attributes_interleaved(
    json: &mut String,
    geom: &mut MeshGeom,
    mesh: &Mesh,
    target: i32,
) {
    struct Attribute {
        stream_idx: usize,
        format: StreamFormat,
        data: Vec<u8>,
    }

    let mut attributes: Vec<Attribute> = Vec::new();
    let mut stride = 0;

    for (j, stream) in mesh.streams.iter().enumerate() {
        if stream.target != target {
            continue;
        }
        let mut data = Vec::new();
        let format = write_vertex_stream(&mut data, stream, geom.qp, geom.qt, geom.settings, false);
        debug_assert!(format.filter == Filter::None);
        stride += format.stride;
        attributes.push(Attribute {
            stream_idx: j,
            format,
            data,
        });
    }

    let compression = if geom.settings.compress {
        Compression::Attribute
    } else {
        Compression::None
    };
    let view = get_buffer_view(
        geom.views,
        BufferViewKind::Vertex,
        Filter::None,
        compression,
        stride,
        0,
    );
    let mut offset = geom.views[view].data.len();
    let base = offset;
    let vertex_count = mesh.streams[0].data.len();

    geom.views[view]
        .data
        .resize(base + stride * vertex_count, 0);

    let mut write_offset = base;
    for i in 0..vertex_count {
        for attr in &attributes {
            let s = attr.format.stride;
            geom.views[view].data[write_offset..write_offset + s]
                .copy_from_slice(&attr.data[i * s..i * s + s]);
            write_offset += s;
        }
    }

    for attr in &attributes {
        let stream = &mesh.streams[attr.stream_idx];
        write_primitive_accessor(
            geom.accessors,
            stream,
            view,
            offset,
            &attr.format,
            geom.qp,
            geom.settings,
        );
        let vertex_accr = *geom.accr_offset;
        *geom.accr_offset += 1;
        write_primitive_attribute(json, stream, vertex_accr);
        offset += attr.format.stride;
    }
}

/// Encodes each attribute stream of one morph target into its own buffer view,
/// emitting accessors and attribute entries.
pub fn write_mesh_attributes(json: &mut String, geom: &mut MeshGeom, mesh: &Mesh, target: i32) {
    if geom.settings.mesh_interleaved {
        return write_mesh_attributes_interleaved(json, geom, mesh, target);
    }

    let mut scratch = Vec::new();
    for stream in &mesh.streams {
        if stream.target != target {
            continue;
        }
        scratch.clear();
        let format =
            write_vertex_stream(&mut scratch, stream, geom.qp, geom.qt, geom.settings, true);
        let compression = if geom.settings.compress {
            Compression::Attribute
        } else {
            Compression::None
        };
        let view = get_buffer_view(
            geom.views,
            BufferViewKind::Vertex,
            format.filter,
            compression,
            format.stride,
            stream.ty as i32,
        );
        let offset = geom.views[view].data.len();
        geom.views[view].data.extend_from_slice(&scratch);

        write_primitive_accessor(
            geom.accessors,
            stream,
            view,
            offset,
            &format,
            geom.qp,
            geom.settings,
        );
        let vertex_accr = *geom.accr_offset;
        *geom.accr_offset += 1;
        write_primitive_attribute(json, stream, vertex_accr);
    }
}

/// Encodes the index buffer into a buffer view, emits its accessor, and returns
/// the accessor index.
pub fn write_mesh_indices(geom: &mut MeshGeom, indices: &[u32], ty: PrimitiveType) -> usize {
    let mut scratch = Vec::new();
    let format = write_index_stream(&mut scratch, indices);
    let compression = if geom.settings.compress {
        if ty == PrimitiveType::Triangles {
            Compression::Index
        } else {
            Compression::IndexSequence
        }
    } else {
        Compression::None
    };

    let view = get_buffer_view(
        geom.views,
        BufferViewKind::Index,
        Filter::None,
        compression,
        format.stride,
        0,
    );
    let offset = geom.views[view].data.len();
    geom.views[view].data.extend_from_slice(&scratch);

    comma(geom.accessors);
    write_accessor(geom.accessors, view, offset, format, indices.len(), None);

    let index_accr = *geom.accr_offset;
    *geom.accr_offset += 1;
    index_accr
}

/// Writes one primitive's geometry: attributes, optional mode, morph targets,
/// and indices.
pub fn write_mesh_geometry(json: &mut String, geom: &mut MeshGeom, mesh: &Mesh) {
    json.push_str("{\"attributes\":{");
    write_mesh_attributes(json, geom, mesh, 0);
    json.push('}');

    if mesh.ty != PrimitiveType::Triangles {
        json.push_str(",\"mode\":");
        number(
            json,
            (mesh.ty as i32 - PrimitiveType::Points as i32) as usize,
        );
    }

    if mesh.targets != 0 {
        json.push_str(",\"targets\":[");
        for j in 0..mesh.targets {
            comma(json);
            json.push('{');
            write_mesh_attributes(json, geom, mesh, (1 + j) as i32);
            json.push('}');
        }
        json.push(']');
    }

    if !mesh.indices.is_empty() {
        let index_accr = write_mesh_indices(geom, &mesh.indices, mesh.ty);
        json.push_str(",\"indices\":");
        number(json, index_accr);
    }
}

/// Writes a texture reference (index, texcoord, optional scale, and a
/// KHR_texture_transform that folds in any texture quantization of the UVs).
pub fn write_texture_info(
    json: &mut String,
    view: &TextureView,
    qt: Option<&QuantizationTexture>,
    textures: &[TextureInfo],
    scale: Option<&str>,
) {
    let mut needs_transform = false;
    let mut transform = TextureTransform {
        scale: [1.0, 1.0],
        ..Default::default()
    };

    if view.has_transform && is_valid_transform(&view.transform) {
        transform = view.transform.clone();
        needs_transform = true;
    }

    if let Some(qt) = qt {
        transform.offset[0] += qt.offset[0];
        transform.offset[1] += qt.offset[1];
        let denom = ((1i32 << qt.bits) - 1) as f32;
        let norm = if qt.normalized { 65535.0 } else { 1.0 };
        transform.scale[0] *= qt.scale[0] / denom * norm;
        transform.scale[1] *= qt.scale[1] / denom * norm;
        needs_transform = true;
    }

    json.push_str("{\"index\":");
    number(json, textures[view.texture.unwrap()].remap as usize);
    if view.texcoord != 0 {
        json.push_str(",\"texCoord\":");
        number(json, view.texcoord as usize);
    }
    if let Some(scale_name) = scale {
        if view.scale != 1.0 {
            json.push_str(",\"");
            json.push_str(scale_name);
            json.push_str("\":");
            float(json, view.scale);
        }
    }
    if needs_transform {
        json.push_str(",\"extensions\":{\"KHR_texture_transform\":{\"offset\":");
        floats(json, &transform.offset);
        json.push_str(",\"scale\":");
        floats(json, &transform.scale);
        if transform.rotation != 0.0 {
            json.push_str(",\"rotation\":");
            float(json, transform.rotation);
        }
        json.push_str("}}");
    }
    json.push('}');
}

/// Appends a `"key":<texture info>` member for a present texture view.
fn texture_member(
    json: &mut String,
    key: &str,
    view: &TextureView,
    qt: Option<&QuantizationTexture>,
    textures: &[TextureInfo],
    scale: Option<&str>,
) {
    if view.texture.is_some() {
        comma(json);
        json.push('"');
        json.push_str(key);
        json.push_str("\":");
        write_texture_info(json, view, qt, textures, scale);
    }
}

/// Appends a `"key":<value>` scalar member when it departs from `default`.
fn scalar_member(json: &mut String, key: &str, value: f32, default: f32) {
    if value != default {
        comma(json);
        json.push('"');
        json.push_str(key);
        json.push_str("\":");
        float(json, value);
    }
}

/// Appends a `"key":[...]` factor member when it differs from `default`.
fn factor_member(json: &mut String, key: &str, value: &[f32], default: &[f32]) {
    if ne_bits(value, default) {
        comma(json);
        json.push('"');
        json.push_str(key);
        json.push_str("\":");
        floats(json, value);
    }
}

/// Writes the core `pbrMetallicRoughness` block: its factors and textures.
fn write_pbr_metallic_roughness(
    json: &mut String,
    pbr: &PbrMetallicRoughness,
    qt: Option<&QuantizationTexture>,
    textures: &[TextureInfo],
) {
    comma(json);
    json.push_str("\"pbrMetallicRoughness\":{");
    factor_member(json, "baseColorFactor", &pbr.base_color_factor, &WHITE4);
    texture_member(
        json,
        "baseColorTexture",
        &pbr.base_color_texture,
        qt,
        textures,
        None,
    );
    scalar_member(json, "metallicFactor", pbr.metallic_factor, 1.0);
    scalar_member(json, "roughnessFactor", pbr.roughness_factor, 1.0);
    texture_member(
        json,
        "metallicRoughnessTexture",
        &pbr.metallic_roughness_texture,
        qt,
        textures,
        None,
    );
    json.push('}');
}

/// Writes the `KHR_materials_pbrSpecularGlossiness` extension block.
fn write_pbr_specular_glossiness(
    json: &mut String,
    pbr: &PbrSpecularGlossiness,
    qt: Option<&QuantizationTexture>,
    textures: &[TextureInfo],
) {
    comma(json);
    json.push_str("\"KHR_materials_pbrSpecularGlossiness\":{");
    texture_member(
        json,
        "diffuseTexture",
        &pbr.diffuse_texture,
        qt,
        textures,
        None,
    );
    texture_member(
        json,
        "specularGlossinessTexture",
        &pbr.specular_glossiness_texture,
        qt,
        textures,
        None,
    );
    factor_member(json, "diffuseFactor", &pbr.diffuse_factor, &WHITE4);
    factor_member(json, "specularFactor", &pbr.specular_factor, &WHITE3);
    scalar_member(json, "glossinessFactor", pbr.glossiness_factor, 1.0);
    json.push('}');
}

/// Writes the `KHR_materials_clearcoat` extension block.
fn write_clearcoat(
    json: &mut String,
    cc: &Clearcoat,
    qt: Option<&QuantizationTexture>,
    textures: &[TextureInfo],
) {
    comma(json);
    json.push_str("\"KHR_materials_clearcoat\":{");
    texture_member(
        json,
        "clearcoatTexture",
        &cc.clearcoat_texture,
        qt,
        textures,
        None,
    );
    texture_member(
        json,
        "clearcoatRoughnessTexture",
        &cc.clearcoat_roughness_texture,
        qt,
        textures,
        None,
    );
    texture_member(
        json,
        "clearcoatNormalTexture",
        &cc.clearcoat_normal_texture,
        qt,
        textures,
        Some("scale"),
    );
    scalar_member(json, "clearcoatFactor", cc.clearcoat_factor, 0.0);
    scalar_member(
        json,
        "clearcoatRoughnessFactor",
        cc.clearcoat_roughness_factor,
        0.0,
    );
    json.push('}');
}

/// Writes the `KHR_materials_transmission` extension block.
fn write_transmission(
    json: &mut String,
    tm: &Transmission,
    qt: Option<&QuantizationTexture>,
    textures: &[TextureInfo],
) {
    comma(json);
    json.push_str("\"KHR_materials_transmission\":{");
    texture_member(
        json,
        "transmissionTexture",
        &tm.transmission_texture,
        qt,
        textures,
        None,
    );
    scalar_member(json, "transmissionFactor", tm.transmission_factor, 0.0);
    json.push('}');
}

/// Writes the `KHR_materials_ior` extension block.
fn write_ior(json: &mut String, tm: &Ior) {
    comma(json);
    json.push_str("\"KHR_materials_ior\":{\"ior\":");
    float(json, tm.ior);
    json.push('}');
}

/// Writes the `KHR_materials_specular` extension block.
fn write_specular(
    json: &mut String,
    tm: &Specular,
    qt: Option<&QuantizationTexture>,
    textures: &[TextureInfo],
) {
    comma(json);
    json.push_str("\"KHR_materials_specular\":{");
    texture_member(
        json,
        "specularTexture",
        &tm.specular_texture,
        qt,
        textures,
        None,
    );
    texture_member(
        json,
        "specularColorTexture",
        &tm.specular_color_texture,
        qt,
        textures,
        None,
    );
    scalar_member(json, "specularFactor", tm.specular_factor, 1.0);
    factor_member(
        json,
        "specularColorFactor",
        &tm.specular_color_factor,
        &WHITE3,
    );
    json.push('}');
}

/// Writes the `KHR_materials_sheen` extension block.
fn write_sheen(
    json: &mut String,
    tm: &Sheen,
    qt: Option<&QuantizationTexture>,
    textures: &[TextureInfo],
) {
    comma(json);
    json.push_str("\"KHR_materials_sheen\":{");
    texture_member(
        json,
        "sheenColorTexture",
        &tm.sheen_color_texture,
        qt,
        textures,
        None,
    );
    texture_member(
        json,
        "sheenRoughnessTexture",
        &tm.sheen_roughness_texture,
        qt,
        textures,
        None,
    );
    factor_member(json, "sheenColorFactor", &tm.sheen_color_factor, &BLACK3);
    scalar_member(json, "sheenRoughnessFactor", tm.sheen_roughness_factor, 0.0);
    json.push('}');
}

/// Writes the `KHR_materials_volume` extension block, rescaling thickness by
/// the position quantization.
fn write_volume(
    json: &mut String,
    tm: &Volume,
    qp: Option<&QuantizationPosition>,
    qt: Option<&QuantizationTexture>,
    textures: &[TextureInfo],
) {
    comma(json);
    json.push_str("\"KHR_materials_volume\":{");
    texture_member(
        json,
        "thicknessTexture",
        &tm.thickness_texture,
        qt,
        textures,
        None,
    );
    if tm.thickness_factor != 0.0 {
        // Thickness is in mesh space, rescaled by position quantization.
        comma(json);
        json.push_str("\"thicknessFactor\":");
        float(json, tm.thickness_factor / qp.map_or(1.0, |q| q.node_scale));
    }
    factor_member(json, "attenuationColor", &tm.attenuation_color, &WHITE3);
    scalar_member(
        json,
        "attenuationDistance",
        tm.attenuation_distance,
        f32::MAX,
    );
    json.push('}');
}

/// Writes the `KHR_materials_emissive_strength` extension block.
fn write_emissive_strength(json: &mut String, tm: &EmissiveStrength) {
    comma(json);
    json.push_str("\"KHR_materials_emissive_strength\":{");
    scalar_member(json, "emissiveStrength", tm.emissive_strength, 1.0);
    json.push('}');
}

/// Writes the `KHR_materials_iridescence` extension block.
fn write_iridescence(
    json: &mut String,
    tm: &Iridescence,
    qt: Option<&QuantizationTexture>,
    textures: &[TextureInfo],
) {
    comma(json);
    json.push_str("\"KHR_materials_iridescence\":{");
    scalar_member(json, "iridescenceFactor", tm.iridescence_factor, 0.0);
    texture_member(
        json,
        "iridescenceTexture",
        &tm.iridescence_texture,
        qt,
        textures,
        None,
    );
    scalar_member(json, "iridescenceIor", tm.iridescence_ior, 1.3);
    scalar_member(
        json,
        "iridescenceThicknessMinimum",
        tm.iridescence_thickness_min,
        100.0,
    );
    scalar_member(
        json,
        "iridescenceThicknessMaximum",
        tm.iridescence_thickness_max,
        400.0,
    );
    texture_member(
        json,
        "iridescenceThicknessTexture",
        &tm.iridescence_thickness_texture,
        qt,
        textures,
        None,
    );
    json.push('}');
}

/// Writes the `KHR_materials_anisotropy` extension block.
fn write_anisotropy(
    json: &mut String,
    tm: &Anisotropy,
    qt: Option<&QuantizationTexture>,
    textures: &[TextureInfo],
) {
    comma(json);
    json.push_str("\"KHR_materials_anisotropy\":{");
    scalar_member(json, "anisotropyStrength", tm.anisotropy_strength, 0.0);
    scalar_member(json, "anisotropyRotation", tm.anisotropy_rotation, 0.0);
    texture_member(
        json,
        "anisotropyTexture",
        &tm.anisotropy_texture,
        qt,
        textures,
        None,
    );
    json.push('}');
}

/// Writes the `KHR_materials_dispersion` extension block.
fn write_dispersion(json: &mut String, tm: &Dispersion) {
    comma(json);
    json.push_str("\"KHR_materials_dispersion\":{\"dispersion\":");
    float(json, tm.dispersion);
    json.push('}');
}

/// Writes the `KHR_materials_diffuse_transmission` extension block.
fn write_diffuse_transmission(
    json: &mut String,
    tm: &DiffuseTransmission,
    qt: Option<&QuantizationTexture>,
    textures: &[TextureInfo],
) {
    comma(json);
    json.push_str("\"KHR_materials_diffuse_transmission\":{");
    scalar_member(
        json,
        "diffuseTransmissionFactor",
        tm.diffuse_transmission_factor,
        0.0,
    );
    texture_member(
        json,
        "diffuseTransmissionTexture",
        &tm.diffuse_transmission_texture,
        qt,
        textures,
        None,
    );
    factor_member(
        json,
        "diffuseTransmissionColorFactor",
        &tm.diffuse_transmission_color_factor,
        &WHITE3,
    );
    texture_member(
        json,
        "diffuseTransmissionColorTexture",
        &tm.diffuse_transmission_color_texture,
        qt,
        textures,
        None,
    );
    json.push('}');
}

/// Serializes a material: its core PBR fields plus every present extension block.
pub fn write_material(
    json: &mut String,
    material: &Material,
    qp: Option<&QuantizationPosition>,
    qt: Option<&QuantizationTexture>,
    textures: &[TextureInfo],
) {
    if let Some(name) = &material.name {
        if !name.is_empty() {
            comma(json);
            json.push_str("\"name\":\"");
            json.push_str(name);
            json.push('"');
        }
    }

    if material.has_pbr_metallic_roughness {
        write_pbr_metallic_roughness(json, &material.pbr_metallic_roughness, qt, textures);
    }

    texture_member(
        json,
        "normalTexture",
        &material.normal_texture,
        qt,
        textures,
        Some("scale"),
    );
    texture_member(
        json,
        "occlusionTexture",
        &material.occlusion_texture,
        qt,
        textures,
        Some("strength"),
    );
    texture_member(
        json,
        "emissiveTexture",
        &material.emissive_texture,
        qt,
        textures,
        None,
    );

    factor_member(json, "emissiveFactor", &material.emissive_factor, &BLACK3);

    if material.alpha_mode != AlphaMode::Opaque {
        comma(json);
        json.push_str("\"alphaMode\":\"");
        json.push_str(alpha_mode(material.alpha_mode));
        json.push('"');
    }
    scalar_member(json, "alphaCutoff", material.alpha_cutoff, 0.5);
    if material.double_sided {
        comma(json);
        json.push_str("\"doubleSided\":true");
    }

    let has_extension = material.has_pbr_specular_glossiness
        || material.has_clearcoat
        || material.has_transmission
        || material.has_ior
        || material.has_specular
        || material.has_sheen
        || material.has_volume
        || material.has_emissive_strength
        || material.has_iridescence
        || material.has_anisotropy
        || material.has_dispersion
        || material.has_diffuse_transmission
        || material.unlit;

    if has_extension {
        comma(json);
        json.push_str("\"extensions\":{");

        if material.has_pbr_specular_glossiness {
            write_pbr_specular_glossiness(json, &material.pbr_specular_glossiness, qt, textures);
        }
        if material.has_clearcoat {
            write_clearcoat(json, &material.clearcoat, qt, textures);
        }
        if material.has_transmission {
            write_transmission(json, &material.transmission, qt, textures);
        }
        if material.has_ior {
            write_ior(json, &material.ior);
        }
        if material.has_specular {
            write_specular(json, &material.specular, qt, textures);
        }
        if material.has_sheen {
            write_sheen(json, &material.sheen, qt, textures);
        }
        if material.has_volume {
            write_volume(json, &material.volume, qp, qt, textures);
        }
        if material.has_emissive_strength {
            write_emissive_strength(json, &material.emissive_strength);
        }
        if material.has_iridescence {
            write_iridescence(json, &material.iridescence, qt, textures);
        }
        if material.has_anisotropy {
            write_anisotropy(json, &material.anisotropy, qt, textures);
        }
        if material.has_dispersion {
            write_dispersion(json, &material.dispersion);
        }
        if material.has_diffuse_transmission {
            write_diffuse_transmission(json, &material.diffuse_transmission, qt, textures);
        }
        if material.unlit {
            comma(json);
            json.push_str("\"KHR_materials_unlit\":{}");
        }

        json.push('}');
    }
}

/// Finds an existing buffer view matching the key (when `variant >= 0`) or
/// appends a new one, returning its index.
pub fn get_buffer_view(
    views: &mut Vec<BufferView>,
    kind: BufferViewKind,
    filter: Filter,
    compression: Compression,
    stride: usize,
    variant: i32,
) -> usize {
    if variant >= 0 {
        for (i, v) in views.iter().enumerate() {
            if v.kind == kind
                && v.filter == filter
                && v.compression == compression
                && v.stride == stride
                && v.variant == variant
            {
                return i;
            }
        }
    }

    views.push(BufferView {
        kind,
        filter,
        compression,
        stride,
        variant,
        ..Default::default()
    });
    views.len() - 1
}

/// The layout of one buffer view to serialize: where its (optionally compressed)
/// bytes live and how they are decoded.
pub struct BufferViewWrite<'a> {
    /// Data classification.
    pub kind: BufferViewKind,
    /// Decode filter.
    pub filter: Filter,
    /// Element count.
    pub count: usize,
    /// Byte stride per element.
    pub stride: usize,
    /// Offset of the uncompressed bytes.
    pub bin_offset: usize,
    /// Length of the uncompressed bytes.
    pub bin_size: usize,
    /// Compression codec.
    pub compression: Compression,
    /// Offset of the compressed bytes.
    pub compressed_offset: usize,
    /// Length of the compressed bytes.
    pub compressed_size: usize,
    /// The EXT_meshopt_compression extension name.
    pub meshopt_ext: &'a str,
}

/// Writes one buffer view object, including the EXT_meshopt_compression
/// extension when the view is compressed.
pub fn write_buffer_view(json: &mut String, v: &BufferViewWrite) {
    // Compressed data lives in buffer 0, uncompressed fallback in buffer 1.
    let buffer = if v.compression != Compression::None {
        1
    } else {
        0
    };

    json.push_str("{\"buffer\":");
    number(json, buffer);
    json.push_str(",\"byteOffset\":");
    number(json, v.bin_offset);
    json.push_str(",\"byteLength\":");
    number(json, v.bin_size);

    if v.kind == BufferViewKind::Vertex {
        json.push_str(",\"byteStride\":");
        number(json, v.stride);
    }
    if v.kind == BufferViewKind::Vertex || v.kind == BufferViewKind::Index {
        json.push_str(",\"target\":");
        json.push_str(if v.kind == BufferViewKind::Vertex {
            "34962"
        } else {
            "34963"
        });
    }

    if v.compression != Compression::None {
        json.push_str(",\"extensions\":{\"");
        json.push_str(v.meshopt_ext);
        json.push_str("\":{\"buffer\":0,\"byteOffset\":");
        number(json, v.compressed_offset);
        json.push_str(",\"byteLength\":");
        number(json, v.compressed_size);
        json.push_str(",\"byteStride\":");
        number(json, v.stride);
        json.push_str(",\"mode\":\"");
        json.push_str(compression_mode(v.compression));
        json.push('"');
        if v.filter != Filter::None {
            json.push_str(",\"filter\":\"");
            json.push_str(compression_filter(v.filter));
            json.push('"');
        }
        json.push_str(",\"count\":");
        number(json, v.count);
        json.push_str("}}");
    }

    json.push('}');
}

/// The output sinks for accessor-accumulating writers: buffer views, the
/// accessor JSON, the running accessor counter, and the output settings.
pub struct AccessorWriter<'a> {
    /// Buffer views being accumulated.
    pub views: &'a mut Vec<BufferView>,
    /// Accessor JSON being built.
    pub accessors: &'a mut String,
    /// Next accessor index to assign.
    pub accr_offset: &'a mut usize,
    /// Output settings.
    pub settings: &'a Settings,
}

/// Writes a scalar time accessor, returning its index.
fn write_animation_time(aw: &mut AccessorWriter, time: &[f32]) -> usize {
    let mut scratch = Vec::new();
    let format = write_time_stream(&mut scratch, time);
    let compression = if aw.settings.compress {
        Compression::Attribute
    } else {
        Compression::None
    };

    let view = get_buffer_view(
        aw.views,
        BufferViewKind::Time,
        Filter::None,
        compression,
        format.stride,
        0,
    );
    let offset = aw.views[view].data.len();
    aw.views[view].data.extend_from_slice(&scratch);

    comma(aw.accessors);
    let min = [time[0]];
    let max = [*time.last().unwrap()];
    write_accessor(
        aw.accessors,
        view,
        offset,
        StreamFormat {
            ty: Type::Scalar,
            ..format
        },
        time.len(),
        Some((&min, &max)),
    );

    let accr = *aw.accr_offset;
    *aw.accr_offset += 1;
    accr
}

/// Writes a regularly spaced time accessor (`mint + j*period`).
fn write_animation_time_range(
    aw: &mut AccessorWriter,
    mint: f32,
    frames: i32,
    period: f32,
) -> usize {
    let time: Vec<f32> = (0..frames).map(|j| mint + j as f32 * period).collect();
    write_animation_time(aw, &time)
}

/// Writes the skin's inverse-bind-matrix accessor (mat4 per joint), folding in
/// position quantization, returning its index.
pub fn write_joint_bind_matrices(
    aw: &mut AccessorWriter,
    doc: &Document,
    skin: &Skin,
    qp: &QuantizationPosition,
) -> usize {
    let mut scratch = Vec::new();

    for j in 0..skin.joints.len() {
        let mut transform = [
            1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];

        if let Some(ibm) = skin.inverse_bind_matrices {
            accessor_read_float(
                &doc.accessors[ibm],
                &doc.buffer_views,
                &doc.buffers,
                j,
                &mut transform,
            );
        }

        if aw.settings.quantize && !aw.settings.pos_float {
            // Offset applies first (rotated by the bind matrix), then node scale.
            transform[12] += qp.offset[0] * transform[0]
                + qp.offset[1] * transform[4]
                + qp.offset[2] * transform[8];
            transform[13] += qp.offset[0] * transform[1]
                + qp.offset[1] * transform[5]
                + qp.offset[2] * transform[9];
            transform[14] += qp.offset[0] * transform[2]
                + qp.offset[1] * transform[6]
                + qp.offset[2] * transform[10];
            for slot in &mut transform[..12] {
                *slot *= qp.node_scale;
            }
        }

        for v in transform {
            scratch.extend_from_slice(&v.to_le_bytes());
        }
    }

    let compression = if aw.settings.compress {
        Compression::Attribute
    } else {
        Compression::None
    };
    let view = get_buffer_view(
        aw.views,
        BufferViewKind::Skin,
        Filter::None,
        compression,
        64,
        0,
    );
    let offset = aw.views[view].data.len();
    aw.views[view].data.extend_from_slice(&scratch);

    comma(aw.accessors);
    let format = StreamFormat {
        ty: Type::Mat4,
        component_type: ComponentType::R32f,
        ..StreamFormat::default()
    };
    write_accessor(aw.accessors, view, offset, format, skin.joints.len(), None);

    let accr = *aw.accr_offset;
    *aw.accr_offset += 1;
    accr
}

/// Writes one GPU-instancing attribute accessor from per-instance keyframe data.
fn write_instance_data(aw: &mut AccessorWriter, ty: AnimationPathType, data: &[Attr]) {
    let compression = if aw.settings.compress {
        Compression::Attribute
    } else {
        Compression::None
    };
    let mut scratch = Vec::new();
    let format = write_keyframe_stream(&mut scratch, ty, data, aw.settings, false);

    let view = get_buffer_view(
        aw.views,
        BufferViewKind::Instance,
        format.filter,
        compression,
        format.stride,
        ty as i32,
    );
    let offset = aw.views[view].data.len();
    aw.views[view].data.extend_from_slice(&scratch);

    comma(aw.accessors);
    write_accessor(aw.accessors, view, offset, format, data.len(), None);
}

/// Writes GPU-instancing translation/rotation/scale (and optional color)
/// accessors from a mesh's instances, returning the first accessor index.
pub fn write_instances(
    aw: &mut AccessorWriter,
    instances: &[Instance],
    qp: &QuantizationPosition,
    has_color: bool,
) -> usize {
    let mut position = vec![Attr::default(); instances.len()];
    let mut rotation = vec![Attr::default(); instances.len()];
    let mut scale = vec![Attr::default(); instances.len()];
    let mut color = if has_color {
        vec![Attr::default(); instances.len()]
    } else {
        Vec::new()
    };

    for (i, instance) in instances.iter().enumerate() {
        let (t, r, s) = decompose_transform(&instance.transform);
        position[i].f[..3].copy_from_slice(&t);
        rotation[i].f = r;
        scale[i].f[..3].copy_from_slice(&s);

        if aw.settings.quantize && !aw.settings.pos_float {
            let m = &instance.transform;
            position[i].f[0] += qp.offset[0] * m[0] + qp.offset[1] * m[4] + qp.offset[2] * m[8];
            position[i].f[1] += qp.offset[0] * m[1] + qp.offset[1] * m[5] + qp.offset[2] * m[9];
            position[i].f[2] += qp.offset[0] * m[2] + qp.offset[1] * m[6] + qp.offset[2] * m[10];
            scale[i].f[0] *= qp.node_scale;
            scale[i].f[1] *= qp.node_scale;
            scale[i].f[2] *= qp.node_scale;
        }

        if has_color {
            color[i].f = instance.color;
        }
    }

    write_instance_data(aw, AnimationPathType::Translation, &position);
    write_instance_data(aw, AnimationPathType::Rotation, &rotation);
    write_instance_data(aw, AnimationPathType::Scale, &scale);

    let result = *aw.accr_offset;
    *aw.accr_offset += 3;

    if has_color {
        let compression = if aw.settings.compress {
            Compression::Attribute
        } else {
            Compression::None
        };
        let stream = Stream {
            ty: AttributeType::Color,
            index: 0,
            target: 0,
            custom_name: None,
            data: color,
        };
        let mut scratch = Vec::new();
        let format = write_vertex_stream(
            &mut scratch,
            &stream,
            &QuantizationPosition::default(),
            &QuantizationTexture::default(),
            aw.settings,
            true,
        );

        let view = get_buffer_view(
            aw.views,
            BufferViewKind::Instance,
            format.filter,
            compression,
            format.stride,
            0,
        );
        let offset = aw.views[view].data.len();
        aw.views[view].data.extend_from_slice(&scratch);

        comma(aw.accessors);
        write_accessor(aw.accessors, view, offset, format, instances.len(), None);
        *aw.accr_offset += 1;
    }

    result
}

/// Serializes one animation: filters out non-moving tracks, writes the shared
/// time accessors (full timeline, single pose, and 2-frame range as needed),
/// then per-track keyframe accessors, samplers, and channels.
pub fn write_animation(
    json: &mut String,
    aw: &mut AccessorWriter,
    animation: &Animation,
    nodes: &[NodeInfo],
) {
    let tracks: Vec<&Track> = animation
        .tracks
        .iter()
        .filter(|track| {
            let ni = &nodes[track.node];
            ni.keep
                && (aw.settings.anim_const
                    || (ni.animated_path_mask & (1u32 << track.path as u32)) != 0)
        })
        .collect();

    if tracks.is_empty() {
        return;
    }

    let mut needs_time = false;
    let mut needs_pose = false;
    for track in &tracks {
        needs_time = needs_time || (track.time.is_empty() && !track.constant);
        needs_pose = needs_pose || track.constant;
    }
    let needs_range = needs_pose && !needs_time && animation.frames > 1;
    needs_pose = needs_pose && !(needs_range && tracks.len() == 1);

    let animation_period = 1.0 / aw.settings.anim_freq as f32;
    let animation_length = (animation.frames - 1) as f32 * animation_period;

    let time_accr = if needs_time {
        write_animation_time_range(aw, animation.start, animation.frames, animation_period)
    } else {
        0
    };
    let pose_accr = if needs_pose {
        write_animation_time_range(aw, animation.start, 1, 0.0)
    } else {
        0
    };
    let range_accr = if needs_range {
        write_animation_time_range(aw, animation.start, 2, animation_length)
    } else {
        0
    };

    let mut json_samplers = String::new();
    let mut json_channels = String::new();
    let mut last_track_time_accr = 0;
    let mut last_track_time: Option<&[f32]> = None;

    for (j, track) in tracks.iter().enumerate() {
        let range = needs_range && j == 0;
        let range_size = if range { 2 } else { 1 };

        let mut track_time_accr = time_accr;
        if !track.time.is_empty() {
            // Reuse a time accessor between consecutive identical tracks.
            if last_track_time == Some(track.time.as_slice()) {
                track_time_accr = last_track_time_accr;
            } else {
                track_time_accr = write_animation_time(aw, &track.time);
                last_track_time_accr = track_time_accr;
                last_track_time = Some(track.time.as_slice());
            }
        }

        let mut scratch = Vec::new();
        let format = write_keyframe_stream(
            &mut scratch,
            track.path,
            &track.data,
            aw.settings,
            track.interpolation == InterpolationType::CubicSpline,
        );
        if range {
            let dup = scratch.clone();
            scratch.extend_from_slice(&dup);
        }

        let compression = if aw.settings.compress && track.path != AnimationPathType::Weights {
            Compression::Attribute
        } else {
            Compression::None
        };
        let view = get_buffer_view(
            aw.views,
            BufferViewKind::Keyframe,
            format.filter,
            compression,
            format.stride,
            track.path as i32,
        );
        let offset = aw.views[view].data.len();
        aw.views[view].data.extend_from_slice(&scratch);

        comma(aw.accessors);
        write_accessor(
            aw.accessors,
            view,
            offset,
            format,
            track.data.len() * range_size,
            None,
        );
        let data_accr = *aw.accr_offset;
        *aw.accr_offset += 1;

        comma(&mut json_samplers);
        json_samplers.push_str("{\"input\":");
        number(
            &mut json_samplers,
            if range {
                range_accr
            } else if track.constant {
                pose_accr
            } else {
                track_time_accr
            },
        );
        json_samplers.push_str(",\"output\":");
        number(&mut json_samplers, data_accr);
        if track.interpolation != InterpolationType::Linear {
            json_samplers.push_str(",\"interpolation\":\"");
            json_samplers.push_str(interpolation_type(track.interpolation));
            json_samplers.push('"');
        }
        json_samplers.push('}');

        let tni = &nodes[track.node];
        let mut target_node = tni.remap as usize;
        // Morph-weight animation may need to follow the mesh onto a mesh node.
        if track.path == AnimationPathType::Weights && tni.mesh_nodes.len() == 1 {
            target_node = tni.mesh_nodes[0];
        }

        comma(&mut json_channels);
        json_channels.push_str("{\"sampler\":");
        number(&mut json_channels, j);
        json_channels.push_str(",\"target\":{\"node\":");
        number(&mut json_channels, target_node);
        json_channels.push_str(",\"path\":\"");
        json_channels.push_str(animation_path(track.path));
        json_channels.push_str("\"}}");
    }

    comma(json);
    json.push('{');
    if let Some(name) = &animation.name {
        if !name.is_empty() {
            json.push_str("\"name\":\"");
            json.push_str(name);
            json.push_str("\",");
        }
    }
    json.push_str("\"samplers\":[");
    json.push_str(&json_samplers);
    json.push_str("],\"channels\":[");
    json.push_str(&json_channels);
    json.push_str("]}");
}

/// Writes a node that carries a baked mesh, with optional skin, dequantization
/// transform, and morph weights.
pub fn write_mesh_node(
    json: &mut String,
    mesh_offset: usize,
    node: Option<&Node>,
    skin: Option<usize>,
    qp: Option<&QuantizationPosition>,
) {
    comma(json);
    json.push_str("{\"mesh\":");
    number(json, mesh_offset);

    if let Some(s) = skin {
        json.push_str(",\"skin\":");
        number(json, s);
    }
    if let Some(qp) = qp {
        json.push_str(",\"translation\":");
        floats(json, &qp.offset);
        json.push_str(",\"scale\":[");
        float(json, qp.node_scale);
        json.push(',');
        float(json, qp.node_scale);
        json.push(',');
        float(json, qp.node_scale);
        json.push(']');
    }
    if let Some(node) = node {
        if !node.weights.is_empty() {
            json.push_str(",\"weights\":");
            floats(json, &node.weights);
        }
    }

    json.push('}');
}

/// Writes a node that instances a mesh via EXT_mesh_gpu_instancing.
pub fn write_mesh_node_instanced(
    json: &mut String,
    mesh_offset: usize,
    accr_offset: usize,
    has_color: bool,
) {
    comma(json);
    json.push_str("{\"mesh\":");
    number(json, mesh_offset);
    json.push_str(",\"extensions\":{\"EXT_mesh_gpu_instancing\":{\"attributes\":{");

    comma(json);
    json.push_str("\"TRANSLATION\":");
    number(json, accr_offset);
    comma(json);
    json.push_str("\"ROTATION\":");
    number(json, accr_offset + 1);
    comma(json);
    json.push_str("\"SCALE\":");
    number(json, accr_offset + 2);
    if has_color {
        comma(json);
        json.push_str("\"_COLOR_0\":");
        number(json, accr_offset + 3);
    }

    json.push_str("}}}}");
}

/// Writes a skin: its remapped joints, inverse-bind-matrix accessor, and
/// optional skeleton root.
pub fn write_skin(json: &mut String, skin: &Skin, matrix_accr: usize, nodes: &[NodeInfo]) {
    comma(json);
    json.push('{');

    if let Some(name) = &skin.name {
        if !name.is_empty() {
            json.push_str("\"name\":\"");
            json.push_str(name);
            json.push_str("\",");
        }
    }

    json.push_str("\"joints\":[");
    for &joint in &skin.joints {
        comma(json);
        number(json, nodes[joint].remap as usize);
    }
    json.push(']');

    json.push_str(",\"inverseBindMatrices\":");
    number(json, matrix_accr);

    if let Some(skeleton) = skin.skeleton {
        comma(json);
        json.push_str("\"skeleton\":");
        number(json, nodes[skeleton].remap as usize);
    }

    json.push('}');
}

/// Writes a scene-graph node: its transform, kept children (plus synthetic mesh
/// nodes), attached mesh/skin/weights, camera, and light.
pub fn write_node(json: &mut String, node: &Node, node_index: usize, nodes: &[NodeInfo]) {
    let ni = &nodes[node_index];

    if let Some(name) = &node.name {
        if !name.is_empty() {
            comma(json);
            json.push_str("\"name\":\"");
            json.push_str(name);
            json.push('"');
        }
    }
    if node.has_translation {
        comma(json);
        json.push_str("\"translation\":");
        floats(json, &node.translation);
    }
    if node.has_rotation {
        comma(json);
        json.push_str("\"rotation\":");
        floats(json, &node.rotation);
    }
    if node.has_scale {
        comma(json);
        json.push_str("\"scale\":");
        floats(json, &node.scale);
    }
    if node.has_matrix {
        comma(json);
        json.push_str("\"matrix\":");
        floats(json, &node.matrix);
    }

    let mut has_children = !ni.mesh_nodes.is_empty();
    for &c in &node.children {
        has_children |= nodes[c].keep;
    }

    if has_children {
        comma(json);
        json.push_str("\"children\":[");
        for &c in &node.children {
            if nodes[c].keep {
                comma(json);
                number(json, nodes[c].remap as usize);
            }
        }
        for &mn in &ni.mesh_nodes {
            comma(json);
            number(json, mn);
        }
        json.push(']');
    }

    if ni.has_mesh {
        comma(json);
        json.push_str("\"mesh\":");
        number(json, ni.mesh_index);
        if let Some(skin) = ni.mesh_skin {
            json.push_str(",\"skin\":");
            number(json, skin);
        }
        if !node.weights.is_empty() {
            json.push_str(",\"weights\":");
            floats(json, &node.weights);
        }
    }
    if let Some(camera) = node.camera {
        comma(json);
        json.push_str("\"camera\":");
        number(json, camera);
    }
    if let Some(light) = node.light {
        comma(json);
        json.push_str("\"extensions\":{\"KHR_lights_punctual\":{\"light\":");
        number(json, light);
        json.push_str("}}");
    }
}

/// Writes a named JSON array `"name":[contents]`, or nothing if empty.
pub fn write_array(json: &mut String, name: &str, contents: &str) {
    if contents.is_empty() {
        return;
    }
    comma(json);
    json.push('"');
    json.push_str(name);
    json.push_str("\":[");
    json.push_str(contents);
    json.push(']');
}

/// Writes the extensionsUsed and extensionsRequired arrays.
pub fn write_extensions(json: &mut String, extensions: &[ExtensionInfo]) {
    let used_extensions = extensions.iter().any(|e| e.used);
    let required_extensions = extensions.iter().any(|e| e.used && e.required);

    if used_extensions {
        comma(json);
        json.push_str("\"extensionsUsed\":[");
        for e in extensions {
            if e.used {
                comma(json);
                json.push('"');
                json.push_str(e.name);
                json.push('"');
            }
        }
        json.push(']');
    }

    if required_extensions {
        comma(json);
        json.push_str("\"extensionsRequired\":[");
        for e in extensions {
            if e.used && e.required {
                comma(json);
                json.push('"');
                json.push_str(e.name);
                json.push('"');
            }
        }
        json.push(']');
    }
}

/// Writes the `"extras"` member if the block carries JSON.
pub fn write_extras(json: &mut String, extras: &Extras) {
    if let Some(data) = &extras.data {
        comma(json);
        json.push_str("\"extras\":");
        embed(json, data);
    }
}

/// Writes a scene object with its optional name, root nodes, and extras.
pub fn write_scene(json: &mut String, scene: &Scene, roots: &str, settings: &Settings) {
    comma(json);
    json.push('{');

    if let Some(name) = &scene.name {
        if !name.is_empty() {
            json.push_str("\"name\":\"");
            json.push_str(name);
            json.push('"');
        }
    }

    if !roots.is_empty() {
        comma(json);
        json.push_str("\"nodes\":[");
        json.push_str(roots);
        json.push(']');
    }

    if settings.keep_extras {
        write_extras(json, &scene.extras);
    }

    json.push('}');
}

#[cfg(all(test, feature = "oracle"))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    /// The image-error warning text has the exact format for each action, with a
    /// reason (`encode`, `save`) and without one (`read`), and falls back to
    /// `embedded` when the image has no uri.
    #[test]
    fn image_error_warning_format() {
        assert_eq!(
            image_error_warning("encode", 0, Some("tex.png"), Some("error: nope")),
            "Warning: unable to encode image 0 (tex.png), skipping (error: nope)"
        );
        assert_eq!(
            image_error_warning("read", 3, None, None),
            "Warning: unable to read image 3 (embedded), skipping"
        );
        assert_eq!(
            image_error_warning("save", 2, Some("out.ktx2"), Some("/tmp/out.ktx2")),
            "Warning: unable to save image 2 (out.ktx2), skipping (/tmp/out.ktx2)"
        );
    }

    extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn gp_write_accessor(
            view: i32,
            offset: i32,
            ty: i32,
            comp: i32,
            normalized: i32,
            count: i32,
            min: *const f32,
            max: *const f32,
            numminmax: i32,
            out: *mut u8,
        ) -> i32;
        fn gp_write_sampler(mag: i32, min: i32, ws: i32, wt: i32, out: *mut u8) -> i32;
        fn gp_write_camera(ty: i32, params: *const f32, out: *mut u8) -> i32;
        fn gp_write_light(
            ty: i32,
            color: *const f32,
            intensity: f32,
            range: f32,
            inner: f32,
            outer: f32,
            out: *mut u8,
        ) -> i32;
        fn gp_write_array(
            prefix: *const u8,
            name: *const u8,
            contents: *const u8,
            out: *mut u8,
        ) -> i32;
        fn gp_write_extensions(
            prefix: *const u8,
            names: *const i32,
            used: *const i32,
            required: *const i32,
            count: i32,
            out: *mut u8,
        ) -> i32;
        fn gp_write_extras(prefix: *const u8, data: *const u8, out: *mut u8) -> i32;
        fn gp_write_scene(
            prefix: *const u8,
            name: *const u8,
            roots: *const u8,
            extras: *const u8,
            keep_extras: i32,
            out: *mut u8,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_write_buffer_view(
            kind: i32,
            filter: i32,
            count: i32,
            stride: i32,
            bin_offset: i32,
            compression: i32,
            compressed_offset: i32,
            compressed_size: i32,
            ext: *const u8,
            out: *mut u8,
        ) -> i32;
        fn gp_get_buffer_view_seq(
            n: i32,
            kind: *const i32,
            filter: *const i32,
            compression: *const i32,
            stride: *const i32,
            variant: *const i32,
            out_indices: *mut i32,
        ) -> i32;
        fn gp_write_mesh_node_instanced(
            mesh_offset: i32,
            accr_offset: i32,
            has_color: i32,
            out: *mut u8,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_write_mesh_node(
            mesh_offset: i32,
            has_node: i32,
            weights: *const f32,
            weights_count: i32,
            has_skin: i32,
            skin_idx: i32,
            has_qp: i32,
            qp_offset: *const f32,
            qp_node_scale: f32,
            out: *mut u8,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_write_node(
            json_in: *const u8,
            len: i32,
            node_index: i32,
            keep: *const i32,
            remap: *const i32,
            has_mesh: *const i32,
            mesh_index: *const i32,
            mesh_skin: *const i32,
            mesh_node_counts: *const i32,
            mesh_node_data: *const i32,
            out: *mut u8,
        ) -> i32;
        fn gp_write_skin(
            json_in: *const u8,
            len: i32,
            skin_index: i32,
            matrix_accr: i32,
            remap: *const i32,
            out: *mut u8,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_write_instances(
            count: i32,
            transforms: *const f32,
            colors: *const f32,
            has_color: i32,
            qp_offset: *const f32,
            qp_node_scale: f32,
            settings_flags: *const i32,
            out_result: *mut i32,
            out_accessors: *mut u8,
            out_acc_len: *mut i32,
            out_view_count: *mut i32,
            out_view_meta: *mut i32,
            out_view_data: *mut u8,
            out_view_sizes: *mut i32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_write_animation(
            num_nodes: i32,
            keep: *const i32,
            anim_mask: *const i32,
            remap: *const i32,
            mesh_node_counts: *const i32,
            mesh_node_data: *const i32,
            frames: i32,
            start: f32,
            name: *const u8,
            num_tracks: i32,
            track_node: *const i32,
            track_path: *const i32,
            track_interp: *const i32,
            track_constant: *const i32,
            track_components: *const i32,
            time_counts: *const i32,
            times: *const f32,
            data_counts: *const i32,
            data: *const f32,
            settings_flags: *const i32,
            out_json: *mut u8,
            out_json_len: *mut i32,
            out_accessors: *mut u8,
            out_acc_len: *mut i32,
            out_accr: *mut i32,
            out_view_count: *mut i32,
            out_view_meta: *mut i32,
            out_view_data: *mut u8,
            out_view_sizes: *mut i32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_write_texture_info(
            json_in: *const u8,
            len: i32,
            selector: i32,
            has_qt: i32,
            qt_off: *const f32,
            qt_scale: *const f32,
            qt_bits: i32,
            qt_norm: i32,
            remaps: *const i32,
            scale: *const u8,
            out: *mut u8,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_write_material(
            json_in: *const u8,
            len: i32,
            mat_index: i32,
            has_qp: i32,
            qp_node_scale: f32,
            has_qt: i32,
            qt_off: *const f32,
            qt_scale: *const f32,
            qt_bits: i32,
            qt_norm: i32,
            remaps: *const i32,
            out: *mut u8,
        ) -> i32;
        fn gp_write_texture(
            json_in: *const u8,
            len: i32,
            texture_index: i32,
            has_info: i32,
            info_kind: i32,
            texture_mode: *const i32,
            out: *mut u8,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_write_image(
            json_in: *const u8,
            len: i32,
            image_index: i32,
            has_encoded: i32,
            encoded: *const u8,
            encoded_len: i32,
            info_kind: i32,
            texture_mode: *const i32,
            texture_embed: i32,
            texture_ref: i32,
            out_json: *mut u8,
            out_json_len: *mut i32,
            out_view_count: *mut i32,
            out_view_meta: *mut i32,
            out_view_data: *mut u8,
            out_view_sizes: *mut i32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_write_mesh_geometry(
            num_streams: i32,
            types: *const i32,
            set_indices: *const i32,
            targets: *const i32,
            data: *const f32,
            vertices: i32,
            indices: *const u32,
            index_count: i32,
            prim_type: i32,
            num_targets: i32,
            qp_offset: *const f32,
            qp_scale: f32,
            qp_bits: i32,
            qp_norm: i32,
            qt_offset: *const f32,
            qt_scale: *const f32,
            qt_bits: i32,
            qt_norm: i32,
            settings_flags: *const i32,
            out_json: *mut u8,
            out_json_len: *mut i32,
            out_accessors: *mut u8,
            out_accessors_len: *mut i32,
            out_accr_offset: *mut i32,
            out_view_count: *mut i32,
            out_view_meta: *mut i32,
            out_view_data: *mut u8,
            out_view_sizes: *mut i32,
        ) -> i32;
    }

    /// A random mesh (position/normal/texcoord/color streams plus per-target
    /// position/normal morphs and triangle indices) produces the same primitive
    /// JSON, accessor block, accessor count, and buffer-view data as the oracle
    /// across the quantization, compression, and interleaving settings.
    #[test]
    fn write_mesh_geometry_matches_oracle() {
        use crate::data::{Attr, Mesh, QuantizationPosition, QuantizationTexture};
        let mut rng = ChaCha8Rng::seed_from_u64(912);

        for _ in 0..4000 {
            let n: usize = rng.gen_range(1..10);
            let num_targets: usize = rng.gen_range(0..3);

            // Base attribute streams, plus position+normal per morph target.
            let mut descriptors: Vec<(AttributeType, i32, i32)> = vec![
                (AttributeType::Position, 0, 0),
                (AttributeType::Normal, 0, 0),
                (AttributeType::Texcoord, 0, 0),
                (AttributeType::Color, 0, 0),
            ];
            for t in 1..=num_targets {
                descriptors.push((AttributeType::Position, 0, t as i32));
                descriptors.push((AttributeType::Normal, 0, t as i32));
            }

            let mut types = Vec::new();
            let mut set_indices = Vec::new();
            let mut targets = Vec::new();
            let mut data = Vec::new();
            let mut streams = Vec::new();
            for &(ty, index, target) in &descriptors {
                let attrs: Vec<Attr> = (0..n)
                    .map(|_| match ty {
                        AttributeType::Texcoord => Attr {
                            f: [rng.gen_range(0.0..1.0), rng.gen_range(0.0..1.0), 0.0, 0.0],
                        },
                        AttributeType::Color => Attr {
                            f: std::array::from_fn(|_| rng.gen_range(0.0..1.0)),
                        },
                        _ => Attr {
                            f: [
                                rng.gen_range(-2.0..2.0),
                                rng.gen_range(-2.0..2.0),
                                rng.gen_range(-2.0..2.0),
                                0.0,
                            ],
                        },
                    })
                    .collect();
                for a in &attrs {
                    data.extend_from_slice(&a.f);
                }
                types.push(ty as i32);
                set_indices.push(index);
                targets.push(target);
                streams.push(Stream {
                    ty,
                    index,
                    target,
                    custom_name: None,
                    data: attrs,
                });
            }

            let triangles: usize = rng.gen_range(1..6);
            let indices: Vec<u32> = (0..triangles * 3)
                .map(|_| rng.gen_range(0..n as u32))
                .collect();

            let mesh = Mesh {
                ty: PrimitiveType::Triangles,
                streams,
                indices: indices.clone(),
                targets: num_targets,
                ..Default::default()
            };

            let qp = QuantizationPosition {
                offset: [-2.0, -2.0, -2.0],
                scale: 4.0,
                bits: rng.gen_range(8..15),
                normalized: rng.gen_bool(0.5),
                node_scale: 0.0,
            };
            let qt = QuantizationTexture {
                offset: [0.0, 0.0],
                scale: [1.0, 1.0],
                bits: rng.gen_range(8..13),
                normalized: rng.gen_bool(0.5),
            };
            let flags = [
                rng.gen_bool(0.7) as i32,         // quantize
                rng.gen_bool(0.3) as i32,         // pos_float
                rng.gen_bool(0.3) as i32,         // tex_float
                rng.gen_bool(0.3) as i32,         // nrm_float
                rng.gen_bool(0.5) as i32,         // compress
                rng.gen_bool(0.5) as i32,         // compressmore
                rng.gen_bool(0.5) as i32,         // compresskhr
                rng.gen_bool(0.5) as i32,         // mesh_interleaved
                [8, 10, 16][rng.gen_range(0..3)], // nrm_bits
                [8, 16][rng.gen_range(0..2)],     // col_bits
            ];
            let settings = Settings {
                quantize: flags[0] != 0,
                pos_float: flags[1] != 0,
                tex_float: flags[2] != 0,
                nrm_float: flags[3] != 0,
                compress: flags[4] != 0,
                compressmore: flags[5] != 0,
                compresskhr: flags[6] != 0,
                mesh_interleaved: flags[7] != 0,
                nrm_bits: flags[8],
                col_bits: flags[9],
                ..Default::default()
            };

            // Rust
            let mut json = String::new();
            let mut accessors = String::new();
            let mut views: Vec<BufferView> = Vec::new();
            let mut accr_offset = 0usize;
            {
                let mut geom = MeshGeom {
                    views: &mut views,
                    accessors: &mut accessors,
                    accr_offset: &mut accr_offset,
                    qp: &qp,
                    qt: &qt,
                    settings: &settings,
                };
                write_mesh_geometry(&mut json, &mut geom, &mesh);
            }

            // Oracle
            let mut out_json = vec![0u8; 16384];
            let mut out_json_len = 0i32;
            let mut out_acc = vec![0u8; 16384];
            let mut out_acc_len = 0i32;
            let mut out_accr = 0i32;
            let mut out_vc = 0i32;
            let mut out_meta = vec![0i32; 64 * 5];
            let mut out_vdata = vec![0u8; 1 << 20];
            let mut out_vsizes = vec![0i32; 64];
            unsafe {
                gp_write_mesh_geometry(
                    streams_len(&mesh) as i32,
                    types.as_ptr(),
                    set_indices.as_ptr(),
                    targets.as_ptr(),
                    data.as_ptr(),
                    n as i32,
                    indices.as_ptr(),
                    indices.len() as i32,
                    PrimitiveType::Triangles as i32,
                    num_targets as i32,
                    qp.offset.as_ptr(),
                    qp.scale,
                    qp.bits,
                    qp.normalized as i32,
                    qt.offset.as_ptr(),
                    qt.scale.as_ptr(),
                    qt.bits,
                    qt.normalized as i32,
                    flags.as_ptr(),
                    out_json.as_mut_ptr(),
                    &mut out_json_len,
                    out_acc.as_mut_ptr(),
                    &mut out_acc_len,
                    &mut out_accr,
                    &mut out_vc,
                    out_meta.as_mut_ptr(),
                    out_vdata.as_mut_ptr(),
                    out_vsizes.as_mut_ptr(),
                );
            }

            assert_eq!(json, oracle_str(&out_json, out_json_len), "geometry json");
            assert_eq!(
                accessors,
                oracle_str(&out_acc, out_acc_len),
                "accessors json"
            );
            assert_eq!(accr_offset as i32, out_accr, "accr_offset");
            assert_eq!(views.len() as i32, out_vc, "view count");

            let mut doff = 0usize;
            for (v, view) in views.iter().enumerate() {
                assert_eq!(view.kind as i32, out_meta[v * 5], "view {v} kind");
                assert_eq!(view.filter as i32, out_meta[v * 5 + 1], "view {v} filter");
                assert_eq!(
                    comp_c(view.compression),
                    out_meta[v * 5 + 2],
                    "view {v} compression"
                );
                assert_eq!(view.stride as i32, out_meta[v * 5 + 3], "view {v} stride");
                assert_eq!(view.variant, out_meta[v * 5 + 4], "view {v} variant");
                let sz = out_vsizes[v] as usize;
                assert_eq!(view.data.len(), sz, "view {v} size");
                assert_eq!(view.data, &out_vdata[doff..doff + sz], "view {v} data");
                doff += sz;
            }
        }
    }

    /// The number of a mesh's attribute streams, forwarded to the oracle as its
    /// stream count.
    fn streams_len(mesh: &crate::data::Mesh) -> usize {
        mesh.streams.len()
    }

    /// A random texture view (`index`/`texCoord`/optional scale/transform).
    fn gen_tv(rng: &mut ChaCha8Rng, scale_key: Option<&str>) -> String {
        let mut f = vec![
            format!("\"index\":{}", rng.gen_range(0..2)),
            format!("\"texCoord\":{}", rng.gen_range(0..3)),
        ];
        if let Some(k) = scale_key {
            if rng.gen_bool(0.5) {
                f.push(format!("\"{k}\":{}", [0.5f32, 2.0][rng.gen_range(0..2)]));
            }
        }
        if rng.gen_bool(0.4) {
            f.push(
                "\"extensions\":{\"KHR_texture_transform\":{\"offset\":[0.25,0],\"scale\":[2,1]}}"
                    .to_string(),
            );
        }
        format!("{{{}}}", f.join(","))
    }

    /// A random material exercising every field and extension.
    fn gen_full_material(rng: &mut ChaCha8Rng) -> String {
        let mut top: Vec<String> = Vec::new();
        if rng.gen_bool(0.5) {
            top.push("\"name\":\"mat\"".to_string());
        }

        if rng.gen_bool(0.8) {
            let mut pbr = Vec::new();
            if rng.gen_bool(0.6) {
                pbr.push("\"baseColorFactor\":[1,0.5,0.25,1]".to_string());
            }
            if rng.gen_bool(0.5) {
                pbr.push(format!("\"baseColorTexture\":{}", gen_tv(rng, None)));
            }
            if rng.gen_bool(0.5) {
                pbr.push(format!(
                    "\"metallicFactor\":{}",
                    [0.0f32, 0.5][rng.gen_range(0..2)]
                ));
            }
            if rng.gen_bool(0.5) {
                pbr.push(format!(
                    "\"roughnessFactor\":{}",
                    [0.0f32, 0.5][rng.gen_range(0..2)]
                ));
            }
            if rng.gen_bool(0.4) {
                pbr.push(format!(
                    "\"metallicRoughnessTexture\":{}",
                    gen_tv(rng, None)
                ));
            }
            top.push(format!("\"pbrMetallicRoughness\":{{{}}}", pbr.join(",")));
        }

        if rng.gen_bool(0.4) {
            top.push(format!("\"normalTexture\":{}", gen_tv(rng, Some("scale"))));
        }
        if rng.gen_bool(0.4) {
            top.push(format!(
                "\"occlusionTexture\":{}",
                gen_tv(rng, Some("strength"))
            ));
        }
        if rng.gen_bool(0.4) {
            top.push(format!("\"emissiveTexture\":{}", gen_tv(rng, None)));
        }
        if rng.gen_bool(0.5) {
            top.push("\"emissiveFactor\":[1,0.5,0]".to_string());
        }
        match rng.gen_range(0..3) {
            0 => top.push("\"alphaMode\":\"MASK\"".to_string()),
            1 => top.push("\"alphaMode\":\"BLEND\"".to_string()),
            _ => {}
        }
        if rng.gen_bool(0.4) {
            top.push(format!(
                "\"alphaCutoff\":{}",
                [0.25f32, 0.75][rng.gen_range(0..2)]
            ));
        }
        if rng.gen_bool(0.3) {
            top.push("\"doubleSided\":true".to_string());
        }

        let mut ext: Vec<String> = Vec::new();
        if rng.gen_bool(0.3) {
            ext.push(format!("\"KHR_materials_pbrSpecularGlossiness\":{{\"diffuseFactor\":[1,0.5,0.25,1],\"specularFactor\":[0.5,0.5,0.5],\"glossinessFactor\":0.5{}}}",
                if rng.gen_bool(0.5) { format!(",\"diffuseTexture\":{}", gen_tv(rng, None)) } else { String::new() }));
        }
        if rng.gen_bool(0.3) {
            ext.push(format!("\"KHR_materials_clearcoat\":{{\"clearcoatFactor\":0.5,\"clearcoatRoughnessFactor\":0.25{}}}",
                if rng.gen_bool(0.5) { format!(",\"clearcoatNormalTexture\":{}", gen_tv(rng, Some("scale"))) } else { String::new() }));
        }
        if rng.gen_bool(0.3) {
            ext.push("\"KHR_materials_transmission\":{\"transmissionFactor\":0.5}".to_string());
        }
        if rng.gen_bool(0.3) {
            ext.push("\"KHR_materials_ior\":{\"ior\":1.4}".to_string());
        }
        if rng.gen_bool(0.3) {
            ext.push("\"KHR_materials_specular\":{\"specularFactor\":0.5,\"specularColorFactor\":[0.5,0.5,0.5]}".to_string());
        }
        if rng.gen_bool(0.3) {
            ext.push("\"KHR_materials_sheen\":{\"sheenColorFactor\":[0.5,0.5,0.5],\"sheenRoughnessFactor\":0.5}".to_string());
        }
        if rng.gen_bool(0.3) {
            ext.push("\"KHR_materials_volume\":{\"thicknessFactor\":2,\"attenuationColor\":[0.5,0.5,0.5],\"attenuationDistance\":10}".to_string());
        }
        if rng.gen_bool(0.3) {
            ext.push("\"KHR_materials_emissive_strength\":{\"emissiveStrength\":2.5}".to_string());
        }
        if rng.gen_bool(0.3) {
            ext.push("\"KHR_materials_iridescence\":{\"iridescenceFactor\":0.5,\"iridescenceIor\":1.5,\"iridescenceThicknessMinimum\":50,\"iridescenceThicknessMaximum\":200}".to_string());
        }
        if rng.gen_bool(0.3) {
            ext.push("\"KHR_materials_anisotropy\":{\"anisotropyStrength\":0.5,\"anisotropyRotation\":0.5}".to_string());
        }
        if rng.gen_bool(0.3) {
            ext.push("\"KHR_materials_dispersion\":{\"dispersion\":0.5}".to_string());
        }
        if rng.gen_bool(0.3) {
            ext.push("\"KHR_materials_diffuse_transmission\":{\"diffuseTransmissionFactor\":0.5,\"diffuseTransmissionColorFactor\":[0.5,0.5,0.5]}".to_string());
        }
        if rng.gen_bool(0.2) {
            ext.push("\"KHR_materials_unlit\":{}".to_string());
        }
        if !ext.is_empty() {
            top.push(format!("\"extensions\":{{{}}}", ext.join(",")));
        }

        format!("{{{}}}", top.join(","))
    }

    /// Base64-encodes bytes for embedding in a `data:` image uri.
    fn b64(data: &[u8]) -> String {
        const C: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in data.chunks(3) {
            let b = [
                chunk[0],
                *chunk.get(1).unwrap_or(&0),
                *chunk.get(2).unwrap_or(&0),
            ];
            out.push(C[(b[0] >> 2) as usize] as char);
            out.push(C[((b[0] & 3) << 4 | b[1] >> 4) as usize] as char);
            out.push(if chunk.len() > 1 {
                C[((b[1] & 15) << 2 | b[2] >> 6) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                C[(b[2] & 63) as usize] as char
            } else {
                '='
            });
        }
        out
    }

    /// A single image, a `data:` uri or an external file reference and optionally
    /// named, produces the same JSON and embedded buffer views as the oracle
    /// across pre-encoded payloads (including the `error` placeholder), texture
    /// modes, and the embed and reference flags.
    #[test]
    fn write_image_matches_oracle() {
        use crate::cgltf::parse;
        use crate::data::{ImageInfo, TextureKind};
        let mut rng = ChaCha8Rng::seed_from_u64(919);
        let kinds = [
            TextureKind::Generic,
            TextureKind::Color,
            TextureKind::Normal,
            TextureKind::Attrib,
        ];

        for _ in 0..20000 {
            let content: Vec<u8> = (0..rng.gen_range(1..30)).map(|_| rng.gen()).collect();
            // Image is either a data URI or an external reference.
            let (image_json, _is_data) = if rng.gen_bool(0.5) {
                (
                    format!(
                        "{{\"uri\":\"data:image/png;base64,{}\"{}}}",
                        b64(&content),
                        if rng.gen_bool(0.5) {
                            ",\"name\":\"img\""
                        } else {
                            ""
                        }
                    ),
                    true,
                )
            } else {
                (
                    format!(
                        "{{\"uri\":\"tex.png\"{}}}",
                        if rng.gen_bool(0.5) {
                            ",\"name\":\"img\""
                        } else {
                            ""
                        }
                    ),
                    false,
                )
            };
            let json = format!("{{\"asset\":{{\"version\":\"2.0\"}},\"images\":[{image_json}]}}");
            let bytes = json.as_bytes();
            let doc = parse(bytes).expect("parse glTF");

            let kind = kinds[rng.gen_range(0..4)];
            let info = ImageInfo {
                kind,
                ..Default::default()
            };
            let modes = [
                TextureMode::Raw,
                TextureMode::Etc1s,
                TextureMode::Uastc,
                TextureMode::WebP,
            ];
            let texture_mode: [TextureMode; 4] =
                std::array::from_fn(|_| modes[rng.gen_range(0..4)]);
            let texture_embed = rng.gen_bool(0.5);
            let texture_ref = rng.gen_bool(0.5);

            // Optional pre-encoded payload (sometimes an "error...").
            let encoded: Option<Vec<u8>> = match rng.gen_range(0..3) {
                0 => None,
                1 => Some((0..rng.gen_range(1..20)).map(|_| rng.gen()).collect()),
                _ => Some(b"error: nope".to_vec()),
            };

            let settings = Settings {
                texture_mode,
                texture_embed,
                texture_ref,
                ..Default::default()
            };

            let mut json_out = String::new();
            let mut views: Vec<BufferView> = Vec::new();
            let mut sink = ImageSink {
                json: &mut json_out,
                views: &mut views,
                output_path: None,
            };
            write_image(
                &mut sink,
                &doc,
                &doc.images[0],
                &info,
                encoded.as_deref(),
                0,
                None,
                &settings,
            );

            let mode_i: [i32; 4] = std::array::from_fn(|k| texture_mode[k] as i32);
            let enc = encoded.clone().unwrap_or_default();
            let mut out_json = vec![0u8; 4096];
            let mut out_json_len = 0i32;
            let mut out_vc = 0i32;
            let mut out_meta = vec![0i32; 16 * 5];
            let mut out_vdata = vec![0u8; 8192];
            let mut out_vsizes = vec![0i32; 16];
            unsafe {
                gp_write_image(
                    bytes.as_ptr(),
                    bytes.len() as i32,
                    0,
                    encoded.is_some() as i32,
                    enc.as_ptr(),
                    enc.len() as i32,
                    kind as i32,
                    mode_i.as_ptr(),
                    texture_embed as i32,
                    texture_ref as i32,
                    out_json.as_mut_ptr(),
                    &mut out_json_len,
                    &mut out_vc,
                    out_meta.as_mut_ptr(),
                    out_vdata.as_mut_ptr(),
                    out_vsizes.as_mut_ptr(),
                );
            }

            assert_eq!(
                json_out,
                oracle_str(&out_json, out_json_len),
                "image json\n{json}"
            );
            assert_eq!(views.len() as i32, out_vc, "view count\n{json}");
            let mut doff = 0usize;
            for (v, view) in views.iter().enumerate() {
                assert_eq!(view.kind as i32, out_meta[v * 5], "view kind");
                assert_eq!(view.variant, out_meta[v * 5 + 4], "view variant");
                let sz = out_vsizes[v] as usize;
                assert_eq!(view.data, &out_vdata[doff..doff + sz], "view data");
                doff += sz;
            }
        }
    }

    /// A texture's sampler, image source, and extension image sources match the
    /// oracle, covering the encoded-texture-mode path that swaps the plain source
    /// for a `KHR_texture_basisu` or `EXT_texture_webp` reference.
    #[test]
    fn write_texture_matches_oracle() {
        use crate::cgltf::parse;
        use crate::data::{ImageInfo, TextureKind};
        let mut rng = ChaCha8Rng::seed_from_u64(918);

        for _ in 0..30000 {
            // A random texture: source/sampler and/or basisu/webp variants.
            let mut fields: Vec<String> = Vec::new();
            if rng.gen_bool(0.7) {
                fields.push(format!("\"source\":{}", rng.gen_range(0..3)));
            }
            if rng.gen_bool(0.6) {
                fields.push(format!("\"sampler\":{}", rng.gen_range(0..2)));
            }
            let mut exts: Vec<String> = Vec::new();
            if rng.gen_bool(0.4) {
                exts.push(format!(
                    "\"KHR_texture_basisu\":{{\"source\":{}}}",
                    rng.gen_range(0..3)
                ));
            }
            if exts.is_empty() && rng.gen_bool(0.4) {
                exts.push(format!(
                    "\"EXT_texture_webp\":{{\"source\":{}}}",
                    rng.gen_range(0..3)
                ));
            }
            if !exts.is_empty() {
                fields.push(format!("\"extensions\":{{{}}}", exts.join(",")));
            }
            let texture = format!("{{{}}}", fields.join(","));

            let json = format!(
                "{{\"asset\":{{\"version\":\"2.0\"}},\
                 \"images\":[{{\"uri\":\"a.png\"}},{{\"uri\":\"b.ktx2\"}},{{\"uri\":\"c.webp\"}}],\
                 \"samplers\":[{{}},{{\"magFilter\":9729}}],\
                 \"textures\":[{texture}]}}"
            );
            let bytes = json.as_bytes();
            let doc = parse(bytes).expect("parse glTF");

            let has_info = rng.gen_bool(0.7);
            let kinds = [
                TextureKind::Generic,
                TextureKind::Color,
                TextureKind::Normal,
                TextureKind::Attrib,
            ];
            let kind = kinds[rng.gen_range(0..4)];
            let info = ImageInfo {
                kind,
                ..Default::default()
            };
            let modes = [
                TextureMode::Raw,
                TextureMode::Etc1s,
                TextureMode::Uastc,
                TextureMode::WebP,
            ];
            let texture_mode: [TextureMode; 4] =
                std::array::from_fn(|_| modes[rng.gen_range(0..4)]);
            let settings = Settings {
                texture_mode,
                ..Default::default()
            };

            let mut rust = String::new();
            write_texture(
                &mut rust,
                &doc.textures[0],
                if has_info { Some(&info) } else { None },
                &settings,
            );

            let mode_i: [i32; 4] = std::array::from_fn(|k| texture_mode[k] as i32);
            let mut out = vec![0u8; 256];
            let n = unsafe {
                gp_write_texture(
                    bytes.as_ptr(),
                    bytes.len() as i32,
                    0,
                    has_info as i32,
                    kind as i32,
                    mode_i.as_ptr(),
                    out.as_mut_ptr(),
                )
            };
            assert_eq!(rust, oracle_str(&out, n), "texture\n{json}");
        }
    }

    /// A material spanning every core field and extension block matches the
    /// oracle byte for byte, with texture indices remapped and optional position
    /// and texture quantization applied.
    #[test]
    fn write_material_matches_oracle() {
        use crate::cgltf::parse;
        use crate::data::{QuantizationPosition, QuantizationTexture, TextureInfo};
        let mut rng = ChaCha8Rng::seed_from_u64(911);

        for _ in 0..20000 {
            let material = gen_full_material(&mut rng);
            let json = format!(
                "{{\"asset\":{{\"version\":\"2.0\"}},\
                 \"images\":[{{\"uri\":\"a.png\"}},{{\"uri\":\"b.png\"}}],\
                 \"textures\":[{{\"source\":0}},{{\"source\":1}}],\
                 \"materials\":[{material}]}}"
            );
            let bytes = json.as_bytes();
            let doc = parse(bytes).expect("parse glTF");

            let remaps: Vec<i32> = (0..doc.textures.len())
                .map(|_| rng.gen_range(0..50))
                .collect();
            let textures: Vec<TextureInfo> = remaps
                .iter()
                .map(|&r| TextureInfo {
                    remap: r,
                    ..Default::default()
                })
                .collect();

            let has_qp = rng.gen_bool(0.5);
            let qp = QuantizationPosition {
                node_scale: [0.5f32, 1.0, 2.0][rng.gen_range(0..3)],
                ..Default::default()
            };
            let has_qt = rng.gen_bool(0.5);
            let qt = QuantizationTexture {
                offset: [rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0)],
                scale: [rng.gen_range(0.5..2.0), rng.gen_range(0.5..2.0)],
                bits: rng.gen_range(8..16),
                normalized: rng.gen_bool(0.5),
            };

            let mut rust = String::new();
            write_material(
                &mut rust,
                &doc.materials[0],
                if has_qp { Some(&qp) } else { None },
                if has_qt { Some(&qt) } else { None },
                &textures,
            );

            let mut out = vec![0u8; 4096];
            let n = unsafe {
                gp_write_material(
                    bytes.as_ptr(),
                    bytes.len() as i32,
                    0,
                    has_qp as i32,
                    qp.node_scale,
                    has_qt as i32,
                    qt.offset.as_ptr(),
                    qt.scale.as_ptr(),
                    qt.bits,
                    qt.normalized as i32,
                    remaps.as_ptr(),
                    out.as_mut_ptr(),
                )
            };
            assert_eq!(rust, oracle_str(&out, n), "material\n{json}");
        }
    }

    /// A base-color or normal texture reference matches the oracle: remapped
    /// index, texcoord, the optional scale field, and the `KHR_texture_transform`
    /// that folds in texture quantization, including when quantization adds a
    /// transform the view lacked.
    #[test]
    fn write_texture_info_matches_oracle() {
        use crate::cgltf::parse;
        use crate::data::{QuantizationTexture, TextureInfo};
        let mut rng = ChaCha8Rng::seed_from_u64(910);

        let gen_tv = |rng: &mut ChaCha8Rng, with_scale: bool| -> String {
            let mut f = vec![
                format!("\"index\":{}", rng.gen_range(0..2)),
                format!("\"texCoord\":{}", rng.gen_range(0..3)),
            ];
            if with_scale && rng.gen_bool(0.5) {
                f.push(format!(
                    "\"scale\":{}",
                    [1.0f32, 0.5, 2.0][rng.gen_range(0..3)]
                ));
            }
            if rng.gen_bool(0.5) {
                let off = [0.0f32, 0.25][rng.gen_range(0..2)];
                let sc = [1.0f32, 2.0][rng.gen_range(0..2)];
                let rot = [0.0f32, 0.5][rng.gen_range(0..2)];
                f.push(format!("\"extensions\":{{\"KHR_texture_transform\":{{\"offset\":[{off},0],\"scale\":[{sc},1],\"rotation\":{rot}}}}}"));
            }
            format!("{{{}}}", f.join(","))
        };

        for _ in 0..50000 {
            let bct = gen_tv(&mut rng, false);
            let nt = gen_tv(&mut rng, true);
            let json = format!(
                "{{\"asset\":{{\"version\":\"2.0\"}},\
                 \"images\":[{{\"uri\":\"a.png\"}},{{\"uri\":\"b.png\"}}],\
                 \"textures\":[{{\"source\":0}},{{\"source\":1}}],\
                 \"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorTexture\":{bct}}},\"normalTexture\":{nt}}}]}}"
            );
            let bytes = json.as_bytes();
            let doc = parse(bytes).expect("parse glTF");

            let selector: usize = rng.gen_range(0..2);
            let material = &doc.materials[0];
            let view = if selector == 0 {
                &material.pbr_metallic_roughness.base_color_texture
            } else {
                &material.normal_texture
            };

            let remaps: Vec<i32> = (0..doc.textures.len())
                .map(|_| rng.gen_range(0..50))
                .collect();
            let textures: Vec<TextureInfo> = remaps
                .iter()
                .map(|&r| TextureInfo {
                    remap: r,
                    ..Default::default()
                })
                .collect();

            let has_qt = rng.gen_bool(0.5);
            let qt = QuantizationTexture {
                offset: [rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0)],
                scale: [rng.gen_range(0.5..2.0), rng.gen_range(0.5..2.0)],
                bits: rng.gen_range(8..16),
                normalized: rng.gen_bool(0.5),
            };

            let scale_name = if selector == 1 { Some("scale") } else { None };
            let mut rust = String::new();
            write_texture_info(
                &mut rust,
                view,
                if has_qt { Some(&qt) } else { None },
                &textures,
                scale_name,
            );

            let cs = scale_name.map(cstr);
            let sptr = cs.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());
            let mut out = vec![0u8; 512];
            let n = unsafe {
                gp_write_texture_info(
                    bytes.as_ptr(),
                    bytes.len() as i32,
                    selector as i32,
                    has_qt as i32,
                    qt.offset.as_ptr(),
                    qt.scale.as_ptr(),
                    qt.bits,
                    qt.normalized as i32,
                    remaps.as_ptr(),
                    sptr,
                    out.as_mut_ptr(),
                )
            };
            assert_eq!(rust, oracle_str(&out, n), "texture info\n{json}");
        }
    }

    const KINDS: [BufferViewKind; 7] = [
        BufferViewKind::Vertex,
        BufferViewKind::Index,
        BufferViewKind::Skin,
        BufferViewKind::Time,
        BufferViewKind::Keyframe,
        BufferViewKind::Instance,
        BufferViewKind::Image,
    ];
    const FILTERS: [Filter; 5] = [
        Filter::None,
        Filter::Oct,
        Filter::Quat,
        Filter::Exp,
        Filter::Color,
    ];
    const COMPRESSIONS: [Compression; 4] = [
        Compression::None,
        Compression::Attribute,
        Compression::Index,
        Compression::IndexSequence,
    ];

    /// The Compression value in the C enum encoding the oracle uses (None = -1).
    fn comp_c(c: Compression) -> i32 {
        match c {
            Compression::None => -1,
            Compression::Attribute => 0,
            Compression::Index => 1,
            Compression::IndexSequence => 2,
        }
    }

    /// A buffer view matches the oracle across every kind, filter, and
    /// compression, covering the `byteStride` and target fields written only for
    /// vertex and index views and the `EXT_meshopt_compression` extension block.
    #[test]
    fn write_buffer_view_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(908);
        let exts = ["EXT_meshopt_compression", "MESHOPT"];
        for _ in 0..100_000 {
            let kind = KINDS[rng.gen_range(0..7)];
            let filter = FILTERS[rng.gen_range(0..5)];
            let count: usize = rng.gen_range(0..1000);
            let stride: usize = rng.gen_range(1..64);
            let bin_offset: usize = rng.gen_range(0..100000);
            let compression = COMPRESSIONS[rng.gen_range(0..4)];
            let compressed_offset: usize = rng.gen_range(0..100000);
            let compressed_size: usize = rng.gen_range(0..100000);
            let ext = exts[rng.gen_range(0..exts.len())];

            let view = BufferViewWrite {
                kind,
                filter,
                count,
                stride,
                bin_offset,
                bin_size: count * stride,
                compression,
                compressed_offset,
                compressed_size,
                meshopt_ext: ext,
            };
            let mut json = String::new();
            write_buffer_view(&mut json, &view);

            let ce = cstr(ext);
            let mut out = vec![0u8; 512];
            let n = unsafe {
                gp_write_buffer_view(
                    kind as i32,
                    filter as i32,
                    count as i32,
                    stride as i32,
                    bin_offset as i32,
                    comp_c(compression),
                    compressed_offset as i32,
                    compressed_size as i32,
                    ce.as_ptr(),
                    out.as_mut_ptr(),
                )
            };
            assert_eq!(json, oracle_str(&out, n), "buffer view");
        }
    }

    /// A sequence of `get_buffer_view` calls over a small key space returns the
    /// same indices and final view count as the oracle, hitting both the dedup
    /// match and the forced append taken when the variant is negative.
    #[test]
    fn get_buffer_view_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(909);
        for _ in 0..20000 {
            let n = rng.gen_range(1..12);
            // Small key space so dedup hits frequently.
            let kinds: Vec<BufferViewKind> = (0..n).map(|_| KINDS[rng.gen_range(0..3)]).collect();
            let filters: Vec<Filter> = (0..n).map(|_| FILTERS[rng.gen_range(0..2)]).collect();
            let comps: Vec<Compression> =
                (0..n).map(|_| COMPRESSIONS[rng.gen_range(0..2)]).collect();
            let strides: Vec<usize> = (0..n).map(|_| rng.gen_range(1..3)).collect();
            let variants: Vec<i32> = (0..n).map(|_| rng.gen_range(-1..3)).collect();

            let mut views = Vec::new();
            let rust_idx: Vec<i32> = (0..n)
                .map(|i| {
                    get_buffer_view(
                        &mut views,
                        kinds[i],
                        filters[i],
                        comps[i],
                        strides[i],
                        variants[i],
                    ) as i32
                })
                .collect();

            let kind_i: Vec<i32> = kinds.iter().map(|&k| k as i32).collect();
            let filter_i: Vec<i32> = filters.iter().map(|&f| f as i32).collect();
            let comp_i: Vec<i32> = comps.iter().map(|&c| comp_c(c)).collect();
            let stride_i: Vec<i32> = strides.iter().map(|&s| s as i32).collect();
            let mut out_idx = vec![0i32; n];
            let count = unsafe {
                gp_get_buffer_view_seq(
                    n as i32,
                    kind_i.as_ptr(),
                    filter_i.as_ptr(),
                    comp_i.as_ptr(),
                    stride_i.as_ptr(),
                    variants.as_ptr(),
                    out_idx.as_mut_ptr(),
                )
            };
            assert_eq!(rust_idx, out_idx, "buffer view indices");
            assert_eq!(views.len() as i32, count, "view count");
        }
    }

    /// The first `n` bytes of an oracle output buffer as a UTF-8 string.
    fn oracle_str(out: &[u8], n: i32) -> &str {
        std::str::from_utf8(&out[..n as usize]).unwrap()
    }

    /// Placeholder extension names the test indexes by number; the oracle must
    /// resolve the same indices to the same names for the two outputs to match.
    const EXT_NAMES: [&str; 4] = ["KHR_a", "EXT_b", "KHR_materials_c", "KHR_mesh_quantization"];

    /// Null-terminated copy of a string for passing to C.
    fn cstr(s: &str) -> Vec<u8> {
        let mut v = s.as_bytes().to_vec();
        v.push(0);
        v
    }

    const PREFIXES: [&str; 5] = ["", "{", "[", "{\"x\":1", "{\"a\":[1,2]"];

    /// An animation matches the oracle (samplers, channels, and the shared time
    /// plus per-track keyframe accessors with their buffer views) across constant
    /// and sampled tracks, every interpolation type, and the resampling,
    /// quantization, and compression settings.
    #[test]
    fn write_animation_matches_oracle() {
        use crate::cgltf::{AnimationPathType, InterpolationType};
        use crate::data::{Animation, Track};
        let mut rng = ChaCha8Rng::seed_from_u64(917);
        let paths = [
            AnimationPathType::Translation,
            AnimationPathType::Rotation,
            AnimationPathType::Scale,
            AnimationPathType::Weights,
        ];
        let interps = [
            InterpolationType::Linear,
            InterpolationType::Step,
            InterpolationType::CubicSpline,
        ];

        for _ in 0..6000 {
            let num_nodes: usize = rng.gen_range(1..5);
            let frames: i32 = rng.gen_range(1..6);

            let mut keep = Vec::new();
            let mut anim_mask = Vec::new();
            let mut remap = Vec::new();
            let mut mesh_node_counts = Vec::new();
            let mut mesh_node_data = Vec::new();
            let mut node_infos: Vec<NodeInfo> = Vec::new();
            for _ in 0..num_nodes {
                let k = rng.gen_bool(0.8);
                let mask: u32 = rng.gen_range(0..32);
                let rm: i32 = rng.gen_range(0..30);
                let mn: Vec<usize> = if rng.gen_bool(0.3) {
                    vec![rng.gen_range(0..30)]
                } else {
                    Vec::new()
                };
                keep.push(k as i32);
                anim_mask.push(mask as i32);
                remap.push(rm);
                mesh_node_counts.push(mn.len() as i32);
                mesh_node_data.extend(mn.iter().map(|&x| x as i32));
                node_infos.push(NodeInfo {
                    keep: k,
                    animated_path_mask: mask,
                    remap: rm,
                    mesh_nodes: mn,
                    ..Default::default()
                });
            }

            let num_tracks: usize = rng.gen_range(1..5);
            let mut track_node = Vec::new();
            let mut track_path = Vec::new();
            let mut track_interp = Vec::new();
            let mut track_constant = Vec::new();
            let mut track_components = Vec::new();
            let mut time_counts = Vec::new();
            let mut times = Vec::new();
            let mut data_counts = Vec::new();
            let mut data_flat = Vec::new();
            let mut tracks: Vec<Track> = Vec::new();

            for _ in 0..num_tracks {
                let node = rng.gen_range(0..num_nodes);
                let path = paths[rng.gen_range(0..4)];
                let constant = rng.gen_bool(0.3);
                let interp = if constant {
                    [InterpolationType::Linear, InterpolationType::Step][rng.gen_range(0..2)]
                } else {
                    interps[rng.gen_range(0..3)]
                };
                let keyframe_size = if interp == InterpolationType::CubicSpline {
                    3
                } else {
                    1
                };
                let components: usize = rng.gen_range(1..3);

                // Satisfy data.size == keyframe_size * components * time_size.
                let (time, time_size): (Vec<f32>, usize) = if constant {
                    (Vec::new(), 1)
                } else if rng.gen_bool(0.5) {
                    (Vec::new(), frames as usize)
                } else {
                    let k = rng.gen_range(1..5);
                    let mut t: Vec<f32> = (0..k).map(|_| rng.gen_range(0.0..10.0)).collect();
                    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    (t, k)
                };
                let data_count = keyframe_size * components * time_size;
                let track_data: Vec<Attr> = (0..data_count)
                    .map(|_| {
                        if path == AnimationPathType::Rotation {
                            let mut q: [f32; 4] = std::array::from_fn(|_| rng.gen_range(-1.0..1.0));
                            let len = (q.iter().map(|x| x * x).sum::<f32>()).sqrt();
                            if len > 0.0 {
                                for c in &mut q {
                                    *c /= len;
                                }
                            }
                            Attr { f: q }
                        } else {
                            Attr {
                                f: std::array::from_fn(|_| rng.gen_range(-2.0..2.0)),
                            }
                        }
                    })
                    .collect();

                track_node.push(node as i32);
                track_path.push(path as i32);
                track_interp.push(interp as i32);
                track_constant.push(constant as i32);
                track_components.push(components as i32);
                time_counts.push(time.len() as i32);
                times.extend_from_slice(&time);
                data_counts.push(track_data.len() as i32);
                for a in &track_data {
                    data_flat.extend_from_slice(&a.f);
                }
                tracks.push(Track {
                    node,
                    path,
                    constant,
                    components,
                    interpolation: interp,
                    time,
                    data: track_data,
                    ..Default::default()
                });
            }

            let animation = Animation {
                name: Some("anim".to_string()),
                start: rng.gen_range(0.0..2.0),
                frames,
                tracks,
            };
            let flags = [
                rng.gen_range(10..40),    // anim_freq
                rng.gen_bool(0.3) as i32, // anim_const
                rng.gen_bool(0.5) as i32, // compress
                rng.gen_bool(0.5) as i32, // compressmore
                16,
                12,
                16, // trn/rot/scl bits
            ];
            let settings = Settings {
                anim_freq: flags[0],
                anim_const: flags[1] != 0,
                compress: flags[2] != 0,
                compressmore: flags[3] != 0,
                trn_bits: flags[4],
                rot_bits: flags[5],
                scl_bits: flags[6],
                ..Default::default()
            };

            let name_c = cstr("anim");
            let mut json = String::new();
            let mut accessors = String::new();
            let mut views: Vec<BufferView> = Vec::new();
            let mut accr_offset = 0usize;
            {
                let mut aw = AccessorWriter {
                    views: &mut views,
                    accessors: &mut accessors,
                    accr_offset: &mut accr_offset,
                    settings: &settings,
                };
                write_animation(&mut json, &mut aw, &animation, &node_infos);
            }

            let mut out_json = vec![0u8; 16384];
            let mut out_json_len = 0i32;
            let mut out_acc = vec![0u8; 16384];
            let mut out_acc_len = 0i32;
            let mut out_accr = 0i32;
            let mut out_vc = 0i32;
            let mut out_meta = vec![0i32; 64 * 5];
            let mut out_vdata = vec![0u8; 1 << 20];
            let mut out_vsizes = vec![0i32; 64];
            unsafe {
                gp_write_animation(
                    num_nodes as i32,
                    keep.as_ptr(),
                    anim_mask.as_ptr(),
                    remap.as_ptr(),
                    mesh_node_counts.as_ptr(),
                    mesh_node_data.as_ptr(),
                    frames,
                    animation.start,
                    name_c.as_ptr(),
                    num_tracks as i32,
                    track_node.as_ptr(),
                    track_path.as_ptr(),
                    track_interp.as_ptr(),
                    track_constant.as_ptr(),
                    track_components.as_ptr(),
                    time_counts.as_ptr(),
                    times.as_ptr(),
                    data_counts.as_ptr(),
                    data_flat.as_ptr(),
                    flags.as_ptr(),
                    out_json.as_mut_ptr(),
                    &mut out_json_len,
                    out_acc.as_mut_ptr(),
                    &mut out_acc_len,
                    &mut out_accr,
                    &mut out_vc,
                    out_meta.as_mut_ptr(),
                    out_vdata.as_mut_ptr(),
                    out_vsizes.as_mut_ptr(),
                );
            }

            assert_eq!(json, oracle_str(&out_json, out_json_len), "animation json");
            assert_eq!(
                accessors,
                oracle_str(&out_acc, out_acc_len),
                "animation accessors"
            );
            assert_eq!(accr_offset as i32, out_accr, "accr_offset");
            assert_eq!(views.len() as i32, out_vc, "view count");
            let mut doff = 0usize;
            for (v, view) in views.iter().enumerate() {
                assert_eq!(view.kind as i32, out_meta[v * 5], "view {v} kind");
                assert_eq!(view.filter as i32, out_meta[v * 5 + 1], "view {v} filter");
                assert_eq!(
                    comp_c(view.compression),
                    out_meta[v * 5 + 2],
                    "view {v} compression"
                );
                assert_eq!(view.stride as i32, out_meta[v * 5 + 3], "view {v} stride");
                assert_eq!(view.variant, out_meta[v * 5 + 4], "view {v} variant");
                let sz = out_vsizes[v] as usize;
                assert_eq!(view.data, &out_vdata[doff..doff + sz], "view {v} data");
                doff += sz;
            }
        }
    }

    /// GPU-instancing translation, rotation, scale, and optional color accessors
    /// match the oracle, checking the returned first accessor index, the final
    /// accessor count, the accessor JSON, and the instance buffer views across
    /// quantization and compression settings.
    #[test]
    fn write_instances_matches_oracle() {
        use crate::data::{Instance, QuantizationPosition};
        let mut rng = ChaCha8Rng::seed_from_u64(916);

        for _ in 0..4000 {
            let count: usize = rng.gen_range(1..12);
            let has_color = rng.gen_bool(0.5);
            let mut transforms = Vec::new();
            let mut colors = Vec::new();
            let mut instances: Vec<Instance> = Vec::new();
            for _ in 0..count {
                let mut t = [0.0f32; 16];
                for c in 0..3 {
                    for r in 0..3 {
                        t[c * 4 + r] = rng.gen_range(-2.0..2.0);
                    }
                }
                t[12] = rng.gen_range(-5.0..5.0);
                t[13] = rng.gen_range(-5.0..5.0);
                t[14] = rng.gen_range(-5.0..5.0);
                t[15] = 1.0;
                let color: [f32; 4] = std::array::from_fn(|_| rng.gen_range(0.0..1.0));
                transforms.extend_from_slice(&t);
                colors.extend_from_slice(&color);
                instances.push(Instance {
                    transform: t,
                    color,
                });
            }

            let qp = QuantizationPosition {
                offset: [
                    rng.gen_range(-1.0..1.0),
                    rng.gen_range(-1.0..1.0),
                    rng.gen_range(-1.0..1.0),
                ],
                node_scale: rng.gen_range(0.1..2.0),
                ..Default::default()
            };
            let flags = [
                rng.gen_bool(0.7) as i32,     // quantize
                rng.gen_bool(0.3) as i32,     // pos_float
                rng.gen_bool(0.5) as i32,     // compress
                rng.gen_bool(0.5) as i32,     // compressmore
                16,                           // trn_bits
                12,                           // rot_bits
                16,                           // scl_bits
                [8, 16][rng.gen_range(0..2)], // col_bits
            ];
            let settings = Settings {
                quantize: flags[0] != 0,
                pos_float: flags[1] != 0,
                compress: flags[2] != 0,
                compressmore: flags[3] != 0,
                trn_bits: flags[4],
                rot_bits: flags[5],
                scl_bits: flags[6],
                col_bits: flags[7],
                ..Default::default()
            };

            let mut accessors = String::new();
            let mut views: Vec<BufferView> = Vec::new();
            let mut accr_offset = 0usize;
            let result = {
                let mut aw = AccessorWriter {
                    views: &mut views,
                    accessors: &mut accessors,
                    accr_offset: &mut accr_offset,
                    settings: &settings,
                };
                write_instances(&mut aw, &instances, &qp, has_color)
            };

            let mut out_result = 0i32;
            let mut out_acc = vec![0u8; 8192];
            let mut out_acc_len = 0i32;
            let mut out_vc = 0i32;
            let mut out_meta = vec![0i32; 32 * 5];
            let mut out_vdata = vec![0u8; 1 << 18];
            let mut out_vsizes = vec![0i32; 32];
            let final_accr = unsafe {
                gp_write_instances(
                    count as i32,
                    transforms.as_ptr(),
                    colors.as_ptr(),
                    has_color as i32,
                    qp.offset.as_ptr(),
                    qp.node_scale,
                    flags.as_ptr(),
                    &mut out_result,
                    out_acc.as_mut_ptr(),
                    &mut out_acc_len,
                    &mut out_vc,
                    out_meta.as_mut_ptr(),
                    out_vdata.as_mut_ptr(),
                    out_vsizes.as_mut_ptr(),
                )
            };

            assert_eq!(result as i32, out_result, "instances result");
            assert_eq!(accr_offset as i32, final_accr, "accr_offset");
            assert_eq!(
                accessors,
                oracle_str(&out_acc, out_acc_len),
                "instance accessors"
            );
            assert_eq!(views.len() as i32, out_vc, "view count");
            let mut doff = 0usize;
            for (v, view) in views.iter().enumerate() {
                assert_eq!(view.kind as i32, out_meta[v * 5], "view {v} kind");
                assert_eq!(view.filter as i32, out_meta[v * 5 + 1], "view {v} filter");
                assert_eq!(
                    comp_c(view.compression),
                    out_meta[v * 5 + 2],
                    "view {v} compression"
                );
                assert_eq!(view.stride as i32, out_meta[v * 5 + 3], "view {v} stride");
                assert_eq!(view.variant, out_meta[v * 5 + 4], "view {v} variant");
                let sz = out_vsizes[v] as usize;
                assert_eq!(view.data, &out_vdata[doff..doff + sz], "view {v} data");
                doff += sz;
            }
        }
    }

    /// A mesh node's `EXT_mesh_gpu_instancing` block points at the translation,
    /// rotation, scale, and optional color accessors at consecutive offsets,
    /// matching the oracle.
    #[test]
    fn write_mesh_node_instanced_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(913);
        for _ in 0..50000 {
            let mesh_offset: usize = rng.gen_range(0..1000);
            let accr_offset: usize = rng.gen_range(0..1000);
            let has_color = rng.gen_bool(0.5);
            let mut json = String::new();
            write_mesh_node_instanced(&mut json, mesh_offset, accr_offset, has_color);
            let mut out = vec![0u8; 256];
            let n = unsafe {
                gp_write_mesh_node_instanced(
                    mesh_offset as i32,
                    accr_offset as i32,
                    has_color as i32,
                    out.as_mut_ptr(),
                )
            };
            assert_eq!(json, oracle_str(&out, n), "mesh node instanced");
        }
    }

    /// A baked-mesh node matches the oracle, including the optional skin index,
    /// the translation and scale derived from position quantization, and morph
    /// weights.
    #[test]
    fn write_mesh_node_matches_oracle() {
        use crate::cgltf::Node;
        use crate::data::QuantizationPosition;
        let mut rng = ChaCha8Rng::seed_from_u64(914);
        for _ in 0..50000 {
            let mesh_offset: usize = rng.gen_range(0..1000);
            let has_node = rng.gen_bool(0.7);
            let weights: Vec<f32> = if has_node && rng.gen_bool(0.5) {
                (0..rng.gen_range(1..4))
                    .map(|_| rng.gen_range(0.0..1.0))
                    .collect()
            } else {
                Vec::new()
            };
            let has_skin = rng.gen_bool(0.5);
            let skin_idx: usize = rng.gen_range(0..16);
            let has_qp = rng.gen_bool(0.5);
            let qp = QuantizationPosition {
                offset: [
                    rng.gen_range(-2.0..2.0),
                    rng.gen_range(-2.0..2.0),
                    rng.gen_range(-2.0..2.0),
                ],
                node_scale: rng.gen_range(0.1..2.0),
                ..Default::default()
            };

            let node = Node {
                weights: weights.clone(),
                ..Default::default()
            };
            let mut json = String::new();
            write_mesh_node(
                &mut json,
                mesh_offset,
                if has_node { Some(&node) } else { None },
                if has_skin { Some(skin_idx) } else { None },
                if has_qp { Some(&qp) } else { None },
            );

            let mut out = vec![0u8; 256];
            let n = unsafe {
                gp_write_mesh_node(
                    mesh_offset as i32,
                    has_node as i32,
                    weights.as_ptr(),
                    weights.len() as i32,
                    has_skin as i32,
                    skin_idx as i32,
                    has_qp as i32,
                    qp.offset.as_ptr(),
                    qp.node_scale,
                    out.as_mut_ptr(),
                )
            };
            assert_eq!(json, oracle_str(&out, n), "mesh node");
        }
    }

    /// A scene node and a skin both match the oracle: the node's transform, kept
    /// children plus synthetic mesh-node children, mesh, skin, weights, and
    /// camera, and the skin's remapped joints, inverse-bind-matrix accessor, and
    /// optional skeleton.
    #[test]
    fn write_node_and_skin_match_oracle() {
        use crate::cgltf::parse;
        let mut rng = ChaCha8Rng::seed_from_u64(915);

        for _ in 0..20000 {
            let n: usize = rng.gen_range(2..7);
            let parent: Vec<Option<usize>> = (0..n)
                .map(|i| {
                    if i > 0 && rng.gen_bool(0.5) {
                        Some(rng.gen_range(0..i))
                    } else {
                        None
                    }
                })
                .collect();
            let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
            for (i, &p) in parent.iter().enumerate() {
                if let Some(p) = p {
                    children[p].push(i);
                }
            }
            let join = |v: &[usize]| {
                v.iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            };

            let node_json: Vec<String> = (0..n)
                .map(|i| {
                    let mut f = Vec::new();
                    if !children[i].is_empty() {
                        f.push(format!("\"children\":[{}]", join(&children[i])));
                    }
                    match rng.gen_range(0..4) {
                        0 => f.push("\"translation\":[1,2,3]".to_string()),
                        1 => f.push("\"rotation\":[0,0,0,1]".to_string()),
                        2 => f.push("\"matrix\":[1,0,0,0,0,1,0,0,0,0,1,0,4,5,6,1]".to_string()),
                        _ => {}
                    }
                    if rng.gen_bool(0.3) {
                        f.push("\"scale\":[2,2,2]".to_string());
                    }
                    if rng.gen_bool(0.3) {
                        f.push(format!("\"name\":\"n{i}\""));
                    }
                    if rng.gen_bool(0.3) {
                        f.push("\"camera\":0".to_string());
                    }
                    if rng.gen_bool(0.3) {
                        f.push("\"weights\":[0.5,0.25]".to_string());
                    }
                    format!("{{{}}}", f.join(","))
                })
                .collect();

            // A skin referencing some joints, optional skeleton + name.
            let joints: Vec<usize> = (0..n).filter(|_| rng.gen_bool(0.5)).collect();
            let joints = if joints.is_empty() { vec![0] } else { joints };
            let skeleton = if rng.gen_bool(0.5) {
                format!(",\"skeleton\":{}", rng.gen_range(0..n))
            } else {
                String::new()
            };
            let skin_name = if rng.gen_bool(0.5) {
                "\"name\":\"sk\","
            } else {
                ""
            };
            let skin_json = format!("{{{skin_name}\"joints\":[{}]{skeleton}}}", join(&joints));

            let json = format!(
                "{{\"asset\":{{\"version\":\"2.0\"}},\
                 \"cameras\":[{{\"type\":\"perspective\",\"perspective\":{{\"yfov\":1,\"znear\":0.1}}}}],\
                 \"nodes\":[{}],\"skins\":[{skin_json}]}}",
                node_json.join(",")
            );
            let bytes = json.as_bytes();
            let doc = parse(bytes).expect("parse glTF");

            // NodeInfo arrays.
            let keep: Vec<i32> = (0..n).map(|_| rng.gen_bool(0.7) as i32).collect();
            let remap: Vec<i32> = (0..n).map(|_| rng.gen_range(0..30)).collect();
            let has_mesh: Vec<i32> = (0..n).map(|_| rng.gen_bool(0.4) as i32).collect();
            let mesh_index: Vec<i32> = (0..n).map(|_| rng.gen_range(0..10)).collect();
            let mesh_skin: Vec<i32> = (0..n)
                .map(|_| if rng.gen_bool(0.3) { 0 } else { -1 })
                .collect();
            let mut mesh_node_counts = Vec::new();
            let mut mesh_node_data = Vec::new();
            let mut node_infos: Vec<NodeInfo> = Vec::new();
            for i in 0..n {
                let mn: Vec<usize> = if rng.gen_bool(0.3) {
                    (0..rng.gen_range(1..3))
                        .map(|_| rng.gen_range(0..30))
                        .collect()
                } else {
                    Vec::new()
                };
                mesh_node_counts.push(mn.len() as i32);
                mesh_node_data.extend(mn.iter().map(|&x| x as i32));
                node_infos.push(NodeInfo {
                    keep: keep[i] != 0,
                    remap: remap[i],
                    has_mesh: has_mesh[i] != 0,
                    mesh_index: mesh_index[i] as usize,
                    mesh_skin: if mesh_skin[i] < 0 {
                        None
                    } else {
                        Some(mesh_skin[i] as usize)
                    },
                    mesh_nodes: mn,
                    ..Default::default()
                });
            }

            // writeNode for a random node.
            let ni: usize = rng.gen_range(0..n);
            let mut rust_node = String::new();
            write_node(&mut rust_node, &doc.nodes[ni], ni, &node_infos);
            let mut out = vec![0u8; 1024];
            let m = unsafe {
                gp_write_node(
                    bytes.as_ptr(),
                    bytes.len() as i32,
                    ni as i32,
                    keep.as_ptr(),
                    remap.as_ptr(),
                    has_mesh.as_ptr(),
                    mesh_index.as_ptr(),
                    mesh_skin.as_ptr(),
                    mesh_node_counts.as_ptr(),
                    mesh_node_data.as_ptr(),
                    out.as_mut_ptr(),
                )
            };
            assert_eq!(rust_node, oracle_str(&out, m), "node\n{json}");

            // writeSkin.
            let matrix_accr: usize = rng.gen_range(0..100);
            let mut rust_skin = String::new();
            write_skin(&mut rust_skin, &doc.skins[0], matrix_accr, &node_infos);
            let mut outs = vec![0u8; 1024];
            let ms = unsafe {
                gp_write_skin(
                    bytes.as_ptr(),
                    bytes.len() as i32,
                    0,
                    matrix_accr as i32,
                    remap.as_ptr(),
                    outs.as_mut_ptr(),
                )
            };
            assert_eq!(rust_skin, oracle_str(&outs, ms), "skin\n{json}");
        }
    }

    /// A named JSON array appends like the oracle after assorted prefixes, and
    /// emits nothing when the contents are empty.
    #[test]
    fn write_array_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(904);
        let names = ["meshes", "nodes", "accessors"];
        for _ in 0..50000 {
            let prefix = PREFIXES[rng.gen_range(0..PREFIXES.len())];
            let name = names[rng.gen_range(0..names.len())];
            let contents = if rng.gen_bool(0.3) {
                String::new()
            } else {
                format!("{},{}", rng.gen_range(0..9), rng.gen_range(0..9))
            };

            let mut json = prefix.to_string();
            write_array(&mut json, name, &contents);

            let (cp, cn, cc) = (cstr(prefix), cstr(name), cstr(&contents));
            let mut out = vec![0u8; 128];
            let n =
                unsafe { gp_write_array(cp.as_ptr(), cn.as_ptr(), cc.as_ptr(), out.as_mut_ptr()) };
            assert_eq!(json, oracle_str(&out, n), "array");
        }
    }

    /// The `extensionsUsed` and `extensionsRequired` arrays match the oracle: the
    /// used list holds every used extension, the required list only those both
    /// used and required, and each array is dropped when empty.
    #[test]
    fn write_extensions_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(905);
        for _ in 0..50000 {
            let prefix = PREFIXES[rng.gen_range(0..PREFIXES.len())];
            let count = rng.gen_range(0..5);
            let names: Vec<i32> = (0..count).map(|_| rng.gen_range(0..4)).collect();
            let used: Vec<i32> = (0..count).map(|_| rng.gen_bool(0.6) as i32).collect();
            let required: Vec<i32> = (0..count).map(|_| rng.gen_bool(0.5) as i32).collect();

            let exts: Vec<ExtensionInfo> = (0..count)
                .map(|i| ExtensionInfo {
                    name: EXT_NAMES[names[i] as usize],
                    used: used[i] != 0,
                    required: required[i] != 0,
                })
                .collect();
            let mut json = prefix.to_string();
            write_extensions(&mut json, &exts);

            let cp = cstr(prefix);
            let mut out = vec![0u8; 256];
            let n = unsafe {
                gp_write_extensions(
                    cp.as_ptr(),
                    names.as_ptr(),
                    used.as_ptr(),
                    required.as_ptr(),
                    count as i32,
                    out.as_mut_ptr(),
                )
            };
            assert_eq!(json, oracle_str(&out, n), "extensions");
        }
    }

    /// An `extras` member embeds its raw JSON payload like the oracle across
    /// object, number, and string blobs, and writes nothing when the block has no
    /// data.
    #[test]
    fn write_extras_matches_oracle() {
        use crate::cgltf::Extras;
        let mut rng = ChaCha8Rng::seed_from_u64(906);
        let blobs = [
            "{\"id\":1}",
            "{ \"a\" : [ 1, 2 ] }",
            "42",
            "\"text with spaces\"",
        ];
        for _ in 0..50000 {
            let prefix = PREFIXES[rng.gen_range(0..PREFIXES.len())];
            let has_data = rng.gen_bool(0.7);
            let data = if has_data {
                Some(blobs[rng.gen_range(0..blobs.len())].to_string())
            } else {
                None
            };

            let extras = Extras {
                data: data.clone(),
                ..Default::default()
            };
            let mut json = prefix.to_string();
            write_extras(&mut json, &extras);

            let cp = cstr(prefix);
            let cd = data.as_ref().map(|d| cstr(d));
            let dptr = cd.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());
            let mut out = vec![0u8; 128];
            let n = unsafe { gp_write_extras(cp.as_ptr(), dptr, out.as_mut_ptr()) };
            assert_eq!(json, oracle_str(&out, n), "extras");
        }
    }

    /// A scene matches the oracle: its optional name (including an empty name),
    /// its root-node list, and its extras only when `keep_extras` is set.
    #[test]
    fn write_scene_matches_oracle() {
        use crate::cgltf::{Extras, Scene};
        let mut rng = ChaCha8Rng::seed_from_u64(907);
        for _ in 0..50000 {
            let prefix = PREFIXES[rng.gen_range(0..PREFIXES.len())];
            let name = match rng.gen_range(0..3) {
                0 => None,
                1 => Some(String::new()),
                _ => Some("MyScene".to_string()),
            };
            let roots = if rng.gen_bool(0.7) {
                format!("{},{}", rng.gen_range(0..9), rng.gen_range(0..9))
            } else {
                String::new()
            };
            let extras_data = if rng.gen_bool(0.5) {
                Some("{\"k\":2}".to_string())
            } else {
                None
            };
            let keep_extras = rng.gen_bool(0.5);

            let scene = Scene {
                name: name.clone(),
                extras: Extras {
                    data: extras_data.clone(),
                    ..Default::default()
                },
                ..Default::default()
            };
            let settings = Settings {
                keep_extras,
                ..Default::default()
            };
            let mut json = prefix.to_string();
            write_scene(&mut json, &scene, &roots, &settings);

            let cp = cstr(prefix);
            let cn = name.as_ref().map(|s| cstr(s));
            let nptr = cn.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());
            let cr = cstr(&roots);
            let ce = extras_data.as_ref().map(|d| cstr(d));
            let eptr = ce.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());
            let mut out = vec![0u8; 256];
            let n = unsafe {
                gp_write_scene(
                    cp.as_ptr(),
                    nptr,
                    cr.as_ptr(),
                    eptr,
                    keep_extras as i32,
                    out.as_mut_ptr(),
                )
            };
            assert_eq!(json, oracle_str(&out, n), "scene");
        }
    }

    /// A sampler matches the oracle, emitting the filter fields only when set and
    /// the wrap fields only when they differ from the default `10497`.
    #[test]
    fn write_sampler_matches_oracle() {
        use crate::cgltf::Sampler;
        let mut rng = ChaCha8Rng::seed_from_u64(901);
        let filters = [0, 9728, 9729, 9984, 9987];
        let wraps = [10497, 33071, 33648];
        for _ in 0..50000 {
            let sampler = Sampler {
                mag_filter: filters[rng.gen_range(0..filters.len())],
                min_filter: filters[rng.gen_range(0..filters.len())],
                wrap_s: wraps[rng.gen_range(0..wraps.len())],
                wrap_t: wraps[rng.gen_range(0..wraps.len())],
                ..Default::default()
            };
            let mut json = String::new();
            write_sampler(&mut json, &sampler);
            let mut out = vec![0u8; 128];
            let n = unsafe {
                gp_write_sampler(
                    sampler.mag_filter,
                    sampler.min_filter,
                    sampler.wrap_s,
                    sampler.wrap_t,
                    out.as_mut_ptr(),
                )
            };
            assert_eq!(json, oracle_str(&out, n), "sampler");
        }
    }

    /// A perspective or orthographic camera matches the oracle, with zeroed fields
    /// exercising the optional `aspectRatio` and `zfar` output on perspective
    /// cameras.
    #[test]
    fn write_camera_matches_oracle() {
        use crate::cgltf::{Camera, CameraType};
        let mut rng = ChaCha8Rng::seed_from_u64(902);
        for _ in 0..50000 {
            let perspective = rng.gen_bool(0.5);
            // Some fields zero to exercise the conditional output.
            let p: [f32; 4] = std::array::from_fn(|_| {
                if rng.gen_bool(0.3) {
                    0.0
                } else {
                    rng.gen_range(-10.0..10.0)
                }
            });

            let mut camera = Camera::default();
            let mut json = String::new();
            if perspective {
                camera.ty = CameraType::Perspective;
                camera.perspective.yfov = p[0];
                camera.perspective.znear = p[1];
                camera.perspective.aspect_ratio = p[2];
                camera.perspective.zfar = p[3];
            } else {
                camera.ty = CameraType::Orthographic;
                camera.orthographic.xmag = p[0];
                camera.orthographic.ymag = p[1];
                camera.orthographic.znear = p[2];
                camera.orthographic.zfar = p[3];
            }
            write_camera(&mut json, &camera);

            let mut out = vec![0u8; 256];
            let n = unsafe { gp_write_camera(camera.ty as i32, p.as_ptr(), out.as_mut_ptr()) };
            assert_eq!(json, oracle_str(&out, n), "camera");
        }
    }

    /// A punctual light matches the oracle, covering the non-default color,
    /// intensity, and range fields and the spot cone angles with the default outer
    /// angle of pi/4 substituted when it is zero.
    #[test]
    fn write_light_matches_oracle() {
        use crate::cgltf::{Light, LightType};
        let mut rng = ChaCha8Rng::seed_from_u64(903);
        let types = [LightType::Directional, LightType::Point, LightType::Spot];
        for _ in 0..50000 {
            let ty = types[rng.gen_range(0..3)];
            let color: [f32; 3] = if rng.gen_bool(0.4) {
                [1.0, 1.0, 1.0]
            } else {
                std::array::from_fn(|_| rng.gen_range(0.0..1.0))
            };
            let intensity = if rng.gen_bool(0.4) {
                1.0
            } else {
                rng.gen_range(0.0..100.0)
            };
            let range = if rng.gen_bool(0.4) {
                0.0
            } else {
                rng.gen_range(0.0..100.0)
            };
            let inner = rng.gen_range(0.0..1.0);
            let outer = if rng.gen_bool(0.4) {
                0.0
            } else {
                rng.gen_range(0.0..1.5)
            };

            let light = Light {
                color,
                intensity,
                ty,
                range,
                spot_inner_cone_angle: inner,
                spot_outer_cone_angle: outer,
                ..Default::default()
            };
            let mut json = String::new();
            write_light(&mut json, &light);

            let mut out = vec![0u8; 256];
            let n = unsafe {
                gp_write_light(
                    ty as i32,
                    color.as_ptr(),
                    intensity,
                    range,
                    inner,
                    outer,
                    out.as_mut_ptr(),
                )
            };
            assert_eq!(json, oracle_str(&out, n), "light");
        }
    }

    /// An accessor matches the oracle across component and element types, the
    /// `normalized` flag, and the optional min and max bounds.
    #[test]
    fn write_accessor_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(900);
        let types = [Type::Scalar, Type::Vec2, Type::Vec3, Type::Vec4, Type::Mat4];
        let comps = [
            ComponentType::R8,
            ComponentType::R8u,
            ComponentType::R16,
            ComponentType::R16u,
            ComponentType::R32u,
            ComponentType::R32f,
        ];

        for _ in 0..100_000 {
            let view: usize = rng.gen_range(0..1000);
            let offset: usize = rng.gen_range(0..100000);
            let ty = types[rng.gen_range(0..types.len())];
            let comp = comps[rng.gen_range(0..comps.len())];
            let normalized = rng.gen_bool(0.5);
            let count: usize = rng.gen_range(0..100000);
            let numminmax: usize = if rng.gen_bool(0.5) {
                rng.gen_range(1..4)
            } else {
                0
            };
            let min: Vec<f32> = (0..numminmax)
                .map(|_| rng.gen_range(-100.0..100.0))
                .collect();
            let max: Vec<f32> = (0..numminmax)
                .map(|_| rng.gen_range(-100.0..100.0))
                .collect();

            let mut json = String::new();
            let bounds = if numminmax > 0 {
                Some((min.as_slice(), max.as_slice()))
            } else {
                None
            };
            let format = StreamFormat {
                ty,
                component_type: comp,
                normalized,
                ..StreamFormat::default()
            };
            write_accessor(&mut json, view, offset, format, count, bounds);

            let mut out = vec![0u8; 512];
            let n = unsafe {
                gp_write_accessor(
                    view as i32,
                    offset as i32,
                    ty as i32,
                    comp as i32,
                    normalized as i32,
                    count as i32,
                    min.as_ptr(),
                    max.as_ptr(),
                    numminmax as i32,
                    out.as_mut_ptr(),
                )
            };
            let oracle = std::str::from_utf8(&out[..n as usize]).unwrap();
            assert_eq!(json, oracle, "accessor json");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each enum-to-string mapping returns the exact glTF constant for every
    /// variant, including the `0` and `ATTRIBUTE` fallbacks for invalid component
    /// and attribute types.
    #[test]
    fn enum_strings_match_upstream() {
        assert_eq!(component_type(ComponentType::R8), "5120");
        assert_eq!(component_type(ComponentType::R8u), "5121");
        assert_eq!(component_type(ComponentType::R16), "5122");
        assert_eq!(component_type(ComponentType::R16u), "5123");
        assert_eq!(component_type(ComponentType::R32u), "5125");
        assert_eq!(component_type(ComponentType::R32f), "5126");
        assert_eq!(component_type(ComponentType::Invalid), "0");

        assert_eq!(shape_type(Type::Scalar), "SCALAR");
        assert_eq!(shape_type(Type::Vec2), "VEC2");
        assert_eq!(shape_type(Type::Vec3), "VEC3");
        assert_eq!(shape_type(Type::Vec4), "VEC4");
        assert_eq!(shape_type(Type::Mat2), "MAT2");
        assert_eq!(shape_type(Type::Mat3), "MAT3");
        assert_eq!(shape_type(Type::Mat4), "MAT4");

        assert_eq!(attribute_type(AttributeType::Position), "POSITION");
        assert_eq!(attribute_type(AttributeType::Normal), "NORMAL");
        assert_eq!(attribute_type(AttributeType::Tangent), "TANGENT");
        assert_eq!(attribute_type(AttributeType::Texcoord), "TEXCOORD");
        assert_eq!(attribute_type(AttributeType::Color), "COLOR");
        assert_eq!(attribute_type(AttributeType::Joints), "JOINTS");
        assert_eq!(attribute_type(AttributeType::Weights), "WEIGHTS");
        assert_eq!(attribute_type(AttributeType::Custom), "CUSTOM");
        assert_eq!(attribute_type(AttributeType::Invalid), "ATTRIBUTE");

        assert_eq!(
            animation_path(AnimationPathType::Translation),
            "translation"
        );
        assert_eq!(animation_path(AnimationPathType::Rotation), "rotation");
        assert_eq!(animation_path(AnimationPathType::Scale), "scale");
        assert_eq!(animation_path(AnimationPathType::Weights), "weights");

        assert_eq!(light_type(LightType::Directional), "directional");
        assert_eq!(light_type(LightType::Point), "point");
        assert_eq!(light_type(LightType::Spot), "spot");

        assert_eq!(alpha_mode(AlphaMode::Opaque), "OPAQUE");
        assert_eq!(alpha_mode(AlphaMode::Mask), "MASK");
        assert_eq!(alpha_mode(AlphaMode::Blend), "BLEND");

        assert_eq!(interpolation_type(InterpolationType::Linear), "LINEAR");
        assert_eq!(interpolation_type(InterpolationType::Step), "STEP");
        assert_eq!(
            interpolation_type(InterpolationType::CubicSpline),
            "CUBICSPLINE"
        );

        assert_eq!(compression_mode(Compression::Attribute), "ATTRIBUTES");
        assert_eq!(compression_mode(Compression::Index), "TRIANGLES");
        assert_eq!(compression_mode(Compression::IndexSequence), "INDICES");
        assert_eq!(compression_mode(Compression::None), "");

        assert_eq!(compression_filter(Filter::None), "NONE");
        assert_eq!(compression_filter(Filter::Oct), "OCTAHEDRAL");
        assert_eq!(compression_filter(Filter::Quat), "QUATERNION");
        assert_eq!(compression_filter(Filter::Exp), "EXPONENTIAL");
        assert_eq!(compression_filter(Filter::Color), "COLOR");
    }
}
