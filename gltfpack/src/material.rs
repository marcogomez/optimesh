//! Material comparison and analysis: deciding when two materials are identical
//! (for deduplication) and which vertex attributes and textures a material
//! actually uses.
//!
//! Scalar factors are compared with floating-point equality (so -0 equals +0
//! and NaN is never equal to itself), while fixed-size factor arrays are
//! compared bitwise, so two arrays match only when their bit patterns are
//! identical (there -0 and +0 differ, and equal NaN bit patterns compare equal).

use crate::cgltf::{AlphaMode, Image, TextureTransform};
use crate::cgltf::{
    Anisotropy, Clearcoat, DiffuseTransmission, Dispersion, Document, EmissiveStrength, Ior,
    Iridescence, Material, PbrMetallicRoughness, PbrSpecularGlossiness, Sheen, Specular, Texture,
    TextureView, Transmission, Volume,
};
use crate::data::{ImageInfo, MaterialInfo, Mesh, Settings, TextureInfo, TextureKind};
use crate::image::{has_alpha, read_image};
use crate::mesh::are_extras_equal;

/// Whether two equal-length factor arrays share identical bit patterns.
fn bits_eq(a: &[f32], b: &[f32]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Whether two textures reference the same image, sampler, and codec variants.
fn are_textures_equal(lhs: &Texture, rhs: &Texture) -> bool {
    lhs.image == rhs.image
        && lhs.sampler == rhs.sampler
        && lhs.basisu_image == rhs.basisu_image
        && lhs.webp_image == rhs.webp_image
}

/// Whether two texture references are equivalent, comparing transforms and, when
/// they point at different texture entries, their content.
fn are_texture_views_equal(doc: &Document, lhs: &TextureView, rhs: &TextureView) -> bool {
    if lhs.has_transform != rhs.has_transform {
        return false;
    }

    if lhs.has_transform {
        let lt = &lhs.transform;
        let rt = &rhs.transform;
        if !bits_eq(&lt.offset, &rt.offset) {
            return false;
        }
        if lt.rotation != rt.rotation {
            return false;
        }
        if !bits_eq(&lt.scale, &rt.scale) {
            return false;
        }
        if lt.texcoord != rt.texcoord {
            return false;
        }
    }

    if lhs.texture != rhs.texture {
        match (lhs.texture, rhs.texture) {
            (Some(l), Some(r)) if are_textures_equal(&doc.textures[l], &doc.textures[r]) => {}
            _ => return false,
        }
    }

    if lhs.texcoord != rhs.texcoord {
        return false;
    }
    if lhs.scale != rhs.scale {
        return false;
    }

    true
}

/// Whether two metallic-roughness blocks match: both texture references and the
/// base-color, metallic, and roughness factors.
fn pbr_metallic_roughness_equal(
    doc: &Document,
    lhs: &PbrMetallicRoughness,
    rhs: &PbrMetallicRoughness,
) -> bool {
    are_texture_views_equal(doc, &lhs.base_color_texture, &rhs.base_color_texture)
        && are_texture_views_equal(
            doc,
            &lhs.metallic_roughness_texture,
            &rhs.metallic_roughness_texture,
        )
        && bits_eq(&lhs.base_color_factor, &rhs.base_color_factor)
        && lhs.metallic_factor == rhs.metallic_factor
        && lhs.roughness_factor == rhs.roughness_factor
}

/// Whether two specular-glossiness blocks match: both textures and the diffuse,
/// specular, and glossiness factors.
fn pbr_specular_glossiness_equal(
    doc: &Document,
    lhs: &PbrSpecularGlossiness,
    rhs: &PbrSpecularGlossiness,
) -> bool {
    are_texture_views_equal(doc, &lhs.diffuse_texture, &rhs.diffuse_texture)
        && are_texture_views_equal(
            doc,
            &lhs.specular_glossiness_texture,
            &rhs.specular_glossiness_texture,
        )
        && bits_eq(&lhs.diffuse_factor, &rhs.diffuse_factor)
        && bits_eq(&lhs.specular_factor, &rhs.specular_factor)
        && lhs.glossiness_factor == rhs.glossiness_factor
}

/// Whether two clearcoat blocks match: the three textures and both factors.
fn clearcoat_equal(doc: &Document, lhs: &Clearcoat, rhs: &Clearcoat) -> bool {
    are_texture_views_equal(doc, &lhs.clearcoat_texture, &rhs.clearcoat_texture)
        && are_texture_views_equal(
            doc,
            &lhs.clearcoat_roughness_texture,
            &rhs.clearcoat_roughness_texture,
        )
        && are_texture_views_equal(
            doc,
            &lhs.clearcoat_normal_texture,
            &rhs.clearcoat_normal_texture,
        )
        && lhs.clearcoat_factor == rhs.clearcoat_factor
        && lhs.clearcoat_roughness_factor == rhs.clearcoat_roughness_factor
}

/// Whether two transmission blocks match: the texture and factor.
fn transmission_equal(doc: &Document, lhs: &Transmission, rhs: &Transmission) -> bool {
    are_texture_views_equal(doc, &lhs.transmission_texture, &rhs.transmission_texture)
        && lhs.transmission_factor == rhs.transmission_factor
}

/// Whether two IOR blocks share the same index of refraction.
fn ior_equal(lhs: &Ior, rhs: &Ior) -> bool {
    lhs.ior == rhs.ior
}

/// Whether two specular blocks match: both textures and the specular and color
/// factors.
fn specular_equal(doc: &Document, lhs: &Specular, rhs: &Specular) -> bool {
    are_texture_views_equal(doc, &lhs.specular_texture, &rhs.specular_texture)
        && are_texture_views_equal(
            doc,
            &lhs.specular_color_texture,
            &rhs.specular_color_texture,
        )
        && lhs.specular_factor == rhs.specular_factor
        && bits_eq(&lhs.specular_color_factor, &rhs.specular_color_factor)
}

/// Whether two sheen blocks match: both textures and the color and roughness
/// factors.
fn sheen_equal(doc: &Document, lhs: &Sheen, rhs: &Sheen) -> bool {
    are_texture_views_equal(doc, &lhs.sheen_color_texture, &rhs.sheen_color_texture)
        && bits_eq(&lhs.sheen_color_factor, &rhs.sheen_color_factor)
        && are_texture_views_equal(
            doc,
            &lhs.sheen_roughness_texture,
            &rhs.sheen_roughness_texture,
        )
        && lhs.sheen_roughness_factor == rhs.sheen_roughness_factor
}

/// Whether two volume blocks match: the thickness texture and factor plus the
/// attenuation color and distance.
fn volume_equal(doc: &Document, lhs: &Volume, rhs: &Volume) -> bool {
    are_texture_views_equal(doc, &lhs.thickness_texture, &rhs.thickness_texture)
        && lhs.thickness_factor == rhs.thickness_factor
        && bits_eq(&lhs.attenuation_color, &rhs.attenuation_color)
        && lhs.attenuation_distance == rhs.attenuation_distance
}

/// Whether two emissive-strength blocks share the same multiplier.
fn emissive_strength_equal(lhs: &EmissiveStrength, rhs: &EmissiveStrength) -> bool {
    lhs.emissive_strength == rhs.emissive_strength
}

/// Whether two iridescence blocks match: both textures, the factor, the IOR,
/// and the thickness range.
fn iridescence_equal(doc: &Document, lhs: &Iridescence, rhs: &Iridescence) -> bool {
    lhs.iridescence_factor == rhs.iridescence_factor
        && are_texture_views_equal(doc, &lhs.iridescence_texture, &rhs.iridescence_texture)
        && lhs.iridescence_ior == rhs.iridescence_ior
        && lhs.iridescence_thickness_min == rhs.iridescence_thickness_min
        && lhs.iridescence_thickness_max == rhs.iridescence_thickness_max
        && are_texture_views_equal(
            doc,
            &lhs.iridescence_thickness_texture,
            &rhs.iridescence_thickness_texture,
        )
}

/// Whether two anisotropy blocks match: strength, rotation, and texture.
fn anisotropy_equal(doc: &Document, lhs: &Anisotropy, rhs: &Anisotropy) -> bool {
    lhs.anisotropy_strength == rhs.anisotropy_strength
        && lhs.anisotropy_rotation == rhs.anisotropy_rotation
        && are_texture_views_equal(doc, &lhs.anisotropy_texture, &rhs.anisotropy_texture)
}

/// Whether two dispersion blocks share the same amount.
fn dispersion_equal(lhs: &Dispersion, rhs: &Dispersion) -> bool {
    lhs.dispersion == rhs.dispersion
}

/// Whether two diffuse-transmission blocks match: both textures, the factor,
/// and the color factor.
fn diffuse_transmission_equal(
    doc: &Document,
    lhs: &DiffuseTransmission,
    rhs: &DiffuseTransmission,
) -> bool {
    lhs.diffuse_transmission_factor == rhs.diffuse_transmission_factor
        && bits_eq(
            &lhs.diffuse_transmission_color_factor,
            &rhs.diffuse_transmission_color_factor,
        )
        && are_texture_views_equal(
            doc,
            &lhs.diffuse_transmission_texture,
            &rhs.diffuse_transmission_texture,
        )
        && are_texture_views_equal(
            doc,
            &lhs.diffuse_transmission_color_texture,
            &rhs.diffuse_transmission_color_texture,
        )
}

/// Whether two materials are interchangeable: every present component matches
/// and the base material fields agree.
pub fn are_materials_equal(
    doc: &Document,
    lhs: &Material,
    rhs: &Material,
    settings: &Settings,
) -> bool {
    if lhs.has_pbr_metallic_roughness != rhs.has_pbr_metallic_roughness {
        return false;
    }
    if lhs.has_pbr_metallic_roughness
        && !pbr_metallic_roughness_equal(
            doc,
            &lhs.pbr_metallic_roughness,
            &rhs.pbr_metallic_roughness,
        )
    {
        return false;
    }

    if lhs.has_pbr_specular_glossiness != rhs.has_pbr_specular_glossiness {
        return false;
    }
    if lhs.has_pbr_specular_glossiness
        && !pbr_specular_glossiness_equal(
            doc,
            &lhs.pbr_specular_glossiness,
            &rhs.pbr_specular_glossiness,
        )
    {
        return false;
    }

    if lhs.has_clearcoat != rhs.has_clearcoat {
        return false;
    }
    if lhs.has_clearcoat && !clearcoat_equal(doc, &lhs.clearcoat, &rhs.clearcoat) {
        return false;
    }

    if lhs.has_transmission != rhs.has_transmission {
        return false;
    }
    if lhs.has_transmission && !transmission_equal(doc, &lhs.transmission, &rhs.transmission) {
        return false;
    }

    if lhs.has_ior != rhs.has_ior {
        return false;
    }
    if lhs.has_ior && !ior_equal(&lhs.ior, &rhs.ior) {
        return false;
    }

    if lhs.has_specular != rhs.has_specular {
        return false;
    }
    if lhs.has_specular && !specular_equal(doc, &lhs.specular, &rhs.specular) {
        return false;
    }

    if lhs.has_sheen != rhs.has_sheen {
        return false;
    }
    if lhs.has_sheen && !sheen_equal(doc, &lhs.sheen, &rhs.sheen) {
        return false;
    }

    if lhs.has_volume != rhs.has_volume {
        return false;
    }
    if lhs.has_volume && !volume_equal(doc, &lhs.volume, &rhs.volume) {
        return false;
    }

    if lhs.has_emissive_strength != rhs.has_emissive_strength {
        return false;
    }
    if lhs.has_emissive_strength
        && !emissive_strength_equal(&lhs.emissive_strength, &rhs.emissive_strength)
    {
        return false;
    }

    if lhs.has_iridescence != rhs.has_iridescence {
        return false;
    }
    if lhs.has_iridescence && !iridescence_equal(doc, &lhs.iridescence, &rhs.iridescence) {
        return false;
    }

    if lhs.has_anisotropy != rhs.has_anisotropy {
        return false;
    }
    if lhs.has_anisotropy && !anisotropy_equal(doc, &lhs.anisotropy, &rhs.anisotropy) {
        return false;
    }

    if lhs.has_dispersion != rhs.has_dispersion {
        return false;
    }
    if lhs.has_dispersion && !dispersion_equal(&lhs.dispersion, &rhs.dispersion) {
        return false;
    }

    if lhs.has_diffuse_transmission != rhs.has_diffuse_transmission {
        return false;
    }
    if lhs.has_diffuse_transmission
        && !diffuse_transmission_equal(doc, &lhs.diffuse_transmission, &rhs.diffuse_transmission)
    {
        return false;
    }

    if !are_texture_views_equal(doc, &lhs.normal_texture, &rhs.normal_texture) {
        return false;
    }
    if !are_texture_views_equal(doc, &lhs.occlusion_texture, &rhs.occlusion_texture) {
        return false;
    }
    if !are_texture_views_equal(doc, &lhs.emissive_texture, &rhs.emissive_texture) {
        return false;
    }

    if !bits_eq(&lhs.emissive_factor, &rhs.emissive_factor) {
        return false;
    }
    if lhs.alpha_mode != rhs.alpha_mode {
        return false;
    }
    if lhs.alpha_cutoff != rhs.alpha_cutoff {
        return false;
    }
    if lhs.double_sided != rhs.double_sided {
        return false;
    }
    if lhs.unlit != rhs.unlit {
        return false;
    }

    if settings.keep_extras && !are_extras_equal(&lhs.extras, &rhs.extras) {
        return false;
    }

    true
}

/// Whether a material's name should hold it back from deduplication.
fn named_kept(doc: &Document, index: usize, settings: &Settings) -> bool {
    settings.keep_materials
        && doc.materials[index]
            .name
            .as_deref()
            .is_some_and(|n| !n.is_empty())
}

/// Collapses duplicate materials, pointing each mesh's material (and variant
/// materials) at the first identical material found.
pub fn merge_mesh_materials(doc: &Document, meshes: &mut [Mesh], settings: &Settings) {
    let mut material_remap: Vec<usize> = (0..doc.materials.len()).collect();

    for (i, slot) in material_remap.iter_mut().enumerate() {
        if named_kept(doc, i, settings) {
            continue;
        }
        for j in 0..i {
            if named_kept(doc, j, settings) {
                continue;
            }
            if are_materials_equal(doc, &doc.materials[i], &doc.materials[j], settings) {
                *slot = j;
                break;
            }
        }
    }

    for mesh in meshes.iter_mut() {
        if let Some(m) = mesh.material {
            mesh.material = Some(material_remap[m]);
        }
        for variant in &mut mesh.variants {
            if let Some(m) = variant.material {
                variant.material = Some(material_remap[m]);
            }
        }
    }
}

/// Marks every material referenced by a mesh (or, when requested, every named
/// material) as needed so it is retained.
pub fn mark_needed_materials(
    doc: &Document,
    materials: &mut [MaterialInfo],
    meshes: &[Mesh],
    settings: &Settings,
) {
    for mesh in meshes {
        if let Some(m) = mesh.material {
            materials[m].keep = true;
        }
        for variant in &mesh.variants {
            if let Some(m) = variant.material {
                materials[m].keep = true;
            }
        }
    }

    if settings.keep_materials {
        for (i, material) in doc.materials.iter().enumerate() {
            if material.name.as_deref().is_some_and(|n| !n.is_empty()) {
                materials[i].keep = true;
            }
        }
    }
}

/// The image a texture resolves to, preferring the plain image, then the
/// Basis Universal variant, then the WebP variant.
fn get_texture_image(doc: &Document, texture: Option<usize>) -> Option<usize> {
    let t = &doc.textures[texture?];
    if t.image.is_some() {
        return t.image;
    }
    if t.basisu_image.is_some() {
        return t.basisu_image;
    }
    if t.webp_image.is_some() {
        return t.webp_image;
    }
    None
}

/// Records what one texture reference contributes: a kept texture, a sampled UV
/// set, tangent need, and the usage classification of its image.
fn analyze_material_texture(
    doc: &Document,
    view: &TextureView,
    kind: TextureKind,
    mi: &mut MaterialInfo,
    textures: &mut [TextureInfo],
    images: &mut [ImageInfo],
) {
    mi.uses_texture_transform |= view.has_transform && is_valid_transform(&view.transform);

    if let Some(t) = view.texture {
        textures[t].keep = true;
        mi.texture_set_mask |= 1u32.wrapping_shl(view.texcoord as u32);
        mi.needs_tangents |= kind == TextureKind::Normal;
    }

    if let Some(img) = get_texture_image(doc, view.texture) {
        let info = &mut images[img];
        if info.kind == TextureKind::Generic || info.kind > kind {
            info.kind = kind;
        }
        info.normal_map |= kind == TextureKind::Normal;
        info.srgb |= kind == TextureKind::Color;
    }
}

/// Analyzes one material, classifying every texture it samples.
fn analyze_material(
    doc: &Document,
    index: usize,
    mi: &mut MaterialInfo,
    textures: &mut [TextureInfo],
    images: &mut [ImageInfo],
) {
    let material = &doc.materials[index];

    if material.has_pbr_metallic_roughness {
        analyze_material_texture(
            doc,
            &material.pbr_metallic_roughness.base_color_texture,
            TextureKind::Color,
            mi,
            textures,
            images,
        );
        analyze_material_texture(
            doc,
            &material.pbr_metallic_roughness.metallic_roughness_texture,
            TextureKind::Attrib,
            mi,
            textures,
            images,
        );
    }

    if material.has_pbr_specular_glossiness {
        analyze_material_texture(
            doc,
            &material.pbr_specular_glossiness.diffuse_texture,
            TextureKind::Color,
            mi,
            textures,
            images,
        );
        analyze_material_texture(
            doc,
            &material.pbr_specular_glossiness.specular_glossiness_texture,
            TextureKind::Attrib,
            mi,
            textures,
            images,
        );
    }

    if material.has_clearcoat {
        analyze_material_texture(
            doc,
            &material.clearcoat.clearcoat_texture,
            TextureKind::Attrib,
            mi,
            textures,
            images,
        );
        analyze_material_texture(
            doc,
            &material.clearcoat.clearcoat_roughness_texture,
            TextureKind::Attrib,
            mi,
            textures,
            images,
        );
        analyze_material_texture(
            doc,
            &material.clearcoat.clearcoat_normal_texture,
            TextureKind::Normal,
            mi,
            textures,
            images,
        );
    }

    if material.has_transmission {
        analyze_material_texture(
            doc,
            &material.transmission.transmission_texture,
            TextureKind::Attrib,
            mi,
            textures,
            images,
        );
    }

    if material.has_specular {
        analyze_material_texture(
            doc,
            &material.specular.specular_texture,
            TextureKind::Attrib,
            mi,
            textures,
            images,
        );
        analyze_material_texture(
            doc,
            &material.specular.specular_color_texture,
            TextureKind::Color,
            mi,
            textures,
            images,
        );
    }

    if material.has_sheen {
        analyze_material_texture(
            doc,
            &material.sheen.sheen_color_texture,
            TextureKind::Color,
            mi,
            textures,
            images,
        );
        analyze_material_texture(
            doc,
            &material.sheen.sheen_roughness_texture,
            TextureKind::Attrib,
            mi,
            textures,
            images,
        );
    }

    if material.has_volume {
        analyze_material_texture(
            doc,
            &material.volume.thickness_texture,
            TextureKind::Attrib,
            mi,
            textures,
            images,
        );
    }

    if material.has_iridescence {
        analyze_material_texture(
            doc,
            &material.iridescence.iridescence_texture,
            TextureKind::Attrib,
            mi,
            textures,
            images,
        );
        analyze_material_texture(
            doc,
            &material.iridescence.iridescence_thickness_texture,
            TextureKind::Attrib,
            mi,
            textures,
            images,
        );
    }

    if material.has_anisotropy {
        analyze_material_texture(
            doc,
            &material.anisotropy.anisotropy_texture,
            TextureKind::Normal,
            mi,
            textures,
            images,
        );
    }

    if material.has_diffuse_transmission {
        analyze_material_texture(
            doc,
            &material.diffuse_transmission.diffuse_transmission_texture,
            TextureKind::Attrib,
            mi,
            textures,
            images,
        );
        analyze_material_texture(
            doc,
            &material
                .diffuse_transmission
                .diffuse_transmission_color_texture,
            TextureKind::Color,
            mi,
            textures,
            images,
        );
    }

    analyze_material_texture(
        doc,
        &material.normal_texture,
        TextureKind::Normal,
        mi,
        textures,
        images,
    );
    analyze_material_texture(
        doc,
        &material.occlusion_texture,
        TextureKind::Attrib,
        mi,
        textures,
        images,
    );
    analyze_material_texture(
        doc,
        &material.emissive_texture,
        TextureKind::Color,
        mi,
        textures,
        images,
    );

    if material.unlit {
        mi.unlit = true;
    }
}

/// Analyzes every material, filling the per-material, per-texture, and per-image
/// usage records.
pub fn analyze_materials(
    doc: &Document,
    materials: &mut [MaterialInfo],
    textures: &mut [TextureInfo],
    images: &mut [ImageInfo],
) {
    for i in 0..doc.materials.len() {
        analyze_material(doc, i, &mut materials[i], textures, images);
    }
}

/// The decoded channel count of an image (3 or 4), or -1 if it cannot be read;
/// memoized into `info.channels`.
fn get_channels(
    doc: &Document,
    image: &Image,
    info: &mut ImageInfo,
    input_path: Option<&str>,
) -> i32 {
    if info.channels != 0 {
        return info.channels;
    }
    info.channels = match read_image(doc, image, input_path) {
        Some((data, mime)) => {
            if has_alpha(&data, &mime) {
                4
            } else {
                3
            }
        }
        None => -1,
    };
    info.channels
}

/// Whether a material's alpha is meaningful: a non-opaque factor, or a color
/// texture whose image carries an alpha channel.
fn should_keep_alpha(
    doc: &Document,
    color: &TextureView,
    alpha: f32,
    input_path: Option<&str>,
    images: &mut [ImageInfo],
) -> bool {
    if alpha != 1.0 {
        return true;
    }
    match get_texture_image(doc, color.texture) {
        Some(img) => get_channels(doc, &doc.images[img], &mut images[img], input_path) == 4,
        None => false,
    }
}

/// Whether material `index` should retain its non-opaque alpha mode.
fn material_keeps_alpha(
    doc: &Document,
    index: usize,
    input_path: Option<&str>,
    images: &mut [ImageInfo],
) -> bool {
    let m = &doc.materials[index];
    if m.has_pbr_metallic_roughness
        && should_keep_alpha(
            doc,
            &m.pbr_metallic_roughness.base_color_texture,
            m.pbr_metallic_roughness.base_color_factor[3],
            input_path,
            images,
        )
    {
        return true;
    }
    if m.has_pbr_specular_glossiness
        && should_keep_alpha(
            doc,
            &m.pbr_specular_glossiness.diffuse_texture,
            m.pbr_specular_glossiness.diffuse_factor[3],
            input_path,
            images,
        )
    {
        return true;
    }
    false
}

/// Resets the alpha mode to opaque for materials whose alpha turns out to carry
/// no information (no per-vertex alpha and no alpha texture/factor).
pub fn optimize_materials(
    doc: &mut Document,
    materials: &[MaterialInfo],
    images: &mut [ImageInfo],
    input_path: Option<&str>,
) {
    for (i, mi) in materials.iter().enumerate() {
        if doc.materials[i].alpha_mode == AlphaMode::Opaque || mi.mesh_alpha {
            continue;
        }
        if material_keeps_alpha(doc, i, input_path, images) {
            continue;
        }
        doc.materials[i].alpha_mode = AlphaMode::Opaque;
        doc.materials[i].alpha_cutoff = 0.5;
    }
}

/// Deduplicates identical kept textures, assigning each surviving texture a
/// sequential output index.
pub fn merge_textures(doc: &Document, textures: &mut [TextureInfo]) {
    let mut offset = 0;
    for i in 0..textures.len() {
        if !textures[i].keep {
            continue;
        }
        for j in 0..i {
            if textures[j].keep && are_textures_equal(&doc.textures[i], &doc.textures[j]) {
                textures[i].keep = false;
                textures[i].remap = textures[j].remap;
                break;
            }
        }
        if textures[i].keep {
            textures[i].remap = offset;
            offset += 1;
        }
    }
}

/// Whether a texture transform departs from the identity (and so must be kept).
pub fn is_valid_transform(transform: &TextureTransform) -> bool {
    transform.offset[0] != 0.0
        || transform.offset[1] != 0.0
        || transform.scale[0] != 1.0
        || transform.scale[1] != 1.0
        || transform.rotation != 0.0
}

#[cfg(all(test, feature = "oracle"))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::cgltf::parse;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        fn gp_materials_equal(json: *const u8, len: i32, i: i32, j: i32, keep_extras: i32) -> i32;
        fn gp_merge_mesh_materials(
            json: *const u8,
            len: i32,
            num_meshes: i32,
            mesh_mats: *const i32,
            keep_materials: i32,
            out_mats: *mut i32,
        ) -> i32;
        fn gp_merge_textures(
            json: *const u8,
            len: i32,
            keep: *const i32,
            out_keep: *mut i32,
            out_remap: *mut i32,
        ) -> i32;
        fn gp_optimize_materials(
            json: *const u8,
            len: i32,
            mesh_alpha: *const i32,
            out_alpha_mode: *mut i32,
            out_alpha_cutoff: *mut f32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_analyze_materials(
            json: *const u8,
            len: i32,
            out_utt: *mut i32,
            out_nt: *mut i32,
            out_unlit: *mut i32,
            out_mask: *mut u32,
            out_tex_keep: *mut i32,
            out_img_kind: *mut i32,
            out_img_nm: *mut i32,
            out_img_srgb: *mut i32,
            out_counts: *mut i32,
        ) -> i32;
    }

    /// Builds one material from small value sets so that distinct materials
    /// frequently collide, exercising every equality branch.
    fn gen_material(rng: &mut ChaCha8Rng) -> String {
        let mut parts: Vec<String> = Vec::new();

        // Some materials are named (only matters when keep_materials is set).
        match rng.gen_range(0..3) {
            0 => parts.push("\"name\":\"red\"".to_string()),
            1 => parts.push("\"name\":\"\"".to_string()),
            _ => {}
        }

        let bcf = [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 0.5, 0.0, 1.0],
            [0.5, 0.5, 0.5, 0.5],
        ][rng.gen_range(0..3)];
        let mr = [0.0f32, 0.5, 1.0];
        let mut pbr = format!(
            "\"baseColorFactor\":[{},{},{},{}],\"metallicFactor\":{},\"roughnessFactor\":{}",
            bcf[0],
            bcf[1],
            bcf[2],
            bcf[3],
            mr[rng.gen_range(0..3)],
            mr[rng.gen_range(0..3)]
        );
        if rng.gen_bool(0.5) {
            let mut tex = format!(
                "\"index\":{},\"texCoord\":{}",
                rng.gen_range(0..3),
                rng.gen_range(0..2)
            );
            if rng.gen_bool(0.5) {
                // Sometimes identity (offset 0, scale 1), sometimes not.
                let off = [0.0f32, 0.5][rng.gen_range(0..2)];
                let sc = [1.0f32, 2.0][rng.gen_range(0..2)];
                tex += &format!(",\"extensions\":{{\"KHR_texture_transform\":{{\"offset\":[{off},0],\"scale\":[{sc},1]}}}}");
            }
            pbr += &format!(",\"baseColorTexture\":{{{tex}}}");
        }
        parts.push(format!("\"pbrMetallicRoughness\":{{{pbr}}}"));

        let am = ["OPAQUE", "MASK", "BLEND"][rng.gen_range(0..3)];
        parts.push(format!("\"alphaMode\":\"{am}\""));
        if am == "MASK" {
            parts.push(format!(
                "\"alphaCutoff\":{}",
                [0.25f32, 0.5][rng.gen_range(0..2)]
            ));
        }
        if rng.gen_bool(0.5) {
            parts.push("\"doubleSided\":true".to_string());
        }

        let ef = [[0.0f32, 0.0, 0.0], [1.0, 0.5, 0.0]][rng.gen_range(0..2)];
        parts.push(format!(
            "\"emissiveFactor\":[{},{},{}]",
            ef[0], ef[1], ef[2]
        ));
        if rng.gen_bool(0.4) {
            parts.push(format!(
                "\"normalTexture\":{{\"index\":{}}}",
                rng.gen_range(0..3)
            ));
        }

        let mut exts: Vec<String> = Vec::new();
        if rng.gen_bool(0.4) {
            exts.push(format!(
                "\"KHR_materials_emissive_strength\":{{\"emissiveStrength\":{}}}",
                [1.0f32, 2.5][rng.gen_range(0..2)]
            ));
        }
        if rng.gen_bool(0.3) {
            exts.push(format!(
                "\"KHR_materials_clearcoat\":{{\"clearcoatFactor\":{}}}",
                [0.0f32, 1.0][rng.gen_range(0..2)]
            ));
        }
        if rng.gen_bool(0.3) {
            exts.push(format!(
                "\"KHR_materials_ior\":{{\"ior\":{}}}",
                [1.0f32, 1.5][rng.gen_range(0..2)]
            ));
        }
        if rng.gen_bool(0.3) {
            exts.push(format!(
                "\"KHR_materials_specular\":{{\"specularFactor\":{}}}",
                [0.5f32, 1.0][rng.gen_range(0..2)]
            ));
        }
        if !exts.is_empty() {
            parts.push(format!("\"extensions\":{{{}}}", exts.join(",")));
        }

        if rng.gen_bool(0.3) {
            parts.push(format!("\"extras\":{{\"id\":{}}}", rng.gen_range(0..3)));
        }

        format!("{{{}}}", parts.join(","))
    }

    /// Checks `are_materials_equal` for every material pair against the oracle,
    /// with `keep_extras` off and on, over random materials that frequently collide.
    #[test]
    fn materials_equal_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(600);

        for _ in 0..3000 {
            let count = rng.gen_range(2..6);
            let materials: Vec<String> = (0..count).map(|_| gen_material(&mut rng)).collect();
            let json = format!(
                "{{\"asset\":{{\"version\":\"2.0\"}},\
                 \"images\":[{{\"uri\":\"a.png\"}},{{\"uri\":\"b.png\"}}],\
                 \"samplers\":[{{}},{{\"magFilter\":9729}}],\
                 \"textures\":[{{\"source\":0,\"sampler\":0}},{{\"source\":1,\"sampler\":1}},{{\"source\":0,\"sampler\":1}}],\
                 \"materials\":[{}]}}",
                materials.join(",")
            );
            let bytes = json.as_bytes();
            let doc = parse(bytes).expect("parse glTF");
            assert_eq!(doc.materials.len(), count, "material count");

            for keep_extras in [false, true] {
                let settings = Settings {
                    keep_extras,
                    ..Default::default()
                };
                for i in 0..count {
                    for j in 0..count {
                        let rust = are_materials_equal(
                            &doc,
                            &doc.materials[i],
                            &doc.materials[j],
                            &settings,
                        );
                        let oracle = unsafe {
                            gp_materials_equal(
                                bytes.as_ptr(),
                                bytes.len() as i32,
                                i as i32,
                                j as i32,
                                keep_extras as i32,
                            )
                        };
                        assert!(oracle >= 0, "oracle parse failed for {json}");
                        assert_eq!(
                            rust as i32, oracle,
                            "materials_equal i={i} j={j} keep_extras={keep_extras}\n{json}"
                        );
                    }
                }
            }
        }
    }

    /// Checks that `merge_mesh_materials` remaps each mesh onto the first identical
    /// material as the oracle does, with `keep_materials` off and on.
    #[test]
    fn merge_mesh_materials_matches_oracle() {
        use crate::data::Mesh;
        let mut rng = ChaCha8Rng::seed_from_u64(601);

        for _ in 0..3000 {
            let count: usize = rng.gen_range(2..6);
            let materials: Vec<String> = (0..count).map(|_| gen_material(&mut rng)).collect();
            let json = format!(
                "{{\"asset\":{{\"version\":\"2.0\"}},\
                 \"images\":[{{\"uri\":\"a.png\"}},{{\"uri\":\"b.png\"}}],\
                 \"samplers\":[{{}},{{\"magFilter\":9729}}],\
                 \"textures\":[{{\"source\":0,\"sampler\":0}},{{\"source\":1,\"sampler\":1}},{{\"source\":0,\"sampler\":1}}],\
                 \"materials\":[{}]}}",
                materials.join(",")
            );
            let bytes = json.as_bytes();
            let doc = parse(bytes).expect("parse glTF");

            let num_meshes = rng.gen_range(1..6);
            let mesh_mats: Vec<i32> = (0..num_meshes)
                .map(|_| rng.gen_range(-1..count as i32))
                .collect();

            for keep_materials in [false, true] {
                let settings = Settings {
                    keep_materials,
                    ..Default::default()
                };
                let mut meshes: Vec<Mesh> = mesh_mats
                    .iter()
                    .map(|&m| Mesh {
                        material: if m < 0 { None } else { Some(m as usize) },
                        ..Default::default()
                    })
                    .collect();

                let mut out_mats = vec![0i32; num_meshes];
                let rc = unsafe {
                    gp_merge_mesh_materials(
                        bytes.as_ptr(),
                        bytes.len() as i32,
                        num_meshes as i32,
                        mesh_mats.as_ptr(),
                        keep_materials as i32,
                        out_mats.as_mut_ptr(),
                    )
                };
                assert_eq!(rc, 0, "oracle parse failed\n{json}");

                merge_mesh_materials(&doc, &mut meshes, &settings);
                for (m, mesh) in meshes.iter().enumerate() {
                    let rust = mesh.material.map_or(-1, |x| x as i32);
                    assert_eq!(
                        rust, out_mats[m],
                        "mesh {m} material keep_materials={keep_materials}\n{json}"
                    );
                }
            }
        }
    }

    /// Standard base64 encoding for the png `data:` uris.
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

    /// A minimal PNG with the given color type (6 = RGBA, 2 = RGB).
    fn png(color_type: u8) -> Vec<u8> {
        let mut d = Vec::new();
        d.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        d.extend_from_slice(&13u32.to_be_bytes());
        d.extend_from_slice(b"IHDR");
        d.extend_from_slice(&4u32.to_be_bytes());
        d.extend_from_slice(&4u32.to_be_bytes());
        d.push(8);
        d.push(color_type);
        d.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0]);
        d
    }

    /// Checks that `merge_textures` collapses identical kept textures and assigns
    /// the same sequential remap indices as the oracle, over random textures with
    /// random keep flags.
    #[test]
    fn merge_textures_matches_oracle() {
        use crate::cgltf::parse;
        let mut rng = ChaCha8Rng::seed_from_u64(603);

        for _ in 0..4000 {
            let count = rng.gen_range(1..6);
            // Small source/sampler pool so identical textures collide.
            let textures: Vec<String> = (0..count)
                .map(|_| {
                    let mut f = vec![format!("\"source\":{}", rng.gen_range(0..2))];
                    if rng.gen_bool(0.7) {
                        f.push(format!("\"sampler\":{}", rng.gen_range(0..2)));
                    }
                    format!("{{{}}}", f.join(","))
                })
                .collect();
            let json = format!(
                "{{\"asset\":{{\"version\":\"2.0\"}},\"images\":[{{\"uri\":\"a.png\"}},{{\"uri\":\"b.png\"}}],\
                 \"samplers\":[{{}},{{\"magFilter\":9729}}],\"textures\":[{}]}}",
                textures.join(",")
            );
            let bytes = json.as_bytes();
            let doc = parse(bytes).expect("parse glTF");

            let keep: Vec<i32> = (0..doc.textures.len())
                .map(|_| rng.gen_bool(0.8) as i32)
                .collect();
            let mut tinfo: Vec<TextureInfo> = keep
                .iter()
                .map(|&k| TextureInfo {
                    keep: k != 0,
                    ..Default::default()
                })
                .collect();
            merge_textures(&doc, &mut tinfo);

            let mut out_keep = vec![0i32; doc.textures.len()];
            let mut out_remap = vec![0i32; doc.textures.len()];
            let rc = unsafe {
                gp_merge_textures(
                    bytes.as_ptr(),
                    bytes.len() as i32,
                    keep.as_ptr(),
                    out_keep.as_mut_ptr(),
                    out_remap.as_mut_ptr(),
                )
            };
            assert_eq!(rc, 0, "parse\n{json}");
            for (i, t) in tinfo.iter().enumerate() {
                assert_eq!(t.keep as i32, out_keep[i], "keep {i}\n{json}");
                assert_eq!(t.remap, out_remap[i], "remap {i}\n{json}");
            }
        }
    }

    /// Checks that `optimize_materials` resets each material's alpha mode and cutoff
    /// to match the oracle, given random alpha factors, rgb or rgba base-color
    /// textures, and mesh-alpha flags.
    #[test]
    fn optimize_materials_matches_oracle() {
        use crate::cgltf::parse;
        use crate::data::{ImageInfo, MaterialInfo};
        let mut rng = ChaCha8Rng::seed_from_u64(604);

        for _ in 0..4000 {
            // Two images: one RGBA (alpha), one RGB.
            let img_rgba = format!("data:image/png;base64,{}", b64(&png(6)));
            let img_rgb = format!("data:image/png;base64,{}", b64(&png(2)));

            let count = rng.gen_range(1..5);
            let materials: Vec<String> = (0..count)
                .map(|_| {
                    let mode = ["OPAQUE", "MASK", "BLEND"][rng.gen_range(0..3)];
                    let mut f = vec![format!("\"alphaMode\":\"{mode}\"")];
                    if mode == "MASK" {
                        f.push("\"alphaCutoff\":0.25".to_string());
                    }
                    // Base color factor alpha + optional base color texture.
                    let a = [1.0f32, 0.5][rng.gen_range(0..2)];
                    let tex = if rng.gen_bool(0.6) {
                        format!(
                            ",\"baseColorTexture\":{{\"index\":{}}}",
                            rng.gen_range(0..2)
                        )
                    } else {
                        String::new()
                    };
                    f.push(format!(
                        "\"pbrMetallicRoughness\":{{\"baseColorFactor\":[1,1,1,{a}]{tex}}}"
                    ));
                    format!("{{{}}}", f.join(","))
                })
                .collect();

            let json = format!(
                "{{\"asset\":{{\"version\":\"2.0\"}},\
                 \"images\":[{{\"uri\":\"{img_rgba}\"}},{{\"uri\":\"{img_rgb}\"}}],\
                 \"textures\":[{{\"source\":0}},{{\"source\":1}}],\
                 \"materials\":[{}]}}",
                materials.join(",")
            );
            let bytes = json.as_bytes();
            let mut doc = parse(bytes).expect("parse glTF");

            let mesh_alpha: Vec<i32> = (0..count).map(|_| rng.gen_bool(0.3) as i32).collect();
            let minfo: Vec<MaterialInfo> = mesh_alpha
                .iter()
                .map(|&a| MaterialInfo {
                    mesh_alpha: a != 0,
                    ..Default::default()
                })
                .collect();
            let mut images = vec![ImageInfo::default(); doc.images.len()];
            optimize_materials(&mut doc, &minfo, &mut images, None);

            let mut out_mode = vec![0i32; count];
            let mut out_cutoff = vec![0.0f32; count];
            let rc = unsafe {
                gp_optimize_materials(
                    bytes.as_ptr(),
                    bytes.len() as i32,
                    mesh_alpha.as_ptr(),
                    out_mode.as_mut_ptr(),
                    out_cutoff.as_mut_ptr(),
                )
            };
            assert_eq!(rc, 0, "parse\n{json}");
            for i in 0..count {
                assert_eq!(
                    doc.materials[i].alpha_mode as i32, out_mode[i],
                    "alpha mode {i}\n{json}"
                );
                assert_eq!(
                    doc.materials[i].alpha_cutoff.to_bits(),
                    out_cutoff[i].to_bits(),
                    "alpha cutoff {i}\n{json}"
                );
            }
        }
    }

    /// Checks `analyze_materials`'s per-material transform, tangent, unlit, and
    /// texcoord-mask flags, per-texture keep, and per-image kind, normal, and srgb
    /// classification against the oracle.
    #[test]
    fn analyze_materials_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(602);

        for _ in 0..3000 {
            let count: usize = rng.gen_range(1..6);
            let materials: Vec<String> = (0..count).map(|_| gen_material(&mut rng)).collect();
            let json = format!(
                "{{\"asset\":{{\"version\":\"2.0\"}},\
                 \"images\":[{{\"uri\":\"a.png\"}},{{\"uri\":\"b.png\"}}],\
                 \"samplers\":[{{}},{{\"magFilter\":9729}}],\
                 \"textures\":[{{\"source\":0,\"sampler\":0}},{{\"source\":1,\"sampler\":1}},{{\"source\":0,\"sampler\":1}}],\
                 \"materials\":[{}]}}",
                materials.join(",")
            );
            let bytes = json.as_bytes();
            let doc = parse(bytes).expect("parse glTF");

            let (nm, nt, ni) = (doc.materials.len(), doc.textures.len(), doc.images.len());
            let mut mi = vec![MaterialInfo::default(); nm];
            let mut ti = vec![TextureInfo::default(); nt];
            let mut ii = vec![ImageInfo::default(); ni];
            analyze_materials(&doc, &mut mi, &mut ti, &mut ii);

            let mut out_utt = vec![0i32; nm];
            let mut out_nt = vec![0i32; nm];
            let mut out_unlit = vec![0i32; nm];
            let mut out_mask = vec![0u32; nm];
            let mut out_tex_keep = vec![0i32; nt.max(1)];
            let mut out_img_kind = vec![0i32; ni.max(1)];
            let mut out_img_nm = vec![0i32; ni.max(1)];
            let mut out_img_srgb = vec![0i32; ni.max(1)];
            let mut out_counts = [0i32; 3];
            let rc = unsafe {
                gp_analyze_materials(
                    bytes.as_ptr(),
                    bytes.len() as i32,
                    out_utt.as_mut_ptr(),
                    out_nt.as_mut_ptr(),
                    out_unlit.as_mut_ptr(),
                    out_mask.as_mut_ptr(),
                    out_tex_keep.as_mut_ptr(),
                    out_img_kind.as_mut_ptr(),
                    out_img_nm.as_mut_ptr(),
                    out_img_srgb.as_mut_ptr(),
                    out_counts.as_mut_ptr(),
                )
            };
            assert_eq!(rc, 0, "oracle parse failed\n{json}");
            assert_eq!(
                [nm as i32, nt as i32, ni as i32],
                out_counts,
                "counts\n{json}"
            );

            for m in 0..nm {
                assert_eq!(
                    mi[m].uses_texture_transform as i32, out_utt[m],
                    "utt {m}\n{json}"
                );
                assert_eq!(
                    mi[m].needs_tangents as i32, out_nt[m],
                    "needs_tangents {m}\n{json}"
                );
                assert_eq!(mi[m].unlit as i32, out_unlit[m], "unlit {m}\n{json}");
                assert_eq!(mi[m].texture_set_mask, out_mask[m], "mask {m}\n{json}");
            }
            for t in 0..nt {
                assert_eq!(ti[t].keep as i32, out_tex_keep[t], "tex keep {t}\n{json}");
            }
            for i in 0..ni {
                assert_eq!(ii[i].kind as i32, out_img_kind[i], "img kind {i}\n{json}");
                assert_eq!(
                    ii[i].normal_map as i32, out_img_nm[i],
                    "img normal_map {i}\n{json}"
                );
                assert_eq!(ii[i].srgb as i32, out_img_srgb[i], "img srgb {i}\n{json}");
            }
        }
    }
}
