//! An OBJ/MTL parser that provides OBJ input to gltfpack.
//!
//! Numbers are parsed by accumulating digits in an f64 and scaling by a
//! power-of-ten table rather than by the platform `strtod`, which keeps float
//! results identical across platforms.

/// Length of the power-of-ten tables. An exponent magnitude at or beyond this
/// scales the parsed value to zero rather than indexing past the table.
const MAX_POWER: usize = 20;

/// Positive powers of ten (`10^0` through `10^19`) for scaling a float exponent.
#[rustfmt::skip]
const POWER_10_POS: [f64; MAX_POWER] = [
    1.0e0,  1.0e1,  1.0e2,  1.0e3,  1.0e4,  1.0e5,  1.0e6,  1.0e7,  1.0e8,  1.0e9,
    1.0e10, 1.0e11, 1.0e12, 1.0e13, 1.0e14, 1.0e15, 1.0e16, 1.0e17, 1.0e18, 1.0e19,
];

/// Negative powers of ten (`10^0` through `10^-19`) for scaling a float exponent.
#[rustfmt::skip]
const POWER_10_NEG: [f64; MAX_POWER] = [
    1.0e0,   1.0e-1,  1.0e-2,  1.0e-3,  1.0e-4,  1.0e-5,  1.0e-6,  1.0e-7,  1.0e-8,  1.0e-9,
    1.0e-10, 1.0e-11, 1.0e-12, 1.0e-13, 1.0e-14, 1.0e-15, 1.0e-16, 1.0e-17, 1.0e-18, 1.0e-19,
];

/// Whether `c` is inline whitespace (space, tab, or carriage return).
fn is_whitespace(c: u8) -> bool {
    c == b' ' || c == b'\t' || c == b'\r'
}

/// Whether `c` is a newline.
fn is_newline(c: u8) -> bool {
    c == b'\n'
}

/// Whether `c` is an ASCII digit.
fn is_digit(c: u8) -> bool {
    c.is_ascii_digit()
}

/// Whether `c` starts a float exponent (`e` or `E`).
fn is_exponent(c: u8) -> bool {
    c == b'e' || c == b'E'
}

/// The byte at `i`, or 0 past the end. The parser treats the input as
/// null-terminated, so reads past the logical end return the 0 terminator.
fn at(b: &[u8], i: usize) -> u8 {
    if i < b.len() {
        b[i]
    } else {
        0
    }
}

/// Advances past spaces, tabs, and carriage returns.
fn skip_whitespace(b: &[u8], mut i: usize) -> usize {
    while is_whitespace(at(b, i)) {
        i += 1;
    }
    i
}

/// Advances to the start of the next line (past the newline).
fn skip_line(b: &[u8], mut i: usize) -> usize {
    while !is_newline(at(b, i)) {
        i += 1;
    }
    i + 1
}

/// Parses an optionally signed decimal integer, returning the new offset.
fn parse_int(b: &[u8], mut i: usize) -> (usize, i32) {
    let sign: i32 = if at(b, i) == b'-' {
        i += 1;
        -1
    } else {
        1
    };

    let mut num: i32 = 0;
    while is_digit(at(b, i)) {
        num = 10i32
            .wrapping_mul(num)
            .wrapping_add((at(b, i) - b'0') as i32);
        i += 1;
    }

    (i, sign.wrapping_mul(num))
}

/// Parses a float by accumulating digits into an f64 and scaling by the
/// `POWER_10` exponent tables, returning the new offset.
fn parse_float(b: &[u8], mut i: usize) -> (usize, f32) {
    i = skip_whitespace(b, i);

    let sign: f64 = match at(b, i) {
        b'+' => {
            i += 1;
            1.0
        }
        b'-' => {
            i += 1;
            -1.0
        }
        _ => 1.0,
    };

    let mut num: f64 = 0.0;
    while is_digit(at(b, i)) {
        num = 10.0 * num + (at(b, i) - b'0') as f64;
        i += 1;
    }

    if at(b, i) == b'.' {
        i += 1;
    }

    let mut fra: f64 = 0.0;
    let mut div: f64 = 1.0;
    while is_digit(at(b, i)) {
        fra = 10.0 * fra + (at(b, i) - b'0') as f64;
        div *= 10.0;
        i += 1;
    }

    num += fra / div;

    if is_exponent(at(b, i)) {
        i += 1;
        let powers: &[f64; MAX_POWER] = match at(b, i) {
            b'+' => {
                i += 1;
                &POWER_10_POS
            }
            b'-' => {
                i += 1;
                &POWER_10_NEG
            }
            _ => &POWER_10_POS,
        };

        let mut eval: u32 = 0;
        while is_digit(at(b, i)) {
            eval = 10u32
                .wrapping_mul(eval)
                .wrapping_add((at(b, i) - b'0') as u32);
            i += 1;
        }

        num *= if eval as usize >= MAX_POWER {
            0.0
        } else {
            powers[eval as usize]
        };
    }

    (i, (sign * num) as f32)
}

/// A face-vertex reference: 1-based indices into the position/texcoord/normal
/// arrays (0 meaning the attribute is absent). `repr(C)` so a slice of these can
/// be hashed as raw bytes by the vertex remapper.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct FastObjIndex {
    pub p: u32,
    pub t: u32,
    pub n: u32,
}

/// An OBJ object (`o`) or group (`g`): a named span of faces.
#[derive(Clone, Default)]
pub struct FastObjGroup {
    pub name: Option<String>,
    pub face_count: u32,
    pub face_offset: u32,
    pub index_offset: u32,
}

/// A texture map referenced from a .mtl file: the name as written and the name
/// resolved against the OBJ's directory (with `\` separators normalized).
#[derive(Clone, Default)]
pub struct FastObjTexture {
    pub name: Option<String>,
    pub path: Option<String>,
}

/// One .mtl material. Field names spell out the MTL statements: `ambient` Ka,
/// `diffuse` Kd, `specular` Ks, `emission` Ke, `transmittance` Kt, `shininess`
/// Ns, `refraction_index` Ni, `transmission_filter` Tf, `dissolve` d (with Tr
/// accepted as 1-d when d is absent), `illumination_model` illum, and the
/// `map_*` texture indices into [`FastObjMesh::textures`] (0 meaning unset).
#[derive(Clone)]
pub struct FastObjMaterial {
    pub name: Option<String>,
    pub ambient: [f32; 3],
    pub diffuse: [f32; 3],
    pub specular: [f32; 3],
    pub emission: [f32; 3],
    pub transmittance: [f32; 3],
    pub shininess: f32,
    pub refraction_index: f32,
    pub transmission_filter: [f32; 3],
    pub dissolve: f32,
    pub illumination_model: i32,
    /// True for materials a `usemtl` named but no mtllib defined.
    pub fallback: bool,
    pub map_ambient: u32,
    pub map_diffuse: u32,
    pub map_specular: u32,
    pub map_emission: u32,
    pub map_transmittance: u32,
    pub map_shininess: u32,
    pub map_refraction: u32,
    pub map_dissolve: u32,
    pub map_bump: u32,
}

impl Default for FastObjMaterial {
    /// The MTL default material: the fields that are not zero (diffuse,
    /// shininess, refraction index, transmission filter, dissolve) default to
    /// one, and the illumination model to 1.
    fn default() -> Self {
        FastObjMaterial {
            name: None,
            ambient: [0.0; 3],
            diffuse: [1.0; 3],
            specular: [0.0; 3],
            emission: [0.0; 3],
            transmittance: [0.0; 3],
            shininess: 1.0,
            refraction_index: 1.0,
            transmission_filter: [1.0; 3],
            dissolve: 1.0,
            illumination_model: 1,
            fallback: false,
            map_ambient: 0,
            map_diffuse: 0,
            map_specular: 0,
            map_emission: 0,
            map_transmittance: 0,
            map_refraction: 0,
            map_shininess: 0,
            map_dissolve: 0,
            map_bump: 0,
        }
    }
}

/// The parsed geometry of an OBJ file, as flat arrays. A dummy zero element
/// occupies index 0 of positions/texcoords/normals/textures, so face vertices
/// that omit a texcoord or normal reference (and materials that omit a map)
/// resolve to zeros and valid attribute indices start at 1.
#[derive(Default)]
pub struct FastObjMesh {
    pub positions: Vec<f32>,
    pub texcoords: Vec<f32>,
    pub normals: Vec<f32>,
    pub colors: Vec<f32>,
    pub face_vertices: Vec<u32>,
    pub face_materials: Vec<u32>,
    pub face_lines: Vec<u8>,
    pub indices: Vec<FastObjIndex>,
    pub objects: Vec<FastObjGroup>,
    pub groups: Vec<FastObjGroup>,
    pub materials: Vec<FastObjMaterial>,
    pub textures: Vec<FastObjTexture>,
}

/// Mutable parser state tracking the current object, group, and material, plus
/// the directory prefix .mtl and texture references resolve against.
struct FastObjData {
    object: FastObjGroup,
    group: FastObjGroup,
    material: u32,
    base: String,
}

/// The bytes from `i` on, or empty past the end (for keyword lookahead).
fn tail(b: &[u8], i: usize) -> &[u8] {
    b.get(i..).unwrap_or(&[])
}

/// Advances past a name, trimming trailing whitespace (but not interior).
fn skip_name(b: &[u8], start: usize) -> usize {
    let mut i = start;
    while !is_newline(at(b, i)) {
        i += 1;
    }
    while i > start && is_whitespace(at(b, i - 1)) {
        i -= 1;
    }
    i
}

/// Copies bytes `start..end` into an owned string, replacing invalid UTF-8.
fn string_copy(b: &[u8], start: usize, end: usize) -> Option<String> {
    Some(String::from_utf8_lossy(&b[start..end]).into_owned())
}

/// Parses a `v` line: three position floats, optionally followed by three vertex
/// colors (with the colors array back-filled to stay aligned with positions).
fn parse_vertex(m: &mut FastObjMesh, b: &[u8], mut i: usize) -> usize {
    for _ in 0..3 {
        let (ni, v) = parse_float(b, i);
        i = ni;
        m.positions.push(v);
    }

    i = skip_whitespace(b, i);
    if !is_newline(at(b, i)) {
        for _ in m.colors.len()..m.positions.len() - 3 {
            m.colors.push(1.0);
        }
        for _ in 0..3 {
            let (ni, v) = parse_float(b, i);
            i = ni;
            m.colors.push(v);
        }
    }
    i
}

/// Parses a `vt` line: two texture-coordinate floats.
fn parse_texcoord(m: &mut FastObjMesh, b: &[u8], mut i: usize) -> usize {
    for _ in 0..2 {
        let (ni, v) = parse_float(b, i);
        i = ni;
        m.texcoords.push(v);
    }
    i
}

/// Parses a `vn` line: three normal-vector floats.
fn parse_normal(m: &mut FastObjMesh, b: &[u8], mut i: usize) -> usize {
    for _ in 0..3 {
        let (ni, v) = parse_float(b, i);
        i = ni;
        m.normals.push(v);
    }
    i
}

/// Parses an `f` (face) or `l` (line) record: a run of `v/t/n` references,
/// resolving negative (relative) indices against the current array sizes.
fn parse_face(
    m: &mut FastObjMesh,
    data: &mut FastObjData,
    b: &[u8],
    mut i: usize,
    line: u8,
) -> usize {
    i = skip_whitespace(b, i);

    let mut count: u32 = 0;
    while !is_newline(at(b, i)) {
        let (ni, v) = parse_int(b, i);
        i = ni;
        let mut t = 0;
        let mut n = 0;
        if at(b, i) == b'/' {
            i += 1;
            if at(b, i) != b'/' {
                let (ni, tv) = parse_int(b, i);
                i = ni;
                t = tv;
            }
            if at(b, i) == b'/' {
                i += 1;
                let (ni, nv) = parse_int(b, i);
                i = ni;
                n = nv;
            }
        }

        let p = match v.cmp(&0) {
            std::cmp::Ordering::Less => (m.positions.len() as u32 / 3).wrapping_sub((-v) as u32),
            std::cmp::Ordering::Greater => v as u32,
            std::cmp::Ordering::Equal => return i, // no valid vertex index: skip
        };
        let tt = match t.cmp(&0) {
            std::cmp::Ordering::Less => (m.texcoords.len() as u32 / 2).wrapping_sub((-t) as u32),
            std::cmp::Ordering::Greater => t as u32,
            std::cmp::Ordering::Equal => 0,
        };
        let nn = match n.cmp(&0) {
            std::cmp::Ordering::Less => (m.normals.len() as u32 / 3).wrapping_sub((-n) as u32),
            std::cmp::Ordering::Greater => n as u32,
            std::cmp::Ordering::Equal => 0,
        };

        m.indices.push(FastObjIndex { p, t: tt, n: nn });
        count += 1;
        i = skip_whitespace(b, i);
    }

    m.face_vertices.push(count);
    m.face_materials.push(data.material);

    if line != 0 || !m.face_lines.is_empty() {
        // Keep face_lines aligned with face_vertices.
        let mut skipped = m.face_vertices.len() - m.face_lines.len();
        while skipped > 1 {
            skipped -= 1;
            m.face_lines.push(0);
        }
        m.face_lines.push(line);
    }

    data.group.face_count += 1;
    data.object.face_count += 1;
    i
}

/// Selects the current material by name for subsequent faces (`usemtl`),
/// creating a placeholder if no loaded .mtl defines it.
fn parse_usemtl(m: &mut FastObjMesh, data: &mut FastObjData, b: &[u8], i: usize) -> usize {
    let s = skip_whitespace(b, i);
    let e = skip_name(b, s);

    let found = m
        .materials
        .iter()
        .position(|mtl| mtl.name.as_deref().map(str::as_bytes) == Some(&b[s..e]));
    data.material = match found {
        Some(idx) => idx as u32,
        None => {
            m.materials.push(FastObjMaterial {
                name: string_copy(b, s, e),
                fallback: true,
                ..Default::default()
            });
            (m.materials.len() - 1) as u32
        }
    };

    e
}

/// Converts `\` separators to `/` so .mtl paths resolve on non-Windows hosts.
fn fix_separators(path: &mut String) {
    *path = path.replace('\\', "/");
}

/// Parses a texture map reference: finds or creates the texture with that name
/// and stores its index, leaving it unset when option flags are present.
fn read_map(m: &mut FastObjMesh, base: &str, b: &[u8], i: usize, index: &mut u32) -> usize {
    let s = skip_whitespace(b, i);

    // Map options (-bm and friends) are not supported; leave the map unset.
    if at(b, s) == b'-' {
        return s;
    }

    let e = skip_name(b, s);

    // The dummy texture at index 0 never matches; names create one entry each.
    let found = m
        .textures
        .iter()
        .skip(1)
        .position(|t| t.name.as_deref().map(str::as_bytes) == Some(&b[s..e]));
    *index = match found {
        Some(idx) => (idx + 1) as u32,
        None => {
            let mut path = format!("{base}{}", String::from_utf8_lossy(&b[s..e]));
            fix_separators(&mut path);
            m.textures.push(FastObjTexture {
                name: string_copy(b, s, e),
                path: Some(path),
            });
            (m.textures.len() - 1) as u32
        }
    };

    e
}

/// Parses one .mtl library's bytes, appending its materials (and the textures
/// they reference) to the mesh. Materials before the first `newmtl` are
/// dropped; `Tr` is honored only until a `d` statement fixes the dissolve.
fn read_mtllib(m: &mut FastObjMesh, base: &str, contents: &[u8]) {
    // A guard newline terminates name/line scans at the buffer end.
    let mut b = contents.to_vec();
    let end = b.len();
    b.push(b'\n');
    let b = &b[..];

    let mut mtl = FastObjMaterial::default();
    let mut found_d = false;

    let triple = |b: &[u8], i: usize, v: &mut [f32; 3]| {
        let (i, x) = parse_float(b, i);
        let (i, y) = parse_float(b, i);
        let (i, z) = parse_float(b, i);
        *v = [x, y, z];
        i
    };

    let mut p = 0;
    while p < end {
        p = skip_whitespace(b, p);
        match at(b, p) {
            b'n' if tail(b, p + 1).starts_with(b"ewmtl") && is_whitespace(at(b, p + 6)) => {
                // found_d deliberately survives newmtl: once any material
                // in the library sets d, later materials' Tr is ignored.
                if mtl.name.is_some() {
                    m.materials.push(std::mem::take(&mut mtl));
                }
                let s = skip_whitespace(b, p + 6);
                let e = skip_name(b, s);
                mtl.name = string_copy(b, s, e);
                p = e;
            }
            b'K' => match at(b, p + 1) {
                b'a' => p = triple(b, p + 2, &mut mtl.ambient),
                b'd' => p = triple(b, p + 2, &mut mtl.diffuse),
                b's' => p = triple(b, p + 2, &mut mtl.specular),
                b'e' => p = triple(b, p + 2, &mut mtl.emission),
                b't' => p = triple(b, p + 2, &mut mtl.transmittance),
                _ => {}
            },
            b'N' => match at(b, p + 1) {
                b's' => {
                    let (ni, v) = parse_float(b, p + 2);
                    mtl.shininess = v;
                    p = ni;
                }
                b'i' => {
                    let (ni, v) = parse_float(b, p + 2);
                    mtl.refraction_index = v;
                    p = ni;
                }
                _ => {}
            },
            b'T' => match at(b, p + 1) {
                b'r' => {
                    let (ni, transparency) = parse_float(b, p + 2);
                    if !found_d {
                        mtl.dissolve = 1.0 - transparency;
                    }
                    p = ni;
                }
                b'f' => p = triple(b, p + 2, &mut mtl.transmission_filter),
                _ => {}
            },
            b'd' => {
                if is_whitespace(at(b, p + 1)) {
                    let (ni, v) = parse_float(b, p + 1);
                    mtl.dissolve = v;
                    found_d = true;
                    p = ni;
                }
            }
            b'i' if tail(b, p + 1).starts_with(b"llum") && is_whitespace(at(b, p + 5)) => {
                let (ni, v) = parse_int(b, p + 5);
                mtl.illumination_model = v;
                p = ni;
            }
            b'm' if tail(b, p + 1).starts_with(b"ap_") => {
                let q = p + 4;
                match at(b, q) {
                    b'K' if is_whitespace(at(b, q + 2)) => {
                        let slot = match at(b, q + 1) {
                            b'a' => Some(&mut mtl.map_ambient),
                            b'd' => Some(&mut mtl.map_diffuse),
                            b's' => Some(&mut mtl.map_specular),
                            b'e' => Some(&mut mtl.map_emission),
                            b't' => Some(&mut mtl.map_transmittance),
                            _ => None,
                        };
                        if let Some(slot) = slot {
                            p = read_map(m, base, b, q + 2, slot);
                        }
                    }
                    b'N' if is_whitespace(at(b, q + 2)) => {
                        let slot = match at(b, q + 1) {
                            b's' => Some(&mut mtl.map_shininess),
                            b'i' => Some(&mut mtl.map_refraction),
                            _ => None,
                        };
                        if let Some(slot) = slot {
                            p = read_map(m, base, b, q + 2, slot);
                        }
                    }
                    b'd' if is_whitespace(at(b, q + 1)) => {
                        p = read_map(m, base, b, q + 1, &mut mtl.map_dissolve);
                    }
                    b'b' | b'B'
                        if tail(b, q + 1).starts_with(b"ump") && is_whitespace(at(b, q + 4)) =>
                    {
                        p = read_map(m, base, b, q + 4, &mut mtl.map_bump);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        p = skip_line(b, p);
    }

    if mtl.name.is_some() {
        m.materials.push(mtl);
    }
}

/// Loads the .mtl library a `mtllib` statement names, resolved against the
/// OBJ's directory. Unreadable libraries are skipped, leaving `usemtl`
/// references to create placeholder materials.
fn parse_mtllib(m: &mut FastObjMesh, data: &FastObjData, b: &[u8], i: usize) -> usize {
    let s = skip_whitespace(b, i);
    let e = skip_name(b, s);

    let mut lib = format!("{}{}", data.base, String::from_utf8_lossy(&b[s..e]));
    fix_separators(&mut lib);

    if let Some(contents) = crate::fileio::read_file(&lib) {
        read_mtllib(m, &data.base, &contents);
    }

    e
}

/// Closes the current object, keeping it if it held faces, and starts a fresh
/// one at the current face/index position.
fn flush_object(m: &mut FastObjMesh, data: &mut FastObjData) {
    if data.object.face_count > 0 {
        m.objects.push(std::mem::take(&mut data.object));
    }
    data.object = FastObjGroup {
        face_offset: m.face_vertices.len() as u32,
        index_offset: m.indices.len() as u32,
        ..Default::default()
    };
}

/// Closes the current group, keeping it if it held faces, and starts a fresh
/// one at the current face/index position.
fn flush_group(m: &mut FastObjMesh, data: &mut FastObjData) {
    if data.group.face_count > 0 {
        m.groups.push(std::mem::take(&mut data.group));
    }
    data.group = FastObjGroup {
        face_offset: m.face_vertices.len() as u32,
        index_offset: m.indices.len() as u32,
        ..Default::default()
    };
}

/// Dispatches each line of the OBJ buffer to the appropriate parser.
fn parse_buffer(m: &mut FastObjMesh, data: &mut FastObjData, b: &[u8]) {
    let mut p = 0;
    while p < b.len() {
        p = skip_whitespace(b, p);
        match at(b, p) {
            b'v' => {
                p += 1;
                let c = at(b, p);
                p += 1;
                match c {
                    b' ' | b'\t' => p = parse_vertex(m, b, p),
                    b't' => p = parse_texcoord(m, b, p),
                    b'n' => p = parse_normal(m, b, p),
                    _ => p -= 1,
                }
            }
            b'f' => {
                p += 1;
                let c = at(b, p);
                p += 1;
                match c {
                    b' ' | b'\t' => p = parse_face(m, data, b, p, 0),
                    _ => p -= 1,
                }
            }
            b'l' => {
                p += 1;
                let c = at(b, p);
                p += 1;
                match c {
                    b' ' | b'\t' => p = parse_face(m, data, b, p, 1),
                    _ => p -= 1,
                }
            }
            b'o' => {
                p += 1;
                let c = at(b, p);
                p += 1;
                match c {
                    b' ' | b'\t' => {
                        p = skip_whitespace(b, p);
                        let e = skip_name(b, p);
                        flush_object(m, data);
                        data.object.name = string_copy(b, p, e);
                        p = e;
                    }
                    _ => p -= 1,
                }
            }
            b'g' => {
                p += 1;
                let c = at(b, p);
                p += 1;
                match c {
                    b' ' | b'\t' => {
                        p = skip_whitespace(b, p);
                        let e = skip_name(b, p);
                        flush_group(m, data);
                        data.group.name = string_copy(b, p, e);
                        p = e;
                    }
                    _ => p -= 1,
                }
            }
            b'm' if tail(b, p + 1).starts_with(b"tllib") && is_whitespace(at(b, p + 6)) => {
                p = parse_mtllib(m, data, b, p + 6);
            }
            b'u' if tail(b, p + 1).starts_with(b"semtl") && is_whitespace(at(b, p + 6)) => {
                p = parse_usemtl(m, data, b, p + 6);
            }
            _ => {}
        }
        p = skip_line(b, p);
    }

    if !m.colors.is_empty() {
        for _ in m.colors.len()..m.positions.len() {
            m.colors.push(1.0);
        }
    }
}

/// Parses an OBJ document into its flat-array geometry and materials. `path` is
/// the OBJ's location: its directory (up to the last `/` or `\`) is what
/// `mtllib` statements and texture paths resolve against, and with no path .mtl
/// libraries load from names as written.
pub fn read_obj(input: &[u8], path: Option<&str>) -> FastObjMesh {
    let mut m = FastObjMesh::default();
    m.positions.extend_from_slice(&[0.0, 0.0, 0.0]);
    m.texcoords.extend_from_slice(&[0.0, 0.0]);
    m.normals.extend_from_slice(&[0.0, 0.0, 1.0]);
    m.textures.push(FastObjTexture::default());

    let base = path
        .and_then(|p| p.rfind(['/', '\\']).map(|sep| &p[..=sep]))
        .unwrap_or("")
        .to_string();

    let mut data = FastObjData {
        object: FastObjGroup::default(),
        group: FastObjGroup::default(),
        material: 0,
        base,
    };

    // line scanning stops at a newline, so make sure one terminates the buffer
    let mut buf = input.to_vec();
    if buf.last() != Some(&b'\n') {
        buf.push(b'\n');
    }
    parse_buffer(&mut m, &mut data, &buf);

    flush_object(&mut m, &mut data);
    flush_group(&mut m, &mut data);
    m
}

#[cfg(all(test, feature = "oracle"))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        fn gp_obj_parse_float(s: *const u8, out_consumed: *mut i32) -> f32;
        fn gp_obj_parse_int(s: *const u8, out_consumed: *mut i32) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_obj_read(
            path: *const u8,
            out_pos: *mut f32,
            pos_n: *mut i32,
            out_tex: *mut f32,
            tex_n: *mut i32,
            out_nrm: *mut f32,
            nrm_n: *mut i32,
            out_col: *mut f32,
            col_n: *mut i32,
            out_fv: *mut u32,
            fv_n: *mut i32,
            out_fm: *mut u32,
            fm_n: *mut i32,
            out_idx: *mut u32,
            idx_n: *mut i32,
            out_obj: *mut u32,
            obj_n: *mut i32,
            out_grp: *mut u32,
            grp_n: *mut i32,
        ) -> i32;
        fn gp_obj_read_mtl(
            path: *const u8,
            out_mf: *mut f32,
            mf_n: *mut i32,
            out_mi: *mut i32,
            mi_n: *mut i32,
            out_text: *mut u8,
            text_n: *mut i32,
            tex_count: *mut i32,
        ) -> i32;
    }

    /// Generates a random OBJ document exercising v/vt/vn/f/l/o/g lines and the
    /// four face-reference forms (v, v/t, v//n, v/t/n) with positive, negative,
    /// and out-of-range indices.
    fn random_obj(rng: &mut ChaCha8Rng) -> String {
        let mut s = String::new();
        let fnum = |rng: &mut ChaCha8Rng| -> String {
            match rng.gen_range(0..3) {
                0 => format!("{}", rng.gen_range(-100..100)),
                1 => format!("{:.4}", rng.gen_range(-5.0f64..5.0)),
                _ => format!(
                    "{:.2}e{}",
                    rng.gen_range(-9.0f64..9.0),
                    rng.gen_range(-3..3)
                ),
            }
        };

        let nv = rng.gen_range(1..10);
        for _ in 0..nv {
            if rng.gen_bool(0.3) {
                s += &format!(
                    "v {} {} {} {} {} {}\n",
                    fnum(rng),
                    fnum(rng),
                    fnum(rng),
                    fnum(rng),
                    fnum(rng),
                    fnum(rng)
                );
            } else {
                s += &format!("v {} {} {}\n", fnum(rng), fnum(rng), fnum(rng));
            }
        }
        for _ in 0..rng.gen_range(0..6) {
            s += &format!("vt {} {}\n", fnum(rng), fnum(rng));
        }
        for _ in 0..rng.gen_range(0..6) {
            s += &format!("vn {} {} {}\n", fnum(rng), fnum(rng), fnum(rng));
        }

        for k in 0..rng.gen_range(1..4) {
            if rng.gen_bool(0.5) {
                s += &format!("o object{k}\n");
            }
            if rng.gen_bool(0.5) {
                s += &format!("g group{k}\n");
            }
            s += "# a comment line\n";
            for _ in 0..rng.gen_range(1..4) {
                let mut line = String::from(if rng.gen_bool(0.15) { "l" } else { "f" });
                for _ in 0..rng.gen_range(2..6) {
                    let vi: i32 = if rng.gen_bool(0.2) {
                        -(rng.gen_range(1..=nv))
                    } else {
                        rng.gen_range(1..=nv + 2)
                    };
                    match rng.gen_range(0..4) {
                        0 => line += &format!(" {vi}"),
                        1 => line += &format!(" {vi}/{}", rng.gen_range(1..6)),
                        2 => line += &format!(" {vi}//{}", rng.gen_range(1..6)),
                        _ => {
                            line +=
                                &format!(" {vi}/{}/{}", rng.gen_range(1..6), rng.gen_range(1..6))
                        }
                    }
                }
                s += &line;
                s += "\n";
            }
        }
        s
    }

    /// Checks `read_obj`'s geometry, face, and object/group arrays against the
    /// oracle over random OBJ documents.
    #[test]
    fn read_obj_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(3002);
        // Process-unique dir so concurrent test binaries cannot race on files.
        let dir = std::env::temp_dir().join(format!("gltfpack_rs_obj_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("gltfpack_rs_obj.obj");
        let mut cpath = path.to_str().unwrap().as_bytes().to_vec();
        cpath.push(0);

        for _ in 0..3000 {
            let obj = random_obj(&mut rng);
            std::fs::write(&path, &obj).unwrap();
            let mesh = read_obj(obj.as_bytes(), None);

            let (mut pos, mut tex, mut nrm, mut col) = (
                vec![0f32; 4096],
                vec![0f32; 4096],
                vec![0f32; 4096],
                vec![0f32; 4096],
            );
            let (mut fv, mut fm, mut idx) = (vec![0u32; 4096], vec![0u32; 4096], vec![0u32; 12288]);
            let (mut obj_a, mut grp_a) = (vec![0u32; 768], vec![0u32; 768]);
            let (mut pn, mut tn, mut nn, mut cn, mut fvn, mut fmn, mut idn, mut on, mut gn) =
                (0i32, 0, 0, 0, 0, 0, 0, 0, 0);
            let rc = unsafe {
                gp_obj_read(
                    cpath.as_ptr(),
                    pos.as_mut_ptr(),
                    &mut pn,
                    tex.as_mut_ptr(),
                    &mut tn,
                    nrm.as_mut_ptr(),
                    &mut nn,
                    col.as_mut_ptr(),
                    &mut cn,
                    fv.as_mut_ptr(),
                    &mut fvn,
                    fm.as_mut_ptr(),
                    &mut fmn,
                    idx.as_mut_ptr(),
                    &mut idn,
                    obj_a.as_mut_ptr(),
                    &mut on,
                    grp_a.as_mut_ptr(),
                    &mut gn,
                )
            };
            assert_eq!(rc, 0, "oracle read failed\n{obj}");

            let fbits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                fbits(&mesh.positions),
                fbits(&pos[..pn as usize]),
                "positions\n{obj}"
            );
            assert_eq!(
                fbits(&mesh.texcoords),
                fbits(&tex[..tn as usize]),
                "texcoords\n{obj}"
            );
            assert_eq!(
                fbits(&mesh.normals),
                fbits(&nrm[..nn as usize]),
                "normals\n{obj}"
            );
            assert_eq!(
                fbits(&mesh.colors),
                fbits(&col[..cn as usize]),
                "colors\n{obj}"
            );
            assert_eq!(
                mesh.face_vertices,
                fv[..fvn as usize],
                "face_vertices\n{obj}"
            );
            assert_eq!(
                mesh.face_materials,
                fm[..fmn as usize],
                "face_materials\n{obj}"
            );

            let ridx: Vec<u32> = mesh.indices.iter().flat_map(|i| [i.p, i.t, i.n]).collect();
            assert_eq!(ridx, idx[..idn as usize * 3], "indices\n{obj}");
            let robj: Vec<u32> = mesh
                .objects
                .iter()
                .flat_map(|g| [g.face_count, g.face_offset, g.index_offset])
                .collect();
            assert_eq!(robj, obj_a[..on as usize * 3], "objects\n{obj}");
            let rgrp: Vec<u32> = mesh
                .groups
                .iter()
                .flat_map(|g| [g.face_count, g.face_offset, g.index_offset])
                .collect();
            assert_eq!(rgrp, grp_a[..gn as usize * 3], "groups\n{obj}");
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Appends a NUL to `s` so it can be handed to the C oracle.
    fn cstr(s: &str) -> Vec<u8> {
        let mut v = s.as_bytes().to_vec();
        v.push(0);
        v
    }

    /// A random .mtl library exercising every statement the parser knows, plus
    /// unknown statements, comments, map options, duplicate texture names, and
    /// the d/Tr ordering quirk.
    fn random_mtl(rng: &mut ChaCha8Rng) -> String {
        let mut s = String::new();
        if rng.gen_bool(0.2) {
            s += "Kd 0.5 0.5 0.5\n"; // properties before any newmtl are dropped
        }
        for mi in 0..rng.gen_range(1..5) {
            s += &format!("newmtl mat{mi}\n");
            for _ in 0..rng.gen_range(0..10) {
                let tex = format!(
                    "tex{}{}",
                    rng.gen_range(0..4),
                    [".png", ".jpg"][rng.gen_range(0..2)]
                );
                match rng.gen_range(0..16) {
                    0 => {
                        s += &format!(
                            "Ka {:.3} {:.3} {:.3}\n",
                            rng.gen_range(0.0f64..1.0),
                            rng.gen_range(0.0f64..1.0),
                            rng.gen_range(0.0f64..1.0)
                        )
                    }
                    1 => {
                        s += &format!(
                            "Kd {:.3} {:.3} {:.3}\n",
                            rng.gen_range(0.0f64..1.0),
                            rng.gen_range(0.0f64..1.0),
                            rng.gen_range(0.0f64..1.0)
                        )
                    }
                    2 => {
                        s += &format!(
                            "Ks {:.3} {:.3} {:.3}\n",
                            rng.gen_range(0.0f64..1.0),
                            rng.gen_range(0.0f64..1.0),
                            rng.gen_range(0.0f64..1.0)
                        )
                    }
                    3 => {
                        s += &format!(
                            "Ke {:.3} {:.3} {:.3}\n",
                            rng.gen_range(0.0f64..1.0),
                            rng.gen_range(0.0f64..1.0),
                            rng.gen_range(0.0f64..1.0)
                        )
                    }
                    4 => {
                        s += &format!(
                            "Kt {:.3} {:.3} {:.3}\n",
                            rng.gen_range(0.0f64..1.0),
                            rng.gen_range(0.0f64..1.0),
                            rng.gen_range(0.0f64..1.0)
                        )
                    }
                    5 => s += &format!("Ns {:.2}\n", rng.gen_range(0.0f64..200.0)),
                    6 => s += &format!("Ni {:.2}\n", rng.gen_range(0.5f64..2.0)),
                    7 => {
                        s += &format!(
                            "Tf {:.3} {:.3} {:.3}\n",
                            rng.gen_range(0.0f64..1.0),
                            rng.gen_range(0.0f64..1.0),
                            rng.gen_range(0.0f64..1.0)
                        )
                    }
                    8 => s += &format!("Tr {:.3}\n", rng.gen_range(0.0f64..1.0)),
                    9 => s += &format!("d {:.3}\n", rng.gen_range(0.0f64..1.0)),
                    10 => s += &format!("illum {}\n", rng.gen_range(0..10)),
                    11 => {
                        s += &format!(
                            "map_K{} {tex}\n",
                            ['a', 'd', 's', 'e', 't'][rng.gen_range(0..5)]
                        )
                    }
                    12 => s += &format!("map_N{} {tex}\n", ['s', 'i'][rng.gen_range(0..2)]),
                    13 => s += &format!("map_d {tex}\n"),
                    14 => s += &format!("map_{}ump dir\\{tex}\n", ['b', 'B'][rng.gen_range(0..2)]),
                    _ => match rng.gen_range(0..4) {
                        0 => s += "# comment\n",
                        1 => s += "map_Kd -bm 0.5 opt.png\n", // options leave the map unset
                        2 => s += "sharpness 60\n",           // unknown statement
                        _ => s += "\n",
                    },
                }
            }
        }
        s
    }

    /// Checks parsed material fields, texture names, and resolved paths against
    /// the oracle for random .mtl libraries.
    #[test]
    fn read_mtl_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(3003);
        // Process-unique dir so concurrent test binaries cannot race on files.
        let dir = std::env::temp_dir().join(format!("gltfpack_rs_mtl_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let obj_path = dir.join("model.obj");
        let mut cpath = obj_path.to_str().unwrap().as_bytes().to_vec();
        cpath.push(0);

        for iter in 0..2000 {
            let mtl = random_mtl(&mut rng);
            let has_lib = rng.gen_bool(0.8);
            std::fs::remove_file(dir.join("lib.mtl")).ok();
            if has_lib {
                std::fs::write(dir.join("lib.mtl"), &mtl).unwrap();
            }

            let mut obj = String::new();
            if rng.gen_bool(0.9) {
                obj += "mtllib lib.mtl\n";
            }
            obj += "v 0 0 0\nv 1 0 0\nv 0 1 0\n";
            for _ in 0..rng.gen_range(1..6) {
                // Reference defined materials, repeats, and undefined names.
                obj += &format!("usemtl mat{}\n", rng.gen_range(0..6));
                obj += "f 1 2 3\n";
            }
            std::fs::write(&obj_path, &obj).unwrap();

            let mesh = read_obj(obj.as_bytes(), obj_path.to_str());

            let mut mf = vec![0f32; 4096];
            let mut mi = vec![0i32; 4096];
            let mut text = vec![0u8; 1 << 16];
            let (mut mf_n, mut mi_n, mut text_n, mut tex_count) = (0i32, 0, 0, 0);
            let rc = unsafe {
                gp_obj_read_mtl(
                    cpath.as_ptr(),
                    mf.as_mut_ptr(),
                    &mut mf_n,
                    mi.as_mut_ptr(),
                    &mut mi_n,
                    text.as_mut_ptr(),
                    &mut text_n,
                    &mut tex_count,
                )
            };
            assert_eq!(rc, 0, "oracle read failed (iter {iter})\n{obj}\n{mtl}");

            assert_eq!(
                mesh.materials.len(),
                mf_n as usize / 21,
                "material count (iter {iter})\n{obj}\n{mtl}"
            );
            assert_eq!(
                mesh.textures.len(),
                tex_count as usize,
                "texture count (iter {iter})\n{obj}\n{mtl}"
            );

            let rust_floats: Vec<u32> = mesh
                .materials
                .iter()
                .flat_map(|m| {
                    let mut v: Vec<f32> = Vec::new();
                    v.extend(m.ambient);
                    v.extend(m.diffuse);
                    v.extend(m.specular);
                    v.extend(m.emission);
                    v.extend(m.transmittance);
                    v.push(m.shininess);
                    v.push(m.refraction_index);
                    v.extend(m.transmission_filter);
                    v.push(m.dissolve);
                    v
                })
                .map(f32::to_bits)
                .collect();
            let want_floats: Vec<u32> = mf[..mf_n as usize].iter().map(|f| f.to_bits()).collect();
            assert_eq!(
                rust_floats, want_floats,
                "material floats (iter {iter})\n{obj}\n{mtl}"
            );

            let rust_ints: Vec<i32> = mesh
                .materials
                .iter()
                .flat_map(|m| {
                    [
                        m.illumination_model,
                        m.fallback as i32,
                        m.map_ambient as i32,
                        m.map_diffuse as i32,
                        m.map_specular as i32,
                        m.map_emission as i32,
                        m.map_transmittance as i32,
                        m.map_shininess as i32,
                        m.map_refraction as i32,
                        m.map_dissolve as i32,
                        m.map_bump as i32,
                        m.name.is_some() as i32,
                    ]
                })
                .collect();
            assert_eq!(
                rust_ints,
                mi[..mi_n as usize],
                "material ints (iter {iter})\n{obj}\n{mtl}"
            );

            let mut rust_text = String::new();
            for m in &mesh.materials {
                rust_text += m.name.as_deref().unwrap_or("");
                rust_text.push('\n');
            }
            for t in &mesh.textures {
                rust_text += t.name.as_deref().unwrap_or("");
                rust_text.push('\n');
                rust_text += t.path.as_deref().unwrap_or("");
                rust_text.push('\n');
            }
            assert_eq!(
                rust_text.as_bytes(),
                &text[..text_n as usize],
                "names/paths (iter {iter})\n{obj}\n{mtl}"
            );
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Fuzzes `parse_float` against the oracle, including a trailing junk tail it
    /// must stop before, and confirms slicing to the NUL does not change the result.
    #[test]
    fn parse_float_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(3000);
        for _ in 0..500_000 {
            // Assemble varied numeric texts: signs, fractions, exponents, junk tail.
            let mut s = String::new();
            if rng.gen_bool(0.3) {
                s.push(['+', '-'][rng.gen_range(0..2)]);
            }
            for _ in 0..rng.gen_range(0..6) {
                s.push((b'0' + rng.gen_range(0..10)) as char);
            }
            if rng.gen_bool(0.7) {
                s.push('.');
                for _ in 0..rng.gen_range(0..8) {
                    s.push((b'0' + rng.gen_range(0..10)) as char);
                }
            }
            if rng.gen_bool(0.4) {
                s.push(['e', 'E'][rng.gen_range(0..2)]);
                if rng.gen_bool(0.6) {
                    s.push(['+', '-'][rng.gen_range(0..2)]);
                }
                for _ in 0..rng.gen_range(1..3) {
                    s.push((b'0' + rng.gen_range(0..10)) as char);
                }
            }
            s.push_str(" rest"); // trailing content the parser must stop before
            if s.trim().is_empty() || s.starts_with(' ') {
                continue;
            }

            let c = cstr(&s);
            let (ri, rv) = parse_float(c.as_slice(), 0);
            // Drop the trailing NUL from the consumed-length comparison.
            let bytes = &c[..c.len() - 1];
            let (ri2, rv2) = parse_float(bytes, 0);
            assert_eq!(ri, ri2);
            assert_eq!(rv.to_bits(), rv2.to_bits());

            let mut consumed = 0i32;
            let ov = unsafe { gp_obj_parse_float(c.as_ptr(), &mut consumed) };
            assert_eq!(rv.to_bits(), ov.to_bits(), "value for {s:?}");
            assert_eq!(ri as i32, consumed, "consumed for {s:?}");
        }
    }

    /// Fuzzes `parse_int` against the oracle on signed integers ending at a slash.
    #[test]
    fn parse_int_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(3001);
        for _ in 0..200_000 {
            let mut s = String::new();
            if rng.gen_bool(0.3) {
                s.push('-');
            }
            for _ in 0..rng.gen_range(1..7) {
                s.push((b'0' + rng.gen_range(0..10)) as char);
            }
            s.push('/');

            let c = cstr(&s);
            let (ri, rv) = parse_int(c.as_slice(), 0);

            let mut consumed = 0i32;
            let ov = unsafe { gp_obj_parse_int(c.as_ptr(), &mut consumed) };
            assert_eq!(rv, ov, "value for {s:?}");
            assert_eq!(ri as i32, consumed, "consumed for {s:?}");
        }
    }
}
