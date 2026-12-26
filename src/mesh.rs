use anyhow::{Result, ensure};
use serde_json::json;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub(crate) struct Mesh {
    positions: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
}

// Surface nets: each mixed-sign cell owns one vertex at the centroid of its
// edge crossings. The four cells sharing a crossing form an oriented quad.
// Only two x-slabs of vertex IDs are needed, even for a 512³ field.
pub(crate) fn extract(sdf: &[f32], side: usize, level: f32) -> Result<Mesh> {
    ensure!(side >= 3 && sdf.len() == side.pow(3), "invalid SDF size");
    let mut mesh = Mesh { positions: Vec::new(), triangles: Vec::new() };
    let plane = side * side;
    let mut ids = vec![0; 2 * plane];
    let offsets = [0, plane, side, plane + side, 1, plane + 1, side + 1, plane + side + 1];
    for x in 0..side - 1 {
        for y in 0..side - 1 {
            for z in 0..side - 1 {
                let base = x * plane + y * side + z;
                let inside = sdf[base] < level;
                if offsets[1..].iter().all(|&d| (sdf[base + d] < level) == inside) {
                    continue;
                }
                let cell = [x, y, z];
                let values = offsets.map(|d| sdf[base + d] - level);
                let mut center = [0.; 3];
                let mut count = 0.;
                for axis in 0..3 {
                    let bit = 1 << axis;
                    for i in 0..8 {
                        if i & bit != 0 {
                            continue;
                        }
                        let (a, b) = (values[i], values[i | bit]);
                        if (a < 0.) == (b < 0.) {
                            continue;
                        }
                        for (j, c) in center.iter_mut().enumerate() {
                            *c += ((i >> j) & 1) as f32;
                        }
                        center[axis] += a / (a - b);
                        count += 1.;
                    }
                }
                let id = mesh.positions.len() as u32;
                mesh.positions.push(std::array::from_fn(|j| {
                    (cell[j] as f32 + center[j] / count) * (2. / side as f32) - 1.
                }));
                let slot = base % ids.len();
                ids[slot] = id;
                for axis in 0..3 {
                    if (values[1 << axis] < 0.) == inside {
                        continue;
                    }
                    let u = (axis + 1) % 3;
                    let v = (axis + 2) % 3;
                    if cell[u] == 0 || cell[v] == 0 {
                        continue;
                    }
                    let du = offsets[1 << u];
                    let dv = offsets[1 << v];
                    let prev = |d: usize| ids[(base - d) % ids.len()];
                    let (b, c, d) = (prev(du), prev(du + dv), prev(dv));
                    let (b, d) = if inside { (b, d) } else { (d, b) };
                    mesh.triangles.extend([[id, b, c], [id, c, d]]);
                }
            }
        }
    }
    ensure!(!mesh.triangles.is_empty(), "SDF has no surface at level {level}");
    Ok(mesh)
}

impl Mesh {
    fn normals(&self) -> Vec<[f32; 3]> {
        let mut normals = vec![[0.; 3]; self.positions.len()];
        for face in &self.triangles {
            let [a, b, c] = face.map(|i| self.positions[i as usize]);
            for j in 0..3 {
                let (u, v) = ((j + 1) % 3, (j + 2) % 3);
                let n = (b[u] - a[u]) * (c[v] - a[v]) - (b[v] - a[v]) * (c[u] - a[u]);
                for &i in face {
                    normals[i as usize][j] += n;
                }
            }
        }
        for n in &mut normals {
            let len = n.iter().map(|x| x * x).sum::<f32>().sqrt();
            *n = if len > 0. { n.map(|x| x / len) } else { [0., 1., 0.] };
        }
        normals
    }

    pub(crate) fn save(&self, path: &Path) -> Result<()> {
        let mut writer = BufWriter::new(File::create(path)?);
        self.write_glb(&mut writer)?;
        writer.flush()?;
        Ok(())
    }

    fn write_glb(&self, out: &mut impl Write) -> Result<()> {
        let vertices = self.positions.len();
        let indices = self.triangles.len() * 3;
        let size = vertices * 12;
        let bin = size * 2 + indices * 4;
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for p in &self.positions {
            for i in 0..3 {
                min[i] = min[i].min(p[i]);
                max[i] = max[i].max(p[i]);
            }
        }
        let mut doc = serde_json::to_vec(&json!({
            "asset": {"version":"2.0","generator":"direct3d-s2"},
            "scene":0, "scenes":[{"nodes":[0]}], "nodes":[{"mesh":0}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2}]}],
            "buffers":[{"byteLength":bin}],
            "bufferViews":[
                {"buffer":0,"byteLength":size,"target":34962},
                {"buffer":0,"byteOffset":size,"byteLength":size,"target":34962},
                {"buffer":0,"byteOffset":2*size,"byteLength":indices*4,"target":34963}
            ],
            "accessors":[
                {"bufferView":0,"componentType":5126,"count":vertices,"type":"VEC3","min":min,"max":max},
                {"bufferView":1,"componentType":5126,"count":vertices,"type":"VEC3"},
                {"bufferView":2,"componentType":5125,"count":indices,"type":"SCALAR"}
            ]
        }))?;
        doc.resize(doc.len().next_multiple_of(4), b' ');
        let total = u32::try_from(28 + doc.len() + bin)?;
        out.write_all(b"glTF")?;
        out.write_all(&2u32.to_le_bytes())?;
        out.write_all(&total.to_le_bytes())?;
        out.write_all(&(doc.len() as u32).to_le_bytes())?;
        out.write_all(b"JSON")?;
        out.write_all(&doc)?;
        out.write_all(&(bin as u32).to_le_bytes())?;
        out.write_all(b"BIN\0")?;
        for x in self.positions.iter().chain(self.normals().iter()).flatten() {
            out.write_all(&x.to_le_bytes())?;
        }
        for i in self.triangles.iter().flatten() {
            out.write_all(&i.to_le_bytes())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn sphere_round_trips_as_closed_outward_glb() -> Result<()> {
        let mut field = Vec::new();
        for x in -10..10 {
            for y in -10..10 {
                for z in -10..10 {
                    field.push(((x * x + y * y + z * z) as f32).sqrt() - 6.);
                }
            }
        }
        let surface = extract(&field, 20, 0.2)?;
        let mut bytes = vec![];
        surface.write_glb(&mut bytes)?;
        let glb = gltf::Gltf::from_slice(&bytes)?;
        let primitive = glb.meshes().next().unwrap().primitives().next().unwrap();
        let reader = primitive.reader(|_| glb.blob.as_deref());
        let p: Vec<_> = reader.read_positions().unwrap().collect();
        let n: Vec<_> = reader.read_normals().unwrap().collect();
        assert_eq!(p.len(), n.len());
        for (v, normal) in p.iter().zip(n) {
            let dot = v.iter().zip(normal).map(|(x, y)| x * y).sum::<f32>();
            assert!((0.59..0.64).contains(&dot), "{v:?} {normal:?}");
        }
        let indices: Vec<_> = reader.read_indices().unwrap().into_u32().collect();
        let mut edges = HashMap::new();
        for f in indices.chunks_exact(3) {
            for j in 0..3 {
                let (a, b) = (f[j], f[(j + 1) % 3]);
                assert!((a as usize) < p.len() && a != b);
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        assert!(!edges.is_empty() && edges.values().all(|&count| count == 2));
        assert!(extract(&[1.; 27], 3, 0.2).is_err());
        Ok(())
    }
}
