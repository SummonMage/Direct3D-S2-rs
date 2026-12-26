//! CPU implementation of the 512 model's three-branch spatial sparse attention.
use super::*;
use rayon::prelude::*;

struct Groups {
    rows: Vec<Vec<usize>>,
    group: Vec<usize>,
}

impl Groups {
    fn new(coords: &[Coord], shift: usize) -> Self {
        let mut groups = HashMap::new();
        let mut rows: Vec<Vec<usize>> = Vec::new();
        let mut group = Vec::new();
        for (i, xyz) in coords.iter().enumerate() {
            let block = xyz.map(|x| (x + shift) / 8);
            let id = *groups.entry(block).or_insert_with(|| {
                rows.push(Vec::new());
                rows.len() - 1
            });
            rows[id].push(i);
            group.push(id);
        }
        Self { rows, group }
    }
}

pub struct Layout {
    windows: [Groups; 2],
    offsets: Tensor,
}

const D: usize = 32;
const KV: usize = 2 * D;

// One KV head serves 16 contiguous query heads. The compressed probabilities
// (not logits) are summed over these heads to select the shared top eight.
fn attend(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    offset: usize,
    indices: &[usize],
    mut scores: Option<&mut [f32]>,
) -> [f32; D] {
    let mut p: Vec<f32> = indices.iter().map(|&i| {
        let start = KV * i + offset;
        q.iter().zip(&k[start..start+D]).map(|(x,y)| x*y).sum::<f32>() / (D as f32).sqrt()
    }).collect();
    let max = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for x in &mut p { *x = (*x - max).exp(); }
    let sum: f32 = p.iter().sum();
    let mut out = [0.; D];
    for (&i, a) in indices.iter().zip(p) {
        let w = a / sum;
        if let Some(s) = &mut scores { s[i] += w; }
        let start = KV * i + offset;
        for j in 0..D { out[j] += w * v[start+j]; }
    }
    out
}

fn flat(x: &Tensor) -> Result<Vec<f32>> {
    Ok(x.flatten_all()?.to_vec1()?)
}

impl Layout {
    pub fn new(coords: &[Coord]) -> Result<Self> {
        ensure!(!coords.is_empty(), "empty sparse structure");
        let offsets: Vec<_> = coords.iter().map(|[x,y,z]| ((x%8)*64+(y%8)*8+z%8) as u32).collect();
        Ok(Self {
            windows: [Groups::new(coords, 0), Groups::new(coords, 4)],
            offsets: Tensor::from_vec(offsets, coords.len(), &Device::Cpu)?,
        })
    }

    fn compress(&self, w: &Weights, prefix: &str, x: &Tensor) -> Result<Vec<f32>> {
        let projected = x.matmul(w.get(&format!("{prefix}.act_layers.0.conv.kernel"))?)?
            .broadcast_add(w.get(&format!("{prefix}.act_layers.0.conv.bias"))?)?.silu()?;
        let data = flat(&projected)?;
        let mut out = vec![0.; self.windows[0].rows.len()*KV];
        for (row, members) in out.chunks_mut(KV).zip(&self.windows[0].rows) {
            for &i in members {
                for j in 0..KV { row[j] += data[i*KV+j]; }
            }
            for v in row { *v /= members.len() as f32; }
        }
        Ok(out)
    }

    pub fn ssa(&self, w: &Weights, b: &str, x: &Tensor, shift: usize) -> Result<Tensor> {
        let q = flat(&w.linear(&format!("{b}.proj_q"), x)?)?;
        let k = w.linear(&format!("{b}.proj_k"), x)?;
        let v = w.linear(&format!("{b}.proj_v"), x)?;
        let gate = flat(&candle_nn::ops::sigmoid(&w.linear(&format!("{b}.gate.0"), x)?)?)?;
        let pe = w.get(&format!("{b}.intra_block_pe"))?.reshape((512,KV))?
            .index_select(&self.offsets, 0)?;
        let ck = self.compress(w, &format!("{b}.compression_key"), &(&k+pe)?)?;
        let cv = self.compress(w, &format!("{b}.compression_value"), &v)?;
        let (k,v) = (flat(&k)?, flat(&v)?);
        let blocks = &self.windows[0].rows;
        let win = &self.windows[shift];
        let all: Vec<_> = (0..blocks.len()).collect();
        let mut out = vec![0.; q.len()];
        out.par_chunks_mut(1024).enumerate().for_each(|(i, row)| {
            let local = &win.rows[win.group[i]];
            for h in 0..2 {
                let mut score = vec![0.; blocks.len()];
                let start = h * 16 * D;
                let queries = &q[1024*i+start..1024*i+start+16*D];
                let mut compressed = [[0.; D];16];
                for (a, query) in compressed.iter_mut().zip(queries.chunks(D)) {
                    *a = attend(query, &ck, &cv, h*D, &all, Some(&mut score));
                }
                let mut ids = all.clone();
                ids.sort_by(|&a,&b| score[b].total_cmp(&score[a]));
                ids.truncate(8);
                ids.sort_unstable();
                let selected: Vec<_> = ids.iter().flat_map(|&j| blocks[j].iter().copied()).collect();
                for (j, query) in queries.chunks(D).enumerate() {
                    let s = attend(query, &k, &v, h*D, &selected, None);
                    let l = attend(query, &k, &v, h*D, local, None);
                    for d in 0..D {
                        row[start+j*D+d] = compressed[j][d]*gate[i*3] + s[d]*gate[i*3+1] + l[d]*gate[i*3+2];
                    }
                }
            }
        });
        w.linear(&format!("{b}.proj_o"), &Tensor::from_vec(out, x.shape(), x.device())?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn windows_and_grouped_selection() -> Result<()> {
        let l = Layout::new(&[[0,0,3],[0,0,4],[0,0,8]])?;
        assert_eq!(l.windows[0].rows, [vec![0,1],vec![2]]);
        assert_eq!(l.windows[1].rows, [vec![0],vec![1,2]]);
        let mut v = [0.; 3*KV];
        v[D] = 4.;
        v[2*KV+D] = 10.;
        let mut scores = [0.; 3];
        let y = attend(&[0.;D], &v, &v, D, &[0,2], Some(&mut scores));
        assert_eq!(scores,[0.5,0.,0.5]);
        assert_eq!(y[0],7.);
        Ok(())
    }
}
