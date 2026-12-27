//! CPU reference inference for Direct3D-S2.
use anyhow::{Result, ensure};
use candle_core::{DType, Device, Tensor, pickle::PthTensors};
use std::{collections::HashMap, path::Path};
mod vision;
mod flow;
mod spatial;
mod decoder;
mod mesh;
mod pipeline;
pub use pipeline::generate;
type Coord = [usize; 3];

fn norm(x: &Tensor, eps: f64) -> Result<Tensor> {
    let y = x.broadcast_sub(&x.mean_keepdim(1)?)?;
    Ok(y.broadcast_div(&(y.sqr()?.mean_keepdim(1)? + eps)?.sqrt()?)?)
}

// Token major [n, heads * width]. Limit scores to 256 rows per head.
fn attention(q: &Tensor, k: &Tensor, v: &Tensor, heads: usize) -> Result<Tensor> {
    let (n, c) = q.dims2()?;
    let d = c / heads;
    let split = |x: &Tensor| x.reshape(((), heads, d))?.transpose(0, 1)?.contiguous();
    let (q, k, v) = (split(q)?, split(k)?.transpose(1, 2)?, split(v)?);
    let mut out = Vec::new();
    for i in (0..n).step_by(256) {
        let qi = q.narrow(1, i, (n-i).min(256))?.contiguous()?;
        let score = qi.matmul(&k)?.affine((d as f64).sqrt().recip(), 0.)?;
        let p = candle_nn::ops::softmax_last_dim(&score)?;
        out.push(p.matmul(&v)?.transpose(0,1)?.reshape(((),c))?);
    }
    Ok(Tensor::cat(&out,0)?)
}

struct Weights(HashMap<String, Tensor>, HashMap<String, mage_inference::candle09::Linear>);

impl Weights {
    fn load(path: &Path, key: Option<&str>, prefix: &str) -> Result<Self> {
        let archive = PthTensors::new(path, key)?;
        let mut weights = HashMap::new();
        let mut projections = HashMap::new();
        for name in archive.tensor_infos().keys().filter(|s| s.starts_with(prefix)) {
            if let Some(t) = archive.get(name)? {
                let name = &name[prefix.len()..];
                let weight = t.to_dtype(DType::F32)?;
                // Pack once for all flow steps, leaving conditioning and heads dense.
                if let Some(layer) = name.strip_suffix(".weight") {
                    if weight.rank() == 2 && layer.starts_with("blocks.")
                        && (layer.contains(".mlp.") ||
                            (layer.contains("attn.") && !layer.contains(".gate.")))
                    {
                        projections.insert(layer.to_owned(), mage_inference::candle09::Linear::new(weight, None));
                        continue;
                    }
                }
                weights.insert(name.to_owned(), weight);
            }
        }
        ensure!(!weights.is_empty() || !projections.is_empty(), "missing {key:?} / {prefix} in {}", path.display());
        Ok(Self(weights, projections))
    }

    fn get(&self, name: &str) -> Result<&Tensor> {
        self.0.get(name).ok_or_else(|| anyhow::anyhow!("missing tensor: {name}"))
    }

    fn linear(&self, name: &str, x: &Tensor) -> Result<Tensor> {
        let y = match self.1.get(name) {
            Some(layer) => x.apply(layer)?,
            None => x.matmul(&self.get(&format!("{name}.weight"))?.t()?)?,
        };
        Ok(match self.0.get(&format!("{name}.bias")) {
            Some(b) => y.broadcast_add(b)?,
            None => y,
        })
    }

    fn ln(&self, name: &str, x: &Tensor, eps: f64) -> Result<Tensor> {
        Ok(norm(x,eps)?.broadcast_mul(self.get(&format!("{name}.weight"))?)?
            .broadcast_add(self.get(&format!("{name}.bias"))?)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn attention_keeps_heads_independent_across_chunks() -> Result<()> {
        let q = Tensor::zeros((263,4),DType::F32,&Device::Cpu)?;
        let v = Tensor::new(&[[1f32,2.,3.,4.],[3.,4.,5.,6.]],&Device::Cpu)?;
        assert_eq!(attention(&q,&v,&v,2)?.to_vec2::<f32>()?,vec![vec![2.,3.,4.,5.];263]);
        Ok(())
    }
    #[test]
    fn row_norm() -> Result<()> {
        let x = Tensor::new(&[[4f32,4.],[1.,-1.]],&Device::Cpu)?;
        let v = norm(&x,1e-6)?.to_vec2::<f32>()?;
        assert_eq!(v[0],[0.,0.]);
        assert!((v[1][0]-1.).abs()<1e-5);
        Ok(())
    }
}
