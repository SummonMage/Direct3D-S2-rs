use super::*;
use crate::spatial::Layout;
use mage_inference::noise::Noise;

pub fn positions(coords: &[Coord], width: usize) -> Result<Tensor> {
    let f=width/6;
    let mut data=vec![0.;coords.len()*width];
    for (row,xyz) in data.chunks_mut(width).zip(coords) {
        for (i,&value) in xyz.iter().enumerate() {
            for j in 0..f {
                let x=value as f32 * 10000f32.powf(-(j as f32)/f as f32);
                row[2*i*f+j]=x.sin();
                row[(2*i+1)*f+j]=x.cos();
            }
        }
    }
    Ok(Tensor::from_vec(data,(coords.len(),width),&Device::Cpu)?)
}

fn time(t:f64)->Result<Tensor>{
    let mut data=[0f32;256];
    for i in 0..128 {
        let x=t as f32*10000f32.powf(-(i as f32)/128.);
        data[i]=x.cos();
        data[i+128]=x.sin();
    }
    Ok(Tensor::from_slice(&data,(1,256),&Device::Cpu)?)
}

impl Weights {
    pub fn rms(&self,name:&str,x:&Tensor)->Result<Tensor>{
        let Some(gamma)=self.0.get(&format!("{name}_rms_norm.gamma")) else {return Ok(x.clone())};
        let (h,d)=gamma.dims2()?;
        let y=x.reshape(((),h,d))?;
        let mag=y.sqr()?.mean_keepdim(2)?.sqrt()?.maximum(1e-12f64)?;
        Ok(y.broadcast_div(&mag)?.broadcast_mul(gamma)?.reshape(x.shape())?)
    }
    pub fn ff(&self,b:&str,x:&Tensor)->Result<Tensor>{
        let a=self.linear(&format!("{b}.mlp.mlp.0"),x)?.gelu()?;
        self.linear(&format!("{b}.mlp.mlp.2"),&a)
    }

    fn predict(&self, x:&Tensor, t:f64, pos:&Tensor, condition:&Tensor, layout:Option<&Layout>)->Result<Tensor>{
        let mut h=(&self.linear("input_layer",x)?+pos)?;
        let tf=self.linear("t_embedder.mlp.0",&time(t)?)?.silu()?;
        let tf=self.linear("t_embedder.mlp.2",&tf)?.silu()?;
        for i in 0..24 {
            let b=format!("blocks.{i}");
            let m=self.linear(&format!("{b}.adaLN_modulation.1"),&tf)?.chunk(6,1)?;
            let ada=|h:&Tensor,j:usize| ->Result<Tensor>{
                Ok(norm(h,1e-6)?.broadcast_mul(&(&m[j+1]+1.)?)?.broadcast_add(&m[j])?)
            };
            let y=ada(&h,0)?;
            let name=format!("{b}.self_attn");
            let z=if let Some(l)=layout {
                l.ssa(self,&name,&y,i%2)?
            } else {
                let a=self.linear(&format!("{name}.to_qkv"),&y)?.chunk(3,1)?;
                let q=self.rms(&format!("{name}.q"),&a[0])?;
                let k=self.rms(&format!("{name}.k"),&a[1])?;
                self.linear(&format!("{name}.to_out"),&attention(&q,&k,&a[2],16)?)?
            };
            h=(&h+z.broadcast_mul(&m[2])?)?;
            let y=self.ln(&format!("{b}.norm2"),&h,1e-6)?;
            let name=format!("{b}.cross_attn");
            let q=self.linear(&format!("{name}.to_q"),&y)?;
            let kv=self.linear(&format!("{name}.to_kv"),condition)?.chunk(2,1)?;
            let q=self.rms(&format!("{name}.q"),&q)?;
            let k=self.rms(&format!("{name}.k"),&kv[0])?;
            let y=attention(&q,&k,&kv[1],if layout.is_some(){32}else{16})?;
            h=(&h+self.linear(&format!("{name}.to_out"),&y)?)?;
            let y=self.ff(&b,&ada(&h,3)?)?;
            h=(&h+y.broadcast_mul(&m[5])?)?;
        }
        self.linear("out_layer",&norm(&h,1e-5)?)
    }
}

// FlowMatchEulerDiscreteScheduler: the training endpoints are shifted before
// interpolation; inference shifts the resulting linearly spaced sigmas again.
fn schedule(n:usize,shift:f64)->Vec<f64>{
    let warp=|x:f64| shift*x/(1.+(shift-1.)*x);
    (0..n).map(|i| warp(1.-i as f64/(n-1).max(1) as f64*(1.-warp(0.001))))
        .chain([0.]).collect()
}

pub fn sample(path:&Path,coords:&[Coord],cond:&Tensor,rng:&mut Noise,steps:usize,sparse:bool)->Result<Tensor>{
    let w=Weights::load(path,Some("dit"),"")?;
    let c=if sparse{16}else{8};
    let layout=sparse.then(||Layout::new(coords)).transpose()?;
    let pe=positions(coords,1024)?;
    let noise=Tensor::from_vec(rng.latent(coords.len()*c),(coords.len(),c),&Device::Cpu)?;
    // Dense initial noise is NCDHW in the original; sparse noise is token major.
    let mut x=if sparse{noise}else{noise.reshape((c,()))?.t()?.contiguous()?};
    let blank=cond.zeros_like()?;
    // Direct3D-S2 v1.1 dense and sparse-512 both use shift 6 and unit latent scale.
    for (i,s) in schedule(steps,6.).windows(2).enumerate(){
        eprintln!("{} {}/{steps}",if sparse {"sparse"}else{"dense"},i+1);
        let p=w.predict(&x,s[0]*1000.,&pe,cond,layout.as_ref())?;
        let n=w.predict(&x,s[0]*1000.,&pe,&blank,layout.as_ref())?;
        let velocity=(p.affine(7.,0.)?-n.affine(6.,0.)?)?;
        x=(&x+velocity.affine(s[1]-s[0],0.)?)?;
    }
    Ok(x)
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn shifted_steps_and_embeddings()->Result<()>{
        let s=schedule(30,6.);
        assert_eq!(s.len(),31);
        assert_eq!(s[0],1.);
        assert!(s.windows(2).all(|p|p[0]>p[1]));
        assert!((s[29]-36./1035.).abs()<1e-10);
        assert_eq!(positions(&[[0,0,0]],8)?.to_vec2::<f32>()?[0],[0.,1.,0.,1.,0.,1.,0.,0.]);
        Ok(())
    }
}
