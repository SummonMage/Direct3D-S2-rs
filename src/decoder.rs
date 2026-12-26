//! VAE decoding. A row is a voxel, with channels contiguous.
use super::*;

pub fn grid(side: usize) -> Vec<Coord> {
    (0..side.pow(3)).map(|i| [i/side/side, i/side%side, i%side]).collect()
}

fn offset([x,y,z]:Coord, side:usize)->usize {
    (x*side+y)*side+z
}

// A bounded im2col tile avoids materializing 27 copies of the full volume.
fn convolve(
    x: &Tensor, kernel: &Tensor, bias: &Tensor,
    neighbors: impl Fn(usize,usize)->Option<usize>,
) -> Result<Tensor> {
    let (rows, channels) = x.dims2()?;
    let (size,out) = kernel.dims2()?;
    ensure!(size==27*channels && bias.dims()==[out], "invalid 3D kernel shape");
    let input=x.flatten_all()?.to_vec1::<f32>()?;
    let mut output=Vec::with_capacity(rows*out);
    let tile=(1024*1024/size).max(1);
    for start in (0..rows).step_by(tile) {
        let n=tile.min(rows-start);
        let mut columns=vec![0f32;n*size];
        for (row, dst) in columns.chunks_mut(size).enumerate() {
            for (k, pixel) in dst.chunks_mut(channels).enumerate() {
                if let Some(i)=neighbors(start+row,k) {
                    pixel.copy_from_slice(&input[i*channels..(i+1)*channels]);
                }
            }
        }
        let col=Tensor::from_vec(columns,(n,size),&Device::Cpu)?;
        let y=col.matmul(kernel)?.broadcast_add(bias)?;
        output.extend(y.flatten_all()?.to_vec1::<f32>()?);
    }
    Ok(Tensor::from_vec(output,(rows,out),&Device::Cpu)?)
}

fn shuffle(x:&Tensor,side:usize)->Result<Tensor>{
    let (rows,c)=x.dims2()?;
    ensure!(rows==side.pow(3) && c%8==0,"invalid 3D pixel shuffle");
    // [x,y,z,c,dx,dy,dz] -> [x,dx,y,dy,z,dz,c]
    Ok(x.reshape(vec![side,side,side,c/8,2,2,2])?
        .permute(vec![0,4,1,5,2,6,3])?.contiguous()?.reshape((rows*8,c/8))?)
}

impl Weights {
    fn dense_conv(&self,name:&str,x:&Tensor,side:usize)->Result<Tensor>{
        let w=self.get(&format!("{name}.weight"))?;
        let b=self.get(&format!("{name}.bias"))?;
        let (out,channels,d,h,width)=w.dims5()?;
        ensure!(x.dims()==[side.pow(3),channels] && (d,h,width)==(3,3,3),"invalid dense convolution {name}");
        let kernel=w.permute((2,3,4,1,0))?.contiguous()?.reshape((27*channels,out))?;
        let coords=grid(side);
        let delta=grid(3);
        convolve(x,&kernel,b,|i,k|{
            let mut p=coords[i];
            for (v,d) in p.iter_mut().zip(delta[k]) {
                *v=(*v+d).checked_sub(1)?;
                if *v>=side {return None}
            }
            Some(offset(p,side))
        })
    }

    fn dense_residual(&self,name:&str,x:&Tensor,side:usize)->Result<Tensor>{
        let mut y=x.clone();
        for i in [1,2] {
            let a=self.ln(&format!("{name}.norm{i}"),&y,1e-5)?.silu()?;
            y=self.dense_conv(&format!("{name}.conv{i}"),&a,side)?;
        }
        Ok((x+y)?)
    }
}

pub fn occupancy(path:&Path,z:&Tensor)->Result<Vec<Coord>>{
    let w=Weights::load(path,Some("vae"),"decoder.")?;
    let mut side=16;
    let mut h=w.dense_conv("input_layer",z,side)?;
    for i in 0..2 {
        h=w.dense_residual(&format!("middle_block.{i}"),&h,side)?;
    }
    for i in 0..8 {
        let block=format!("blocks.{i}");
        if i==2 || i==5 {
            h=shuffle(&w.dense_conv(&format!("{block}.conv"),&h,side)?,side)?;
            side*=2;
        } else {
            h=w.dense_residual(&block,&h,side)?;
        }
    }
    let a=w.ln("out_layer.0",&h,1e-5)?.silu()?;
    let logits=w.dense_conv("out_layer.2",&a,side)?.squeeze(1)?.to_vec1::<f32>()?;
    ensure!(logits.iter().all(|x|x.is_finite()),"non-finite occupancy");
    // sigmoid(logit) >= 0.5; sort into contiguous 8^3 selection blocks.
    let mut coords:Vec<_>=grid(side).into_iter().zip(logits)
        .filter_map(|(p,l)|(l>=0.).then_some(p)).collect();
    ensure!(!coords.is_empty(),"dense decoder produced no occupied voxels");
    coords.sort_by_key(|p|p.map(|v|v/8));
    Ok(coords)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_padding_channels_and_axes()->Result<()>{
        let mut kernel=vec![0f32;54];
        kernel[22]=1.; // +x
        kernel[27+14]=2.; // channel 1, +z
        let w=Weights(HashMap::from([
            ("c.weight".into(),Tensor::from_vec(kernel,(1,2,3,3,3),&Device::Cpu)?),
            ("c.bias".into(),Tensor::new(&[1f32],&Device::Cpu)?),
        ]));
        let x=Tensor::arange(0f32,16.,&Device::Cpu)?.reshape((8,2))?;
        assert_eq!(w.dense_conv("c",&x,2)?.squeeze(1)?.to_vec1::<f32>()?,
            [15.,11.,27.,15.,23.,1.,31.,1.]);
        Ok(())
    }

    #[test]
    fn subvoxels_interleave_spatially()->Result<()>{
        let x=Tensor::arange(0f32,128.,&Device::Cpu)?.reshape((8,16))?;
        let y=shuffle(&x,2)?.to_vec2::<f32>()?;
        assert_eq!(y[offset([2,1,3],4)], [83.,91.]);
        Ok(())
    }
}
