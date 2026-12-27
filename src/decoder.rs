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
    x: &Tensor, kernel: &Tensor, bias: &Tensor, copies:usize,
    neighbors: impl Fn(usize,usize)->Option<usize>,
) -> Result<Tensor> {
    let (n_input, channels) = x.dims2()?;
    let rows=n_input*copies;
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
                    let i=i/copies;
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
        convolve(x,&kernel,b,1,|i,k|{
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
    for i in 0..4 {
        h=w.dense_residual(&format!("middle_block.{i}"),&h,side)?;
    }
    // Four residual blocks per resolution, with a shuffle between stages.
    for i in 0..14 {
        let block=format!("blocks.{i}");
        if i==4 || i==9 {
            h=shuffle(&w.dense_conv(&format!("{block}.conv"),&h,side)?,side)?;
            side*=2;
        } else {
            h=w.dense_residual(&block,&h,side)?;
        }
    }
    let a=w.ln("out_layer.0",&h,1e-5)?.silu()?;
    let logits=w.dense_conv("out_layer.2",&a,side)?.squeeze(1)?.to_vec1::<f32>()?;
    sparse_coords(side,&logits)
}

fn sparse_coords(side:usize,logits:&[f32])->Result<Vec<Coord>>{
    ensure!(logits.len()==side.pow(3),"invalid occupancy grid");
    ensure!(logits.iter().all(|x|x.is_finite()),"non-finite occupancy");
    // sigmoid(logit) >= 0.1; sort into contiguous 8^3 selection blocks.
    let threshold=(0.1f32/0.9).ln();
    let mut coords:Vec<_>=grid(side).into_iter().zip(logits)
        .filter_map(|(p,&l)|(l>=threshold).then_some(p)).collect();
    ensure!(!coords.is_empty(),"dense decoder produced no occupied voxels");
    coords.sort_by_key(|p|p.map(|v|v/8));
    Ok(coords)
}

// Sparse subdivision writes a whole cube of children per occupied coarse
// voxel. Use an inverse map only at the 64^3 resolution, not at 512^3.
struct SparseGrid<'a> {
    coords:&'a [Coord],
    inverse:Vec<usize>,
    side:usize,
    scale:usize,
}

impl<'a> SparseGrid<'a> {
    fn new(coords:&'a [Coord],side:usize)->Self {
        let mut inverse=vec![usize::MAX;side.pow(3)];
        for (i,&p) in coords.iter().enumerate(){
            inverse[offset(p,side)]=i;
        }
        Self {coords,inverse,side,scale:1}
    }

    fn position(&self,i:usize)->Coord {
        let s=self.scale;
        let p=self.coords[i/s.pow(3)];
        [p[0]*s+i/s/s%s,p[1]*s+i/s%s,p[2]*s+i%s]
    }

    fn index(&self,p:Coord)->Option<usize>{
        let s=self.scale;
        if p.iter().any(|v|*v>=self.side*s) {return None;}
        let parent=self.inverse[offset(p.map(|v|v/s),self.side)];
        if parent==usize::MAX {return None;}
        Some(parent*s.pow(3)+offset(p.map(|v|v%s),s))
    }
}

impl Weights {
    fn sparse_conv(&self,name:&str,x:&Tensor,g:&SparseGrid<'_>,subdivide:bool)->Result<Tensor>{
        let kernel=self.get(&format!("{name}.conv.kernel"))?;
        let bias=self.get(&format!("{name}.conv.bias"))?;
        let (n,c,out)=kernel.dims3()?;
        ensure!(n==27 && c==x.dim(1)?,"invalid sparse convolution {name}");
        let kernel=kernel.reshape((27*c,out))?;
        let s=g.scale;
        let delta=grid(3);
        // TorchSparse odd-sized kernels enumerate x fastest.
        let copies=if subdivide {8}else{1};
        convolve(x,&kernel,bias,copies,|i,k|{
            let p=g.position(i);
            let [dz,dy,dx]=delta[k];
            let q=[(p[0]+dx).checked_sub(1)?,(p[1]+dy).checked_sub(1)?,(p[2]+dz).checked_sub(1)?];
            if !subdivide {return g.index(q)}
            // Child rows are in local xyz order, not sibling order. Find the
            // input parent directly before the implicit feature replication.
            let child=g.index(q)?;
            let local=offset(q.map(|v|v%s/2),s/2);
            Some(child/s.pow(3)*s.pow(3)+8*local)
        })?.silu().map_err(Into::into)
    }

    fn window_block(&self,h:&Tensor,coords:&[Coord],i:usize)->Result<Tensor>{
        let name=format!("blocks.{i}");
        let shift=4*(i%2);
        let window=|index:usize| coords[index].map(|v|(v+shift)/8);
        let mut order:Vec<u32>=(0..coords.len() as u32).collect();
        order.sort_by_key(|&index|window(index as usize));
        let mut inverse=vec![0u32;coords.len()];
        for (i,&j) in order.iter().enumerate(){inverse[j as usize]=i as u32;}
        let indices=Tensor::new(order.as_slice(),&Device::Cpu)?;
        let x=norm(h,1e-6)?.index_select(&indices,0)?;
        let qkv=self.linear(&format!("{name}.attn.to_qkv"),&x)?;
        let mut windows=vec![];
        let mut start=0;
        for group in order.chunk_by(|&a,&b|window(a as usize)==window(b as usize)) {
            let qkv=qkv.narrow(0,start,group.len())?.chunk(3,1)?;
            windows.push(attention(&qkv[0],&qkv[1],&qkv[2],8)?);
            start+=group.len();
        }
        let inverse=Tensor::new(inverse.as_slice(),&Device::Cpu)?;
        let attn=Tensor::cat(&windows,0)?.index_select(&inverse,0)?;
        let h=(h+self.linear(&format!("{name}.attn.to_out"),&attn)?)?;
        let mlp=self.linear(&format!("{name}.mlp.mlp.0"),&norm(&h,1e-6)?)?.gelu()?;
        Ok((h+self.linear(&format!("{name}.mlp.mlp.2"),&mlp)?)?)
    }
}

pub fn sdf(path:&Path,coords:&[Coord],z:&Tensor)->Result<Vec<f32>>{
    let w=Weights::load(path,Some("vae"),"decoder.")?;
    let mut g=SparseGrid::new(coords,64);
    let mut h=(w.linear("input_layer",z)?+flow::positions(coords,512)?)?;
    for i in 0..4 {
        h=w.window_block(&h,coords,i)?;
    }
    for i in 0..3 {
        h=w.sparse_conv(&format!("upsample.{i}.act_layers.0"),&h,&g,false)?;
        g.scale*=2;
        h=w.sparse_conv(&format!("upsample.{i}.out_layers.0"),&h,&g,true)?;
    }
    let values=w.linear("out_layer",&h)?.tanh()?.squeeze(1)?.to_vec1::<f32>()?;
    drop(h);
    let mut sdf=vec![1f32;512usize.pow(3)];
    for (i,v) in values.into_iter().enumerate() {
        ensure!(v.is_finite(),"non-finite sparse SDF");
        sdf[offset(g.position(i),512)]=v;
    }
    Ok(sdf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn occupancy_threshold_axes_and_block_order() -> Result<()> {
        let mut logits = vec![-2.2; 16usize.pow(3)];
        assert!(sparse_coords(16,&logits).is_err());
        logits[8] = 1.;
        logits[16] = -2.19;
        logits[256] = 0.;
        assert_eq!(sparse_coords(16,&logits)?, [[0,1,0],[1,0,0],[0,0,8]]);
        logits[0] = f32::NAN;
        assert!(sparse_coords(16,&logits).is_err());
        Ok(())
    }

    #[test]
    fn dense_padding_channels_and_axes()->Result<()>{
        let mut kernel=vec![0f32;54];
        kernel[22]=1.; // +x
        kernel[27+14]=2.; // channel 1, +z
        let w=Weights(HashMap::from([
            ("c.weight".into(),Tensor::from_vec(kernel,(1,2,3,3,3),&Device::Cpu)?),
            ("c.bias".into(),Tensor::new(&[1f32],&Device::Cpu)?),
        ]), HashMap::new());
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

    #[test]
    fn sparse_subdivision_and_neighborhood()->Result<()>{
        let mut g=SparseGrid::new(&[[1,0,0],[0,0,0]],2);
        g.scale=4;
        for i in 0..128 {assert_eq!(g.index(g.position(i)),Some(i));}
        assert_eq!(g.index([1,5,0]),None);
        let mut kernel=vec![0f32;27];
        kernel[14]=1.; // +x, including across coarse voxel boundaries
        let w=Weights(HashMap::from([
            ("c.conv.kernel".into(),Tensor::from_vec(kernel,(27,1,1),&Device::Cpu)?),
            ("c.conv.bias".into(),Tensor::new(&[0f32],&Device::Cpu)?),
        ]), HashMap::new());
        let x=Tensor::arange(0f32,16.,&Device::Cpu)?.reshape((16,1))?;
        let y=w.sparse_conv("c",&x,&g,true)?.squeeze(1)?.to_vec1::<f32>()?;
        for (i,actual) in y.iter().enumerate(){
            let [a,b,c]=g.position(i);
            g.scale=2;
            let input=g.index([(a+1)/2,b/2,c/2]).unwrap_or(0) as f32;
            g.scale=4;
            assert!((actual-input/(1.+(-input).exp())).abs()<1e-5);
        }
        Ok(())
    }
}
