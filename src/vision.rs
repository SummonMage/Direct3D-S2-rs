//! Original torch.hub dinov2_vitl14_reg checkpoint, not the Hugging Face layout.
use super::*;
use image::{RgbaImage,imageops::{resize,FilterType}};

fn patches(img: &RgbaImage) -> Result<Tensor> {
    let (mut l,mut t) = img.dimensions();
    let (mut r,mut b) = (0,0);
    for (x,y,p) in img.enumerate_pixels(){
        if p[3] > 0 { l=l.min(x);t=t.min(y);r=r.max(x+1);b=b.max(y+1); }
    }
    ensure!(l<r && t<b,"empty alpha mask");
    let (w,h)=(r-l,b-t);
    let side = ((w.max(h) as f32 / 0.95) as u32).max(1);
    let mut square = RgbaImage::new(side,side);
    for y in 0..h {
        for x in 0..w {
            square.put_pixel(x+(side-w)/2,y+(side-h)/2,*img.get_pixel(l+x,t+y));
        }
    }
    let image = resize(&square,518,518,FilterType::Triangle);
    let mut data = vec![0.;518*518*3];
    for (x,y,p) in image.enumerate_pixels(){
        let (x,y)=(x as usize,y as usize);
        let alpha=p[3] as f32/255.;
        for c in 0..3 {
            let val=alpha*(p[c] as f32/255.)+(1.-alpha)*0.5;
            let offset=((((y/14)*37+x/14)*3+c)*14+y%14)*14+x%14;
            data[offset]=(val-[0.485,0.456,0.406][c])/[0.229,0.224,0.225][c];
        }
    }
    Ok(Tensor::from_vec(data,(37*37,3*14*14),&Device::Cpu)?)
}

pub fn encode(path: &Path, image: &Path) -> Result<Tensor> {
    let x=patches(&image::open(image)?.to_rgba8())?;
    let w=Weights::load(path,None,"")?;
    let patches=x.matmul(&w.get("patch_embed.proj.weight")?.flatten_from(1)?.t()?)?
        .broadcast_add(w.get("patch_embed.proj.bias")?)?;
    let pos=w.get("pos_embed")?.squeeze(0)?;
    let cls=(w.get("cls_token")?.squeeze(0)?+pos.narrow(0,0,1)?)?;
    let regs=w.get("register_tokens")?.squeeze(0)?;
    let mut h=Tensor::cat(&[cls,regs,(&patches+pos.narrow(0,1,1369)?)?],0)?;
    for i in 0..24 {
        let b=format!("blocks.{i}");
        let x=w.ln(&format!("{b}.norm1"),&h,1e-6)?;
        let qkv=w.linear(&format!("{b}.attn.qkv"),&x)?.chunk(3,1)?;
        let y=attention(&qkv[0],&qkv[1],&qkv[2],16)?;
        h=(&h+w.linear(&format!("{b}.attn.proj"),&y)?.broadcast_mul(w.get(&format!("{b}.ls1.gamma"))?)?)?;
        let x=w.ln(&format!("{b}.norm2"),&h,1e-6)?;
        let x=w.linear(&format!("{b}.mlp.fc1"),&x)?.gelu_erf()?;
        h=(&h+w.linear(&format!("{b}.mlp.fc2"),&x)?.broadcast_mul(w.get(&format!("{b}.ls2.gamma"))?)?)?;
    }
    norm(&h,1e-5)
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn cutout_patch_order() -> Result<()> {
        let mut img=RgbaImage::new(3,5);
        assert!(patches(&img).is_err());
        img.put_pixel(1,3,image::Rgba([255,0,0,255]));
        let data=patches(&img)?.to_vec2::<f32>()?;
        assert_eq!(data.len(),1369);
        assert!((data[0][0]-(1.-0.485)/0.229).abs()<1e-5);
        assert!((data[1368][196]+0.456/0.224).abs()<1e-5);
        Ok(())
    }
}
