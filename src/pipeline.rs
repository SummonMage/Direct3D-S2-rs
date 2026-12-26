use crate::{decoder, flow, mesh, vision};
use anyhow::{Context, Result, ensure};
use mage_inference::noise::Noise;
use std::path::{Path, PathBuf};

fn checkpoint(root: &Path, name: &str) -> Result<PathBuf> {
    let path = root.join(name);
    ensure!(path.is_file(), "missing checkpoint: {}", path.display());
    Ok(path)
}

/// Run Direct3D-S2 v1.1 through the unrefined 512³ sparse decoder on CPU.
pub fn generate(weights: &Path, image: &Path, seed: u32, output: &Path) -> Result<()> {
    let dense = checkpoint(weights, "model_dense.ckpt")?;
    let sparse = checkpoint(weights, "model_sparse_512.ckpt")?;
    let dino = checkpoint(weights, "dinov2_vitl14_reg4_pretrain.pth")?;
    let mut noise = Noise::new(seed);
    let condition = vision::encode(&dino, image).context("DINOv2 conditioning")?;
    let z = flow::sample(&dense, &decoder::grid(16), &condition, &mut noise, 50, false)
        .context("dense flow")?;
    let coords = decoder::occupancy(&dense, &z).context("dense VAE")?;
    eprintln!("{} active voxels", coords.len());
    let z = flow::sample(&sparse, &coords, &condition, &mut noise, 30, true)
        .context("sparse flow")?;
    let sdf = decoder::sdf(&sparse, &coords, &z).context("sparse VAE")?;
    let surface = mesh::extract(&sdf, 512, 0.2)?;
    drop(sdf);
    surface.save(output).with_context(|| format!("writing {}", output.display()))
}
