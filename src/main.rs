use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;

/// Generate a 512-resolution Direct3D-S2 mesh from a PNG or JPEG.
#[derive(Parser)]
struct Args {
    /// Directory with model_dense.ckpt, model_sparse_512.ckpt and dinov2_vitl14_reg4_pretrain.pth.
    #[arg(long)]
    weights: PathBuf,
    /// Prefer a foreground object on a transparent background.
    #[arg(long)]
    image: PathBuf,
    #[arg(long)]
    seed: u32,
    /// Destination binary glTF file.
    #[arg(long, value_name = "FILE.glb")]
    output: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let _session = mage_inference::runtime::Session::enter().map_err(anyhow::Error::msg)?;
    direct3d_s2::generate(&args.weights, &args.image, args.seed, &args.output)
}
