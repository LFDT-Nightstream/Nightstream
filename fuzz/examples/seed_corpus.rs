use std::path::PathBuf;

fn main() {
    // The `CARGO_MANIFEST_DIR` that `cargo run` sets, not the one fixed at compile time: a build
    // reused from another checkout, as CI's shared cache does, would write into that checkout.
    let crate_dir = std::env::var_os("CARGO_MANIFEST_DIR").map_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")), PathBuf::from);
    let root = crate_dir.join("corpus");
    for (target, name, bytes) in pgl_fuzz::seeds() {
        let dir = root.join(target);
        std::fs::create_dir_all(&dir).expect("create the corpus directory");
        std::fs::write(dir.join(format!("seed-{name}")), &bytes).expect("write a seed");
        println!("{target}/seed-{name}: {} bytes", bytes.len());
    }
}
