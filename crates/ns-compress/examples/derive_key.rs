use p3_field::PrimeField64;
use std::{env, fs};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let blocks = match args.next().as_deref().and_then(std::ffi::OsStr::to_str) {
        Some("key20") => 1 << 9,
        Some("key30") => 1 << 19,
        _ => return Err("usage: derive_key <key20|key30> <output.vk>".into()),
    };
    let output = args.next().ok_or("missing output file")?;
    if args.next().is_some() {
        return Err("unexpected argument after output file".into());
    }
    let key = ns_compress::ProverKey::shared(blocks)?;
    let bytes = key.verification_key().to_bytes();
    let digest = neo_ccs::crypto::poseidon2::poseidon2_hash(&ns_compress::byte_words(&bytes));
    fs::write(output, bytes)?;
    println!("{:?}", digest.map(|word| word.as_canonical_u64()));
    Ok(())
}
