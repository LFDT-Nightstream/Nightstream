//! The verifier's trusted lane package from Lean's emitter.

use std::{
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

use protogalattice::Package;
use serde_json::Value;

use super::LiveError;

fn metadata(dir: &Path, name: &str) -> Result<Value, LiveError> {
    let path = dir.join(name);
    let file =
        File::open(&path).map_err(|e| LiveError::PackageFile(path.clone(), e.to_string()))?;
    serde_json::from_reader(file).map_err(|e| LiveError::PackageFile(path, e.to_string()))
}

fn number(object: &Value, name: &'static str) -> Result<usize, LiveError> {
    object[name]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or(LiveError::Metadata(name))
}

fn bytes(dir: &Path, meta: &Value, name: &'static str) -> Result<Vec<u8>, LiveError> {
    let file = meta["files"][name]
        .as_str()
        .ok_or(LiveError::Metadata(name))?;
    let path = dir.join(file);
    let error = |e: std::io::Error| LiveError::PackageFile(path.clone(), e.to_string());
    let mut reader = BufReader::new(File::open(&path).map_err(error)?);
    let mut out = Vec::new();
    if file.ends_with(".xz") {
        lzma_rs::xz_decompress(&mut reader, &mut out)
            .map_err(|e| LiveError::PackageFile(path, e.to_string()))?;
    } else {
        reader.read_to_end(&mut out).map_err(error)?;
    }
    Ok(out)
}

pub(super) fn fprime(dir: &Path) -> Result<Package, LiveError> {
    let meta = metadata(dir, "fprime_v1.json")?;
    let schema = "pgl-vectors/lane_package/fprime_v1/v1";
    if meta["schema"].as_str() != Some(schema) {
        return Err(LiveError::Metadata("schema"));
    }
    Package::from_bytes(
        &bytes(dir, &meta, "ccs")?,
        &bytes(dir, &meta, "witness")?,
        number(&meta, "circuit_inputs")?,
    )
    .map_err(LiveError::Package)
}
