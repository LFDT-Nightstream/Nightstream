//! The verifier's local packages from Lean's lane and memory emitters.

use std::{
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

use protogalattice::{AppShape, LaneProtocol, LeanBlock, MemoryGeometry, Package, Span};
use serde_json::Value;

use super::LiveError;

fn metadata(dir: &Path, name: &str) -> Result<Value, LiveError> {
    let path = dir.join(name);
    let file = File::open(&path).map_err(|e| LiveError::PackageFile(path.clone(), e.to_string()))?;
    serde_json::from_reader(file).map_err(|e| LiveError::PackageFile(path, e.to_string()))
}

fn number(object: &Value, name: &'static str) -> Result<usize, LiveError> {
    object[name].as_u64().and_then(|n| usize::try_from(n).ok()).ok_or(LiveError::Metadata(name))
}

fn bytes(dir: &Path, meta: &Value, name: &'static str) -> Result<Vec<u8>, LiveError> {
    let file = meta["files"][name].as_str().ok_or(LiveError::Metadata(name))?;
    let path = dir.join(file);
    let error = |e: std::io::Error| LiveError::PackageFile(path.clone(), e.to_string());
    let mut reader = BufReader::new(File::open(&path).map_err(error)?);
    let mut out = Vec::new();
    if file.ends_with(".xz") {
        lzma_rs::xz_decompress(&mut reader, &mut out).map_err(|e| LiveError::PackageFile(path, e.to_string()))?;
    } else {
        reader.read_to_end(&mut out).map_err(error)?;
    }
    Ok(out)
}

pub(super) fn fprime(dir: &Path) -> Result<Package, LiveError> {
    let compact = dir.join("fprime_v2.json");
    let (filename, protocol, schema) = if compact.try_exists().map_err(|e| LiveError::PackageFile(compact.clone(), e.to_string()))? {
        ("fprime_v2.json", LaneProtocol::CompactV2, "pgl-vectors/lane_package_v2/fprime_v2/v2")
    } else {
        ("fprime_v1.json", LaneProtocol::V1, "pgl-vectors/lane_package/fprime_v1/v1")
    };
    let meta = metadata(dir, filename)?;
    if meta["schema"].as_str() != Some(schema) { return Err(LiveError::Metadata("schema")); }
    Package::from_protocol_bytes(protocol, &bytes(dir, &meta, "ccs")?, &bytes(dir, &meta, "witness")?, number(&meta, "circuit_inputs")?).map_err(LiveError::Package)
}

pub(super) struct MemoryPackage {
    pub block: LeanBlock,
    pub geometry: MemoryGeometry,
    pub n: usize,
    pub width: usize,
}

pub(super) fn memory(dir: &Path, name: &str) -> Result<MemoryPackage, LiveError> {
    let meta = metadata(dir, &format!("memory_{name}.json"))?;
    let g = |k| number(&meta["geometry"], k);
    let geometry = MemoryGeometry {
        r: g("r")?,
        mu: g("mu")?,
        w_ts: g("w_ts")?,
        b_ops: g("b_ops")?,
        b_scan: g("b_scan")?,
        n: g("n")?,
        s_max: g("s_max")?,
    };
    let layout = &meta["layout"];
    let n = number(layout, "steps")?;
    let app = AppShape {
        width: number(layout, "app_width")?,
        aux: number(layout, "app_aux")?,
    };
    if n == 0 || geometry.n == 0 || !geometry.n.is_multiple_of(n) || app.aux != 0 {
        return Err(LiveError::Metadata("layout"));
    }
    let spans = meta["spans"]
        .as_array()
        .ok_or(LiveError::Metadata("spans"))?
        .iter()
        .map(|r| {
            let span = match r["span"].as_str() {
                Some("lane") => Span::Lane,
                Some("field") => Span::Field,
                _ => return Err(LiveError::Metadata("span")),
            };
            Ok((span, number(r, "len")?))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let block = LeanBlock::from_bytes(
        &bytes(dir, &meta, "ccs")?,
        &bytes(dir, &meta, "witness")?,
        &bytes(dir, &meta, "next")?,
        geometry.block_words(app, n),
        &spans,
    )
    .map_err(LiveError::Package)?;
    Ok(MemoryPackage {
        block,
        geometry,
        n,
        width: app.width,
    })
}
