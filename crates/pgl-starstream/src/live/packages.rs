//! The verifier's local packages from Lean's lane emitter and `pgl-memory-run`.

use std::{
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

use protogalattice::{AppShape, CloseWords, LaneProtocol, LeanBlock, MemoryGeometry, Package, RunWords, Span};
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

/// A geometry's whole-run blocks from `pgl-memory-run`: the step block of `n` steps and the close
/// block, for an application of `width` state words.
pub(super) struct MemoryPackage {
    pub step: LeanBlock,
    pub close: LeanBlock,
    pub geometry: MemoryGeometry,
    pub n: usize,
    pub width: usize,
}

fn geometry(meta: &Value) -> Result<MemoryGeometry, LiveError> {
    let g = |k| number(&meta["geometry"], k);
    Ok(MemoryGeometry {
        r: g("r")?,
        mu: g("mu")?,
        w_ts: g("w_ts")?,
        b_ops: g("b_ops")?,
        b_scan: g("b_scan")?,
        n: g("n")?,
        s_max: g("s_max")?,
    })
}

fn spans(block: &Value) -> Result<Vec<(Span, usize)>, LiveError> {
    block["spans"]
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
        .collect()
}

/// The block that `pgl-memory-run` wrote to `dir/kind/` as `kind_name.json`, with its schema,
/// geometry and layout, on `words(geometry, layout)` words.
fn block(dir: &Path, kind: &'static str, name: &str, words: impl FnOnce(&MemoryGeometry, &Value) -> Result<usize, LiveError>) -> Result<(LeanBlock, MemoryGeometry, Value), LiveError> {
    let dir = dir.join(kind);
    let meta = metadata(&dir, &format!("{kind}_{name}.json"))?;
    if meta["schema"].as_str() != Some(&format!("pgl-vectors/memory_run/{kind}/v1")) {
        return Err(LiveError::Metadata("schema"));
    }
    let geometry = geometry(&meta)?;
    let layout = meta[kind]["layout"].clone();
    let words = words(&geometry, &layout)?;
    let block = LeanBlock::from_bytes(&bytes(&dir, &meta, "ccs")?, &bytes(&dir, &meta, "witness")?, &bytes(&dir, &meta, "next")?, words, &spans(&meta[kind])?).map_err(LiveError::Package)?;
    Ok((block, geometry, layout))
}

/// The step and close blocks of `name` under `dir`, of one geometry and one application width. The
/// application has no private words.
pub(super) fn memory(dir: &Path, name: &str) -> Result<MemoryPackage, LiveError> {
    let (mut n, mut width) = (0, 0);
    let (step, geometry, _) = block(dir, "step", name, |g, layout| {
        n = number(layout, "steps")?;
        width = number(layout, "app_width")?;
        if n == 0 || number(layout, "app_aux")? != 0 {
            return Err(LiveError::Metadata("layout"));
        }
        Ok(RunWords::new(*g).chain_count(AppShape { width, aux: 0 }, n))
    })?;
    let (close, close_geometry, layout) = block(dir, "close", name, |g, _| Ok(CloseWords::new(*g).count(width)))?;
    if close_geometry != geometry || number(&layout, "app_width")? != width {
        return Err(LiveError::Metadata("layout"));
    }
    Ok(MemoryPackage { step, close, geometry, n, width })
}
