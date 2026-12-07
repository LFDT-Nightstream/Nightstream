//! # H7a's export of a run's segments, as the converter reads them (`export/FORMAT.md`)
//!
//! [`Segment::read`] reads one segment's export directory: `meta.json`, the circuit's CSR matrices and
//! constants (FORMAT.md, "The circuit"), every step's witness (FORMAT.md, "Steps"), of the
//! application (FORMAT.md, "The application") its rows, its state and private words, the
//! operation-slot words and which private words its column families declare `Boolean`, and the
//! memory trace (FORMAT.md, "The memory trace"): the geometry, each step's operation and scan
//! slots, the program's images and the run's statement, and the segment's index in its run with
//! SuperNeo's carry and state digest in and out. A file is read plain, or through `xz` when
//! `meta.json` stores it as `<name>.xz`. A run's export is one directory a segment, in order
//! ([`run_segments`]), each the next one's predecessor as SuperNeo passes it
//! ([`Segment::follows`]). [`Transaction::read`] reads a transaction's `transaction.json`
//! (FORMAT.md, "The transaction"), which names its runs. Every other file, the native blocks and the
//! checker's outputs among them, is not read: DR-029's memory block replaces SuperNeo's memory
//! step, its words written by our honest prover from the trace ([`Segment::memory_words`]), and the
//! converter classifies the columns from the rows itself.
//!
//! The witness words are the prover's own input, as an `Assignment` is: they are read with
//! `Fq::reduce`, which does not branch on them, and the converter copies them into the step's
//! private inputs without reading them ([`crate::Block::private_inputs`]). The trace's records are
//! the prover's too, and `StepRecords::encode` writes them as bits without a branch on a value.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::ops::Range;
use std::path::{Path, PathBuf};

use protogalattice::{Fq, HonestRun, MemoryError, MemoryGeometry, MemoryPlan, MemoryStep, OpSlot, ScanSlot, StepRecords, Word};
use serde_json::Value;

use crate::transaction::{Coroutine, EntryCall, InputUtxo, OutputUtxo, TransactionStatement};

/// The schema `meta.json` names.
const SCHEMA: &str = "protogalattice-h7/nebula-step/v1";

/// Why an export directory did not read.
#[derive(Debug)]
#[non_exhaustive]
pub enum ReadError {
    /// A file did not open, read or decompress.
    Io { path: PathBuf, error: String },
    /// `meta.json` is not the schema's, or a file does not have the length it states.
    Format(String),
}

impl core::fmt::Display for ReadError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            ReadError::Io { path, error } => write!(f, "{}: {error}", path.display()),
            ReadError::Format(why) => write!(f, "{why}"),
        }
    }
}

impl std::error::Error for ReadError {}

fn bad(why: impl Into<String>) -> ReadError {
    ReadError::Format(why.into())
}

/// An affine form over the export's variables, `constant + Σ coeff · z[var]`: its terms sorted by
/// variable, each variable once, no coefficient zero (a variable that repeats in a row's form has
/// its coefficients summed, FORMAT.md, "The circuit").
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Form {
    pub terms: Vec<(u32, Fq)>,
    pub constant: Fq,
}

impl Form {
    /// The form of `terms` in any order, repeats summed and zeros dropped.
    pub fn new(mut terms: Vec<(u32, Fq)>, constant: Fq) -> Form {
        terms.sort_unstable_by_key(|&(v, _)| v);
        terms.dedup_by(|a, b| {
            if a.0 != b.0 { return false }
            b.1 += a.1;
            true
        });
        terms.retain(|&(_, c)| c != Fq::ZERO);
        Form { terms, constant }
    }

    /// The constant form `c`.
    pub fn constant(c: Fq) -> Form {
        Form { terms: Vec::new(), constant: c }
    }

    /// `z[v]`.
    pub fn var(v: u32) -> Form {
        Form { terms: vec![(v, Fq::ONE)], constant: Fq::ZERO }
    }

    /// Does it read no variable?
    pub fn is_constant(&self) -> bool {
        self.terms.is_empty()
    }

    /// `self + k · other`.
    pub fn add_scaled(&self, k: Fq, other: &Form) -> Form {
        let terms = self.terms.iter().copied().chain(other.terms.iter().map(|&(v, c)| (v, k * c))).collect();
        Form::new(terms, self.constant + k * other.constant)
    }

    /// `k · self`.
    pub fn scaled(&self, k: Fq) -> Form {
        Form::default().add_scaled(k, self)
    }

    /// When the form is `α + β·z[x]` with `β ≠ 0`: `(x, α, β)`.
    pub fn single(&self) -> Option<(u32, Fq, Fq)> {
        match self.terms[..] {
            [(x, beta)] => Some((x, self.constant, beta)),
            _ => None,
        }
    }

    /// When the form is exactly `z[x]`: `x`.
    pub fn as_var(&self) -> Option<u32> {
        self.single().filter(|&(_, alpha, beta)| alpha == Fq::ZERO && beta == Fq::ONE).map(|(x, ..)| x)
    }
}

/// A row `(A·z + a0)·(B·z + b0) = C·z + c0` of the export's R1CS (FORMAT.md, "The circuit").
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct R1csRow {
    pub a: Form,
    pub b: Form,
    pub c: Form,
}

/// One segment of a Starstream run, SuperNeo's step circuit cut to its `Application rows`
/// phase, and the witness of each of its steps.
#[derive(Clone, Debug)]
pub struct Segment {
    /// `extra.kind`, then `extra.coroutine` when given, else the directory's name.
    pub name: String,
    /// The segment's index in its run (`run.exported_segment`) and the run's segments
    /// (`run.segments`).
    pub index: usize,
    pub segments: usize,
    /// SuperNeo's carry (39 words) and state digest into the segment, its first step's
    /// `carry_in` and `state_in`, and out of it, its last step's `carry_out` and `state_out`, as
    /// SuperNeo's run passes them from segment to segment. Our carry differs (its tags and its
    /// three copies), so the honest prover reads none of them; [`Segment::follows`] does.
    pub carry_in: Vec<Fq>,
    pub carry_out: Vec<Fq>,
    pub state_in: [Fq; 4],
    pub state_out: [Fq; 4],
    /// SuperNeo's step circuit: its rows, variables and private inputs, all phases.
    pub circuit_rows: usize,
    pub variables: usize,
    /// The `Application rows` phase, in order (FORMAT.md, "The application": "Compiled row
    /// `app_row_start + i` is application row i").
    pub rows: Vec<R1csRow>,
    /// The application's state words in and out (`app_in`, `app_out`) and private words
    /// (`app_aux`), and the operation slots' words (`op_slots`), as variables.
    pub app_in: Range<u32>,
    pub app_out: Range<u32>,
    pub app_aux: Range<u32>,
    pub op_slots: Range<u32>,
    /// Each state word's name, Starstream's carried column in the continuity links' order: the
    /// next step's column's family without `_BEFORE`, then `[i]` in a family of several words
    /// (`application.links`, `column_families`), so `COL_COMM_CHAIN[0]` or `COL_TX_PHASE`.
    pub state: Vec<String>,
    /// For each variable, whether it is an application private word whose column family the
    /// application declares `Boolean` (`column_families`, through `app_aux_sources.bin`).
    pub declared_boolean: Vec<bool>,
    /// Each step's witness `z`, one word a variable.
    pub steps: Vec<Vec<Fq>>,
    /// The memory's geometry (`meta.geometry`), and an operation slot's words (`words.op_words`)
    /// and its fields' first words (`words.op_fields`): `pad`, `is_write`, `is_ram`, the address,
    /// the read value, the written value, the read stamp and the difference.
    pub geometry: MemoryGeometry,
    pub op_words: usize,
    pub op_fields: [usize; 8],
    /// Each step's memory records (`mem_ports.bin`, `mem_scan.bin`).
    pub trace: Vec<StepTrace>,
    /// The program's images, the memory before the run (`program_images.bin`).
    pub rom: Vec<u32>,
    pub ram: Vec<u32>,
    /// The run's statement (`run.statement`), the same in each of its segments.
    pub statement: Statement,
}

/// One step's memory records: its operation slots, each port's access with `rt` its cell's stamp
/// before it (the export's `diff` is not read, since the honest prover computes it), and its
/// initial and final scan slots.
#[derive(Clone, Debug)]
pub struct StepTrace {
    pub ops: Vec<OpSlot>,
    pub initial: Vec<ScanSlot>,
    pub final_: Vec<ScanSlot>,
}

/// What the run claims beside its states (`run.statement`): its steps and segments, the final
/// carry's timestamp and memory root. The root is SuperNeo's, under its tags, so ours differs;
/// the timestamp, one an active port, is the same.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Statement {
    pub steps: u64,
    pub segments: u64,
    pub final_ts: u64,
    pub final_root: [Fq; 4],
}

/// One export directory's `meta.json` and the files it names.
struct Dir {
    path: PathBuf,
    meta: Value,
}

impl Dir {
    fn num(&self, at: &[&str]) -> Result<usize, ReadError> {
        let v = at.iter().fold(&self.meta, |v, k| &v[*k]);
        v.as_u64().map(|n| n as usize).ok_or_else(|| bad(format!("meta.json has no number at {}", at.join("."))))
    }

    /// The file `name` as `meta.json` lists it, decompressed when stored as `.xz`, and checked to
    /// hold `len` entries of `width` bytes.
    fn bytes(&self, name: &str, width: usize) -> Result<Vec<u8>, ReadError> {
        let entry = &self.meta["files"][name];
        let stored = entry["stored_as"].as_str().unwrap_or(name);
        let path = self.path.join(stored);
        let io = |e: std::io::Error| ReadError::Io { path: path.clone(), error: e.to_string() };
        let mut out = Vec::new();
        let mut file = BufReader::new(File::open(&path).map_err(io)?);
        if stored.ends_with(".xz") {
            lzma_rs::xz_decompress(&mut file, &mut out).map_err(|e| ReadError::Io { path: path.clone(), error: format!("{e:?}") })?;
        } else {
            file.read_to_end(&mut out).map_err(io)?;
        }
        if let Some(len) = entry["len"].as_u64()
            && out.len() != len as usize * width
        {
            return Err(bad(format!("{name}: {} bytes, not {len} entries of {width}", out.len())));
        }
        Ok(out)
    }

    fn words(&self, name: &str) -> Result<Vec<u64>, ReadError> {
        Ok(self.bytes(name, 8)?.as_chunks::<8>().0.iter().map(|b| u64::from_le_bytes(*b)).collect())
    }

    /// A region of private words (`words.regions`) as variables: private word `k` is variable
    /// `4 + k`.
    fn region(&self, name: &str) -> Result<Range<u32>, ReadError> {
        let start = self.num(&["words", "regions", name, "start"])?;
        let len = self.num(&["words", "regions", name, "len"])?;
        Ok((4 + start) as u32..(4 + start + len) as u32)
    }
}

/// A coefficient or constant of the circuit, public: canonical, or the export is malformed.
fn coeff(v: u64) -> Result<Fq, ReadError> {
    Fq::from_canonical(v).ok_or_else(|| bad(format!("a coefficient of {v} is not below q")))
}

/// One matrix of the circuit in CSR (FORMAT.md, "The circuit"), its rows `rows` as forms with
/// their constants at `constant(r)`.
fn forms(dir: &Dir, m: &str, rows: Range<usize>, constant: impl Fn(usize) -> u64) -> Result<Vec<Form>, ReadError> {
    let ptr = dir.words(&format!("{m}_ptr.bin"))?;
    let col = dir.words(&format!("{m}_col.bin"))?;
    let val = dir.words(&format!("{m}_val.bin"))?;
    let variables = dir.num(&["circuit", "variables"])? as u64;
    rows.map(|r| {
        let (s, e) = (ptr[r] as usize, ptr[r + 1] as usize);
        if s > e || e > col.len() {
            return Err(bad(format!("{m}_ptr.bin is not increasing at row {r}")));
        }
        let terms = (s..e).map(|i| if col[i] < variables { Ok((col[i] as u32, coeff(val[i])?)) } else { Err(bad(format!("{m}_col.bin: variable {} at row {r}", col[i]))) });
        Ok(Form::new(terms.collect::<Result<_, _>>()?, coeff(constant(r))?))
    })
    .collect()
}

impl Segment {
    /// Read the export directory `path` (FORMAT.md).
    pub fn read(path: &Path) -> Result<Segment, ReadError> {
        let meta_path = path.join("meta.json");
        let text = std::fs::read(&meta_path).map_err(|e| ReadError::Io { path: meta_path.clone(), error: e.to_string() })?;
        let meta: Value = serde_json::from_slice(&text).map_err(|e| ReadError::Io { path: meta_path, error: e.to_string() })?;
        if meta["schema"].as_str() != Some(SCHEMA) {
            return Err(bad(format!("meta.json's schema is not {SCHEMA}")));
        }
        if meta["field"]["q"].as_u64() != Some((-Fq::ONE).get() + 1) {
            return Err(bad("meta.json's field is not v1's"));
        }
        let dir = Dir { path: path.to_path_buf(), meta };
        let (circuit_rows, variables) = (dir.num(&["circuit", "rows"])?, dir.num(&["circuit", "variables"])?);
        let (start, count) = (dir.num(&["application", "app_row_start"])?, dir.num(&["application", "app_rows"])?);
        let rows = start..start + count;
        if rows.end > circuit_rows {
            return Err(bad("the application's rows end past the circuit's"));
        }
        let consts = dir.words("const.bin")?;
        let mut abc = ["a", "b", "c"].into_iter().enumerate().map(|(k, m)| forms(&dir, m, rows.clone(), |r| consts[3 * r + k]));
        let (a, b, c) = (abc.next().expect("a")?, abc.next().expect("b")?, abc.next().expect("c")?);
        drop(consts);
        let rows = a.into_iter().zip(b).zip(c).map(|((a, b), c)| R1csRow { a, b, c }).collect();

        let app_aux = dir.region("app_aux")?;
        let declared_boolean = declared_boolean(&dir, &app_aux, variables)?;
        let run_steps = dir.meta["run"]["steps"].as_array().filter(|s| !s.is_empty()).ok_or_else(|| bad("meta.json has no run.steps"))?;
        let steps = run_steps
            .iter()
            .map(|s| {
                let name = s["values"].as_str().ok_or_else(|| bad("a step names no values file"))?;
                let z: Vec<Fq> = dir.words(name)?.into_iter().map(Fq::reduce).collect();
                if z.len() != variables {
                    return Err(bad(format!("{name}: {} words, not {variables}", z.len())));
                }
                Ok(z)
            })
            .collect::<Result<Vec<_>, ReadError>>()?;
        let extra = &dir.meta["extra"];
        let name = match (extra["kind"].as_str(), extra["coroutine"].as_str()) {
            (Some(kind), Some(co)) => format!("{kind} {co}"),
            (Some(kind), None) => kind.to_owned(),
            _ => path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned()),
        };
        let (app_in, app_out, op_slots) = (dir.region("app_in")?, dir.region("app_out")?, dir.region("op_slots")?);
        if app_in.len() != app_out.len() {
            return Err(bad("the application's state words in and out differ in number"));
        }
        let state = state_names(&dir)?;
        if state.len() != app_in.len() {
            return Err(bad("the continuity links are not the application's state words"));
        }
        let g = |k: &str| dir.num(&["geometry", k]);
        let geometry = MemoryGeometry { r: g("r")?, mu: g("mu")?, w_ts: g("w_ts")?, b_ops: g("b_ops")?, b_scan: g("b_scan")?, n: g("n")?, s_max: g("s_max")? };
        let op_words = dir.num(&["words", "op_words"])?;
        let mut op_fields = [0; 8];
        for (f, key) in op_fields.iter_mut().zip(["pad", "is_write", "is_ram", "addr_bits", "vr_bits", "vw_bits", "rt_bits", "diff_bits"]) {
            *f = dir.num(&["words", "op_fields", key])?;
        }
        if op_slots.len() != geometry.b_ops * op_words {
            return Err(bad("the operation slots' words are not b_ops slots of op_words"));
        }
        let (index, segments) = (dir.num(&["run", "exported_segment"])?, dir.num(&["run", "segments"])?);
        if index >= segments {
            return Err(bad(format!("segment {index} of a run of {segments}")));
        }
        let (first, last) = (&run_steps[0], &run_steps[run_steps.len() - 1]);
        let words = |v: &Value, what: &str| -> Result<Vec<Fq>, ReadError> { v.as_array().ok_or_else(|| bad(format!("a step has no {what}")))?.iter().map(|w| w.as_u64().map(Fq::reduce).ok_or_else(|| bad(format!("a word of {what}")))).collect() };
        let digest = |v: &Value, what: &str| -> Result<[Fq; 4], ReadError> { words(v, what)?.try_into().map_err(|_| bad(format!("{what} is not 4 words"))) };
        let (carry_in, carry_out) = (words(&first["carry_in"], "carry_in")?, words(&last["carry_out"], "carry_out")?);
        let (state_in, state_out) = (digest(&first["state_in"], "state_in")?, digest(&last["state_out"], "state_out")?);
        let trace = trace(&dir, &geometry, steps.len())?;
        let images = dir.words("program_images.bin")?.into_iter().map(|w| u32::try_from(w).map_err(|_| bad("an image word past 32 bits"))).collect::<Result<Vec<u32>, _>>()?;
        if images.len() != (1 << geometry.r) + (1 << geometry.mu) {
            return Err(bad("program_images.bin is not 2^r ROM and 2^mu RAM words"));
        }
        let (rom, ram) = images.split_at(1 << geometry.r);
        let st = &dir.meta["run"]["statement"];
        let n = |k: &str| st[k].as_u64().ok_or_else(|| bad(format!("run.statement has no {k}")));
        let root = st["final_root"].as_array().filter(|r| r.len() == 4).ok_or_else(|| bad("run.statement's final_root is not 4 words"))?;
        let root: Vec<Fq> = root.iter().map(|w| w.as_u64().ok_or_else(|| bad("a root word")).and_then(coeff)).collect::<Result<_, _>>()?;
        let statement = Statement { steps: n("steps")?, segments: n("segments")?, final_ts: n("final_ts")?, final_root: [root[0], root[1], root[2], root[3]] };
        Ok(Segment {
            name,
            index,
            segments,
            carry_in,
            carry_out,
            state_in,
            state_out,
            circuit_rows,
            variables,
            rows,
            app_in,
            app_out,
            app_aux,
            op_slots,
            state,
            declared_boolean,
            steps,
            geometry,
            op_words,
            op_fields,
            trace,
            rom: rom.to_vec(),
            ram: ram.to_vec(),
            statement,
        })
    }

    /// The run's memory plan: its geometry and its program's images.
    pub fn plan(&self) -> Result<MemoryPlan, MemoryError> {
        MemoryPlan::new(self.geometry, self.rom.clone(), self.ram.clone())
    }

    /// The memory block's words of the segment's `N` Nebula steps, on `T`, in blocks of `n` steps,
    /// `N / n` blocks in order, an IVC step each: one block of the `N` steps (DR-033's item 7), or
    /// at `n = 1` one a Nebula step. They are the honest prover's (`HonestRun`, Lean's
    /// `Honest.witness`) on the trace's records and the steps' state words, from the carry `run` is
    /// at, which the run's previous segment closed (`HonestRun::start` for segment 0). The run then
    /// holds the next segment's start carry, and after the last segment a claim's final words
    /// (`HonestRun::final_words` on secrets). It is the caller's to give the run its segments in
    /// order ([`Segment::follows`]); the block's rows and the IVC's states refuse any other. The
    /// application's own private words are not the block's: they follow its words in the joined
    /// block's private inputs.
    pub fn memory_words<T: Word>(&self, run: &mut HonestRun<T>, n: usize) -> Result<Vec<T::Words>, MemoryError> {
        self.with_memory_steps(|steps| run.segment(steps, n))
    }

    pub(crate) fn linked_memory_words(&self, run: &mut HonestRun<protogalattice::Secret<Fq>>) -> Result<(Vec<protogalattice::SecretVec<Fq>>, [Fq; 4]), MemoryError> {
        self.with_memory_steps(|steps| {
            let pair = steps.try_into().map_err(|_| MemoryError::Steps { want: 2, got: steps.len() })?;
            run.linked_pair(pair)
        })
    }

    fn with_memory_steps<T: Word, R>(&self, f: impl FnOnce(&[MemoryStep<'_, T>]) -> Result<R, MemoryError>) -> Result<R, MemoryError> {
        let records = self.trace.iter().map(|t| StepRecords::<T>::encode(&self.geometry, &t.ops, &t.initial, &t.final_)).collect::<Result<Vec<_>, _>>()?;
        let lift = |z: &[Fq], r: &Range<u32>| z[r.start as usize..r.end as usize].iter().map(|&x| T::from(x)).collect::<Vec<T>>();
        let states: Vec<[Vec<T>; 2]> = self.steps.iter().map(|z| [lift(z, &self.app_in), lift(z, &self.app_out)]).collect();
        let steps: Vec<MemoryStep<'_, T>> = records.iter().zip(&states).map(|(records, [app_in, app_out])| MemoryStep { records, app_in, app_out, aux: &[] }).collect();
        f(&steps)
    }

    /// Does this segment follow `previous` in one run, as SuperNeo passes a run from segment to
    /// segment? Its index is the next, of the same run's segments, statement and images; its carry
    /// in is `previous`'s carry out and its state digest in `previous`'s state digest out; and its
    /// first step's `app_in` is `previous`'s last step's `app_out`. These are the export's words,
    /// the prover's: a reader's check that it holds the run's segments in order, not a verifier's.
    pub fn follows(&self, previous: &Segment) -> Result<(), ReadError> {
        let state = |s: &Segment, k: usize, r: &Range<u32>| s.steps[k][r.start as usize..r.end as usize].to_vec();
        let checks = [
            (self.index == previous.index + 1, "its index is not the next"),
            (self.segments == previous.segments && self.statement == previous.statement, "it is of another run"),
            (self.rom == previous.rom && self.ram == previous.ram, "it is of another program"),
            (self.carry_in == previous.carry_out, "its carry in is not the carry out before it"),
            (self.state_in == previous.state_out, "its state in is not the state out before it"),
            (state(self, 0, &self.app_in) == state(previous, previous.steps.len() - 1, &previous.app_out), "its app_in is not the app_out before it"),
        ];
        match checks.into_iter().find(|&(holds, _)| !holds) {
            Some((_, why)) => Err(bad(format!("{}, segment {}, does not follow segment {}: {why}", self.name, self.index, previous.index))),
            None => Ok(()),
        }
    }
}

/// The directories of a run's export, one a segment in order: `run/segment0/` to
/// `run/segment<S-1>/` (FORMAT.md, "Runs"), the last one that exists. A run has one segment or more.
pub fn run_segments(run: &Path) -> Result<Vec<PathBuf>, ReadError> {
    let dirs: Vec<PathBuf> = (0..).map(|j| run.join(format!("segment{j}"))).take_while(|d| d.join("meta.json").is_file()).collect();
    if dirs.is_empty() {
        return Err(ReadError::Io { path: run.join("segment0/meta.json"), error: "a run has no segment".into() });
    }
    Ok(dirs)
}

/// Each step's memory records: `mem_ports.bin`'s `b_ops` slots of pad, is_write, is_ram, addr, vr,
/// vw, rt and diff a step, and `mem_scan.bin`'s `b_scan` slots of the initial value and stamp,
/// then the final ones.
fn trace(dir: &Dir, g: &MemoryGeometry, steps: usize) -> Result<Vec<StepTrace>, ReadError> {
    let (ports, scans) = (dir.words("mem_ports.bin")?, dir.words("mem_scan.bin")?);
    if ports.len() != steps * g.b_ops * 8 || scans.len() != steps * g.b_scan * 4 {
        return Err(bad("the memory trace is not b_ops ports and b_scan scan slots a step"));
    }
    let (ports, scans) = (ports.as_chunks::<8>().0, scans.as_chunks::<4>().0);
    Ok((0..steps)
        .map(|k| StepTrace {
            ops: ports[k * g.b_ops..][..g.b_ops].iter().map(|&[pad, w, ram, addr, vr, vw, rt, _]| OpSlot { pad: pad == 1, is_write: w == 1, is_ram: ram == 1, addr, vr, vw, rt }).collect(),
            initial: scans[k * g.b_scan..][..g.b_scan].iter().map(|s| ScanSlot { value: s[0], stamp: s[1] }).collect(),
            final_: scans[k * g.b_scan..][..g.b_scan].iter().map(|s| ScanSlot { value: s[2], stamp: s[3] }).collect(),
        })
        .collect())
}

/// The state words' names: each continuity link's next-step column by its family
/// (`application.links`, `column_families`), the family's name without `_BEFORE`, then `[i]` when
/// the family has several columns.
fn state_names(dir: &Dir) -> Result<Vec<String>, ReadError> {
    let app = &dir.meta["application"];
    let families = app["column_families"].as_array().ok_or_else(|| bad("meta.json has no column_families"))?;
    let links = app["links"].as_array().ok_or_else(|| bad("meta.json has no application.links"))?;
    links
        .iter()
        .map(|link| {
            let column = link[1].as_u64().ok_or_else(|| bad("a link has no next-step column"))?;
            let family = families.iter().find(|f| f["start"].as_u64().zip(f["len"].as_u64()).is_some_and(|(s, l)| (s..s + l).contains(&column))).ok_or_else(|| bad(format!("column {column} is in no family")))?;
            let (name, start, len) = (family["name"].as_str().unwrap_or_default(), family["start"].as_u64().unwrap_or_default(), family["len"].as_u64().unwrap_or_default());
            let name = name.strip_suffix("_BEFORE").ok_or_else(|| bad(format!("{name} is not a next step's column")))?;
            Ok(if len > 1 { format!("{name}[{}]", column - start) } else { name.to_owned() })
        })
        .collect()
}

/// A transaction as the export gives it (`transaction.json`, FORMAT.md, "The transaction"): the
/// ledger's statement, each WASM run's trace commitment by packed coroutine id, Starstream's
/// transaction commitment of both (`transaction_commitment`), which the interleaving's final IO
/// words equal, and its runs in proof order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Transaction {
    pub statement: TransactionStatement,
    pub roots: BTreeMap<u32, [Fq; 4]>,
    pub commitment: [Fq; 4],
    pub runs: Vec<RunEntry>,
}

/// A run as `transaction.json` lists it: its directory beside `transaction.json`, which
/// [`run_segments`] reads, its coroutine when it is a WASM run, and its segments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunEntry {
    pub name: String,
    pub coroutine: Option<Coroutine>,
    pub segments: usize,
}

impl Transaction {
    /// Read `transaction.json` at `path`.
    pub fn read(path: &Path) -> Result<Transaction, ReadError> {
        let text = std::fs::read(path).map_err(|e| ReadError::Io { path: path.to_path_buf(), error: e.to_string() })?;
        let t: Value = serde_json::from_slice(&text).map_err(|e| ReadError::Io { path: path.to_path_buf(), error: e.to_string() })?;
        let words = |v: &Value, what: &str| -> Result<Vec<u64>, ReadError> { v.as_array().ok_or_else(|| bad(format!("{what} is not an array")))?.iter().map(|w| w.as_u64().ok_or_else(|| bad(format!("{what} holds a word past 64 bits")))).collect() };
        let fixed = |v: &Value, what: &str| -> Result<[u64; 4], ReadError> { words(v, what)?.try_into().map_err(|_| bad(format!("{what} is not 4 words"))) };
        let method = |v: &Value| -> Result<[u32; 8], ReadError> {
            let w: Vec<u32> = words(v, "a method")?.into_iter().map(|x| u32::try_from(x).map_err(|_| bad("a method word past 32 bits"))).collect::<Result<_, _>>()?;
            w.try_into().map_err(|_| bad("a method is not 8 words"))
        };
        let methods = |v: &Value| -> Result<Vec<[u32; 8]>, ReadError> { v["methods"].as_array().ok_or_else(|| bad("no methods"))?.iter().map(method).collect() };
        let list = |key: &str| t["statement"][key].as_array().ok_or_else(|| bad(format!("the statement has no {key}")));
        let entry = &t["statement"]["entry"];
        let statement = TransactionStatement {
            entry: EntryCall { script: method(&entry["script"])?, arguments: fixed(&entry["arguments"], "the entry's arguments")? },
            inputs: list("inputs")?.iter().map(|i| Ok(InputUtxo { storage: fixed(&i["storage"], "an input's storage")?, methods: methods(i)? })).collect::<Result<_, ReadError>>()?,
            outputs: list("outputs")?
                .iter()
                .map(|o| Ok(OutputUtxo { utxo: o["utxo"].as_u64().and_then(|u| u32::try_from(u).ok()).ok_or_else(|| bad("an output's utxo"))?, storage: fixed(&o["storage"], "an output's storage")?, methods: methods(o)? }))
                .collect::<Result<_, ReadError>>()?,
        };
        let field = |v: &Value, what: &str| -> Result<[Fq; 4], ReadError> {
            let w = fixed(v, what)?;
            let f: Vec<Fq> = w.iter().map(|&x| coeff(x)).collect::<Result<_, _>>()?;
            Ok([f[0], f[1], f[2], f[3]])
        };
        let roots = t["roots"].as_object().ok_or_else(|| bad("transaction.json has no roots"))?;
        let roots = roots.iter().map(|(k, v)| Ok((k.parse::<u32>().map_err(|_| bad(format!("a root's coroutine {k}")))?, field(v, "a root")?))).collect::<Result<_, ReadError>>()?;
        let runs = t["runs"].as_array().ok_or_else(|| bad("transaction.json has no runs"))?;
        let runs = runs
            .iter()
            .map(|r| {
                let name = r["name"].as_str().ok_or_else(|| bad("a run has no name"))?.to_owned();
                let coroutine = match &r["packed"] {
                    Value::Null => None,
                    v => Some(Coroutine::from_packed(v.as_u64().and_then(|p| u32::try_from(p).ok()).ok_or_else(|| bad(format!("{name}'s coroutine")))?)),
                };
                let segments = r["segments"].as_u64().ok_or_else(|| bad(format!("{name} has no segments")))? as usize;
                Ok(RunEntry { name, coroutine, segments })
            })
            .collect::<Result<_, ReadError>>()?;
        Ok(Transaction { statement, roots, commitment: field(&t["commitment"], "the commitment")?, runs })
    }
}

/// For each variable, whether it is an application private word of a column family of width
/// `Boolean`: `app_aux_sources.bin` gives each word's one-row column, and `column_families` each
/// column's family. A column past the families' end is a shared host-commitment lane, a field
/// value (FORMAT.md, "The application").
fn declared_boolean(dir: &Dir, app_aux: &Range<u32>, variables: usize) -> Result<Vec<bool>, ReadError> {
    let families = dir.meta["application"]["column_families"].as_array().ok_or_else(|| bad("meta.json has no column_families"))?;
    let mut boolean = families
        .iter()
        .map(|f| Ok((f["start"].as_u64().ok_or_else(|| bad("a family has no start"))?, f["len"].as_u64().ok_or_else(|| bad("a family has no len"))?, f["width"].as_str() == Some("Boolean"))))
        .collect::<Result<Vec<_>, ReadError>>()?;
    boolean.sort_unstable_by_key(|f| f.0);
    let sources = dir.words("app_aux_sources.bin")?;
    if sources.len() != 2 * app_aux.len() {
        return Err(bad("app_aux_sources.bin does not hold two words a private word"));
    }
    let mut out = vec![false; variables];
    for (k, pair) in sources.as_chunks::<2>().0.iter().enumerate() {
        let column = pair[1];
        let at = boolean.partition_point(|f| f.0 <= column);
        out[app_aux.start as usize + k] = at > 0 && column < boolean[at - 1].0 + boolean[at - 1].1 && boolean[at - 1].2;
    }
    Ok(out)
}
