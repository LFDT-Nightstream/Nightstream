//! Lean `Export/BoundedDepth/StepPackage`.

mod application;
mod boolean;
mod expand;
mod field_lowering;
mod guard_fusion;
pub mod layout;
mod packed_boolean;
mod packed_product;
mod packed_zero;
mod witness;
mod word_packing;
pub mod words;

pub use application::{NativeBlock, NativeShape};
pub use expand::PlanRows;

use std::sync::Arc;

use neo_ccs::crypto::poseidon2;
use neo_math::Fq;
use p3_field::{PrimeCharacteristicRing, PrimeField64};
use serde_json::Value;

use crate::application_records::ApplicationRecords;
use crate::identity::append_value_preimage;
use crate::package::json::{array, exact_array, usize_atom};
use crate::package::{IdentityKind, PackageError, BLOCK_OUTPUTS, SBOX_ROWS};
use crate::witness::{validate_witness_batch, validate_witness_batch_order, RawWitnessBatch, WitnessBatch};

const IDENTITY_DOMAIN: &[u8] = b"Nightstream/OptionB/packages/v1";
pub const BOUNDED_DEPTH_PACKAGES_IDENTITY: [u64; 4] = [
    616_112_228_699_134_922,
    10_859_459_732_713_010_541,
    1_301_713_692_523_339_791,
    10_645_128_625_613_389_908,
];

/// Lean `Pieces.linear?`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Linear {
    pub constant: Fq,
    pub terms: Vec<(usize, Fq)>,
}

impl Linear {
    fn scale(mut self, factor: Fq) -> Self {
        self.constant *= factor;
        let mut i = 0;
        while i < self.terms.len() {
            self.terms[i].1 *= factor;
            i += 1;
        }
        self
    }

    fn plus(mut self, other: Self) -> Self {
        self.constant += other.constant;
        self.terms.extend_from_slice(&other.terms);
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Row {
    pub(crate) a: Linear,
    pub(crate) b: Linear,
    pub(crate) c: Linear,
}

/// Lean `StepPackage.PackagePiece`.
#[derive(Clone, Debug)]
pub(crate) enum Piece {
    Rows(Vec<Row>),
    Ring {
        cells: usize,
        start: usize,
        quotient: usize,
        lanes: Vec<Linear>,
    },
    Block {
        start: usize,
        lanes: Vec<Linear>,
    },
}

/// Lean `StepPackage.Package.application`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Region {
    witness_words: usize,
    local_start: usize,
    locals: usize,
    pieces: usize,
    fresh: usize,
}

/// Lean `StepPackage.Package`.
#[derive(Clone, Debug)]
pub struct StepPackage {
    circuit: usize,
    public_columns: usize,
    width: usize,
    first_fresh: usize,
    sbox_start: usize,
    pieces: Vec<Piece>,
    witness: Vec<WitnessBatch>,
    slots: Vec<(usize, usize, u8)>,
    application: Region,
    native: Option<Arc<ApplicationRecords>>,
    packed_booleans: packed_boolean::PackedBooleans,
    field_lowering: field_lowering::FieldLowering,
    guard_fusion: guard_fusion::GuardFusion,
    word_packing: word_packing::WordPacking,
}

impl StepPackage {
    pub fn circuit(&self) -> usize {
        self.circuit
    }

    pub fn public_columns(&self) -> usize {
        self.public_columns
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn first_fresh(&self) -> usize {
        self.first_fresh
    }

    pub fn sbox_start(&self) -> usize {
        self.sbox_start
    }

    pub fn packed_product_count(&self) -> usize {
        self.packed_booleans.products.len()
    }

    pub fn packed_boolean_count(&self) -> usize {
        self.packed_booleans.sources.len() + self.packed_product_count()
    }

    pub fn packed_zero_count(&self) -> usize {
        self.packed_booleans.zeros.len()
    }

    /// `SPEC.md` section 7.11 (`Export.Generic.NativePower.Chain.restore`, `Export.Generic.Substitute.refill`).
    pub fn lowered_column_count(&self) -> usize {
        self.field_lowering.dead.len()
    }

    pub fn packed_zero_products(&self) -> impl Iterator<Item = [usize; 6]> + '_ {
        self.packed_booleans
            .zeros
            .iter()
            .enumerate()
            .map(|(index, zero)| {
                [
                    zero.row,
                    zero.left.column,
                    usize::from(zero.left.complement),
                    zero.right.column,
                    usize::from(zero.right.complement),
                    self.packed_booleans.zero_start() + index,
                ]
            })
    }

    pub fn packed_products(&self) -> impl Iterator<Item = [usize; 6]> + '_ {
        self.packed_booleans
            .products
            .iter()
            .enumerate()
            .map(|(index, product)| {
                let xor = self.packed_booleans.product_start() + 2 * index;
                [product.row, product.left, product.right, product.output, xor, xor + 1]
            })
    }

    fn source_end(&self) -> usize {
        (self.sbox_start + SBOX_ROWS * self.block_count()).max(self.packed_booleans.end())
    }

    pub fn application_local_start(&self) -> usize {
        self.application.local_start
    }

    pub fn witness_words(&self) -> usize {
        self.application.witness_words
    }

    pub fn witness_batch_count(&self) -> usize {
        self.witness.len()
    }

    pub fn block_count(&self) -> usize {
        self.blocks().count()
    }

    pub fn blocks(&self) -> impl Iterator<Item = Block<'_>> {
        self.pieces.iter().filter_map(|piece| match piece {
            Piece::Block { start, lanes } => Some(Block { start: *start, lanes }),
            _ => None,
        })
    }

    fn decode(value: &Value) -> Result<Self, PackageError> {
        let fields = exact_array(value, 9, "bounded-depth package")?;
        let pieces = decode_pieces(&fields[5])?;
        let application = decode_region(&fields[8])?;
        let first_fresh = usize_atom(&fields[3], "bounded-depth first fresh column")?;
        let witness = decode_witness(&fields[6], application.local_start, first_fresh)?;
        Ok(Self {
            circuit: usize_atom(&fields[0], "bounded-depth circuit")?,
            public_columns: usize_atom(&fields[1], "bounded-depth public columns")?,
            width: usize_atom(&fields[2], "bounded-depth width")?,
            first_fresh,
            sbox_start: usize_atom(&fields[4], "bounded-depth S-box start")?,
            pieces,
            witness,
            slots: decode_slots(&fields[7])?,
            application,
            native: None,
            packed_booleans: packed_boolean::PackedBooleans::default(),
            field_lowering: field_lowering::FieldLowering::default(),
            guard_fusion: guard_fusion::GuardFusion::default(),
            word_packing: word_packing::WordPacking::default(),
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Block<'a> {
    start: usize,
    lanes: &'a [Linear],
}

impl Block<'_> {
    pub fn start(&self) -> usize {
        self.start
    }

    pub fn first_output(&self) -> usize {
        self.start + BLOCK_OUTPUTS
    }

    pub fn lane_values(&self, assignment: &[Fq]) -> Vec<Fq> {
        self.lanes
            .iter()
            .map(|lane| {
                lane.terms
                    .iter()
                    .fold(lane.constant, |sum, &(column, coefficient)| {
                        sum + coefficient * assignment[column]
                    })
            })
            .collect()
    }
}

enum WitnessPackage {
    Embedded(&'static StepPackage),
    Owned(Box<StepPackage>),
}

impl WitnessPackage {
    fn step(&self) -> &StepPackage {
        match self {
            Self::Embedded(step) => step,
            Self::Owned(step) => step,
        }
    }
}

/// Lean `CircuitRelation.plan`, `SlotLayout.layout`.
pub struct ExpandedPackage {
    package: WitnessPackage,
    rows: PlanRows,
    fresh_product_rows: Box<[usize]>,
    layout: layout::LogicalLayout,
}

impl ExpandedPackage {
    pub fn rows(&self) -> &PlanRows {
        &self.rows
    }

    pub fn layout(&self) -> &layout::LogicalLayout {
        &self.layout
    }

    pub fn circuit(&self) -> usize {
        self.package.step().circuit
    }

    pub fn sbox_start(&self) -> usize {
        self.package.step().sbox_start
    }

    pub fn block_count(&self) -> usize {
        self.package.step().block_count()
    }

    pub fn circuit_columns_with(&self, shared: &[Fq], locals: Option<&[Fq]>) -> Result<Vec<Fq>, PackageError> {
        self.package.step().circuit_columns_with(shared, locals)
    }

    pub fn relation_columns(&self, columns: Vec<Fq>) -> Result<Vec<Fq>, PackageError> {
        self.package.step().relation_columns(columns, &self.rows)
    }
}

impl StepPackage {
    fn compiled_rows(&self) -> Result<(PlanRows, Box<[usize]>, layout::LogicalLayout), PackageError> {
        let rows = self.plan_rows();
        let layout = self.layout();
        let (rows, layout) = (rows?, layout?);
        let fresh_product_rows = self.fresh_product_rows(&rows);
        Ok((rows, fresh_product_rows, layout))
    }

    pub fn expand(mut self) -> Result<ExpandedPackage, PackageError> {
        let (rows, fresh_product_rows, layout) = self.compiled_rows()?;
        for piece in &mut self.pieces {
            if let Piece::Rows(rows) = piece {
                *rows = Vec::new();
            }
        }
        self.packed_booleans.removed = Vec::new();
        self.guard_fusion = guard_fusion::GuardFusion::default();
        self.word_packing = word_packing::WordPacking::default();
        self.slots = Vec::new();
        Ok(ExpandedPackage {
            rows,
            fresh_product_rows,
            layout,
            package: WitnessPackage::Owned(Box::new(self)),
        })
    }

    fn expand_embedded(&'static self) -> Result<ExpandedPackage, PackageError> {
        let (rows, fresh_product_rows, layout) = self.compiled_rows()?;
        Ok(ExpandedPackage {
            rows,
            fresh_product_rows,
            layout,
            package: WitnessPackage::Embedded(self),
        })
    }
}

#[derive(Clone, Debug)]
pub struct BoundedDepthPackages {
    light: StepPackage,
    refresh: StepPackage,
    identity: [u64; 4],
}

pub struct ExpandedPackages {
    pub light: ExpandedPackage,
    pub refresh: ExpandedPackage,
    pub identity: [u64; 4],
}

impl BoundedDepthPackages {
    pub fn light(&self) -> &StepPackage {
        &self.light
    }

    pub fn refresh(&self) -> &StepPackage {
        &self.refresh
    }

    pub fn identity(&self) -> [u64; 4] {
        self.identity
    }

    pub fn expand_embedded(&'static self) -> Result<ExpandedPackages, PackageError> {
        Ok(ExpandedPackages {
            light: self.light.expand_embedded()?,
            refresh: self.refresh.expand_embedded()?,
            identity: self.identity,
        })
    }

    pub fn expand(self) -> Result<ExpandedPackages, PackageError> {
        let (light, refresh) = rayon::join(|| self.light.expand(), || self.refresh.expand());
        Ok(ExpandedPackages {
            light: light?,
            refresh: refresh?,
            identity: self.identity,
        })
    }
}

pub fn load_bounded_depth_packages(
    light: &[u8],
    refresh: &[u8],
    expected: [u64; 4],
) -> Result<BoundedDepthPackages, PackageError> {
    let (pair, light, refresh) = decode_pair(light, refresh)?;
    let identity = bounded_depth_identity(&Value::Array(Vec::from(pair)))?;
    if identity != expected {
        return Err(PackageError::IdentityMismatch {
            kind: IdentityKind::Package,
            expected,
            computed: identity,
        });
    }
    Ok(BoundedDepthPackages {
        identity,
        light,
        refresh,
    })
}

pub fn load_pinned_bounded_depth_packages(
    light: &[u8],
    refresh: &[u8],
    pinned: [u64; 4],
) -> Result<BoundedDepthPackages, PackageError> {
    let (_, light, refresh) = decode_pair(light, refresh)?;
    Ok(BoundedDepthPackages {
        identity: pinned,
        light,
        refresh,
    })
}

const INVALID_CIRCUIT_INDICES: PackageError = PackageError::Malformed("bounded-depth circuit indices");

fn decode_pair(light: &[u8], refresh: &[u8]) -> Result<([Value; 2], StepPackage, StepPackage), PackageError> {
    let light_value = parse_atoms(light)?;
    let refresh_value = parse_atoms(refresh)?;
    let light = StepPackage::decode(&light_value)?;
    let refresh = StepPackage::decode(&refresh_value)?;
    if light.circuit != 0 || refresh.circuit != 1 {
        return Err(INVALID_CIRCUIT_INDICES);
    }
    Ok(([light_value, refresh_value], light, refresh))
}

fn decode_pieces(value: &Value) -> Result<Vec<Piece>, PackageError> {
    decode_list(value, "bounded-depth pieces")
}

trait PackageItem: Sized {
    fn decode(value: &Value) -> Result<Self, PackageError>;
}

fn decode_list<T: PackageItem>(value: &Value, location: &'static str) -> Result<Vec<T>, PackageError> {
    let array = array(value, location)?;
    let mut out = Vec::new();
    let mut i = 0;
    let error = loop {
        if i == array.len() {
            break None;
        }
        match T::decode(&array[i]) {
            Ok(item) => out.push(item),
            Err(error) => break Some(error),
        }
        i += 1;
    };
    match error {
        None => Ok(out),
        Some(error) => Err(error),
    }
}

fn decode_slot(run: &Value) -> Result<(usize, usize, u8), PackageError> {
    let pair = exact_array(run, 2, "bounded-depth slot run")?;
    let tail = exact_array(&pair[1], 2, "bounded-depth slot run")?;
    let kind = usize_atom(&tail[1], "bounded-depth slot kind")?;
    let start = usize_atom(&pair[0], "bounded-depth slot start")?;
    let count = usize_atom(&tail[0], "bounded-depth slot count")?;
    if kind > 2 {
        return Err(PackageError::Malformed("bounded-depth slot kind"));
    }
    Ok((start, count, kind as u8))
}

fn decode_slots(value: &Value) -> Result<Vec<(usize, usize, u8)>, PackageError> {
    let slots = array(value, "bounded-depth slots")?;
    let mut runs = Vec::new();
    let mut i = 0;
    let error = loop {
        if i == slots.len() {
            break None;
        }
        match decode_slot(&slots[i]) {
            Ok(run) => runs.push(run),
            Err(error) => break Some(error),
        }
        i += 1;
    };
    match error {
        None => Ok(runs),
        Some(error) => Err(error),
    }
}

fn decode_witness(value: &Value, local_start: usize, first_fresh: usize) -> Result<Vec<WitnessBatch>, PackageError> {
    let witness = array(value, "bounded-depth witness")?
        .iter()
        .map(|raw| {
            let raw: RawWitnessBatch = serde_json::from_value(raw.clone())?;
            validate_witness_batch(raw, local_start, first_fresh, 0, first_fresh)
        })
        .collect::<Result<Vec<_>, _>>()?;
    validate_witness_batch_order(&witness)?;
    Ok(witness)
}

fn decode_region(value: &Value) -> Result<Region, PackageError> {
    let mut region = [0; 5];
    let mut rest = value;
    for (index, word) in region.iter_mut().enumerate() {
        if index == 4 {
            *word = usize_atom(rest, "bounded-depth application")?;
        } else {
            let pair = exact_array(rest, 2, "bounded-depth application")?;
            *word = usize_atom(&pair[0], "bounded-depth application")?;
            rest = &pair[1];
        }
    }
    let [witness_words, local_start, locals, pieces_count, fresh] = region;
    Ok(Region {
        witness_words,
        local_start,
        locals,
        pieces: pieces_count,
        fresh,
    })
}

/// Lean `StepPackage.identity`.
pub fn bounded_depth_identity(pair: &Value) -> Result<[u64; 4], PackageError> {
    let mut input = poseidon2::Poseidon2Hasher::default();
    for &byte in IDENTITY_DOMAIN {
        input.update(&[Fq::from_u64(u64::from(byte))]);
    }
    append_value_preimage(pair, &mut input)?;
    Ok(input.finalize().map(|word| word.as_canonical_u64()))
}

/// Lean `Codec.Value`. Packages nest deeper than the recursion limit of serde_json.
pub fn parse_atoms(bytes: &[u8]) -> Result<Value, PackageError> {
    let mut stack: Vec<Vec<Value>> = Vec::new();
    let mut done = None;
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        match byte {
            b'[' => stack.push(Vec::new()),
            b']' => {
                let finished = Value::Array(
                    stack
                        .pop()
                        .ok_or(PackageError::Malformed("unbalanced array"))?,
                );
                match stack.last_mut() {
                    Some(parent) => parent.push(finished),
                    None if done.is_none() => done = Some(finished),
                    None => return Err(PackageError::Malformed("trailing value")),
                }
            }
            b',' | b' ' | b'\n' | b'\r' | b'\t' => {}
            b'0'..=b'9' => {
                let end = bytes[index..]
                    .iter()
                    .position(|byte| !byte.is_ascii_digit())
                    .map_or(bytes.len(), |offset| index + offset);
                let number = std::str::from_utf8(&bytes[index..end])
                    .ok()
                    .and_then(|digits| digits.parse::<u64>().ok())
                    .ok_or(PackageError::Malformed("package atom"))?;
                stack
                    .last_mut()
                    .ok_or(PackageError::Malformed("atom outside an array"))?
                    .push(Value::from(number));
                index = end;
                continue;
            }
            _ => return Err(PackageError::Malformed("package byte")),
        }
        index += 1;
    }
    if !stack.is_empty() {
        return Err(PackageError::Malformed("unbalanced array"));
    }
    done.ok_or(PackageError::Malformed("empty package"))
}

fn field(value: &Value, location: &'static str) -> Result<Fq, PackageError> {
    let word = value.as_u64().ok_or(PackageError::Malformed(location))?;
    if word >= neo_math::field::Q {
        return Err(PackageError::NonCanonicalField { location, value: word });
    }
    Ok(Fq::new(word))
}

fn decode_terms(value: &Value) -> Result<Vec<(usize, Fq)>, PackageError> {
    decode_list(value, "bounded-depth terms")
}

fn decode_term(term: &Value) -> Result<(usize, Fq), PackageError> {
    let pair = exact_array(term, 2, "bounded-depth term")?;
    Ok((
        usize_atom(&pair[0], "bounded-depth term column")?,
        field(&pair[1], "bounded-depth term coefficient")?,
    ))
}

/// Lean `StepPackage.combinationFormat`.
fn decode_combination(value: &Value) -> Result<Linear, PackageError> {
    let fields = exact_array(value, 2, "bounded-depth combination")?;
    Ok(Linear {
        constant: field(&fields[0], "bounded-depth combination constant")?,
        terms: decode_terms(&fields[1])?,
    })
}

fn decode_row(value: &Value) -> Result<Row, PackageError> {
    let fields = exact_array(value, 3, "bounded-depth row")?;
    Ok(Row {
        a: decode_combination(&fields[0])?,
        b: decode_combination(&fields[1])?,
        c: decode_combination(&fields[2])?,
    })
}

/// Lean `Pieces.linear?`.
fn decode_linear(value: &Value) -> Result<Linear, PackageError> {
    let fields = array(value, "bounded-depth expression")?;
    if fields.is_empty() {
        return Err(PackageError::Malformed("bounded-depth expression tag"));
    }
    let tag = fields[0]
        .as_u64()
        .ok_or(PackageError::Malformed("bounded-depth expression tag"))?;
    match (tag, fields.len()) {
        (0, 2) => {
            let mut linear = Linear {
                constant: Fq::new(0),
                terms: Vec::new(),
            };
            linear
                .terms
                .push((usize_atom(&fields[1], "bounded-depth expression column")?, Fq::new(1)));
            Ok(linear)
        }
        (1, 2) => Ok(Linear {
            constant: field(&fields[1], "bounded-depth expression constant")?,
            terms: Vec::new(),
        }),
        (2, 3) => Ok(decode_linear(&fields[1])?.plus(decode_linear(&fields[2])?)),
        (3, 3) => match (constant_node(&fields[1])?, constant_node(&fields[2])?) {
            (Some(factor), _) => Ok(decode_linear(&fields[2])?.scale(factor)),
            (None, Some(factor)) => Ok(decode_linear(&fields[1])?.scale(factor)),
            (None, None) => Err(PackageError::Malformed("bounded-depth lane is not linear")),
        },
        _ => Err(PackageError::Malformed("bounded-depth expression")),
    }
}

fn constant_node(value: &Value) -> Result<Option<Fq>, PackageError> {
    let fields = array(value, "bounded-depth expression")?;
    if fields.len() != 2 {
        return Ok(None);
    }
    match fields[0].as_u64() {
        Some(1) => Ok(Some(field(&fields[1], "bounded-depth expression constant")?)),
        _ => Ok(None),
    }
}

fn decode_lanes(value: &Value) -> Result<Vec<Linear>, PackageError> {
    decode_list(value, "bounded-depth lanes")
}

fn decode_piece(value: &Value) -> Result<Piece, PackageError> {
    let fields = array(value, "bounded-depth piece")?;
    if fields.is_empty() {
        return Err(PackageError::Malformed("bounded-depth piece"));
    }
    match (fields[0].as_u64(), fields.len()) {
        (Some(0), 2) => Ok(Piece::Rows(decode_list(&fields[1], "bounded-depth rows")?)),
        (Some(1), 5) => Ok(Piece::Ring {
            cells: usize_atom(&fields[1], "bounded-depth ring cells")?,
            start: usize_atom(&fields[2], "bounded-depth ring start")?,
            quotient: usize_atom(&fields[3], "bounded-depth ring quotient")?,
            lanes: decode_lanes(&fields[4])?,
        }),
        (Some(2), 3) => Ok(Piece::Block {
            start: usize_atom(&fields[1], "bounded-depth block start")?,
            lanes: decode_lanes(&fields[2])?,
        }),
        _ => Err(PackageError::Malformed("bounded-depth piece")),
    }
}

impl PackageItem for Piece {
    fn decode(value: &Value) -> Result<Self, PackageError> {
        decode_piece(value)
    }
}

impl PackageItem for Linear {
    fn decode(value: &Value) -> Result<Self, PackageError> {
        decode_linear(value)
    }
}

impl PackageItem for Row {
    fn decode(value: &Value) -> Result<Self, PackageError> {
        decode_row(value)
    }
}

impl PackageItem for (usize, Fq) {
    fn decode(value: &Value) -> Result<Self, PackageError> {
        decode_term(value)
    }
}
