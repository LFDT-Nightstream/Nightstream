//! # DR-030's layout and its decoding (section 1; `Implementation/Folding/Lane/Computation/Layout.lean`)
//!
//! A lane is one coefficient of one ring element: lane `(k, t)` is coefficient `t` of element `k`
//! of the witness. The layout gives each column `c` of the CCS a span, the lanes of its digits in
//! order, and the column's value is its digits' balanced-ternary value
//! `z_c = Σ_i 3^i cf(w_{k_i})_{t_i}` (`decodeLaneC`). The constant column holds no lane and decodes
//! to 1. No lane belongs to two digits (`LaneLayoutC.owner`), so a lane decodes into one column.
//!
//! v1's span layout ([`Span`], [`Layout::from_spans`]; DR-033, item 4) packs the lanes in column
//! order, one a bit and 41 a field value, as SuperNeo's `SlotLayout.layout` packs coordinates
//! at `2e4818e` (`crates/nightstream-fprime/src/bounded_depth/layout.rs`, and `LowNormSlot.Kind`
//! in `formal/nightstream-fprime/NightstreamFPrime/Layout/LowNormSlot.lean`).
//!
//! The layout is the application's, public and fixed before proving. A wrong layout breaks
//! completeness and never soundness, since Π_NC bounds every lane (DR-030, section 1). The step's
//! verifier does not read it: it reaches the step only through the claims, which the final check
//! computes ([`crate::folding`]'s `decide`).

#[cfg(feature = "prover")]
use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use pgl_arith::{D, Fq, LOG_SLOTS, Rq};

use crate::circuit::ccs::MAX_LOG_SIZE;

/// Why a list of spans is not a layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LayoutError {
    /// `m` is above `2^24`: a CCS on the lane cube has one row a lane, and at most
    /// `2^MAX_LOG_SIZE = 2^30` rows.
    Elements(usize),
    /// The column offsets do not fit in an allocated slice.
    Columns(usize),
    /// The head does not fit in its public layout word.
    HeadWord(usize),
    /// There is no column, or the constant column 0 has a digit.
    ConstantColumn,
    /// A digit's lane is not a coefficient below 64 of one of the `m` elements.
    LaneOutOfRange { column: usize, digit: usize },
    /// A digit's lane is an earlier digit's.
    LaneTwice { column: usize, digit: usize },
    /// The digit radix is unsupported (only `3` and `7` are implemented).
    Radix(u32),
}

/// Where an application's own column goes on DR-033's span layout (item 4; `Span`, `spanLayoutC`),
/// chosen from the circuit's rows before proving ([`LaneAssembly::new`](crate::LaneAssembly::new)).
/// SuperNeo's `LowNormSlot.Kind` at `2e4818e`, a bit or a centred value on one coordinate and a
/// field value on 41. A column whose honest value does not fit its span makes the step fail, and
/// never makes a false statement pass, since Π_NC bounds every lane: Lean's knowledge soundness
/// holds on every spans (`v1Lane_knowledgeSound`), and its completeness on spans the block fits
/// (`Block.FitsSpans`, `v1Lane_complete`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Span {
    /// One lane, for a column whose honest values are −1, 0 or 1: a bit that a row checks, or a
    /// value that is one by meaning.
    Lane,
    /// A field value's 41 balanced ternary digits on 41 lanes, for any other column. Its lanes
    /// follow the columns before it, so it may straddle two ring elements.
    Field,
}

impl Span {
    /// The span's word in `pgl/pp` (`Span.word`): 0 for a lane, 1 for a field value.
    fn word(self) -> u32 {
        match self {
            Span::Lane => 0,
            Span::Field => 1,
        }
    }

    /// The span's lanes (`Span.width`): one for a lane, `digits` for a field value.
    fn width(self, digits: usize) -> usize {
        match self {
            Span::Lane => 1,
            Span::Field => digits,
        }
    }
}

/// A validated layout of the columns of a CCS on the lanes of `m` ring elements (`LaneLayoutC`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Column `c`'s digits are `lanes[starts[c]..starts[c + 1]]`, digit `i` first.
    starts: Arc<[u32]>,
    /// A scattered layout's lane numbers. Packed spans place digit `i` at lane `i`.
    lanes: Option<Vec<u32>>,
    max_digits: usize,
    m: usize,
    /// Balanced digit radix: `3` for v1 ternary layouts, `7` for balanced base-7 layouts.
    radix: u32,
    /// A span layout's head and spans ([`Layout::from_spans`]), whose words `pgl/pp` absorbs
    /// (`spanWords`). A layout given lane by lane ([`Layout::new`]) has none.
    spans: Option<(u32, Vec<Span>)>,
}

impl Layout {
    /// The layout of `spans` on `m` elements: `spans[c]` lists column `c`'s digits' lanes, digit
    /// `i` at `(k, t)`, coefficient `t` of element `k`. The constant column, `spans[0]`, holds no
    /// lane, every lane lies below `(m, 64)` with `m ≤ 2^24`, and no lane is two digits'. The checks
    /// read every lane once and keep one bit a lane. Such a layout has no span words, so `pgl/pp`
    /// absorbs no word under `pp/layout` for it: the vectors of the step alone (`vectors/lane_fs/`,
    /// `vectors/lane_run/`) run on it, and an application attaches on spans instead
    /// ([`Layout::from_spans`]).
    pub fn new(m: usize, spans: &[Vec<(u32, u32)>]) -> Result<Layout, LayoutError> {
        Self::new_radix(m, 3, spans)
    }

    pub fn new_radix(m: usize, radix: u32, spans: &[Vec<(u32, u32)>]) -> Result<Layout, LayoutError> {
        if !matches!(radix, 3 | 7) {
            return Err(LayoutError::Radix(radix));
        }
        if m > 1 << (MAX_LOG_SIZE as usize - LOG_SLOTS) {
            return Err(LayoutError::Elements(m));
        }
        if spans.first().is_none_or(|c| !c.is_empty()) {
            return Err(LayoutError::ConstantColumn);
        }
        let mut used = vec![0u64; m];
        let (mut starts, mut lanes) = (Vec::with_capacity(spans.len() + 1), Vec::new());
        starts.push(0u32);
        for (column, span) in spans.iter().enumerate() {
            for (digit, &(k, t)) in span.iter().enumerate() {
                if k as usize >= m || t as usize >= D {
                    return Err(LayoutError::LaneOutOfRange { column, digit });
                }
                let (word, bit) = (&mut used[k as usize], 1u64 << t);
                if *word & bit != 0 {
                    return Err(LayoutError::LaneTwice { column, digit });
                }
                *word |= bit;
                lanes.push(k * D as u32 + t);
            }
            starts.push(lanes.len() as u32);
        }
        let max_digits = spans.iter().map(Vec::len).max().unwrap_or(0);
        Ok(Layout { starts: starts.into(), lanes: Some(lanes), max_digits, m, radix, spans: None })
    }

    /// DR-033's span layout of `columns` columns on `m` elements, Lean's closed form
    /// (`spanLayoutC ℓz m 64 digits head spans`, `spanPlace`), the lanes packed in column order as
    /// SuperNeo's `SlotLayout.layout` packs them (`bounded_depth/layout.rs` at `2e4818e`): column
    /// `c` in `1..head` on lanes `digits (c − 1)` to `digits c − 1`; then column `head + j` by
    /// `spans[j]` on the next lanes, `digits` for a [`Span::Field`] and one for a [`Span::Lane`];
    /// every later column on no lane. Lane `λ` is coefficient `λ mod 64` of element `λ / 64`, so a
    /// field value may straddle two elements, and the layout takes
    /// `⌈(digits (min(head, columns) − 1) + #Lane + digits · #Field) / 64⌉` elements (`spanElements`). `head ≥ 1`,
    /// the head must fit its public 32-bit word, the spans must be among the `columns`, and every
    /// lane must lie below `(m, 64)`. An unrepresentable head or offset allocation returns
    /// [`LayoutError::HeadWord`] or [`LayoutError::Columns`], respectively.
    /// No lane belongs to two digits (`spanLane_injective`).
    /// An empty span list permits a head past the last column. Only the existing columns take lanes.
    /// v1 uses the package's first application column as `head` and calls
    /// `from_spans(2^ℓz, 2^19, 41, head, spans)`. Its 41
    /// balanced ternary digits hold every field element (`abs_centre_le_balReach41`).
    pub fn from_spans(columns: usize, m: usize, digits: usize, head: usize, spans: &[Span]) -> Result<Layout, LayoutError> {
        Self::from_spans_radix(columns, m, digits, 3, head, spans)
    }

    pub fn from_spans_radix(
        columns: usize,
        m: usize,
        digits: usize,
        radix: u32,
        head: usize,
        spans: &[Span],
    ) -> Result<Layout, LayoutError> {
        if !matches!(radix, 3 | 7) {
            return Err(LayoutError::Radix(radix));
        }
        if m > 1 << (MAX_LOG_SIZE as usize - LOG_SLOTS) {
            return Err(LayoutError::Elements(m));
        }
        if columns == 0 || head == 0 {
            return Err(LayoutError::ConstantColumn);
        }
        let head_word = u32::try_from(head).map_err(|_| LayoutError::HeadWord(head))?;
        if spans.len() > columns.saturating_sub(head) {
            return Err(LayoutError::LaneOutOfRange { column: columns, digit: 0 });
        }
        let heads = head.min(columns) - 1;
        let widths = (0..heads).map(|_| digits).chain(spans.iter().map(|s| s.width(digits)));
        let offsets = columns.checked_add(1).ok_or(LayoutError::Columns(columns))?;
        let mut starts: Vec<u32> = Vec::new();
        starts.try_reserve_exact(offsets).map_err(|_| LayoutError::Columns(columns))?;
        starts.extend([0, 0]);
        let mut next = 0usize;
        let mut max_digits = 0;
        for (j, width) in widths.enumerate() {
            max_digits = max_digits.max(width);
            if width > m * D - next {
                return Err(LayoutError::LaneOutOfRange { column: 1 + j, digit: m * D - next });
            }
            next += width;
            starts.push(next as u32);
        }
        starts.resize(offsets, next as u32);
        Ok(Layout { starts: starts.into(), lanes: None, max_digits, m, radix, spans: Some((head_word, spans.to_vec())) })
    }

    /// The layout's words in `pgl/pp` (`pp/layout`, a `LaneIVC`'s `layWords`): a span layout's
    /// `spanWords`, `head` and then each span's word, 0 for a lane and 1 for an element, and none
    /// for a layout given lane by lane.
    pub fn words(&self) -> Vec<u32> {
        self.spans.as_ref().map_or_else(Vec::new, |(head, spans)| core::iter::once(*head).chain(spans.iter().map(|s| s.word())).collect())
    }

    /// A span layout's head and spans ([`Layout::from_spans`]).
    pub fn spans(&self) -> Option<(usize, &[Span])> {
        self.spans.as_ref().map(|(head, spans)| (*head as usize, &spans[..]))
    }

    /// Flat lane offsets for each column in a consecutive span layout.
    #[cfg(feature = "prover")]
    pub(crate) fn packed_offsets(&self) -> Option<&[u32]> {
        self.spans.as_ref().map(|_| &self.starts[..])
    }

    /// One past the last element that holds a digit of the first `columns` columns: an assignment
    /// that is zero from column `columns` on encodes to a witness that is zero from here on.
    pub(crate) fn elements_of(&self, columns: usize) -> usize {
        let end = self.starts[columns.min(self.columns())] as usize;
        self.lanes.as_ref().map_or_else(|| end.div_ceil(D), |lanes| lanes[..end].iter().map(|&lane| lane as usize / D + 1).max().unwrap_or(0))
    }

    /// The columns, one span each.
    pub fn columns(&self) -> usize {
        self.starts.len() - 1
    }

    /// The ring elements whose lanes the spans take, `m`.
    pub fn m(&self) -> usize {
        self.m
    }

    /// Column `c`'s digits' lanes `(k, t)`, digit 0 first.
    pub fn span(&self, c: usize) -> impl ExactSizeIterator<Item = (usize, usize)> + '_ {
        (self.starts[c]..self.starts[c + 1]).map(|i| {
            let lane = self.lanes.as_ref().map_or(i, |lanes| lanes[i as usize]) as usize;
            (lane / D, lane % D)
        })
    }

    /// Column `c`'s digit count, `|span(c)|`.
    pub fn width(&self, c: usize) -> usize {
        (self.starts[c + 1] - self.starts[c]) as usize
    }

    /// Balanced digit radix (`3` for ternary, `7` for balanced base-7).
    pub fn radix(&self) -> u32 {
        self.radix
    }

    /// Powers `radix^i` for `i < self.max_digits`.
    #[cfg(any(feature = "prover", feature = "compress"))]
    pub(crate) fn digit_weights(&self) -> Vec<Fq> {
        radix_powers(self.radix, self.max_digits)
    }

    /// The most digits a column has.
    #[cfg(any(feature = "prover", test))]
    pub(crate) fn digits(&self) -> usize {
        self.max_digits
    }

    /// `decodeLaneC`: `z = G · cf(w)`, `z_0 = 1` and `z_c = Σ_i radix^i cf(w_{k_i})_{t_i}` over column
    /// `c`'s digits. An element past `w`'s end reads 0.
    pub fn decode(&self, w: &[Rq]) -> Vec<Fq> {
        let base = Fq::reduce(u64::from(self.radix));
        let mut z = vec![Fq::ONE];
        z.extend((1..self.columns()).map(|c| {
            let (mut sum, mut power) = (Fq::ZERO, Fq::ONE);
            for (k, t) in self.span(c) {
                sum += power * w.get(k).map_or(Fq::ZERO, |x| x.coeff(t));
                power *= base;
            }
            sum
        }));
        z
    }
}

#[cfg(any(feature = "prover", feature = "compress"))]
pub(crate) fn radix_powers(radix: u32, count: usize) -> Vec<Fq> {
    let base = Fq::reduce(u64::from(radix));
    core::iter::successors(Some(Fq::ONE), |&power| Some(power * base)).take(count).collect()
}

/// The lane a digit takes, as an element's lanes list it ([`Owners`]): coefficient `t` holds digit
/// `digit` of column `column` (`LaneLayoutC.owner`).
#[cfg(feature = "prover")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Owner {
    pub(crate) column: u32,
    pub(crate) digit: u32,
    pub(crate) t: u8,
}

/// The most pieces an element read by its pieces has ([`Owners::pieces`]). An element of more,
/// such as one of 64 one-lane columns, is read by its block, whose ring products cost less than
/// as many pieces' scaled sums.
#[cfg(feature = "prover")]
const PIECES: usize = 8;

/// The most patterns of pieces a layout's [`Owners`] keep. An element with a piece of another
/// pattern is read by its block. It bounds the step's tables and sums by pattern (`folding::claims::prover`).
/// v1's layouts take at most 168: a field value's first piece from each of the 64 coefficients,
/// its second piece for each of the 40 starts that leave one, and a lane on each of the 64
/// (inferred).
#[cfg(feature = "prover")]
const PATTERNS: usize = 256;

/// A piece of an element ([`Owners::pieces`]): the lanes of column `column` on it, of pattern
/// `pattern`.
#[cfg(feature = "prover")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Piece {
    pub(crate) column: u32,
    pub(crate) pattern: u32,
}

/// A layout's lanes by element (`LaneLayoutC.owner`), public: element `k`'s owned lanes, each with
/// its column and digit, in the columns' order. The prover's encoding and claims run over the
/// elements, an element on one thread, and read its lanes here.
///
/// **Pieces** ([`Owners::pieces`]). Element `k` holds the part `P_{k,c} · w_k` of the value
/// `Σ_i 3^i X^{−t_i} w_{k_i}` of each column `c` with lanes on it (`colDigC`), with the public
/// pattern `P_{k,c} = Σ 3^i X^{−t}` over its lanes `(t, i)` there. On v1's layout, where a field
/// value's 41 lanes follow the columns before it, an element holds two or three pieces and the
/// pieces take a few patterns, so the claims and the twisted reads read an element through its
/// pieces' patterns, at a few products a pattern and step and a scaled sum or a dot product a
/// piece, not the ring products of its block (`Implementation/Folding/Lane/Computation/Claims.lean`, `Pieces`).
#[cfg(feature = "prover")]
#[derive(Clone, Debug)]
pub(crate) struct Owners {
    lanes: LaneOwners,
    /// The most digits a column has, so every digit is below it.
    digits: usize,
    radix: u32,
    /// Element `k`'s pieces are `pieces[cuts[k]..cuts[k + 1]]`, none for an element read by its
    /// block.
    cuts: Vec<u32>,
    pieces: Vec<Piece>,
    /// The pieces' patterns `P_{k,c}`, each once, at most [`PATTERNS`].
    patterns: Vec<Rq>,
}

#[cfg(feature = "prover")]
#[derive(Clone, Debug)]
enum LaneOwners {
    /// Every occupied lane is consecutive. Keep the first owner in each element and share the
    /// layout's column offsets; adjacent offsets give all its other owners and their digits.
    Packed { offsets: Arc<[u32]>, first_columns: Vec<u32>, singletons: Vec<bool> },
    Scattered { starts: Vec<u32>, lanes: Vec<Owner> },
}

#[cfg(feature = "prover")]
impl LaneOwners {
    fn new(layout: &Layout, elements: usize) -> Self {
        let Some(order) = &layout.lanes else {
            let mut column = 0;
            let mut singletons = Vec::with_capacity(elements);
            let first_columns = (0..elements).map(|k| {
                while layout.starts[column + 1] as usize <= k * D { column += 1; }
                let first_lane = (k * D) as u32;
                let cols = layout.starts.get(column..=column + D);
                singletons.push(cols.is_some_and(|s| s[0] == first_lane && s[D] == first_lane + D as u32 && s.windows(2).all(|pair| pair[1] - pair[0] == 1)));
                column as u32
            }).collect();
            return Self::Packed { offsets: layout.starts.clone(), first_columns, singletons };
        };
        let mut starts = vec![0u32; elements + 1];
        for &lane in order {
            starts[lane as usize / D + 1] += 1;
        }
        for k in 0..elements {
            starts[k + 1] += starts[k];
        }
        let mut next = starts[..elements].to_vec();
        let mut lanes = vec![Owner { column: 0, digit: 0, t: 0 }; order.len()];
        for c in 0..layout.columns() {
            for (digit, (k, t)) in layout.span(c).enumerate() {
                let at = &mut next[k];
                lanes[*at as usize] = Owner { column: c as u32, digit: digit as u32, t: t as u8 };
                *at += 1;
            }
        }
        Self::Scattered { starts, lanes }
    }

    fn of(&self, k: usize) -> impl ExactSizeIterator<Item = Owner> + '_ {
        let count = match self {
            Self::Packed { offsets, first_columns, .. } if k < first_columns.len() => (*offsets.last().unwrap() as usize - k * D).min(D),
            Self::Scattered { starts, .. } if k < starts.len() - 1 => (starts[k + 1] - starts[k]) as usize,
            _ => 0,
        };
        let mut column = match self {
            Self::Packed { first_columns, .. } => first_columns.get(k).copied().unwrap_or(0) as usize,
            Self::Scattered { .. } => 0,
        };
        (0..count).map(move |t| match self {
            Self::Packed { offsets, .. } => {
                let lane = (k * D + t) as u32;
                while offsets[column + 1] <= lane { column += 1; }
                Owner { column: column as u32, digit: lane - offsets[column], t: t as u8 }
            }
            Self::Scattered { starts, lanes } => lanes[starts[k] as usize + t],
        })
    }
}

#[cfg(feature = "prover")]
impl Owners {
    pub(crate) fn new(layout: &Layout) -> Owners {
        let elements = layout.elements_of(layout.columns());
        let lanes = LaneOwners::new(layout, elements);
        let (cuts, pieces, patterns) = pieces(elements, &lanes, layout.digits(), layout.radix());
        Owners { lanes, digits: layout.digits(), radix: layout.radix(), cuts, pieces, patterns }
    }

    pub(crate) fn digit_weights(&self) -> Vec<Fq> {
        radix_powers(self.radix, self.digits)
    }

    /// A full element carrying one digit from each of 64 consecutive columns.
    pub(crate) fn single_digit_columns(&self, k: usize) -> Option<core::ops::Range<usize>> {
        match &self.lanes {
            LaneOwners::Packed { first_columns, singletons, .. } if singletons.get(k) == Some(&true) => {
                let first = first_columns[k] as usize;
                Some(first..first + D)
            }
            _ => None,
        }
    }

    /// Visit one column's consecutive digits at a time, giving the column, its first digit
    /// and the lane range within the element. Scattered layouts use one visit per lane.
    pub(crate) fn visit_columns(&self, k: usize, mut visit: impl FnMut(usize, usize, core::ops::Range<usize>)) {
        match &self.lanes {
            LaneOwners::Packed { offsets, first_columns, .. } => {
                let Some(&first_column) = first_columns.get(k) else { return };
                let start = k * D;
                let end = (start + D).min(*offsets.last().unwrap() as usize);
                let mut lane = start;
                for (i, span) in offsets[first_column as usize..].windows(2).enumerate() {
                    let stop = (span[1] as usize).min(end);
                    if lane < stop {
                        visit(first_column as usize + i, lane - span[0] as usize, lane - start..stop - start);
                        lane = stop;
                    }
                    if lane == end { break; }
                }
            }
            LaneOwners::Scattered { .. } => {
                for owner in self.of(k) {
                    let lane = owner.t as usize;
                    visit(owner.column as usize, owner.digit as usize, lane..lane + 1);
                }
            }
        }
    }

    /// Element `k`'s lanes in column order, none past the last element that holds one.
    pub(crate) fn of(&self, k: usize) -> impl ExactSizeIterator<Item = Owner> + '_ {
        self.lanes.of(k)
    }

    /// Element `k`'s pieces in the columns' order, each column with lanes on it once, or none
    /// when it is read by its block: more than [`PIECES`] pieces, or a pattern past the first
    /// [`PATTERNS`].
    pub(crate) fn pieces(&self, k: usize) -> &[Piece] {
        match self.cuts.get(k + 1) {
            Some(&end) => &self.pieces[self.cuts[k] as usize..end as usize],
            None => &[],
        }
    }

    /// The pattern of column `c`'s piece on element `k`, when `k` is read by its pieces.
    pub(crate) fn pattern(&self, k: usize, c: usize) -> Option<usize> {
        self.pieces(k).iter().find(|p| p.column as usize == c).map(|p| p.pattern as usize)
    }

    /// The pieces' patterns `P = Σ 3^i X^{−t}` over their lanes `(t, i)`.
    pub(crate) fn patterns(&self) -> &[Rq] {
        &self.patterns
    }
}

/// Each element's pieces, cut by element, and their patterns, each once, the first [`PATTERNS`]
/// found. An element's lanes come in the columns' order, so each piece is a run of them.
/// `X^{−t}` is `1` at `t = 0` and `−X^{64−t}` after it.
#[cfg(feature = "prover")]
fn pieces(elements: usize, lanes: &LaneOwners, digits: usize, radix: u32) -> (Vec<u32>, Vec<Piece>, Vec<Rq>) {
    let weights = radix_powers(radix, digits);
    let mut found: BTreeMap<[u64; D], u32> = BTreeMap::new();
    let (mut cuts, mut pieces, mut patterns) = (vec![0u32], Vec::new(), Vec::new());
    let mut own: Vec<(u32, Rq)> = Vec::with_capacity(PIECES + 1);
    for k in 0..elements {
        own.clear();
        for o in lanes.of(k) {
            if own.last().is_none_or(|p| p.0 != o.column) {
                if own.len() == PIECES {
                    own.push((o.column, Rq::ZERO));
                    break;
                }
                own.push((o.column, Rq::ZERO));
            }
            let (at, v) = if o.t == 0 { (0, weights[o.digit as usize]) } else { (D - o.t as usize, -weights[o.digit as usize]) };
            own.last_mut().expect("a piece").1.coeffs_mut()[at] += v;
        }
        let mut chosen = Vec::with_capacity(own.len());
        if own.len() <= PIECES {
            for (column, p) in &own {
                let key: [u64; D] = core::array::from_fn(|i| p.coeff(i).get());
                let pattern = match found.get(&key) {
                    Some(&i) => i,
                    None if patterns.len() < PATTERNS => {
                        found.insert(key, patterns.len() as u32);
                        patterns.push(*p);
                        patterns.len() as u32 - 1
                    }
                    None => break,
                };
                chosen.push(Piece { column: *column, pattern });
            }
        }
        if chosen.len() == own.len() {
            pieces.extend(chosen);
        }
        cuts.push(pieces.len() as u32);
    }
    (cuts, pieces, patterns)
}
