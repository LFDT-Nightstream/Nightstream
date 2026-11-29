//! Lean `CircuitRelation.plan`, `Package.relationRows`, `CircuitRelation.outputForms`.

use std::collections::HashMap;
use std::ops::Range;

use neo_ccs::{
    crypto::poseidon2::SBOX_DEGREE,
    sparse::{FactoredEntries, FactoredPorts, SharedPort},
};
use neo_math::Fq;
use p3_field::{PrimeCharacteristicRing, PrimeField64};

use super::{Linear, Piece, Row, StepPackage};
use crate::package::{
    append_scaled, external_outputs, permutation_rows, Entries, PackageError, BLOCK_OUTPUTS, RING_DEGREE, RING_NODES,
    SBOX_ROWS,
};

const PORTS: usize = 4;
const BLOCK_LANES: usize = neo_ccs::crypto::poseidon2::WIDTH;
const LAST_FULL_ROUND_SBOX_START: usize = SBOX_ROWS - BLOCK_LANES;

fn reserve_span(end: &mut usize, len: usize) -> u32 {
    let start = *end;
    *end += len;
    start as u32
}

fn shared_span<'a, T: Eq + std::hash::Hash>(
    forms: &mut HashMap<&'a [T], u32>,
    values: &'a [T],
    end: &mut usize,
) -> u32 {
    if forms.len() == 1 << 16 {
        forms.clear();
    }
    *forms
        .entry(values)
        .or_insert_with(|| reserve_span(end, values.len()))
}

fn compact_spans<T: Copy>(
    values: &[T],
    offsets: &[usize],
    ports: &[SharedPort],
    size: usize,
    start: impl Fn(&SharedPort) -> u32,
) -> Option<Vec<T>> {
    let mut compact = Vec::new();
    compact.try_reserve_exact(size).ok()?;
    for (bounds, port) in offsets.windows(2).zip(ports) {
        if start(port) as usize == compact.len() {
            compact.extend_from_slice(&values[bounds[0]..bounds[1]]);
        }
    }
    Some(compact)
}

struct SharedRows {
    ports: Box<[SharedPort]>,
    columns: Vec<u32>,
    coefficients: Vec<Fq>,
}

fn same_port(left: (&[u32], &[Fq]), right: (&[u32], &[Fq])) -> bool {
    let len = left.0.len();
    if len != right.0.len() || len != left.1.len() || len != right.1.len() {
        return false;
    }
    let mut i = 0;
    while i < len {
        if left.0[i] != right.0[i] || left.1[i].canonical_word() != right.1[i].canonical_word() {
            break;
        }
        i += 1;
    }
    i == len
}

fn offset_port<'a>(
    port: usize,
    offsets: &[usize],
    columns: &'a [u32],
    coefficients: &'a [Fq],
) -> (&'a [u32], &'a [Fq]) {
    let start = offsets[port];
    let end = offsets[port + 1];
    (&columns[start..end], &coefficients[start..end])
}

fn shared_port<'a>(
    port: usize,
    ports: &[SharedPort],
    columns: &'a [u32],
    coefficients: &'a [Fq],
) -> (&'a [u32], &'a [Fq]) {
    let p = ports[port];
    let c = p.slot_start as usize;
    let v = p.coefficient_start as usize;
    let len = p.len as usize;
    (&columns[c..c + len], &coefficients[v..v + len])
}

fn same_port_at(port: usize, source: &PlanRows, shared: &SharedRows) -> bool {
    let old = offset_port(port, &source.offsets, &source.columns, &source.coefficients);
    let new = shared_port(port, &shared.ports, &shared.columns, &shared.coefficients);
    same_port(old, new)
}

fn same_ports(count: usize, source: &PlanRows, shared: &SharedRows) -> bool {
    let mut port = 0;
    while port < count {
        if !same_port_at(port, source, shared) {
            break;
        }
        port += 1;
    }
    port == count
}

pub struct PlanRows {
    ordinary: usize,
    piece_ranges: Vec<Range<usize>>,
    rings: Vec<Range<usize>>,
    offsets: Vec<usize>,
    columns: Vec<u32>,
    coefficients: Vec<Fq>,
    shared_ports: Option<(Box<[SharedPort]>, usize)>,
}

impl PlanRows {
    fn shrink_to_fit(&mut self) {
        let Some(shared) = self.sharing_plan() else {
            return;
        };
        let count = shared.ports.len();
        let entries = self.columns.len();
        if self.shared_ports.is_none()
            && !self.offsets.is_empty()
            && self.offsets.len() - 1 == count
            && same_ports(count, self, &shared)
        {
            self.shared_ports = Some((shared.ports, entries));
            self.offsets = Vec::new();
            self.columns = shared.columns;
            self.coefficients = shared.coefficients;
        }
    }

    pub fn piece_ranges(&self) -> &[Range<usize>] {
        &self.piece_ranges
    }

    pub fn row_count(&self) -> usize {
        let ports = match &self.shared_ports {
            Some((ports, _)) => std::ops::Deref::deref(ports).len(),
            None => self.offsets.len() - 1,
        };
        ports / PORTS
    }

    pub fn ordinary_row_count(&self) -> usize {
        self.ordinary
    }

    pub fn entry_count(&self) -> usize {
        self.entries().entry_count()
    }

    pub fn entries(&self) -> FactoredEntries<'_> {
        FactoredEntries {
            ports: match &self.shared_ports {
                Some((ports, entries)) => FactoredPorts::Shared {
                    ports: std::ops::Deref::deref(ports),
                    entries: *entries,
                },
                None => FactoredPorts::Offsets(&self.offsets),
            },
            slots: &self.columns,
            coefficients: &self.coefficients,
        }
    }

    fn sharing_plan(&self) -> Option<SharedRows> {
        let port_count = self.offsets.len() - 1;
        let entries = self.columns.len();
        let overhead = (port_count as u64) * (size_of::<SharedPort>() - size_of::<usize>()) as u64;
        if entries > u32::MAX as usize || (entries as u64) * (size_of::<u32>() + size_of::<Fq>()) as u64 <= overhead {
            return None;
        }
        let mut slot_forms = HashMap::new();
        let mut coefficient_forms = HashMap::new();
        let mut ports = Vec::new();
        if ports.try_reserve_exact(port_count).is_err() {
            return None;
        }
        let mut slot_count = 0;
        let mut coefficient_count = 0;
        for bounds in self.offsets.windows(2) {
            let range = bounds[0]..bounds[1];
            let columns = &self.columns[range.clone()];
            let slot_start = if columns.len() < 4 {
                reserve_span(&mut slot_count, columns.len())
            } else {
                shared_span(&mut slot_forms, columns, &mut slot_count)
            };
            let coefficient_start = shared_span(
                &mut coefficient_forms,
                &self.coefficients[range],
                &mut coefficient_count,
            );
            ports.push(SharedPort {
                slot_start,
                coefficient_start,
                len: columns.len() as u32,
            });
        }
        let saved = (entries - slot_count) as u64 * size_of::<u32>() as u64
            + (entries - coefficient_count) as u64 * size_of::<Fq>() as u64;
        if saved <= overhead {
            return None;
        }
        let columns = compact_spans(&self.columns, &self.offsets, &ports, slot_count, |port| port.slot_start)?;
        let coefficients = compact_spans(&self.coefficients, &self.offsets, &ports, coefficient_count, |port| {
            port.coefficient_start
        })?;
        Some(SharedRows {
            ports: ports.into_boxed_slice(),
            columns,
            coefficients,
        })
    }

    pub fn ring_rows(&self) -> &[Range<usize>] {
        &self.rings
    }

    pub fn sbox_rows(&self) -> Range<usize> {
        self.ordinary..self.row_count()
    }

    #[inline]
    pub fn evaluate(&self, row: usize, port: usize, columns: &[Fq]) -> Fq {
        let (slots, coefficients) = self.entries().port(PORTS * row + port);
        match (slots, coefficients) {
            ([], []) => Fq::ZERO,
            ([slot], [coefficient]) => {
                let value = columns[*slot as usize];
                match *coefficient {
                    Fq::ONE => value,
                    Fq::NEG_ONE => -value,
                    coefficient => coefficient * value,
                }
            }
            _ => Fq::sum_of_products(
                slots
                    .iter()
                    .zip(coefficients)
                    .map(|(&slot, &coefficient)| (coefficient, columns[slot as usize])),
            ),
        }
    }

    pub fn single(&self, row: usize, port: usize) -> Option<(usize, Fq)> {
        let entries = self.entries();
        let port = PORTS * row + port;
        (entries.port_len(port) == 1).then(|| {
            let (slots, coefficients) = entries.port(port);
            (slots[0] as usize, coefficients[0])
        })
    }

    pub fn residual(&self, row: usize, columns: &[Fq]) -> Fq {
        let entries = self.entries();
        let index = PORTS * row;
        let evaluate = |port: usize| self.evaluate(row, port, columns);
        let output = evaluate(2);
        if entries.port_len(index + 3) != 0 {
            return evaluate(0) * evaluate(1) - output + evaluate(3).exp_u64(SBOX_DEGREE);
        }
        let (first, second) = if entries.port_len(index) <= entries.port_len(index + 1) {
            (0, 1)
        } else {
            (1, 0)
        };
        let factor = evaluate(first);
        if factor == Fq::ZERO {
            return -output;
        }
        factor * evaluate(second) - output
    }

    pub fn port(&self, row: usize, port: usize) -> impl Iterator<Item = (usize, Fq)> + '_ {
        let (columns, coefficients) = self.entries().port(PORTS * row + port);
        columns
            .iter()
            .zip(coefficients)
            .map(|(&column, &coefficient)| (column as usize, coefficient))
    }

    /// Lean `Parity.summary`.
    pub fn ordinary_checksum(&self) -> u64 {
        let mut total = Fq::ZERO;
        for slot in 0..PORTS * self.ordinary {
            let unit = slot as u64;
            let (columns, coefficients) = self.entries().port(slot);
            for (&column, &coefficient) in columns.iter().zip(coefficients) {
                total += coefficient * mix(unit, u64::from(column));
            }
        }
        total.as_canonical_u64()
    }
}

pub(super) fn mix(unit: u64, column: u64) -> Fq {
    let point = Fq::from_u64(unit * 16_777_259 + column + 1);
    point * point * point + Fq::from_u64(unit)
}

fn sift_down(port: &mut [(usize, Fq)], mut root: usize, end: usize) {
    while root < end / 2 {
        let mut child = 2 * root + 1;
        if child + 1 < end && port[child].0 < port[child + 1].0 {
            child += 1;
        }
        if port[root].0 >= port[child].0 {
            break;
        }
        port.swap(root, child);
        root = child;
    }
}

fn sort_port(port: &mut [(usize, Fq)]) {
    let mut end = port.len();
    let mut root = end / 2;
    while root > 0 {
        root -= 1;
        sift_down(port, root, end);
    }
    while end > 1 {
        end -= 1;
        port.swap(0, end);
        sift_down(port, 0, end);
    }
}

fn append_port(port: &[(usize, Fq)], columns: &mut Vec<u32>, coefficients: &mut Vec<Fq>) {
    let mut i = 0;
    let mut sum = Fq::new(0);
    while i < port.len() {
        let (column, coefficient) = port[i];
        sum += coefficient;
        i += 1;
        if i == port.len() || port[i].0 != column {
            if sum.canonical_word() != 0 {
                columns.push(column as u32);
                coefficients.push(sum);
            }
            sum = Fq::new(0);
        }
    }
}

fn ring_dimensions(cells: usize, start: usize, quotient: usize, lanes: usize) -> bool {
    let Some(words) = RING_DEGREE.checked_mul(cells) else {
        return false;
    };
    let Some(pair) = words.checked_mul(2) else {
        return false;
    };
    let Some(count) = pair.checked_add(RING_DEGREE) else {
        return false;
    };
    count == lanes && start.checked_add(words).is_some() && quotient.checked_add(words).is_some()
}

fn ring_weights(node: usize) -> (Vec<Fq>, Fq) {
    let point = Fq::new(node as u64);
    let one = Fq::new(1);
    let mut power = one;
    let mut powers = Vec::with_capacity(RING_DEGREE);
    while powers.len() < RING_DEGREE {
        powers.push(power);
        power *= point;
    }
    (powers, power + one)
}

fn add_scaled(target: &mut Linear, form: &Linear, weight: Fq) {
    target.constant += form.constant * weight;
    append_scaled(&mut target.terms, &form.terms, weight);
}

fn ring_row(
    cells: usize,
    start: usize,
    quotient: usize,
    lanes: &[Linear],
    cell: usize,
    powers: &[Fq],
    modulus: Fq,
) -> Row {
    let zero = || Linear {
        constant: Fq::new(0),
        terms: Vec::new(),
    };
    let mut row = Row {
        a: zero(),
        b: zero(),
        c: zero(),
    };
    let mut lane = 0;
    while lane < RING_DEGREE {
        let power = powers[lane];
        let offset = lane * cells + cell;
        add_scaled(&mut row.a, &lanes[lane], power);
        add_scaled(&mut row.b, &lanes[RING_DEGREE + offset], power);
        add_scaled(&mut row.c, &lanes[RING_DEGREE + RING_DEGREE * cells + offset], -power);
        row.c.terms.push((start + offset, power));
        row.c
            .terms
            .push((quotient + cell * RING_DEGREE + lane, modulus * power));
        lane += 1;
    }
    row
}

const INVALID_RING_LANES: PackageError = PackageError::Malformed("bounded-depth ring lane count");

const COLUMN_OUTSIDE_PLAN: PackageError = PackageError::Malformed("bounded-depth plan column beyond the width");

type OutputBuckets = Vec<Vec<(usize, Entries)>>;

fn output_first(sbox: usize, block: usize) -> Option<usize> {
    match block.checked_mul(SBOX_ROWS) {
        Some(offset) => match sbox.checked_add(offset) {
            Some(start) => start.checked_add(LAST_FULL_ROUND_SBOX_START),
            None => None,
        },
        None => None,
    }
}

fn output_block(buckets: &mut OutputBuckets, start: usize, first: usize, width: usize) -> Result<(), PackageError> {
    if start > usize::MAX - (BLOCK_OUTPUTS + BLOCK_LANES) {
        return Err(COLUMN_OUTSIDE_PLAN);
    }
    let count = buckets.len();
    let mut lane = 0;
    while lane < BLOCK_LANES {
        let column = start + BLOCK_OUTPUTS + lane;
        let entries = super::output_lane::output_lane(first, lane, width)?;
        buckets[column % count].push((column, entries));
        lane += 1;
    }
    Ok(())
}

fn empty_buckets(count: usize) -> OutputBuckets {
    let mut buckets = Vec::new();
    while buckets.len() < count {
        buckets.push(Vec::new());
    }
    buckets
}

fn output_piece(
    piece: &Piece,
    sbox: usize,
    width: usize,
    block: usize,
    buckets: &mut OutputBuckets,
) -> Result<usize, PackageError> {
    if let Piece::Block { start, .. } = piece {
        let first = output_first(sbox, block).ok_or(COLUMN_OUTSIDE_PLAN)?;
        output_block(buckets, *start, first, width)?;
        Ok(block + 1)
    } else {
        Ok(block)
    }
}

fn fill_outputs(pieces: &[Piece], sbox: usize, width: usize, buckets: &mut OutputBuckets) -> Result<(), PackageError> {
    let mut block = 0;
    for piece in pieces.iter() {
        block = output_piece(piece, sbox, width, block, buckets)?;
    }
    Ok(())
}

enum ResolvedForms {
    Reference(OutputBuckets),
    Native(HashMap<usize, Entries>),
}

impl ResolvedForms {
    fn get(&self, column: usize) -> Option<&Entries> {
        match self {
            Self::Native(forms) => forms.get(&column),
            Self::Reference(buckets) => {
                let count = buckets.len();
                if count == 0 {
                    return None;
                }
                let bucket = &buckets[column % count];
                let mut i = bucket.len();
                while i != 0 {
                    i -= 1;
                    if bucket[i].0 == column {
                        return Some(&bucket[i].1);
                    }
                }
                None
            }
        }
    }
}

struct Builder {
    width: usize,
    /// Lean `CircuitRelation.outputForms`.
    forms: ResolvedForms,
    port: Entries,
    rows: PlanRows,
}

impl Builder {
    /// Lean `Substitute.term`.
    fn push(&mut self, column: usize, coefficient: Fq) -> Result<(), PackageError> {
        if column >= self.width {
            return Err(COLUMN_OUTSIDE_PLAN);
        }
        match self.forms.get(column) {
            Some(form) => append_scaled(&mut self.port, form, coefficient),
            None => self.port.push((column, coefficient)),
        }
        Ok(())
    }

    fn end_port(&mut self) {
        sort_port(&mut self.port);
        append_port(&self.port, &mut self.rows.columns, &mut self.rows.coefficients);
        self.port.resize(0, (0, Fq::new(0)));
        self.rows.offsets.push(self.rows.columns.len());
    }

    fn push_linear(&mut self, linear: &Linear) -> Result<(), PackageError> {
        self.push(0, linear.constant)?;
        for &(column, coefficient) in linear.terms.iter() {
            self.push(column, coefficient)?;
        }
        self.end_port();
        Ok(())
    }

    fn push_row(&mut self, row: &Row) -> Result<(), PackageError> {
        self.push_linear(&row.a)?;
        self.push_linear(&row.b)?;
        self.push_linear(&row.c)?;
        self.end_port();
        Ok(())
    }

    fn push_rows(&mut self, rows: &[Row]) -> Result<(), PackageError> {
        for row in rows.iter() {
            self.push_row(row)?;
        }
        Ok(())
    }

    fn push_power(&mut self, input: &Linear, output: usize) -> Result<(), PackageError> {
        self.end_port();
        self.end_port();
        self.push(output, Fq::ONE)?;
        self.end_port();
        self.push_linear(input)
    }

    /// Lean `PieceRows.ringRows`.
    fn push_ring(&mut self, cells: usize, start: usize, quotient: usize, lanes: &[Linear]) -> Result<(), PackageError> {
        if !ring_dimensions(cells, start, quotient, lanes.len()) {
            return Err(INVALID_RING_LANES);
        }
        let mut cell = 0;
        while cell < cells {
            self.push_ring_cell(cells, start, quotient, lanes, cell)?;
            cell += 1;
        }
        Ok(())
    }

    fn push_ring_cell(
        &mut self,
        cells: usize,
        start: usize,
        quotient: usize,
        lanes: &[Linear],
        cell: usize,
    ) -> Result<(), PackageError> {
        let mut node = 0;
        while node < RING_NODES {
            let (powers, modulus) = ring_weights(node);
            let row = ring_row(cells, start, quotient, lanes, cell, &powers, modulus);
            self.push_row(&row)?;
            node += 1;
        }
        Ok(())
    }

    fn push_entries(&mut self, entries: &[(usize, Fq)]) -> Result<(), PackageError> {
        for &(column, coefficient) in entries {
            self.push(column, coefficient)?;
        }
        self.end_port();
        Ok(())
    }
}

impl StepPackage {
    pub(super) fn output_forms(&self) -> Result<HashMap<usize, Entries>, PackageError> {
        let mut forms = HashMap::new();
        for (index, block) in self.blocks().enumerate() {
            let sbox = self.sbox_start + index * SBOX_ROWS;
            let finals = (0..BLOCK_LANES)
                .map(|lane| sbox + LAST_FULL_ROUND_SBOX_START + lane)
                .collect::<Vec<_>>();
            for (lane, form) in external_outputs(&finals, self.width)?
                .into_iter()
                .enumerate()
            {
                forms.insert(block.start() + BLOCK_OUTPUTS + lane, form);
            }
        }
        Ok(forms)
    }

    pub(super) fn native_forms(&self) -> Result<HashMap<usize, Entries>, PackageError> {
        let mut forms = self.output_forms()?;
        for (&column, (_, linear)) in &self.field_lowering.affine {
            let mut entries = vec![(0, linear.constant)];
            for &(input, coefficient) in &linear.terms {
                if let Some(form) = forms.get(&input) {
                    entries.extend(
                        form.iter()
                            .map(|&(source, value)| (source, value * coefficient)),
                    );
                } else {
                    entries.push((input, coefficient));
                }
            }
            forms.insert(column, entries);
        }
        Ok(forms)
    }

    fn reference_forms(&self) -> Result<ResolvedForms, PackageError> {
        let mut buckets = empty_buckets(self.pieces.len());
        fill_outputs(&self.pieces, self.sbox_start, self.width, &mut buckets)?;
        Ok(ResolvedForms::Reference(buckets))
    }

    fn resolved_forms(&self) -> Result<ResolvedForms, PackageError> {
        if self.native.is_none() {
            self.reference_forms()
        } else {
            Ok(ResolvedForms::Native(self.native_forms()?))
        }
    }

    /// Lean `Package.relationRows`.
    pub(super) fn plan_rows(&self) -> Result<PlanRows, PackageError> {
        self.rows(true)
    }

    pub fn source_rows(&self) -> Result<PlanRows, PackageError> {
        self.rows(false)
    }

    fn append_ordinary(
        &self,
        builder: &mut Builder,
        rows: &[Row],
        index: usize,
        with_forms: bool,
        word_edits: &std::collections::BTreeMap<usize, Vec<Row>>,
    ) -> Result<(), PackageError> {
        if index != 0 || self.native.is_none() {
            return builder.push_rows(rows);
        }
        self.append_application_rows(builder, rows, with_forms, word_edits)
    }

    fn append_application_rows(
        &self,
        builder: &mut Builder,
        rows: &[Row],
        with_forms: bool,
        word_edits: &std::collections::BTreeMap<usize, Vec<Row>>,
    ) -> Result<(), PackageError> {
        if !with_forms {
            for row in self.packed_booleans.original_rows(rows)? {
                builder.push_row(row)?;
            }
            return Ok(());
        }
        for (row_index, row) in rows.iter().enumerate() {
            if let Some(replacements) = word_edits.get(&row_index) {
                builder.push_rows(replacements)?;
                continue;
            }
            if let Some(power) = self.field_lowering.powers.get(&row_index) {
                builder.push_power(&power.input, power.powers[3])?;
            }
            if self.field_lowering.removed.contains(&row_index) || self.guard_fusion.removed.contains(&row_index) {
                continue;
            }
            builder.push_row(
                self.guard_fusion
                    .replacements
                    .get(&row_index)
                    .unwrap_or(row),
            )?;
        }
        Ok(())
    }

    fn append_piece(
        &self,
        builder: &mut Builder,
        piece: &Piece,
        index: usize,
        with_forms: bool,
        word_edits: &std::collections::BTreeMap<usize, Vec<Row>>,
    ) -> Result<(), PackageError> {
        match piece {
            Piece::Rows(rows) => self.append_ordinary(builder, rows, index, with_forms, word_edits)?,
            Piece::Ring {
                cells,
                start,
                quotient,
                lanes,
            } => {
                let first = builder.rows.row_count();
                builder.push_ring(*cells, *start, *quotient, lanes)?;
                builder.rows.rings.push(first..builder.rows.row_count());
            }
            Piece::Block { .. } => {}
        }
        Ok(())
    }

    fn append_block(&self, builder: &mut Builder, index: usize, lanes: &[Linear]) -> Result<(), PackageError> {
        let mut lane_forms: Vec<Entries> = Vec::with_capacity(BLOCK_LANES);
        for lane in lanes {
            builder.push_linear(lane)?;
            let end = builder.rows.columns.len();
            let begin = builder.rows.offsets[builder.rows.offsets.len() - 2];
            lane_forms.push(
                builder.rows.columns[begin..end]
                    .iter()
                    .zip(&builder.rows.coefficients[begin..end])
                    .map(|(&column, &coefficient)| (column as usize, coefficient))
                    .collect(),
            );
            builder.rows.columns.truncate(begin);
            builder.rows.coefficients.truncate(begin);
            builder.rows.offsets.pop();
        }
        permutation_rows(&lane_forms, self.sbox_start + index * SBOX_ROWS, self.width, |ports| {
            for port in ports {
                builder.push_entries(port)?;
            }
            Ok(())
        })?;
        Ok(())
    }

    fn check_lanes(&self) -> Result<(), PackageError> {
        for piece in self.pieces.iter() {
            if matches!(piece, Piece::Block { lanes, .. } if lanes.len() != BLOCK_LANES) {
                return Err(PackageError::Malformed("bounded-depth block lane count"));
            }
        }
        Ok(())
    }

    fn append_pieces(&self, builder: &mut Builder, with_forms: bool) -> Result<(), PackageError> {
        let word_edits = self.word_packing.edits();
        let mut index = 0;
        while index < self.pieces.len() {
            let piece = &self.pieces[index];
            let first = builder.rows.row_count();
            self.append_piece(builder, piece, index, with_forms, &word_edits)?;
            builder
                .rows
                .piece_ranges
                .push(first..builder.rows.row_count());
            index += 1;
        }
        Ok(())
    }

    fn append_blocks(&self, builder: &mut Builder) -> Result<(), PackageError> {
        let mut index = 0;
        let mut block = 0;
        while index < self.pieces.len() {
            if let Piece::Block { lanes, .. } = &self.pieces[index] {
                self.append_block(builder, block, lanes)?;
                block += 1;
            }
            index += 1;
        }
        Ok(())
    }

    fn rows(&self, with_forms: bool) -> Result<PlanRows, PackageError> {
        self.check_lanes()?;
        let forms = if with_forms {
            self.resolved_forms()?
        } else {
            ResolvedForms::Native(HashMap::new())
        };
        let mut builder = Builder {
            width: self.width,
            forms,
            port: Vec::new(),
            rows: PlanRows {
                ordinary: 0,
                piece_ranges: Vec::new(),
                rings: Vec::new(),
                offsets: vec![0; 1],
                columns: Vec::new(),
                coefficients: Vec::new(),
                shared_ports: None,
            },
        };
        self.append_pieces(&mut builder, with_forms)?;
        builder.rows.ordinary = builder.rows.row_count();
        self.append_blocks(&mut builder)?;
        builder.rows.shrink_to_fit();
        Ok(builder.rows)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/bounded_depth_source_rows.rs"]
mod source_rows_tests;
