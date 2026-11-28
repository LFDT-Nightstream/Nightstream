//! The public weights `G` of the witness polynomial `W` and the value that
//! `Σ_x W(x) · G(x)` must have (SPEC.md section 6).

mod counts;
mod matrix;
mod padding;
pub(crate) mod prefix;
mod public;
pub(crate) mod target;

use std::ops::{ControlFlow, Mul};

use neo_ajtai::nightstream_fprime_setup::PRODUCTION_VERIFIER_ROWS;
use neo_ccs::GeometricRowRun;
use neo_math::{KExtensions, ProductSum, D, F, K};
use neo_reductions::superneo_eval::{EqualityWeights, FactoredSlots, MatrixRowSink};
use neo_reductions::PiCcsError;
use p3_field::PrimeCharacteristicRing;
use rayon::prelude::*;

use crate::akita::requests::Word;
use crate::layout::{Cells, Layout, LANE_VARS, LOOKUPS};
use crate::lookup::Inverses;
use crate::ring::{conjugate, dot, Point};
use crate::{Error, Statement};

pub(crate) const KAPPA: usize = PRODUCTION_VERIFIER_ROWS as usize;

pub(crate) struct Challenges {
    pub(crate) taus: [F; LOOKUPS],
    pub(crate) omega: K,
    pub(crate) delta: K,
    pub(crate) gamma: K,
    pub(crate) mu: K,
    pub(crate) psi: [K; LOOKUPS],
    pub(crate) xi: Vec<K>,
    pub(crate) lambda: Vec<K>,
    pub(crate) beta: Vec<K>,
}

pub(crate) fn powers(base: K, count: usize) -> Vec<K> {
    let base = Word::from_coordinate(base);
    let mut values = Vec::with_capacity(count);
    let mut power = Word::ONE;
    while values.len() < count {
        values.push(power.coordinate());
        power = power.mul(base);
    }
    values
}

fn split_weight(value: K, coordinate: K) -> (K, K) {
    let one = ProductSum::default().add(value, coordinate).value();
    let [x, y] = neo_math::field::coefficients(value);
    let [a, b] = neo_math::field::coefficients(one);
    (K::new([x - a, y - b]), one)
}

fn extend_table(table: &mut Vec<K>, coordinate: K, count: usize) {
    let width = table.len();
    let mut i = 0;
    while i < width {
        let (zero, one) = split_weight(table[i], coordinate);
        table[i] = zero;
        if table.len() < count {
            table.push(one);
        }
        i += 1;
    }
}

pub(crate) fn equality(point: &[K], count: usize) -> Vec<K> {
    let mut table = Vec::with_capacity(count);
    if count == 0 {
        return table;
    }
    let bits = (usize::BITS - count.saturating_sub(1).leading_zeros()) as usize;
    let (low, high) = point.split_at(bits);
    table.push(prefix::high(high, 0).coordinate());
    let mut bit = 0;
    while bit < low.len() {
        let coordinate = Word::from_coordinate(low[bit]).coordinate();
        extend_table(&mut table, coordinate, count);
        bit += 1;
    }
    table
}

pub(crate) fn prefix_equality(point: &[K], count: usize, at: &[K]) -> K {
    prefix::weight(point, at, 0, count).0.coordinate()
}

fn omega_powers(statement: &Statement<'_>, omega: K) -> Vec<K> {
    powers(omega, KAPPA + 2 + statement.claim.eval_a.len())
}

pub(crate) const COLUMNS_PER_TASK: usize = 1 << 16;
const _: () = assert!(COLUMNS_PER_TASK.is_multiple_of(D));

/// `Mᵀ = Gᵀ · Lᵀ` (Lean `SlotLayout.layout`, `LogicalPlan.plan`).
struct Matrices<'a> {
    slots: FactoredSlots<'a>,
    weights: Vec<K>,
    slots_per_task: Vec<Vec<Vec<u32>>>,
    runs: Option<std::borrow::Cow<'a, neo_reductions::superneo_eval::SlotRuns>>,
    powers: [F; 256],
}

impl<'a> Matrices<'a> {
    fn new(statement: &'a Statement<'a>, omega: &[K]) -> Result<Self, Error> {
        let rows = matrix::factored(statement.rows)?;
        let row_weights = EqualityWeights::new(&statement.claim.r);
        let matrices = statement.claim.eval_a.len();
        let weights = rows.slot_weights(&|row| row_weights.at(row), &omega[KAPPA + 1..][..matrices]);
        Ok(Self::with_runs(
            rows.slots(),
            weights,
            rows.shape().columns,
            rows.slot_runs(),
        ))
    }

    #[cfg(test)]
    fn of_slots(slots: FactoredSlots<'a>, weights: Vec<K>, columns: usize) -> Self {
        let runs =
            neo_reductions::superneo_eval::SlotRuns::new(slots.starts, slots.widths).map(std::borrow::Cow::Owned);
        Self::with_runs(slots, weights, columns, runs)
    }

    fn with_runs(
        slots: FactoredSlots<'a>,
        weights: Vec<K>,
        columns: usize,
        runs: Option<std::borrow::Cow<'a, neo_reductions::superneo_eval::SlotRuns>>,
    ) -> Self {
        let tasks = columns.div_ceil(COLUMNS_PER_TASK);
        let mut powers = [F::ONE; 256];
        for i in 1..powers.len() {
            powers[i] = powers[i - 1] * slots.ratio;
        }
        let slots_per_task = if runs.is_some() {
            Vec::new()
        } else {
            slots
                .starts
                .par_iter()
                .zip(slots.widths)
                .enumerate()
                .with_min_len(1 << 16)
                .fold(
                    || vec![Vec::new(); tasks],
                    |mut part, (slot, (&start, &width))| {
                        if width == 0 {
                            return part;
                        }
                        let end = start as usize + usize::from(width);
                        for task in start as usize / COLUMNS_PER_TASK..end.div_ceil(COLUMNS_PER_TASK) {
                            part[task].push(slot as u32);
                        }
                        part
                    },
                )
                .collect()
        };
        Self {
            slots,
            weights,
            slots_per_task,
            runs,
            powers,
        }
    }

    fn add_columns(&self, task: usize, output: &mut [K]) {
        let first = task * COLUMNS_PER_TASK;
        if let Some(runs) = &self.runs {
            crate::column_runs::write(runs, &self.weights, first, output, &self.powers);
            return;
        }
        output.fill(K::ZERO);
        for &slot in self.slots_per_task.iter().flat_map(|part| &part[task]) {
            let slot = slot as usize;
            let weight = self.weights[slot];
            if weight == K::ZERO {
                continue;
            }
            let start = self.slots.starts[slot] as usize;
            let width = usize::from(self.slots.widths[slot]);
            let lo = start.max(first);
            let hi = (start + width).min(first + output.len());
            if lo < hi {
                for (value, &scale) in output[lo - first..hi - first]
                    .iter_mut()
                    .zip(&self.powers[lo - start..])
                {
                    *value += weight.scale_base(scale);
                }
            }
        }
    }
}

struct Evaluation<'a> {
    lanes: [K; D],
    r_high: &'a [K],
    public: K,
}

impl<'a> Evaluation<'a> {
    fn new(statement: &Statement<'a>, omega: &[K]) -> Self {
        let (low, r_high) = statement.claim.r.split_at(LANE_VARS);
        let low: [K; D] = equality(low, D).try_into().expect("D lane weights");
        Self {
            lanes: conjugate(&low).map(|weight| weight * omega[KAPPA]),
            r_high,
            public: omega[KAPPA + 1 + statement.claim.eval_a.len()],
        }
    }
}

fn count_weights(bound: u64, lambda: K, challenges: &Challenges) -> Result<Vec<K>, Error> {
    let inverses = Inverses::new(bound, &challenges.taus)?;
    Ok(inverses
        .combine(&challenges.psi)
        .into_iter()
        .map(|weight| -(lambda * weight))
        .collect())
}

pub(crate) struct LaneSource<'a> {
    matrices: Matrices<'a>,
    pub(crate) lanes: [K; D],
    pub(crate) blocks: Vec<K>,
    public: Vec<K>,
    pub(crate) scale: K,
}

impl<'a> LaneSource<'a> {
    pub(crate) fn new(statement: &'a Statement<'a>, challenges: &Challenges, blocks: usize) -> Result<Self, Error> {
        let omega = omega_powers(statement, challenges.omega);
        let matrices = Matrices::new(statement, &omega)?;
        let evaluation = Evaluation::new(statement, &omega);
        Ok(Self {
            matrices,
            lanes: evaluation.lanes,
            blocks: equality(evaluation.r_high, blocks),
            public: powers(challenges.gamma, statement.claim.m_in)
                .into_iter()
                .map(|power| power * evaluation.public)
                .collect(),
            scale: challenges.mu,
        })
    }

    pub(crate) fn columns(&self, task: usize, values: &mut [K]) {
        self.matrices.add_columns(task, values);
    }

    pub(crate) fn element(&self, columns: &[K], key: &[K]) -> [K; D] {
        let columns = conjugate(columns.try_into().expect("D columns"));
        std::array::from_fn(|lane| key[lane] + columns[lane])
    }

    pub(crate) fn projection_windows(&self, form: &[K; D]) -> Option<crate::column_runs::Windows> {
        self.matrices
            .runs
            .as_ref()
            .map(|r| crate::column_runs::windows(r, &conjugate(form), &self.matrices.powers))
    }
    pub(crate) fn project_task(
        &self,
        task: usize,
        output: &mut [K],
        columns: &mut Vec<K>,
        folded: &[K],
        form: &[K; D],
        evaluation: K,
        windows: Option<&crate::column_runs::Windows>,
    ) {
        let start = task * COLUMNS_PER_TASK;
        let blocks = &self.blocks[start / D..];
        let key = &folded[start..][..output.len() * D];
        if let (Some(runs), Some(windows)) = (&self.matrices.runs, windows) {
            crate::column_runs::project(runs, &self.matrices.weights, start, output, windows);
            for ((out, key), &block) in output.iter_mut().zip(key.chunks_exact(D)).zip(blocks) {
                let dot = key
                    .iter()
                    .zip(form)
                    .fold(ProductSum::default(), |s, (&v, &f)| s.add(v, f))
                    .value();
                *out += dot + block * evaluation;
            }
        } else {
            columns.resize(output.len() * D, K::ZERO);
            self.columns(task, columns);
            for (((out, key), columns), &block) in output
                .iter_mut()
                .zip(key.chunks_exact(D))
                .zip(columns.chunks_exact(D))
                .zip(blocks)
            {
                *out = dot(&self.element(columns, key), form) + block * evaluation;
            }
        }
    }

    pub(crate) fn public(&self) -> &[K] {
        &self.public
    }
}

pub(crate) fn count_tail(layout: &Layout, challenges: &Challenges, start: usize) -> Result<Vec<K>, Error> {
    let mut weights = vec![K::ZERO; layout.witness_len - start];
    for (table, (_, _, bound, counts)) in layout.tables().enumerate() {
        let cells = count_weights(bound, challenges.lambda[table], challenges)?;
        weights[counts.offset - start..][..cells.len()].copy_from_slice(&cells);
    }
    Ok(weights)
}

pub(crate) fn table(
    statements: &[Statement<'_>],
    layout: &Layout,
    challenges: &Challenges,
    fold_key: impl FnOnce() -> Vec<K> + Send,
    omit_zero_prefix: bool,
) -> Result<(Vec<K>, Vec<K>), Error> {
    let point = Point::new(challenges.delta);
    let transform = crate::ring::LaneTransform::new(&point);
    let prefix = if omit_zero_prefix {
        layout.cells[0].witness.len()
    } else {
        0
    };
    let prepare = || {
        statements
            .par_iter()
            .zip(&layout.cells)
            .skip(usize::from(omit_zero_prefix))
            .map(|(statement, cells)| {
                let omega = omega_powers(statement, challenges.omega);
                let matrices = Matrices::new(statement, &omega)?;
                let evaluation = Evaluation::new(statement, &omega);
                let blocks = equality(evaluation.r_high, cells.blocks);
                Ok((evaluation, blocks, matrices))
            })
            .collect::<Result<Vec<_>, Error>>()
    };
    let ((prepared, mut table), folded) = rayon::join(
        || rayon::join(prepare, || vec![K::ZERO; layout.witness_len - prefix]),
        fold_key,
    );
    let mut prepared = prepared?.into_iter();
    let mut tables = 0;
    for ((statement, cells), mu) in statements
        .iter()
        .zip(&layout.cells)
        .zip(powers(challenges.mu, statements.len()))
    {
        if cells.witness.offset >= prefix {
            let (evaluation, blocks, matrices) = prepared.next().expect("prepared weights for the claim");
            let start = cells.witness.offset - prefix;
            let witness = &mut table[start..][..cells.blocks * D];
            witness
                .par_chunks_mut(COLUMNS_PER_TASK)
                .enumerate()
                .for_each_init(Vec::new, |columns, (task, output)| {
                    columns.clear();
                    columns.resize(output.len(), K::ZERO);
                    matrices.add_columns(task, columns);
                    let first = task * COLUMNS_PER_TASK;
                    let (key, blocks) = (&folded[first..], &blocks[first / D..]);
                    for (((output, columns), key), &block) in output
                        .chunks_mut(D)
                        .zip(columns.chunks(D))
                        .zip(key.chunks(D))
                        .zip(blocks)
                    {
                        let columns = conjugate(columns.try_into().expect("D columns"));
                        let element: [K; D] =
                            std::array::from_fn(|lane| evaluation.lanes[lane] * block + columns[lane] + key[lane]);
                        for (output, lane) in output.iter_mut().zip(transform.lanes(&element)) {
                            *output = mu * lane;
                        }
                    }
                });
            let mut public = mu * evaluation.public;
            for output in &mut witness[..statement.claim.m_in] {
                *output += public;
                public *= challenges.gamma;
            }
        }
        if let Some((bound, counts)) = cells.table {
            let weights = count_weights(bound, challenges.lambda[tables], challenges)?;
            table[counts.offset - prefix..][..weights.len()].copy_from_slice(&weights);
            tables += 1;
        }
    }
    Ok((table, folded))
}

struct MatrixAt<'a> {
    coefficients: &'a [K],
    lanes: [K; D],
    blocks: EqualityWeights,
    value: K,
}

impl MatrixRowSink for MatrixAt<'_> {
    fn push_run(&mut self, _: usize, matrix: usize, run: GeometricRowRun<F>) -> Result<(), PiCcsError> {
        run.for_each_term(|_, column, coefficient| {
            self.value += (self.lanes[column % D] * self.blocks.at(column / D) * self.coefficients[matrix])
                .scale_base(coefficient);
        });
        Ok(())
    }

    fn finish_matrix_row(&mut self, _: usize, _: usize) -> Result<ControlFlow<()>, PiCcsError> {
        Ok(ControlFlow::Continue(()))
    }
}

pub(crate) fn first_slice_at(
    statement: &Statement<'_>,
    challenges: &Challenges,
    folded: &[K],
    rho: &[K],
) -> Result<(K, K), Error> {
    let (lanes, block_point) = rho.split_at(LANE_VARS);
    let lanes: [K; D] = equality(lanes, D).try_into().expect("D lane weights");
    let form = Point::new(challenges.delta).lanes(&lanes);
    let block_count = statement.blocks();
    let uses = Uses {
        form,
        claims: vec![Use {
            coefficient: K::ONE,
            point: block_point.to_vec(),
            blocks: block_count,
        }],
    };
    let omega = omega_powers(statement, challenges.omega);
    let evaluation = Evaluation::new(statement, &omega);
    let key = key_part(&form, &equality(block_point, block_count), folded);
    let pad = dot(&form, &evaluation.lanes) * prefix_equality(block_point, block_count, evaluation.r_high);
    let public = evaluation.public * public::weight(rho, statement.claim.m_in, challenges.gamma);
    let matrix = if statement
        .claim
        .r
        .iter()
        .all(|&coordinate| coordinate == K::ZERO)
    {
        let mut sink = MatrixAt {
            coefficients: &omega[KAPPA + 1..][..statement.claim.eval_a.len()],
            lanes: conjugate(&form),
            blocks: EqualityWeights::new(block_point),
            value: K::ZERO,
        };
        let rows = matrix::factored(statement.rows)?;
        rows.visit_rows(0..1, &mut sink)?;
        sink.value
    } else {
        matrix_part(std::slice::from_ref(statement), challenges, &uses)?
    };
    Ok((key + pad + public + matrix, key))
}

pub(crate) struct Uses {
    pub(crate) form: [K; D],
    pub(crate) claims: Vec<Use>,
}

pub(crate) struct Use {
    pub(crate) coefficient: K,
    pub(crate) point: Vec<K>,
    pub(crate) blocks: usize,
}

fn copy_point(xs: &[K]) -> Vec<K> {
    let mut point = Vec::with_capacity(xs.len());
    while point.len() < xs.len() {
        point.push(xs[point.len()]);
    }
    point
}

fn claim_uses(rho: &[K], cells: &[Cells], mu: K) -> Vec<Use> {
    let mut out = Vec::with_capacity(cells.len());
    let mu = Word::from_coordinate(mu);
    let mut power = Word::ONE;
    while out.len() < cells.len() {
        let cell = cells[out.len()];
        let selector = Word::from_coordinate(cell.witness.selector(rho));
        out.push(Use {
            coefficient: power.mul(selector).coordinate(),
            point: copy_point(&rho[LANE_VARS..cell.witness.vars]),
            blocks: cell.blocks,
        });
        power = power.mul(mu);
    }
    out
}

impl Uses {
    pub(crate) fn new(layout: &Layout, challenges: &Challenges, rho: &[K]) -> Self {
        Self {
            form: prefix::lane_form(challenges.delta, &rho[..LANE_VARS]),
            claims: claim_uses(rho, &layout.cells, challenges.mu),
        }
    }
}

pub(crate) fn key_part(form: &[K; D], blocks: &[K], folded: &[K]) -> K {
    folded
        .par_chunks(D)
        .zip(blocks)
        .map(|(key, &block)| {
            let lane_sum = key
                .iter()
                .zip(form)
                .fold(ProductSum::default(), |sum, (&key, &form)| sum.add(form, key));
            block * lane_sum.value()
        })
        .sum()
}

pub(crate) fn matrix_part(statements: &[Statement<'_>], challenges: &Challenges, uses: &Uses) -> Result<K, Error> {
    let groups = matrix::groups(statements, uses);
    matrix::sum(statements, uses, challenges, &groups, 0, Word::ZERO)
}

struct RowTable {
    low: Vec<Word>,
    high: Vec<Word>,
    bits: usize,
}

impl RowTable {
    fn half(point: &[K], scale: Word) -> Vec<Word> {
        let count = 1usize << (point.len() as u32);
        let mut table = Vec::with_capacity(count);
        counts::equalities(point, point.len(), count, scale, &mut table);
        table
    }

    fn new(term: &matrix::Term) -> Self {
        let bits = term.point.len() / 2;
        let (low, high) = term.point.split_at(bits);
        Self {
            low: Self::half(low, Word::ONE),
            high: Self::half(high, Word::from_coordinate(term.coefficient)),
            bits,
        }
    }
}

struct RowWeights(Vec<RowTable>);

impl RowWeights {
    fn from_terms(terms: &[matrix::Term]) -> Self {
        let mut tables = Vec::with_capacity(terms.len());
        while tables.len() < terms.len() {
            tables.push(RowTable::new(&terms[tables.len()]));
        }
        Self(tables)
    }

    fn at(&self, row: usize) -> K {
        let mut i = 0;
        let mut sum = ProductSum::default();
        while i < self.0.len() {
            let table = &self.0[i];
            let low = table.low[row & ((1usize << (table.bits as u32)) - 1)];
            let high = table.high[row >> (table.bits as u32)];
            sum = sum.add(low.coordinate(), high.coordinate());
            i += 1;
        }
        sum.value()
    }
}

pub(crate) fn slot_values(slots: FactoredSlots<'_>, blocks: &[K], form: &[K; D]) -> Vec<K> {
    let windows = slot_windows(slots.widths, slots.ratio, form);
    map_slots(slots.starts, slots.widths, |start, width| {
        slot_value(start, width, blocks, &windows)
    })
}

fn map_slots(starts: &[u32], widths: &[u8], at: impl Fn(u32, u8) -> K) -> Vec<K> {
    let count = starts.len().min(widths.len());
    let mut values = Vec::with_capacity(count);
    while values.len() < count {
        let i = values.len();
        values.push(at(starts[i], widths[i]));
    }
    values
}

fn slot_windows(widths: &[u8], ratio: F, form: &[K; D]) -> Vec<Vec<[K; D]>> {
    let mut widest = 0;
    let mut i = 0;
    while i < widths.len() {
        widest = widest.max(widths[i]);
        i += 1;
    }
    make_windows(widest, ratio, form)
}

fn make_windows(widest: u8, ratio: F, form: &[K; D]) -> Vec<Vec<[K; D]>> {
    let mut windows: Vec<Vec<[K; D]>> = Vec::with_capacity(usize::from(widest) + 1);
    windows.push(Vec::new());
    let mut power = F::new(1);
    let mut k = 0;
    while k < usize::from(widest) {
        let next = next_window(&windows[k], form, power, k);
        windows.push(next);
        power = power.mul(ratio);
        k += 1;
    }
    windows
}

fn next_window(previous: &[[K; D]], form: &[K; D], power: F, k: usize) -> Vec<[K; D]> {
    let count = k.div_ceil(D) + 1;
    let mut window = Vec::with_capacity(count);
    while window.len() < count {
        let t = window.len();
        let row = if t < previous.len() {
            previous[t]
        } else {
            [K::new([F::new(0); 2]); D]
        };
        window.push(row);
    }
    advance_window(&mut window, form, power, k);
    window
}

fn advance_window(window: &mut [[K; D]], form: &[K; D], power: F, k: usize) {
    let mut lane = 0;
    while lane < D {
        let column = k + lane;
        window[column / D][lane] = extend_cell(window[column / D][lane], form[column % D], power);
        lane += 1;
    }
}

fn extend_cell(previous: K, form: K, power: F) -> K {
    let [a, b] = neo_math::field::coefficients(previous);
    let [x, y] = neo_math::field::coefficients(form);
    K::new([a + x * power, b + y * power])
}

fn slot_value(start: u32, width: u8, blocks: &[K], windows: &[Vec<[K; D]>]) -> K {
    let block = start as usize / D;
    let lane = start as usize % D;
    let width = usize::from(width);
    let window = &windows[width];
    let blocks = &blocks[block..];
    let count = (lane + width)
        .div_ceil(D)
        .min(window.len())
        .min(blocks.len());
    let mut total = ProductSum::default();
    let mut t = 0;
    while t < count {
        total = total.add(blocks[t], window[t][lane]);
        t += 1;
    }
    total.value()
}

fn closed_counts(
    counts: crate::layout::CellSlice,
    bound: u64,
    lambda: K,
    challenges: &Challenges,
    rho: &[K],
) -> Result<K, Error> {
    counts::evaluate(counts, bound, lambda, challenges, rho)
}

fn closed_row(
    statements: &[Statement<'_>],
    layout: &Layout,
    challenges: &Challenges,
    uses: &Uses,
    rho: &[K],
    i: usize,
    tables: usize,
    mut total: crate::akita::requests::Word,
) -> Result<(crate::akita::requests::Word, usize), Error> {
    use crate::akita::requests::Word;
    let statement = &statements[i];
    let cells = &layout.cells[i];
    let claim = &uses.claims[i];
    let ce = statement.claim();
    let omega = Word::from_coordinate(challenges.omega);
    let pad = padding::value(&uses.form, &claim.point, claim.blocks, &ce.r, omega);
    let public = public::weight(&rho[..cells.witness.vars], ce.m_in, challenges.gamma);
    let public = omega
        .pow(KAPPA as u128 + 1 + ce.eval_a.len() as u128)
        .mul(Word::from_coordinate(public));
    total = total.add(Word::from_coordinate(claim.coefficient).mul(pad.add(public)));
    if let Some((bound, counts)) = cells.table {
        let term = closed_counts(counts, bound, challenges.lambda[tables], challenges, rho)?;
        total = total.add(Word::from_coordinate(term));
        return Ok((total, tables + 1));
    }
    Ok((total, tables))
}

fn closed_sum(
    statements: &[Statement<'_>],
    layout: &Layout,
    challenges: &Challenges,
    uses: &Uses,
    rho: &[K],
    i: usize,
    tables: usize,
    total: crate::akita::requests::Word,
) -> Result<K, Error> {
    if i == statements.len() || i == layout.cells.len() || i == uses.claims.len() {
        return Ok(total.coordinate());
    }
    let (total, tables) = closed_row(statements, layout, challenges, uses, rho, i, tables, total)?;
    closed_sum(statements, layout, challenges, uses, rho, i + 1, tables, total)
}

pub(crate) fn closed_part(
    statements: &[Statement<'_>],
    layout: &Layout,
    challenges: &Challenges,
    uses: &Uses,
    rho: &[K],
) -> Result<K, Error> {
    closed_sum(
        statements,
        layout,
        challenges,
        uses,
        rho,
        0,
        0,
        crate::akita::requests::Word::ZERO,
    )
}

#[cfg(test)]
#[path = "../tests/unit/weights.rs"]
mod tests;
