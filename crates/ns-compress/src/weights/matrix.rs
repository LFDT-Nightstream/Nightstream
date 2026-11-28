use neo_math::{D, K};
use neo_reductions::superneo_eval::FactoredRows;

use super::{copy_point, equality, omega_powers, slot_values, Challenges, RowWeights, Use, Uses, KAPPA};
use crate::akita::requests::Word;
use crate::ring::conjugate;
use crate::{Error, PhysicalRows, Statement, StatementRows};

pub(super) struct Term {
    pub(super) coefficient: K,
    pub(super) point: Vec<K>,
}

pub(super) struct Group {
    pub(super) first: usize,
    pub(super) terms: Vec<Term>,
}

fn same_address(left: PhysicalRows<'_>, right: PhysicalRows<'_>) -> bool {
    std::ptr::addr_eq(left.0, right.0)
}

fn same_rows(left: StatementRows<'_>, right: StatementRows<'_>) -> bool {
    left.index == right.index && same_address(left.physical, right.physical)
}

fn same_point(left: &[K], right: &[K]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut i = 0;
    while i < left.len() {
        if !Word::from_coordinate(left[i]).agrees(Word::from_coordinate(right[i])) {
            return false;
        }
        i += 1;
    }
    true
}

fn same(left: &Statement<'_>, left_use: &Use, right: &Statement<'_>, right_use: &Use) -> bool {
    same_rows(left.rows, right.rows) && same_point(&left_use.point, &right_use.point)
}

fn locate(statements: &[Statement<'_>], uses: &Uses, groups: &[Group], row: usize, g: usize) -> usize {
    if g == groups.len() {
        return g;
    }
    let first = groups[g].first;
    if same(
        &statements[first],
        &uses.claims[first],
        &statements[row],
        &uses.claims[row],
    ) {
        return g;
    }
    locate(statements, uses, groups, row, g + 1)
}

fn term(statement: &Statement<'_>, claim: &Use) -> Term {
    Term {
        coefficient: claim.coefficient,
        point: copy_point(&statement.claim().r),
    }
}

fn collect(statements: &[Statement<'_>], uses: &Uses, mut groups: Vec<Group>, row: usize) -> Vec<Group> {
    if row == statements.len() || row == uses.claims.len() {
        return groups;
    }
    let g = locate(statements, uses, &groups, row, 0);
    let term = term(&statements[row], &uses.claims[row]);
    if g == groups.len() {
        groups.push(Group {
            first: row,
            terms: Vec::new(),
        });
    }
    groups[g].terms.push(term);
    collect(statements, uses, groups, row + 1)
}

pub(super) fn groups(statements: &[Statement<'_>], uses: &Uses) -> Vec<Group> {
    collect(statements, uses, Vec::new(), 0)
}

pub(super) fn sum(
    statements: &[Statement<'_>],
    uses: &Uses,
    ch: &Challenges,
    groups: &[Group],
    g: usize,
    total: Word,
) -> Result<K, Error> {
    if g == groups.len() {
        return Ok(total.coordinate());
    }
    let group = &groups[g];
    let first = group.first;
    let value = sum_rows(&statements[first], &uses.claims[first], ch, &uses.form, &group.terms)?;
    sum(
        statements,
        uses,
        ch,
        groups,
        g + 1,
        total.add(Word::from_coordinate(value)),
    )
}

pub(super) fn sum_rows(
    statement: &Statement<'_>,
    claim: &Use,
    challenges: &Challenges,
    form: &[K; D],
    terms: &[Term],
) -> Result<K, Error> {
    let rows = factored(statement.rows)?;
    let omega = omega_powers(statement, challenges.omega);
    let omega = &omega[KAPPA + 1..][..statement.claim.eval_a.len()];
    let slots = slot_values(rows.slots(), &equality(&claim.point, claim.blocks), &conjugate(form));
    let weights = RowWeights::from_terms(terms);
    Ok(weighted_sum(rows, &weights, omega, &slots))
}

pub(super) fn factored(rows: StatementRows<'_>) -> Result<FactoredRows<'_>, Error> {
    match rows.factored {
        Some(stored) => Ok(stored),
        None => rows.physical.factored(),
    }
}

const CHUNK_ROWS: usize = 4096;

fn chunk_sum(count: usize, chunk: usize, product: impl Fn(usize) -> Word) -> Word {
    let mut row = chunk * CHUNK_ROWS;
    let end = count.min(row.saturating_add(CHUNK_ROWS));
    let mut total = Word::ZERO;
    while row < end {
        total = total.add(product(row));
        row += 1;
    }
    total
}

fn map_reduce(
    count: usize,
    visit: impl Fn(usize) -> Word,
    identity: impl Fn() -> Word,
    merge: impl Fn(Word, Word) -> Word,
) -> Word {
    let mut total = identity();
    let mut chunk = 0;
    while chunk < count {
        total = merge(total, visit(chunk));
        chunk += 1;
    }
    total
}

fn sum_chunks(count: usize, product: impl Fn(usize) -> Word) -> Word {
    map_reduce(
        count.div_ceil(CHUNK_ROWS),
        |chunk| chunk_sum(count, chunk, &product),
        || Word::ZERO,
        |left, right| left.add(right),
    )
}

fn weighted_sum(rows: FactoredRows<'_>, weights: &RowWeights, omega: &[K], slots: &[K]) -> K {
    sum_chunks(rows.shape().rows, move |row| {
        Word::from_coordinate(weights.at(row)).mul(Word::from_coordinate(rows.weighted_row(row, omega, slots)))
    })
    .coordinate()
}
