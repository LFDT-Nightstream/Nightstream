//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-wasm/src/operations/r1cs/builder.rs`
//! (Apache-2.0; see `NOTICE`).

use crate::operations::r1cs::OperationRelation;
use crate::operations::OPERATIONS_REGION;
use crate::tagged_r1cs_builder::{WasmConstraintScope, WasmConstraintTag};
use pgl_application::FieldOps;
use pgl_application::F;
use pgl_application::{
    AuxiliaryBuilder, AuxiliaryLayout, ColumnFamilySpec, ColumnRegistry, ColumnWidth, ConstraintTag, R1csBuilder,
};
pub(super) use pgl_application::{ColumnId, LinearExpression as Lc};

pub(super) struct CircuitBuilder {
    allocation: AuxiliaryBuilder,
    rows: R1csBuilder<WasmConstraintScope>,
    tag: WasmConstraintTag,
    scope: &'static str,
    next_family: usize,
    bit_groups: Vec<Vec<ColumnFamilySpec>>,
}

impl CircuitBuilder {
    pub(super) fn new(base: &OperationRelation) -> Self {
        Self {
            allocation: AuxiliaryBuilder::new(base.columns()),
            rows: R1csBuilder::from_relation(base.r1cs()),
            tag: ConstraintTag::new(OPERATIONS_REGION, WasmConstraintScope::Always),
            scope: OPERATIONS_REGION,
            next_family: 0,
            bit_groups: Vec::new(),
        }
    }

    pub(super) fn section(&mut self, name: &'static str, operations: Vec<crate::WasmOpcode>) {
        self.scope = name;
        self.next_family = 0;
        self.tag = ConstraintTag::new(name, WasmConstraintScope::Opcodes(operations.into_boxed_slice()));
    }

    pub(super) fn position(&mut self) -> (usize, usize) {
        (
            self.allocation.column_count(),
            self.rows.tagged(self.tag.clone()).next_row_index(),
        )
    }

    pub(super) fn one(&self) -> Lc {
        Lc::var(self.rows.const_one_column())
    }

    fn family_name(&mut self, role: &'static str) -> String {
        let name = format!("{OPERATIONS_REGION}.{}.{}[{}]", self.scope, role, self.next_family);
        self.next_family += 1;
        name
    }

    pub(super) fn allocate(
        &mut self,
        role: &'static str,
        width: ColumnWidth,
        len: usize,
        assign: impl Fn(&[F], &mut [F]) -> Result<(), String> + Send + Sync + 'static,
    ) -> Vec<ColumnId> {
        let name = self.family_name(role);
        self.allocation
            .allocate(OPERATIONS_REGION, name, role, width, len, assign)
            .expect("operation family has a bounded, nonzero size")
            .map(ColumnId)
            .collect()
    }

    pub(super) fn alloc_bit_group<T>(
        &mut self,
        define: impl FnOnce(&mut dyn FnMut(&'static str, usize) -> Vec<ColumnId>) -> T,
        assign: impl Fn(&[F], &mut [F]) -> Result<(), String> + Send + Sync + 'static,
    ) -> T {
        let mut families = Vec::new();
        let mut start = self.allocation.column_count();
        let columns = define(&mut |role, len| {
            assert!((1..=64).contains(&len));
            let family = ColumnFamilySpec {
                region: OPERATIONS_REGION,
                name: self.family_name(role).into(),
                role,
                width: ColumnWidth::Boolean,
                start,
                len,
            };
            let bits = (start..family.end()).map(ColumnId).collect::<Vec<_>>();
            self.enforce_boolean(&bits);
            start = family.end();
            families.push(family);
            bits
        });
        let first = &families[0];
        self.allocation
            .allocate(
                first.region,
                first.name.clone(),
                first.role,
                first.width,
                start - first.start,
                assign,
            )
            .expect("operation family has a bounded, nonzero size");
        self.bit_groups.push(families);
        columns
    }

    pub(super) fn alloc_bits(
        &mut self,
        role: &'static str,
        width: usize,
        value: impl Fn(&[F]) -> Result<u64, String> + Send + Sync + 'static,
    ) -> Vec<ColumnId> {
        assert!((1..=64).contains(&width));
        let columns = self.allocate(role, ColumnWidth::Boolean, width, move |input, output| {
            write_bits(value(input)?, output);
            Ok(())
        });
        self.enforce_boolean(&columns);
        columns
    }

    fn enforce_boolean(&mut self, columns: &[ColumnId]) {
        for &column in columns {
            self.push_row(Lc::var(column), Lc::var(column).minus(&self.one()), Lc::zero());
        }
    }

    pub(super) fn alloc_bit(
        &mut self,
        role: &'static str,
        value: impl Fn(&[F]) -> Result<bool, String> + Send + Sync + 'static,
    ) -> ColumnId {
        self.alloc_bits(role, 1, move |z| value(z).map(u64::from))[0]
    }

    pub(super) fn alloc_product(&mut self, left: &Lc, right: &Lc) -> ColumnId {
        self.product(left, right, ColumnWidth::Boolean)
    }

    fn product(&mut self, left: &Lc, right: &Lc, width: ColumnWidth) -> ColumnId {
        let (l, r) = (left.clone(), right.clone());
        let column = self.allocate("product", width, 1, move |z, output| {
            output[0] = l.evaluate(z) * r.evaluate(z);
            Ok(())
        })[0];
        self.push_row(left.clone(), right.clone(), Lc::var(column));
        column
    }

    pub(super) fn alloc_xor(&mut self, left: &Lc, right: &Lc) -> Result<ColumnId, String> {
        let (l, r) = (left.clone(), right.clone());
        let column = self.alloc_bit("xor", move |z| Ok(eval_bit(z, &l)? ^ eval_bit(z, &r)?));
        self.push_row(
            left.clone(),
            right.clone(),
            left.clone()
                .plus(right)
                .minus(&Lc::var(column))
                .scaled(F::from_u64(2).inverse()),
        );
        Ok(column)
    }

    pub(super) fn enforce_bits_zero_when(&mut self, gate: &Lc, bits: &[ColumnId]) {
        for chunk in bits.chunks(32) {
            self.enforce_zero_when(gate, &Lc::from_bits(chunk));
        }
    }

    pub(super) fn enforce_equal_when(&mut self, gate: &Lc, left: &Lc, right: &Lc) {
        self.push_row(gate.clone(), left.clone().minus(right), Lc::zero());
    }
    pub(super) fn enforce_zero_when(&mut self, gate: &Lc, value: &Lc) {
        self.push_row(gate.clone(), value.clone(), Lc::zero());
    }
    pub(super) fn enforce_linear_zero(&mut self, value: Lc) {
        self.push_row(value, self.one(), Lc::zero());
    }
    pub(super) fn push_row(&mut self, left: Lc, right: Lc, output: Lc) {
        self.rows
            .tagged(self.tag.clone())
            .push_row(left.terms, right.terms, output.terms);
    }
    pub(super) fn finish(self) -> Result<(OperationRelation, AuxiliaryLayout), String> {
        let layout = self.allocation.finish().map_err(|e| e.to_string())?;
        let mut families = layout.columns().families().to_vec();
        for group in self.bit_groups.into_iter().rev() {
            let index = families.partition_point(|family| family.start < group[0].start);
            families.splice(index..=index, group);
        }
        let columns = ColumnRegistry::new(families).map_err(|e| e.to_string())?;
        let relation = self.rows.build(&columns).map_err(|e| e.to_string())?;
        let relation = OperationRelation::new(relation, columns).map_err(|e| e.to_string())?;
        Ok((relation, layout))
    }
}

pub(super) fn write_bits(value: u64, output: &mut [F]) {
    for (bit, output) in output.iter_mut().enumerate() {
        *output = F::from_u64((value >> bit) & 1);
    }
}

pub(super) fn selector_lc(selectors: &[ColumnId]) -> Lc {
    Lc {
        terms: selectors.iter().map(|&column| (column.0, F::ONE)).collect(),
    }
}

pub(super) fn eval_bit(z: &[F], lc: &Lc) -> Result<bool, String> {
    match lc.evaluate(z).as_canonical_u64() {
        0 => Ok(false),
        1 => Ok(true),
        value => Err(format!("operation expected Boolean expression, got {value}")),
    }
}

pub(super) fn bits_u64(z: &[F], bits: &[ColumnId]) -> Result<u64, String> {
    bits.iter()
        .enumerate()
        .try_fold(0, |value, (bit, &column)| {
            Ok(value | (u64::from(eval_bit(z, &Lc::var(column))?) << bit))
        })
}
