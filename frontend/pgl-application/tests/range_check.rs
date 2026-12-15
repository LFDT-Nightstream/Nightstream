//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-application/tests/range_check.rs`
//! (Apache-2.0; see `NOTICE`).

use pgl_application::ccs::check_ccs_rowwise_zero;
use pgl_application::FieldOps;
use pgl_application::F;
use pgl_application::{
    range_checked_variable_widths, ColumnFamilySpec, ColumnWidth, R1csBuilder, RangeCheckAssignmentError,
    RangeCheckBitFamily, RangeCheckLayout,
};

const ONE: usize = 0;
const BYTE: usize = 1;
const WORD: usize = 2;
const TWO_BITS: usize = 3;
const FIELD: usize = 4;
const BASE_WIDTH: usize = 5;

fn range_layout() -> RangeCheckLayout {
    RangeCheckLayout::new(
        [
            ColumnFamilySpec {
                region: "base",
                start: ONE,
                len: 1,
                name: "ONE".into(),
                role: "constant one",
                width: ColumnWidth::Boolean,
            },
            ColumnFamilySpec {
                region: "base",
                start: BYTE,
                len: 1,
                name: "BYTE".into(),
                role: "byte value",
                width: ColumnWidth::Byte,
            },
            ColumnFamilySpec {
                region: "base",
                start: WORD,
                len: 1,
                name: "WORD".into(),
                role: "32-bit word",
                width: ColumnWidth::U32,
            },
            ColumnFamilySpec {
                region: "base",
                start: TWO_BITS,
                len: 1,
                name: "TWO_BITS".into(),
                role: "two-bit value",
                width: ColumnWidth::Bits(2),
            },
            ColumnFamilySpec {
                region: "base",
                start: FIELD,
                len: 1,
                name: "FIELD".into(),
                role: "unrestricted field value",
                width: ColumnWidth::Field,
            },
        ],
        RangeCheckBitFamily {
            region: "range_bits",
            name: "RANGE_BITS",
            role: "explicit decomposition bits",
        },
    )
    .expect("valid range-check layout")
}

#[test]
fn range_check_layout_allocates_and_assigns_explicit_bits() {
    let layout = range_layout();
    assert_eq!(layout.base_column_count(), BASE_WIDTH);
    assert_eq!(layout.bit_columns(), BASE_WIDTH..BASE_WIDTH + 42);
    assert_eq!(layout.bit_columns_for(ONE), None);
    assert_eq!(layout.bit_columns_for(BYTE), Some(BASE_WIDTH..BASE_WIDTH + 8));
    assert_eq!(layout.bit_columns_for(WORD), Some(BASE_WIDTH + 8..BASE_WIDTH + 40));
    assert_eq!(layout.bit_columns_for(TWO_BITS), Some(BASE_WIDTH + 40..BASE_WIDTH + 42));
    assert_eq!(layout.bit_columns_for(FIELD), None);
    assert_eq!(layout.bit_columns_for(layout.column_count()), None);

    let bit_family = layout
        .columns()
        .family_for_column(BASE_WIDTH)
        .expect("generated bits must belong to the completed registry");
    assert_eq!(bit_family.region, "range_bits");
    assert_eq!(bit_family.width, ColumnWidth::Boolean);
    assert_eq!(
        range_checked_variable_widths(layout.columns()),
        [1, 8, 32, 2, 64]
            .into_iter()
            .chain([1; 42])
            .collect::<Vec<_>>()
    );

    let mut witness = vec![
        F::ONE,
        F::from_u64(0xa5),
        F::from_u64(0x89ab_cdef),
        F::from_u64(3),
        -F::ONE,
    ];
    layout
        .assign_bits(&mut witness)
        .expect("base witness must extend");
    assert_eq!(witness.len(), layout.column_count());
    for (index, bit) in layout.bit_columns_for(BYTE).unwrap().enumerate() {
        assert_eq!(witness[bit], F::from_u64((0xa5 >> index) & 1));
    }
    for (index, bit) in layout.bit_columns_for(WORD).unwrap().enumerate() {
        assert_eq!(witness[bit], F::from_u64((0x89ab_cdef >> index) & 1));
    }
    let two_bits = layout.bit_columns_for(TWO_BITS).unwrap();
    assert_eq!(witness[two_bits.start], F::ONE);
    assert_eq!(witness[two_bits.start + 1], F::ONE);
}

#[test]
fn range_check_constraints_accept_valid_values_and_reject_overflow() {
    let layout = range_layout();
    let mut builder = R1csBuilder::new(1, ONE).unwrap();
    layout.push_constraints(
        &mut builder.tagged(pgl_application::ConstraintTag::new("range checks", "test")),
        "range check",
    );
    let relation = builder.build(layout.columns()).unwrap();
    let rebuilt = R1csBuilder::from_relation(&relation)
        .build(layout.columns())
        .unwrap();
    let occurrences = rebuilt.catalog().gadget_occurrences();
    assert_eq!(occurrences.len(), 3);
    let mut first_row = 1;
    for (occurrence, column) in occurrences.iter().zip([BYTE, WORD, TWO_BITS]) {
        let bits = layout.bit_columns_for(column).unwrap();
        let end = first_row + bits.len() + 1;
        assert_eq!(
            occurrence.descriptor(),
            &pgl_application::GadgetDescriptor::RangeCheck { column, bits }
        );
        assert_eq!(occurrence.row_range(), &(first_row..end));
        first_row = end;
    }

    let mut witness = vec![
        F::ONE,
        F::from_u64(u8::MAX.into()),
        F::from_u64(u32::MAX.into()),
        F::from_u64(3),
        -F::ONE,
    ];
    layout.assign_bits(&mut witness).unwrap();
    check_ccs_rowwise_zero(relation.structure(), &witness[..1], &witness[1..])
        .expect("valid declared widths must satisfy the generated rows");

    witness[BYTE] = F::from_u64(1 << 8);
    layout.assign_bits(&mut witness).unwrap();
    check_ccs_rowwise_zero(relation.structure(), &witness[..1], &witness[1..])
        .expect_err("a byte overflow must fail recomposition");

    witness[BYTE] = F::from_u64(u8::MAX.into());
    witness[TWO_BITS] = F::from_u64(4);
    layout.assign_bits(&mut witness).unwrap();
    check_ccs_rowwise_zero(relation.structure(), &witness[..1], &witness[1..])
        .expect_err("a two-bit overflow must fail recomposition");

    assert_eq!(
        layout.assign_bits(&mut vec![F::ZERO; 2]).unwrap_err(),
        RangeCheckAssignmentError::WitnessWidth {
            base: BASE_WIDTH,
            range_checked: BASE_WIDTH + 42,
            actual: 2,
        }
    );
}

#[test]
fn proof_obligations_skip_explicit_checks_without_narrowing_the_representation() {
    pgl_application::define_column_region! {
        region: "obligations",
        start: 0,
        width: WIDTH,
        families: FAMILIES,
        indices:,
        columns: [
            CONSTANT: Boolean => "constant one",
            IMPLIED: (Implied(32)) => "bound proved elsewhere",
            REPAIRABLE: [(Repairable(32)); 2] => "equivalent bounded advice",
            IMPLIED_BIT: (Implied(1)) => "Boolean bound proved elsewhere",
            MEMORY: MemoryRepairable => "bound requires checked memory events",
        ]
    }
    let layout = RangeCheckLayout::new(
        FAMILIES.iter().cloned(),
        RangeCheckBitFamily {
            region: "bits",
            name: "BITS",
            role: "explicit bits",
        },
    )
    .unwrap();
    assert!(layout.bit_columns().is_empty());
    assert_eq!(
        range_checked_variable_widths(layout.columns()),
        vec![1, 64, 64, 64, 64, 64]
    );
    assert!(!FAMILIES[3].width.is_boolean());
    let mut builder = R1csBuilder::new(1, CONSTANT).unwrap();
    layout.push_constraints(
        &mut builder.tagged(pgl_application::ConstraintTag::new("ranges", "test")),
        "test",
    );
    let relation = builder.build(layout.columns()).unwrap();
    assert_eq!(
        relation.catalog().len(),
        1,
        "only the Boolean row of CONSTANT; annotations carry obligations and emit no rows"
    );
}
