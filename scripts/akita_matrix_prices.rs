// Akita (2026/1983), Remark 10.50 and decisions/wasm-classical-security.md.
use akita_config::{proof_optimized::fp64::QuarticDense, RecursiveCommitmentConfig, TrustedScheduleCatalog};
use akita_params::{
    ChunkedWitnessCfg, FoldSchedule, ScheduleSisBound, ScheduleSisOccurrence, ScheduleSisRole, SisModulusProfileId,
};
use akita_sis_estimator::{
    estimate, scalar_sis_from_ring_euclidean, scalar_sis_from_ring_wide, Adps16Mode, CostValue, EstimateConfig,
    ReductionCostModel,
};
use std::{collections::HashMap, error::Error, fs};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn price(view: &ScheduleSisOccurrence, rank: u32, stop_bits: u32) -> Result<(&'static str, f64)> {
    let modulus = view.modulus_profile.into();
    let dimension = view.ring_dimension.try_into()?;
    let width = view.input_width.try_into()?;
    let (params, mut config) = match view.bound {
        ScheduleSisBound::Linf(bound) => {
            let mut config = EstimateConfig::akita_infinity_table();
            config.proven_pruned_target_log2_rop = Some(f64::from(stop_bits));
            (
                scalar_sis_from_ring_wide(modulus, dimension, rank, width, bound.try_into()?)?,
                config,
            )
        }
        ScheduleSisBound::L2Squared(bound) => (
            scalar_sis_from_ring_euclidean(modulus, dimension, rank, width, bound)?,
            EstimateConfig::akita_euclidean_table(),
        ),
    };
    config.red_cost_model = ReductionCostModel::Adps16 {
        mode: Adps16Mode::Classical,
    };
    match estimate(&params, &config)?.rop {
        CostValue::Finite(x) if x.log2.is_finite() => Ok(("finite", x.log2)),
        CostValue::ProvenAboveTarget(x) if x.log2.is_finite() && x.log2 >= f64::from(stop_bits) => {
            Ok(("lower_bound", x.log2))
        }
        other => Err(format!("unsupported price at {:?}, rank {rank}: {other:?}", view.location).into()),
    }
}

fn checkpoint_tree(schedule: &FoldSchedule) -> Result<u128> {
    let root_claims: usize = schedule
        .root
        .params
        .groups()
        .iter()
        .map(|g| g.profile.group.num_polynomials())
        .sum();
    let root_batch = if root_claims > 1 { 2 } else { 1 };
    let mut tree = root_batch * (1 + schedule.terminal.blocks.live_blocks as u128);
    for fold in std::iter::once(&schedule.root).chain(&schedule.recursive_folds) {
        let coordinates: u128 = fold
            .params
            .groups()
            .iter()
            .map(|group| group.num_live_blocks() as u128 * group.profile.group.num_polynomials() as u128)
            .sum();
        tree = tree
            .checked_mul(2 * (1 + coordinates))
            .ok_or("checkpoint tree overflow")?;
    }
    Ok(tree)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [catalog_path, target] = args.as_slice() else {
        return Err("supply key30.aks and a whole-bit search target".into());
    };
    let stop_bits: u32 = target.parse()?;
    let bytes = fs::read(catalog_path)?;
    let catalog = TrustedScheduleCatalog::<RecursiveCommitmentConfig<QuarticDense>>::from_artifact_bytes(
        &bytes,
        ChunkedWitnessCfg::default_non_chunked(),
    )?;
    let mut prices = HashMap::new();
    let mut witness_sizes = Vec::new();
    println!("row_digest\twitness_vars\tindex\tlocation\trole\tmodulus\tnorm\tbound\tdimension\twidth\tcurrent_rank\trank\tcost_kind\tbits\ttree\tview_count");
    for row in catalog.rows() {
        let profiles = row.profiles();
        let [key, witness_profile] = profiles.precommitteds.as_slice() else {
            return Err("expected key and witness root groups".into());
        };
        let witness = witness_profile.group.num_vars();
        if key.group.num_vars() != 30
            || profiles.final_group.group.num_vars() != 26
            || ![key, witness_profile, &profiles.final_group]
                .iter()
                .all(|g| g.group.num_polynomials() == 1)
        {
            return Err("expected single-polynomial key30 groups with 30 key and 26 final variables".into());
        }
        witness_sizes.push(witness);
        let digest = row
            .selection()
            .row_digest
            .as_bytes()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        let occurrences = row.schedule().sis_occurrences()?;
        let tree = checkpoint_tree(row.schedule())?;
        let view_count = occurrences.len();
        for (index, view) in occurrences.iter().enumerate() {
            if view.modulus_profile != SisModulusProfileId::Q64Offset59 {
                return Err("expected Nightstream modulus".into());
            }
            let (norm, bound) = match view.bound {
                ScheduleSisBound::Linf(bound) => ("linf", bound),
                ScheduleSisBound::L2Squared(bound) => ("l2sq", bound),
            };
            let mut rank = u32::try_from(view.output_rank)?;
            loop {
                let key = (view.ring_dimension, view.input_width, norm, bound, rank);
                let (kind, bits) = *match prices.entry(key) {
                    std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::hash_map::Entry::Vacant(entry) => entry.insert(price(view, rank, stop_bits)?),
                };
                println!("{digest}\t{witness}\t{index}\t{}\t{:?}\tQ64Offset59\t{norm}\t{bound}\t{}\t{}\t{}\t{rank}\t{kind}\t{bits}\t{tree}\t{view_count}",
                    view.location, view.role, view.ring_dimension, view.input_width, view.output_rank);
                if view.role == ScheduleSisRole::Compression || bits >= f64::from(stop_bits) {
                    break;
                }
                rank = rank.checked_add(1).ok_or("output rank overflow")?;
                if u64::from(rank) >= u64::try_from(view.input_width)? {
                    return Err(format!("no price before width at {}", view.location).into());
                }
            }
        }
    }
    witness_sizes.sort_unstable();
    if witness_sizes != [26, 27] {
        return Err("key30 must contain W26 and W27".into());
    }
    Ok(())
}
