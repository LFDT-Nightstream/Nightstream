// Akita (180), (183), (185)–(195), (197), (212) and decisions/wasm-classical-security.md.
use akita_config::{proof_optimized::fp64::QuarticDense, RecursiveCommitmentConfig, TrustedScheduleCatalog};
use akita_params::{ChunkedWitnessCfg, GrindingQueryKind, GrindingSite};
use std::{collections::BTreeMap, error::Error, fs};

type Config = RecursiveCommitmentConfig<QuarticDense>;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn matrix_mass(
    prices: &str,
    w: usize,
    digest: &[u8],
    views: &[akita_params::ScheduleSisOccurrence],
    tree: u128,
) -> Result<u128> {
    let digest = digest
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    let mut next = 0;
    let mut mass = 0u128;
    for line in prices.lines().skip(1) {
        let f: Vec<_> = line.split('\t').collect();
        if f.len() != 16 {
            return Err("malformed matrix price".into());
        }
        if f[1].parse::<usize>()? != w || f[10] != f[11] {
            continue;
        }
        let view = views.get(next).ok_or("extra matrix occurrence")?;
        let (norm, bound) = match view.bound {
            akita_params::ScheduleSisBound::Linf(bound) => ("linf", bound),
            akita_params::ScheduleSisBound::L2Squared(bound) => ("l2sq", bound),
        };
        if f[0] != digest
            || f[2].parse::<usize>()? != next
            || f[3] != view.location.to_string()
            || f[4] != format!("{:?}", view.role)
            || f[5] != format!("{:?}", view.modulus_profile)
            || f[6] != norm
            || f[7].parse::<u128>()? != bound
            || f[8].parse::<usize>()? != view.ring_dimension
            || f[9].parse::<usize>()? != view.input_width
            || f[10].parse::<usize>()? != view.output_rank
            || f[14].parse::<u128>()? != tree
            || f[15].parse::<usize>()? != views.len()
        {
            return Err("matrix price does not match the admitted row".into());
        }
        if !matches!(f[12], "finite" | "lower_bound") {
            return Err("unpriced matrix".into());
        }
        let (whole, fraction) = f[13].split_once('.').unwrap_or((f[13], "0"));
        if fraction.is_empty() || !fraction.bytes().all(|b| b.is_ascii_digit()) {
            return Err("invalid matrix price".into());
        }
        let bits = whole.parse::<u32>()?;
        let weight = 1u128
            .checked_shl(336 - bits.min(336))
            .ok_or("matrix below work target")?;
        mass = mass
            .checked_add(weight)
            .ok_or("matrix price sum exceeds scale")?;
        next += 1;
    }
    if next != views.len() {
        return Err("missing matrix price".into());
    }
    Ok(mass)
}

fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .ok_or("supply the quartic key30 catalog")?;
    let bytes = fs::read(path)?;
    let catalog =
        TrustedScheduleCatalog::<Config>::from_artifact_bytes(&bytes, ChunkedWitnessCfg::default_non_chunked())?;
    let prices = std::env::args()
        .nth(2)
        .map(fs::read_to_string)
        .transpose()?;
    let mut witnesses = Vec::new();
    let mut max_tree = 0;
    let mut max_error = 0;
    let mut mass = 0u128;
    for row in catalog.rows() {
        let profiles = row.profiles();
        let [key, witness] = profiles.precommitteds.as_slice() else {
            return Err("expected key and witness".into());
        };
        let groups = [key, witness, &profiles.final_group];
        if groups.map(|g| g.group.num_polynomials()) != [1; 3]
            || groups.map(|g| g.group.num_vars()) != [30, witness.group.num_vars(), 26]
        {
            return Err("expected key30 groups".into());
        }
        let digest_bytes = akita_transcript::COMMITMENT_DIGEST_LEN;
        if ![32, 33].contains(&digest_bytes)
            || akita_transcript::FIELD_DIGEST_BYTES != digest_bytes
            || akita_params::TERMINAL_BLOCK_DIGEST_BYTES != 2 * digest_bytes
        {
            return Err("inconsistent commitment or terminal digest widths".into());
        }
        let w = witness.group.num_vars();
        witnesses.push(w);
        println!("digest_bytes\t{w}\t{digest_bytes}");
        let schedule = row.schedule();
        let layout = profiles.opening_layout()?;
        let lookup = akita_params::ScheduleLookupKey {
            root_accumulated_setup_prefix_len: schedule.root_accumulated_setup_prefix_len,
            final_group: profiles.final_group.group,
            precommitteds: profiles.precommitteds.clone(),
        };
        let policy = akita_config::policy_of::<Config>(ChunkedWitnessCfg::default_non_chunked());
        let proof_bytes = akita_schedules::expanded_schedule_proof_bound(&lookup, schedule, &policy)?;
        println!("proof_bytes\t{w}\t{proof_bytes}");
        let plan = akita_config::derive_transcript_grinding_plan::<Config>(schedule, &layout, None)?;
        if plan.nominal_capacity_bits() != 256 {
            return Err("expected quartic scalar plan".into());
        }
        let digest = plan
            .digest()?
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        let (expected_plan, expected_scalar) = match w {
            26 => (
                "e7e64a8861a8b3e14078126fd54ba08c22fa6d3796338f3ce6d24425a23733d6",
                21940,
            ),
            27 => (
                "bbf375978c9a3dde6c683598591a79038a7538ec09c736a273f2c80fc922a3b8",
                21939,
            ),
            _ => return Err("unexpected witness size".into()),
        };
        if digest != expected_plan {
            return Err("quartic challenge replay changed".into());
        }
        println!("plan\t{w}\t{digest}");
        let occurrences = schedule.sis_occurrences()?;
        if occurrences.iter().any(|v| v.ring_dimension % 8 != 0) {
            return Err("quartic embedding requires four to divide each ring half-degree".into());
        }
        let max_ring = occurrences
            .iter()
            .map(|v| v.ring_dimension)
            .max()
            .ok_or("empty matrix inventory")?;
        let mut scalar = 0u128;
        let mut bins = BTreeMap::<u32, u128>::new();
        let mut tree = 2u128;
        let mut proof_of_work = 0u64;
        for run in plan.runs() {
            if run.grind_bits() > 0 {
                let probes = run.multiplicity() * (1u64 << run.nonce_bits());
                proof_of_work += if run.kind() == GrindingQueryKind::FoldChallengeWork {
                    probes * u64::from(akita_params::FOLD_RESPONSE_ATTEMPTS)
                } else {
                    probes
                };
            }
            if run.kind() == GrindingQueryKind::ProofOfWork {
                let charge = u128::from(run.loss_factor()) * u128::from(run.multiplicity());
                scalar += charge;
                if let GrindingSite::Tau0Point { .. } = run.site() {
                    scalar += charge;
                }
            }
        }
        for (level, fold) in std::iter::once(&schedule.root)
            .chain(&schedule.recursive_folds)
            .enumerate()
        {
            let mut coordinates = 0u128;
            scalar += 2 * max_ring as u128;
            for group in fold.params.groups() {
                let family = group.fold_challenge_family()?;
                let count = group.num_live_blocks() as u128 * group.profile.group.num_polynomials() as u128;
                *bins.entry(family.set_bits()).or_default() += count;
                coordinates += count;
                if let Some(policy) = family.rejection() {
                    if policy.threshold != 26 || family.ring_d() != 64 || family.set_bits() != 140 {
                        return Err("unsupported norm-filter certificate".into());
                    }
                    let stream = family.stream(usize::try_from(count)?)?;
                    println!(
                        "pool\t{w}\t{level}\t{count}\t{}\t{}\t{}",
                        stream.candidates(),
                        stream.candidate_bits(),
                        stream.message_len()
                    );
                    let akita_params::InnerCommitSecurityRoute::L2 { norm_proof_shape, .. } =
                        group.profile.inner.matrix.security_route()
                    else {
                        return Err("missing norm route".into());
                    };
                    scalar += match norm_proof_shape.limb_gram_layout()? {
                        None => 2,
                        Some(layout) => (layout.subclaim_count() + group.num_digits_fold()) as u128,
                    };
                }
            }
            let replay = plan
                .runs()
                .iter()
                .find(|run| run.site() == GrindingSite::FoldChallengeWork { level: level as u32 })
                .ok_or("missing fold challenge")?;
            if coordinates != u128::from(replay.loss_factor()) {
                return Err("replay coordinate mismatch".into());
            }
            tree = tree
                .checked_mul(2 * (1 + coordinates))
                .ok_or("fold tree overflow")?;
            println!("fold\t{w}\t{level}\t{coordinates}");
        }
        let family = schedule.terminal.fold_challenge_family()?;
        if let Some(policy) = family.rejection() {
            if policy.threshold != 26 || family.ring_d() != 64 || family.set_bits() != 140 {
                return Err("unsupported terminal norm-filter certificate".into());
            }
        }
        let terminal = schedule.terminal.blocks.live_blocks as u128;
        let stream = family.stream(usize::try_from(terminal)?)?;
        println!(
            "terminal_pool\t{w}\t{terminal}\t{}\t{}\t{}",
            stream.candidates(),
            stream.candidate_bits(),
            stream.message_len()
        );
        println!("nonce_probes\t{w}\t{proof_of_work}");
        tree = tree
            .checked_mul(1 + terminal)
            .ok_or("terminal tree overflow")?;
        *bins.entry(family.set_bits()).or_default() += terminal;
        let mut scaled_fold = 0u128;
        for (bits, count) in bins {
            let weight = 1u128
                .checked_shl(192u32.checked_sub(bits).ok_or("unsupported scale")?)
                .ok_or("sparse term exceeds scale")?;
            let term = count
                .checked_mul(weight)
                .ok_or("sparse term exceeds scale")?;
            scaled_fold = scaled_fold
                .checked_add(term)
                .ok_or("sparse sum exceeds scale")?;
            println!("support\t{w}\t{bits}\t{count}");
        }
        let q = u64::MAX - 58;
        if q < 7 * (1u64 << 61) || scalar != expected_scalar || scalar > 1u128 << 63 {
            return Err("scalar rounding bound".into());
        }
        let scaled_error = scaled_fold
            .checked_add(1)
            .ok_or("interactive error exceeds scale")?;
        max_error = max_error.max(scaled_error);
        max_tree = max_tree.max(tree);
        if let Some(ref prices) = prices {
            let row_mass = matrix_mass(prices, w, row.selection().row_digest.as_bytes(), &occurrences, tree)?;
            mass = mass
                .checked_add(row_mass)
                .ok_or("family matrix sum exceeds scale")?;
        }
        println!(
            "row\t{w}\t{scalar}\t{scaled_fold}\t{tree}\t{}\t{}",
            occurrences.len(),
            plan.expanded_query_count()
        );
        if scaled_error > ((1u128 << 72) - 1) / (16 * 257) {
            return Err("FS term exceeds 1/16".into());
        }
    }
    witnesses.sort_unstable();
    if witnesses != [26, 27] {
        return Err("expected both key30 rows".into());
    }
    if prices.is_some() {
        let fs = max_error * 257 * 256;
        let binding = max_tree
            .checked_mul(3)
            .and_then(|n| n.checked_mul(mass))
            .ok_or("binding allowance overflow")?;
        if binding >= 1u128 << 76 {
            return Err("binding exceeds its allocation".into());
        }
        let digest_264 = (451u128 << 80).div_ceil(128_000);
        if 1000 * (fs + binding) + 451 * (1u128 << 80) >= 500 * (1u128 << 80) {
            return Err("257-bit digest exceeds conditional family allocation".into());
        }
        if fs + binding + digest_264 >= 1u128 << 79 {
            return Err("combined conditional allocation fails".into());
        }
        println!("family\t{mass}\t{fs}\t{binding}\t{digest_264}\t2^80");
    }
    Ok(())
}
