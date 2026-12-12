//! Is this the file the engine was built for? The hyperparameters are checked by `Config`; here the
//! number formats (another quant of the same model has the same shapes and would otherwise fail
//! deep inside a kernel, or not at all) and which MTP block the first shard carries.

mod layout;
pub use layout::mismatch;

use crate::{Error, Result};
use gguf::{GgmlType, Model};

/// `general.file_type` of the UD-IQ4_XS files (llama.cpp's `LLAMA_FTYPE_MOSTLY_IQ4_XS`).
const FILE_TYPE: u64 = 30;

/// How many tensors of each number format the two shards hold, most frequent first.
pub fn census(m: &Model) -> Vec<(GgmlType, usize)> {
    let mut counts: Vec<(GgmlType, usize)> = Vec::new();
    for t in m.tensors() {
        match counts.iter_mut().find(|(ty, _)| *ty == t.ty) {
            Some((_, n)) => *n += 1,
            None => counts.push((t.ty, 1)),
        }
    }
    counts.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| format!("{:?}", a.0).cmp(&format!("{:?}", b.0)))
    });
    counts
}

/// FNV-1a over the bytes of one small tensor of the MTP block (`blk.N.nextn.enorm.weight`, 8 KiB):
/// enough to tell the block's revisions apart without reading the file.
pub fn mtp_digest(m: &Model, n_layer: usize) -> Option<u64> {
    let t = m.tensor(&format!("blk.{n_layer}.nextn.enorm.weight"))?;
    Some(m.data(t).iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ b as u64).wrapping_mul(0x0100_0000_01b3)
    }))
}

/// [`census`] of the UD-IQ4_XS files (both revisions of the MTP block).
const CENSUS: [(GgmlType, usize); 9] = [
    (GgmlType::F32, 335),
    (GgmlType::Q8_0, 302),
    (GgmlType::Q6_K, 81),
    (GgmlType::IQ4_XS, 80),
    (GgmlType::Q5_K, 48),
    (GgmlType::Q4_K, 40),
    (GgmlType::BF16, 24),
    (GgmlType::F16, 1),
    (GgmlType::IQ4_NL, 1),
];

/// The hybrid published layout: stock part-1 plus the original Qwen4 BF16
/// n-gram table as part-2 (copied unchanged from the checkpoint; ISTA-DASLab
/// distributes it standalone and recommends it in their discussion 14 -- their
/// own GSQ-RCO builds pair with the Q8_0 table). Identical to
/// [`CENSUS`] except `per_layer_token_embd.weight` is BF16 instead of IQ4_NL.
/// Downstream dequantisation is dtype-dispatched on the tensor's own type,
/// so accepting it needs no kernel change.
const CENSUS_NGRAM: [(GgmlType, usize); 8] = [
    (GgmlType::F32, 335),
    (GgmlType::Q8_0, 302),
    (GgmlType::Q6_K, 81),
    (GgmlType::IQ4_XS, 80),
    (GgmlType::Q5_K, 48),
    (GgmlType::Q4_K, 40),
    (GgmlType::BF16, 25),
    (GgmlType::F16, 1),
];

/// Which MTP block the first shard carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpRevision {
    /// Qwen's update of 2026-12-07: the block every current number was measured with.
    Update20261207,
    /// The block of the first upload (2026-12-04). Runs; its drafts are accepted less often.
    Original,
    /// Neither of the two.
    Unknown,
}

impl MtpRevision {
    pub fn name(self) -> &'static str {
        match self {
            MtpRevision::Update20261207 => "update of 2026-12-07",
            MtpRevision::Original => "original of 2026-12-04",
            MtpRevision::Unknown => "unknown",
        }
    }
}

/// The MTP block's revision, from [`mtp_digest`].
pub fn mtp_revision(m: &Model, n_layer: usize) -> MtpRevision {
    match mtp_digest(m, n_layer) {
        Some(0x9181_cb86_3690_6810) => MtpRevision::Update20261207,
        Some(0xf102_b983_229b_5157) => MtpRevision::Original,
        _ => MtpRevision::Unknown,
    }
}

/// Whether a census matches either published layout exactly.
fn census_ok(have: &[(GgmlType, usize)]) -> bool {
    have == CENSUS.as_slice() || have == CENSUS_NGRAM.as_slice()
}

fn spell(counts: &[(GgmlType, usize)]) -> String {
    let parts: Vec<String> = counts.iter().map(|(ty, n)| format!("{n} {ty:?}")).collect();
    parts.join(", ")
}

/// Refuses a file whose quantisation is not UD-IQ4_XS: by `general.file_type`, and by the number
/// format of every tensor, since the kernels are written for exactly these. Accepts both the stock
/// [`CENSUS`] and the hybrid BF16 n-gram [`CENSUS_NGRAM`] layout.
pub fn check(m: &Model) -> Result<()> {
    let not_it = "not the Unsloth UD-IQ4_XS quantisation this engine runs";
    let ft = m.kv_u64("general.file_type")?;
    if ft != FILE_TYPE {
        return Err(Error(format!(
            "{not_it}: general.file_type = {ft}, expected {FILE_TYPE}"
        )));
    }
    // Model::open rejects duplicate names. Together with the census this
    // verifies that every expected tensor is present in its proper place.
    if let Some(reason) = m.tensors().iter().find_map(|t| mismatch(t, m.files.len())) {
        return Err(Error(format!("{not_it}: {reason}")));
    }
    let have = census(m);
    if !census_ok(&have) {
        return Err(Error(format!(
            "{not_it}: its tensors are {}, expected {} (stock) or {} (hybrid n-gram part-2)",
            spell(&have),
            spell(&CENSUS),
            spell(&CENSUS_NGRAM)
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn total(c: &[(GgmlType, usize)]) -> usize {
        c.iter().map(|(_, n)| n).sum()
    }

    fn count(c: &[(GgmlType, usize)], ty: GgmlType) -> usize {
        c.iter().find(|(t, _)| *t == ty).map_or(0, |(_, n)| *n)
    }

    #[test]
    fn both_censuses_cover_the_same_tensors() {
        assert_eq!(total(&CENSUS), 912);
        assert_eq!(total(&CENSUS_NGRAM), 912);
        // The hybrid differs from stock by exactly one tensor changing type:
        // per_layer_token_embd.weight IQ4_NL -> BF16.
        for &(ty, n) in &CENSUS {
            match ty {
                GgmlType::BF16 => assert_eq!(count(&CENSUS_NGRAM, ty), n + 1),
                GgmlType::IQ4_NL => assert_eq!(count(&CENSUS_NGRAM, ty), 0),
                _ => assert_eq!(count(&CENSUS_NGRAM, ty), n, "{ty:?}"),
            }
        }
        for &(ty, _) in &CENSUS_NGRAM {
            assert!(
                CENSUS.iter().any(|(t, _)| *t == ty),
                "{ty:?} appears only in the hybrid census"
            );
        }
    }

    #[test]
    fn census_ok_accepts_both_layouts_and_nothing_off_by_one() {
        assert!(census_ok(&CENSUS));
        assert!(census_ok(&CENSUS_NGRAM));
        for base in [CENSUS.to_vec(), CENSUS_NGRAM.to_vec()] {
            for i in 0..base.len() {
                let mut bad = base.clone();
                bad[i].1 += 1;
                assert!(!census_ok(&bad), "count +1 at {i} must fail");
                let mut bad = base.clone();
                bad[i].1 -= 1;
                assert!(!census_ok(&bad), "count -1 at {i} must fail");
            }
        }
        assert!(!census_ok(&[]));
    }
}
