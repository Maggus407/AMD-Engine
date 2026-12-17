//! VRAM budgeting: one place computes the load-time partition the loader
//! must keep free above the weights, instead of each consumer re-deriving
//! its slice from the live heap.
//!
//! Preparatory accounting for more cards (RX 7900 XT at 20 GiB, Radeon AI
//! PRO R9700 at 32 GiB, alongside the RX 7900 XTX at 24 GiB): the partition
//! is pure arithmetic from `(ctx, hot, q8, pf_bytes, seqs)`, and enforcement stays
//! in the loader's existing `check_budget` against the live heap free bytes
//! (so a future `--vram-cap-mib` applies underneath with no change here).
//! When the weights fit the device heap, placement is exactly as before;
//! the reserve only makes the existing allocations fail at load time with
//! the weights' own error instead of partway through decoder construction.
//!
//! Partitions, sized once from `(ctx, hot, q8, seqs)`:
//! - `kv_bytes`: hot ring planes + slot blocks, x11 caches (10 trunk + 1 MTP),
//!   charged for each of the `seqs` resident seats
//! - `pf_bytes`: prefill scratch plan (passed in: it lives in `decode`)
//! - `fixed_bytes`: fixed decoder buffers (167 MiB, see `FIXED_BYTES`)
//! - `keep`: allocator reserve (`device_keep()`)

use gpu::device_keep;

/// Fixed decoder buffers reserved at load, summed from the allocation sites
/// at ctx 262144 with vision on and the default shortlist: decode scratch
/// arena ~2.7 MiB + verify-window scratch ~10.8 + GDN states
/// 30 x 2,195,456 B = 62.8 + GDN/PLE commit stores ~7.7 + draft shortlist
/// ~78.8 + step/mrope BAR ~4.1 = ~167 MiB. This term feeds only the loader
/// reserve via `total()`; live-free consumers size themselves separately.
/// Checkpoint slots are host buffers and are not counted here.
pub const FIXED_BYTES: u64 = 167 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budgets {
    /// KV slot blocks per cache (0 = untiered).
    pub slots: u32,
    pub kv_bytes: u64,
    pub pf_bytes: u64,
    pub fixed_bytes: u64,
    pub keep: u64,
}

impl Budgets {
    /// The load-time partition for one configuration. `pf_bytes` is the
    /// prefill scratch size at this context (the caller owns the plan);
    /// `seqs` is the resident-sequence count (`--seqs`): each seat allocates
    /// its own ring and its share of the slot blocks, so the KV partition
    /// scales by `seqs` at the per-seat `(ctx, hot)` the caller passes (auto
    /// mode divides them via `seq_room`; an explicit `--kv-hot` is used
    /// verbatim per seat). The decoder's original GDN state/store allocation
    /// stays in `FIXED_BYTES`; an extra seat's own arenas (~70-80 MiB measured,
    /// `seat_new` in decode/seat.rs) are not counted here and remain within
    /// the `keep` margin.
    pub fn compute(ctx: u32, hot: u32, q8: bool, pf_bytes: u64, seqs: usize) -> Self {
        let slots = if hot < ctx {
            crate::attn::seq_slots(ctx, hot, seqs)
        } else {
            0
        };
        let kv_bytes = seqs.max(1) as u64
            * 11
            * (crate::attn::AttnCache::bytes_hot(ctx, q8, hot)
                + crate::attn::AttnCache::slot_bytes(ctx, q8, slots));
        Self {
            slots,
            kv_bytes,
            pf_bytes,
            fixed_bytes: FIXED_BYTES,
            keep: device_keep(),
        }
    }

    /// Everything the loader must keep free above the weights placement.
    pub fn total(&self) -> u64 {
        self.kv_bytes + self.pf_bytes + self.fixed_bytes + self.keep
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn total_is_the_partition_sum() {
        let b = Budgets::compute(262144, 65536, true, 419 << 20, 1);
        assert_eq!(b.total(), b.kv_bytes + b.pf_bytes + b.fixed_bytes + b.keep);
        assert_eq!(b.keep, device_keep());
        assert_eq!(b.fixed_bytes, FIXED_BYTES);
        assert_eq!(b.pf_bytes, 419 << 20);
    }

    #[test]
    fn untiered_ctx_has_no_slots() {
        let b = Budgets::compute(131072, 131072, true, 0, 1);
        assert_eq!(b.slots, 0);
        // Untiered: the KV partition is the whole context on the card.
        assert_eq!(
            b.kv_bytes,
            11 * crate::attn::AttnCache::bytes_hot(131072, true, 131072)
        );
    }

    #[test]
    fn tiered_ring_grows_with_hot() {
        let small = Budgets::compute(262144, 65536, true, 0, 1);
        let big = Budgets::compute(262144, 131072, true, 0, 1);
        assert!(small.slots > 0);
        assert!(big.kv_bytes > small.kv_bytes);
        assert!(big.total() > small.total());
    }

    #[test]
    fn q8_ring_is_smaller_than_f16() {
        let q8 = Budgets::compute(262144, 65536, true, 0, 1);
        let f16 = Budgets::compute(262144, 65536, false, 0, 1);
        assert!(q8.kv_bytes < f16.kv_bytes);
    }

    #[test]
    fn seqs_one_is_the_single_seat_partition() {
        // seqs=1 must stay byte-identical to the pre-seqs accounting.
        let b = Budgets::compute(262144, 65536, true, 0, 1);
        assert_eq!(b.slots, crate::attn::kv_slots(262144, 65536));
        assert_eq!(
            b.kv_bytes,
            11 * (crate::attn::AttnCache::bytes_hot(262144, true, 65536)
                + crate::attn::AttnCache::slot_bytes(262144, true, b.slots))
        );
    }

    #[test]
    fn seqs_two_charges_each_seat() {
        // Auto mode hands each seat its own ring (seq_room) and a shared slot
        // share; the decoder allocates both per seat (set_hot in decode/build.rs).
        let one = Budgets::compute(262144, 41984, true, 0, 1);
        let two = Budgets::compute(262144, 41984, true, 0, 2);
        assert_eq!(two.slots, crate::attn::seq_slots(262144, 41984, 2));
        assert!(two.slots < one.slots);
        assert_eq!(
            two.kv_bytes,
            2 * 11
                * (crate::attn::AttnCache::bytes_hot(262144, true, 41984)
                    + crate::attn::AttnCache::slot_bytes(262144, true, two.slots))
        );
        assert!(two.kv_bytes > one.kv_bytes);
    }

    #[test]
    fn untiered_seqs_two_divides_the_context() {
        // seq_room splits an untiered context per seat: (each, each) → hot >= ctx.
        let b = Budgets::compute(131072, 131072, true, 0, 2);
        assert_eq!(b.slots, 0);
        assert_eq!(
            b.kv_bytes,
            2 * 11 * crate::attn::AttnCache::bytes_hot(131072, true, 131072)
        );
    }
}
