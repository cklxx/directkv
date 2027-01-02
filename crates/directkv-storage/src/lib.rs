pub mod engine;
pub mod hlc_lww_verified;
pub mod index_log;
pub mod nvme_tier;
pub mod striped;

pub use engine::{GetResult, StorageConfig, StorageEngine, StorageMetrics};
pub use index_log::{
    encode_record, log_path_for, parse_record, snapshot_path_for, IndexLog, IndexRecord,
    SnapshotEntry, INDEX_RECORD_LEN,
};
pub use nvme_tier::{
    NvmeBackend, NvmeBatchItem, NvmeConfig, NvmeDeleteOutcome, NvmeStats, NvmeTier, PAYLOAD_OFFSET,
};
pub use striped::NvmeStripedTier;

/// HLC timestamps are 64-bit nanosecond wall-clock values. `0` is reserved as
/// the "no tombstone / no GC floor" sentinel and the top two values
/// (`u64::MAX - 1`, `u64::MAX`) are reserved as poison/saturation sentinels;
/// none of these may be accepted as a mutation timestamp or GC floor.
pub const MAX_VALID_HLC: u64 = u64::MAX - 2;

/// True when `hlc` is a legal mutation timestamp / GC floor watermark.
#[inline]
pub fn valid_mutation_hlc(hlc: u64) -> bool {
    hlc_lww_verified::directkv_hlc_lww_is_valid_mutation_hlc(hlc as i64)
}
