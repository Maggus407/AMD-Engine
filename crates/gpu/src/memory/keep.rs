//! The device-heap reserve [`super::Gpu::buffer`] leaves free.

use std::sync::OnceLock;

/// Device-heap budget that `Gpu::buffer` leaves free by default: room for the desktop to
/// grow while we run. See [`device_keep`] for the resolved setting.
pub const DEVICE_KEEP: u64 = 256 << 20;

static DEVICE_KEEP_SETTING: OnceLock<u64> = OnceLock::new();

/// Names the device keep every later [`device_keep`] of this process returns, in MiB.
/// Like `select_device` in `pick`: the first call wins.
pub fn set_device_keep(mib: u64) {
    let _ = DEVICE_KEEP_SETTING.set(mib << 20);
}

/// The device-heap budget `Gpu::buffer` leaves free: the value set by
/// [`set_device_keep`], else `AMD_ENGINE_DEVICE_KEEP_MIB` (MiB; invalid values are
/// ignored), else [`DEVICE_KEEP`]. Resolved once per process, following the
/// device-selector pattern in `pick`: smaller cards can run a smaller keep
/// without a recompile.
pub fn device_keep() -> u64 {
    *DEVICE_KEEP_SETTING.get_or_init(|| {
        std::env::var("AMD_ENGINE_DEVICE_KEEP_MIB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map(|mib| mib << 20)
            .unwrap_or(DEVICE_KEEP)
    })
}
