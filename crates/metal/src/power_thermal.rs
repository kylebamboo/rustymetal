//! Safe Darwin thermal-state (`NSProcessInfo`) and AC/battery power-source (`IOKit`) probes.
//!
//! Used exclusively by opt-in `rustymetal tune` to invalidate measurement blocks on thermal
//! throttling or AC/battery power transitions. Zero external crates; all raw FFI stays inside
//! `crates/metal`.

use crate::objc::{NSInteger, autoreleasepool, class, id, msg};
use core::ffi::{CStr, c_char, c_void};

/// macOS `NSProcessInfoThermalState` (`<Foundation/NSProcessInfo.h>`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ThermalState {
    Nominal,
    Fair,
    Serious,
    Critical,
}

impl ThermalState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nominal => "nominal",
            Self::Fair => "fair",
            Self::Serious => "serious",
            Self::Critical => "critical",
        }
    }
}

/// System power supply state from `IOPSGetProvidingPowerSourceType` (`<IOKit/ps/IOPowerSources.h>`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PowerSource {
    Ac,
    Battery,
    Ups,
}

impl PowerSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ac => "ac",
            Self::Battery => "battery",
            Self::Ups => "ups",
        }
    }
}

const CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOPSCopyPowerSourcesInfo() -> *const c_void;
    fn IOPSGetProvidingPowerSourceType(snapshot: *const c_void) -> *const c_void;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRelease(cf: *const c_void);
    fn CFStringGetCString(
        the_string: *const c_void,
        buffer: *mut c_char,
        buffer_size: isize,
        encoding: u32,
    ) -> u8;
}

struct CfOwned(*const c_void);

impl Drop for CfOwned {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was returned as a +1 owned `CFTypeRef` by
            // `IOPSCopyPowerSourcesInfo` and is released exactly once here.
            unsafe { CFRelease(self.0) };
        }
    }
}

/// Query current macOS thermal state via `[[NSProcessInfo processInfo] thermalState]`.
/// Returns `None` if Foundation is unavailable or reports an unrecognized enum value.
pub fn thermal_state() -> Option<ThermalState> {
    autoreleasepool(|| {
        let cls = class(c"NSProcessInfo")?;
        // SAFETY: `cls` is the `NSProcessInfo` class; `+processInfo` returns the shared singleton
        // (`id`) and `-thermalState` returns `NSProcessInfoThermalState` (`NSInteger`, 0..=3).
        let raw: NSInteger = unsafe {
            let info: id = msg!(id; cls, "processInfo");
            if info.is_null() {
                return None;
            }
            msg!(NSInteger; info, "thermalState")
        };
        match raw {
            0 => Some(ThermalState::Nominal),
            1 => Some(ThermalState::Fair),
            2 => Some(ThermalState::Serious),
            3 => Some(ThermalState::Critical),
            _ => None,
        }
    })
}

/// Query current macOS power source (`AC Power`, `Battery Power`, or `UPS Power`) via IOKit
/// `IOPSCopyPowerSourcesInfo` + `IOPSGetProvidingPowerSourceType`. Returns `None` if unavailable.
pub fn power_source() -> Option<PowerSource> {
    // SAFETY: `IOPSCopyPowerSourcesInfo` takes no arguments and returns a +1 `CFTypeRef` or NULL.
    let snapshot_ptr = unsafe { IOPSCopyPowerSourcesInfo() };
    if snapshot_ptr.is_null() {
        return None;
    }
    let _owned = CfOwned(snapshot_ptr);
    // SAFETY: `snapshot_ptr` is a live `CFTypeRef` returned by `IOPSCopyPowerSourcesInfo`;
    // `IOPSGetProvidingPowerSourceType` returns a borrowed `CFStringRef` (or NULL) valid while
    // `snapshot_ptr` is alive and MUST NOT be released by the caller.
    let ty_cf = unsafe { IOPSGetProvidingPowerSourceType(snapshot_ptr) };
    if ty_cf.is_null() {
        return None;
    }
    let mut buf = [0u8; 64];
    // SAFETY: `ty_cf` is a non-null `CFStringRef` and `buf` is a 64-byte writable stack buffer.
    let ok = unsafe {
        CFStringGetCString(
            ty_cf,
            buf.as_mut_ptr().cast::<c_char>(),
            buf.len() as isize,
            CF_STRING_ENCODING_UTF8,
        )
    };
    if ok == 0 {
        return None;
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let s = CStr::from_bytes_with_nul(&buf[..=end.min(buf.len() - 1)])
        .ok()?
        .to_str()
        .ok()?;
    match s {
        "AC Power" => Some(PowerSource::Ac),
        "Battery Power" => Some(PowerSource::Battery),
        "UPS Power" => Some(PowerSource::Ups),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn darwin_thermal_and_power_probes_return_valid_states() {
        let th = thermal_state();
        assert!(th.is_some(), "NSProcessInfo.thermalState returned None on macOS");
        assert!(!th.unwrap_or(ThermalState::Nominal).as_str().is_empty());

        let pw = power_source();
        assert!(pw.is_some(), "IOPSGetProvidingPowerSourceType returned None on macOS");
        assert!(!pw.unwrap_or(PowerSource::Ac).as_str().is_empty());
    }
}
