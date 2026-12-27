use super::{
    inventory,
    reflection::{Row, SRAM_LIMIT, inspect},
};
use kernels::metal::{Error, SpillFlags};
use kernels::{Context, GpuCaps, probe};
use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const BIT0: &str = "kernelRegisterSpill";
const BIT4: &str = "kernelThreadInvariantRegisterSpill";

type Baseline<'a> = BTreeMap<&'a str, SpillFlags>;

struct Profile {
    gpu: String,
    os_build: String,
    caps: String,
}

impl Profile {
    fn from_context(ctx: &Context) -> Self {
        let env = probe::environment(ctx);
        let GpuCaps {
            simdgroup_f16_f32,
            simdgroup_bf16,
            metal4,
            metal4_tensor,
        } = ctx.caps;
        Self {
            gpu: env.gpu,
            os_build: env.os_build,
            caps: format!(
                "f16-{}_bf16-{}_metal4-{}_tensor-{}",
                u8::from(simdgroup_f16_f32),
                u8::from(simdgroup_bf16),
                u8::from(metal4),
                u8::from(metal4_tensor)
            ),
        }
    }

    fn filename(&self) -> String {
        format!("{}__{}__{}.tsv", self.gpu, self.os_build, self.caps)
    }
}

impl fmt::Display for Profile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} / {} / {}", self.gpu, self.os_build, self.caps)
    }
}

#[derive(Debug)]
enum Failure {
    MissingProfile(String),
    InvalidBaseline(usize),
    CannotRead(PathBuf, io::Error),
    Inspection(Error),
}

impl Failure {
    fn code(&self) -> u8 {
        match self {
            Self::MissingProfile(_) => 77,
            _ => 2,
        }
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "spillcheck ratchet: ")?;
        match self {
            Self::MissingProfile(profile) => write!(f, "no baseline for {profile}"),
            Self::InvalidBaseline(line) => write!(f, "invalid baseline at line {line}"),
            Self::CannotRead(path, error) => write!(f, "cannot read baseline {}: {error}", path.display()),
            Self::Inspection(error) => write!(f, "inspection failed: {error}"),
        }
    }
}

fn read_baseline(dir: &Path, profile: &Profile) -> Result<String, Failure> {
    let filename = profile.filename();
    // A device name is data. Only select a fixture directly inside the supplied directory.
    if Path::new(&filename).file_name() != Some(OsStr::new(&filename)) {
        return Err(Failure::MissingProfile(profile.to_string()));
    }
    let read_error = |error| Failure::CannotRead(dir.to_owned(), error);
    for entry in fs::read_dir(dir).map_err(read_error)? {
        let entry = entry.map_err(read_error)?;
        if entry.file_name() == filename.as_str() {
            let path = entry.path();
            return fs::read_to_string(&path).map_err(|error| Failure::CannotRead(path, error));
        }
    }
    Err(Failure::MissingProfile(profile.to_string()))
}

fn parse_baseline<'a>(text: &'a str, profile: &Profile) -> Result<Baseline<'a>, Failure> {
    let mut lines = text.lines().enumerate();
    let headers = [
        ("# spillcheck-v1", None),
        ("# sha=", None),
        ("# gpu=", Some(profile.gpu.as_str())),
        ("# os_build=", Some(profile.os_build.as_str())),
        ("# caps=", Some(profile.caps.as_str())),
        ("# raw_logs=", None),
    ];
    for (index, (prefix, expected)) in headers.into_iter().enumerate() {
        let value = lines.next().and_then(|(_, line)| line.strip_prefix(prefix));
        let valid = match (prefix, value, expected) {
            ("# spillcheck-v1", Some(""), _) => true,
            ("# sha=", Some(sha), _) => sha.len() == 40 && sha.bytes().all(|c| c.is_ascii_hexdigit()),
            ("# raw_logs=", Some(logs), _) => !logs.trim().is_empty(),
            (_, Some(value), Some(expected)) => value == expected,
            _ => false,
        };
        if !valid {
            return Err(Failure::InvalidBaseline(index + 1));
        }
    }

    let mut baseline = Baseline::new();
    let mut previous = "";
    for (index, line) in lines {
        let invalid = || Failure::InvalidBaseline(index + 1);
        let (name, mask) = line.split_once('\t').ok_or_else(invalid)?;
        if name <= previous || name.len() <= 3 || !name.starts_with("t1_") || !name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
        {
            return Err(invalid());
        }
        let mask = match mask {
            "0x01" => SpillFlags::REGISTER_SPILL_MASK,
            "0x10" => SpillFlags::THREAD_INVARIANT_REGISTER_SPILL_MASK,
            "0x11" => SpillFlags::REGISTER_SPILL_MASK | SpillFlags::THREAD_INVARIANT_REGISTER_SPILL_MASK,
            _ => return Err(invalid()),
        };
        baseline.insert(name, SpillFlags::from_usage_flags(mask));
        previous = name;
    }
    Ok(baseline)
}

fn compare<'a>(rows: &[Row<'a>], mut baseline: Baseline<'a>) -> Vec<String> {
    let mut differences = Vec::new();
    let mut compare_flags = |name, want: SpillFlags, got: SpillFlags| {
        for (flag, want, got) in [
            (BIT0, want.register_spill, got.register_spill),
            (BIT4, want.thread_invariant_register_spill, got.thread_invariant_register_spill),
        ] {
            if got != want {
                let change = if got { "new" } else { "stale" };
                differences.push((name, flag, format!("spillcheck ratchet: {change} {flag} on {name}")));
            }
        }
    };
    for row in rows {
        compare_flags(row.name, baseline.remove(row.name).unwrap_or_default(), row.flags);
    }
    for (name, flags) in baseline {
        compare_flags(name, flags, SpillFlags::default());
    }
    for row in rows {
        if let Some(bytes) = row.excess_sram() {
            differences.push((
                row.name,
                "staticThreadgroupMemoryLength",
                format!(
                    "spillcheck ratchet: {} uses {bytes} bytes of threadgroup memory (limit {SRAM_LIMIT})",
                    row.name
                ),
            ));
        }
    }
    differences.sort_unstable();
    differences.into_iter().map(|(_, _, diagnostic)| diagnostic).collect()
}

fn audit(dir: &Path) -> Result<Vec<String>, Failure> {
    let ctx = Context::new().map_err(Failure::Inspection)?;
    let profile = Profile::from_context(&ctx);
    let text = read_baseline(dir, &profile)?;
    let baseline = parse_baseline(&text, &profile)?;
    let names = inventory::kernel_names(ctx.caps, false, false).map_err(Failure::Inspection)?;
    let rows = inspect(&ctx, &names).map_err(Failure::Inspection)?;
    Ok(compare(&rows, baseline))
}

pub(super) fn run(dir: &Path) -> ExitCode {
    match audit(dir) {
        Ok(differences) => {
            for diagnostic in &differences {
                eprintln!("{diagnostic}");
            }
            ExitCode::from(u8::from(!differences.is_empty()))
        }
        Err(error) => {
            eprintln!("{error}");
            ExitCode::from(error.code())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_profile() -> Profile {
        Profile {
            gpu: "Test GPU".into(),
            os_build: "0TEST".into(),
            caps: "f16-1_bf16-1_metal4-1_tensor-0".into(),
        }
    }

    const HEADER: &str = concat!(
        "# spillcheck-v1\n",
        "# sha=f579a6e1b54f14944c4bf2ea593704bc8578360c\n",
        "# gpu=Test GPU\n",
        "# os_build=0TEST\n",
        "# caps=f16-1_bf16-1_metal4-1_tensor-0\n",
        "# raw_logs=capture-1.log capture-2.log\n",
    );

    fn row(name: &str, mask: u64, bytes: usize) -> Row<'_> {
        Row {
            name,
            flags: SpillFlags::from_usage_flags(mask),
            sram: Some(bytes),
        }
    }

    #[test]
    fn unchanged_flags_and_sram_at_limit_pass() -> Result<(), Failure> {
        let text = format!("{HEADER}t1_a\t0x01\nt1_c\t0x10\nt1_d\t0x11\n");
        let baseline = parse_baseline(&text, &test_profile())?;
        let rows = [
            row("t1_a", 1, SRAM_LIMIT),
            row("t1_b", 0, 0),
            row("t1_c", 16, 0),
            row("t1_d", 17, 0),
        ];
        assert!(compare(&rows, baseline).is_empty());
        Ok(())
    }

    #[test]
    fn reports_new_flags_cleared_flags_removed_names_and_sram_in_order() -> Result<(), Failure> {
        let text = format!("{HEADER}t1_c\t0x10\nt1_d\t0x11\nt1_e\t0x11\n");
        let baseline = parse_baseline(&text, &test_profile())?;
        let rows = [row("t1_d", 1, 0), row("t1_c", 17, 0), row("t1_a", 17, SRAM_LIMIT + 1)];
        assert_eq!(
            compare(&rows, baseline),
            [
                "spillcheck ratchet: new kernelRegisterSpill on t1_a",
                "spillcheck ratchet: new kernelThreadInvariantRegisterSpill on t1_a",
                "spillcheck ratchet: t1_a uses 16385 bytes of threadgroup memory (limit 16384)",
                "spillcheck ratchet: new kernelRegisterSpill on t1_c",
                "spillcheck ratchet: stale kernelThreadInvariantRegisterSpill on t1_d",
                "spillcheck ratchet: stale kernelRegisterSpill on t1_e",
                "spillcheck ratchet: stale kernelThreadInvariantRegisterSpill on t1_e",
            ]
        );
        Ok(())
    }

    #[test]
    fn rejects_malformed_duplicate_and_unsorted_baseline_rows() {
        for line in [
            "t1_a\t0x11",
            "t1_0\t0x01",
            "t1_b\t0x00",
            "t1_b\t0x02",
            "t1_b 0x11",
            "t1_b\t0x01\textra",
            "",
            "# skip",
        ] {
            let text = format!("{HEADER}t1_a\t0x01\n{line}\n");
            let error = match parse_baseline(&text, &test_profile()) {
                Err(error) => error,
                Ok(_) => panic!("accepted invalid line {line:?}"),
            };
            assert_eq!(error.code(), 2);
            assert_eq!(error.to_string(), "spillcheck ratchet: invalid baseline at line 8");
        }
    }

    #[test]
    fn rejects_fixture_with_mismatched_profile_header() {
        let mut profile = test_profile();
        profile.os_build = "different".into();
        assert!(matches!(parse_baseline(HEADER, &profile), Err(Failure::InvalidBaseline(4))));
    }

    #[test]
    fn distinguishes_missing_profile_from_fixture_io_and_inspection_errors() {
        let profile = test_profile();
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let Err(absent) = read_baseline(root, &profile) else {
            panic!("test profile must be absent")
        };
        assert_eq!(absent.code(), 77);
        assert_eq!(
            absent.to_string(),
            "spillcheck ratchet: no baseline for Test GPU / 0TEST / f16-1_bf16-1_metal4-1_tensor-0"
        );

        let file = root.join("Cargo.toml");
        let Err(unreadable) = read_baseline(&file, &profile) else {
            panic!("a regular file cannot be read as a fixture directory")
        };
        assert_eq!(unreadable.code(), 2);
        assert!(
            unreadable
                .to_string()
                .starts_with(&format!("spillcheck ratchet: cannot read baseline {}: ", file.display()))
        );

        let cause = Error::Internal("reflection failed".into());
        let expected = format!("spillcheck ratchet: inspection failed: {cause}");
        let inspection = Failure::Inspection(cause);
        assert_eq!(inspection.code(), 2);
        assert_eq!(inspection.to_string(), expected);
    }
}
