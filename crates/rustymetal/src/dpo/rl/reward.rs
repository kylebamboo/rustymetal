//! Local reward daemon with independent framing, deadlines and restart policy.

use super::protocol::{FrameError, parse_response};
use super::{
    MAX_REWARD_RESP_BYTES, RewardRequest, RewardResponse, RlConfig, invalid, invalid_payload,
};
use crate::sha256::Sha256;
use crate::{Error, Result};
use kernels::metal::sys::{ProcessGroupChild, interrupt_requested};
use std::io::{self, ErrorKind};
use std::time::{Duration, Instant};

pub const DEFAULT_REWARD_TIMEOUT_MS: u64 = 30_000;
const MIN_REWARD_TIMEOUT_MS: u64 = 100;
const MAX_REWARD_TIMEOUT_MS: u64 = 600_000;
const REWARD_RETRY_BACKOFF_MS: [u64; 2] = [250, 1_000];

pub fn validate_reward_timeout_ms(timeout_ms: u64) -> Result<u64> {
    if !(MIN_REWARD_TIMEOUT_MS..=MAX_REWARD_TIMEOUT_MS).contains(&timeout_ms) {
        return Err(invalid(format_args!(
            "--reward-timeout-ms must be in [{MIN_REWARD_TIMEOUT_MS}, {MAX_REWARD_TIMEOUT_MS}]"
        )));
    }
    Ok(timeout_ms)
}

/// Supply rewards for one sampled group in its original emitted-token indexing.
pub trait RewardProvider {
    fn score(&mut self, request: &RewardRequest, config: &RlConfig) -> Result<RewardResponse>;
}

/// Parsed direct argv, independent of shell syntax and configuration sources.
pub struct RewardCommand(Vec<String>);

impl RewardCommand {
    pub fn parse(command: &str, literal_args: Vec<String>) -> Result<Self> {
        let bad = |reason| invalid(format_args!("invalid --reward-cmd: {reason}"));
        if std::iter::once(command)
            .chain(literal_args.iter().map(String::as_str))
            .any(|s| s.contains(['\0', '\n', '\r']))
        {
            return Err(bad("NUL or newline"));
        }
        let mut argv = Vec::new();
        let mut token = String::new();
        let mut active = false;
        let mut quote = None;
        let mut chars = command.chars().peekable();
        while let Some(c) = chars.next() {
            match (quote, c) {
                (Some(q), c) if q == c => quote = None,
                (Some('"'), '\\') if chars.peek().is_some_and(|c| matches!(c, '"' | '\\')) => {
                    token.push(chars.next().ok_or_else(|| bad("dangling escape"))?);
                }
                (Some(_), c) => token.push(c),
                (None, c @ ('\'' | '"')) => {
                    active = true;
                    quote = Some(c);
                }
                (None, '\\') => {
                    active = true;
                    token.push(chars.next().ok_or_else(|| bad("dangling escape"))?);
                }
                (None, c) if c.is_ascii_whitespace() => {
                    if active {
                        argv.push(std::mem::take(&mut token));
                        active = false;
                    }
                }
                (None, ';' | '|' | '&' | '`' | '>' | '<') => {
                    return Err(bad("unquoted shell metacharacter"));
                }
                (None, '$') if chars.peek() == Some(&'(') => {
                    return Err(bad("unquoted shell metacharacter"));
                }
                (None, c) => {
                    active = true;
                    token.push(c);
                }
            }
        }
        if quote.is_some() {
            return Err(bad("unterminated quote"));
        }
        if active {
            argv.push(token);
        }
        if argv.first().is_none_or(String::is_empty) {
            return Err(bad("empty executable"));
        }
        argv.extend(literal_args);
        Ok(Self(argv))
    }

    pub fn sha256(&self) -> String {
        let mut digest = Sha256::new();
        digest.update(b"rustymetal.rl-trainer.reward-argv.v1");
        digest.update_u64_le(self.0.len() as u64);
        for arg in &self.0 {
            digest.update_u64_le(arg.len() as u64);
            digest.update(arg.as_bytes());
        }
        digest.finalize_hex()
    }
}

/// A persistent single-request-at-a-time JSONL transport. Creation has no external side effects.
pub struct JsonlDaemonRewardProvider {
    command: RewardCommand,
    timeout: Duration,
    instance: Option<ProcessGroupChild>,
    last_id: u64,
    stopped: bool,
}

impl JsonlDaemonRewardProvider {
    pub fn new(command: RewardCommand, timeout_ms: u64) -> Result<Self> {
        let timeout_ms = validate_reward_timeout_ms(timeout_ms)?;
        Ok(Self {
            command,
            timeout: Duration::from_millis(timeout_ms),
            instance: None,
            last_id: 0,
            stopped: false,
        })
    }

    /// Explicitly retire the process tree and settle the stderr worker.
    pub fn shutdown(&mut self) -> Result<()> {
        self.stopped = true;
        self.retire().map(|_| ())
    }

    fn retire(&mut self) -> Result<String> {
        let Some(mut instance) = self.instance.take() else {
            return Ok(String::new());
        };
        let tail = instance.shutdown().map_err(|error| {
            invalid(format_args!(
                "reward daemon teardown failed ({error}); aborting without step"
            ))
        })?;
        Ok(String::from_utf8_lossy(&tail)
            .chars()
            .flat_map(char::escape_default)
            .collect())
    }

    fn exchange(
        &mut self,
        id: u64,
        line: &str,
        request: &RewardRequest,
        config: &RlConfig,
    ) -> std::result::Result<RewardResponse, ExchangeError> {
        if self.instance.is_none() {
            let instance = ProcessGroupChild::spawn(&self.command.0).map_err(|error| {
                if matches!(
                    error.kind(),
                    ErrorKind::NotFound | ErrorKind::PermissionDenied
                ) {
                    ExchangeError::Spawn(error)
                } else {
                    ExchangeError::Io(error)
                }
            })?;
            self.instance = Some(instance);
        }
        let instance = self.instance.as_mut().ok_or(ExchangeError::Desync)?;
        let deadline = Instant::now() + self.timeout;
        if instance.has_output()? {
            return Err(ExchangeError::Desync);
        }
        instance.write_all(line.as_bytes(), deadline)?;
        let mut buffer = [0; 4096];
        let mut frame = Vec::new();
        loop {
            let n = instance.read(&mut buffer, deadline)?;
            if n == 0 {
                return Err(ExchangeError::Io(ErrorKind::UnexpectedEof.into()));
            }
            let chunk = &buffer[..n];
            let lf = chunk.iter().position(|&byte| byte == b'\n');
            let end = lf.unwrap_or(n);
            if end > MAX_REWARD_RESP_BYTES - frame.len() {
                return Err(ExchangeError::Payload);
            }
            frame.extend_from_slice(&chunk[..end]);
            if lf.is_some() {
                if end + 1 != n || instance.has_output()? {
                    return Err(ExchangeError::Desync);
                }
                return parse_response(&frame, id, request, &config.component_weights).map_err(
                    |error| match error {
                        FrameError::Invalid => ExchangeError::Payload,
                        FrameError::IdMismatch => ExchangeError::Desync,
                    },
                );
            }
        }
    }
}

enum ExchangeError {
    Spawn(io::Error),
    Io(io::Error),
    Desync,
    Payload,
}

impl From<io::Error> for ExchangeError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

impl std::fmt::Display for ExchangeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Spawn(error) | Self::Io(error) => error.fmt(f),
            Self::Desync => f.write_str("reward response out of sync"),
            Self::Payload => f.write_str("invalid GS-CISPO reward payload"),
        }
    }
}

impl RewardProvider for JsonlDaemonRewardProvider {
    fn score(&mut self, request: &RewardRequest, config: &RlConfig) -> Result<RewardResponse> {
        if self.stopped {
            return Err(invalid("reward daemon is closed"));
        }
        if request.group.len() != config.group_size as usize {
            return Err(invalid_payload());
        }
        let result = self.attempts(request, config);
        if result.is_err() {
            self.stopped = true;
            self.retire()?;
        }
        result
    }
}

impl JsonlDaemonRewardProvider {
    fn attempts(&mut self, request: &RewardRequest, config: &RlConfig) -> Result<RewardResponse> {
        let attempts = REWARD_RETRY_BACKOFF_MS.len() + 1;
        for attempt in 1..=attempts {
            check_interrupt()?;
            let id = self.last_id.checked_add(1).ok_or_else(invalid_payload)?;
            let line = request.encode(id, config.rollout_max_tokens as usize)?;
            self.last_id = id;
            let failure = match self.exchange(id, &line, request, config) {
                Ok(response) => return Ok(response),
                Err(ExchangeError::Payload) => return Err(invalid_payload()),
                Err(ExchangeError::Spawn(error)) => {
                    return Err(invalid(format_args!(
                        "reward daemon spawn failed ({error}); aborting without step"
                    )));
                }
                Err(error) => error,
            };
            let tail = self.retire()?;
            check_interrupt()?;
            let Some(&backoff_ms) = REWARD_RETRY_BACKOFF_MS.get(attempt - 1) else {
                return Err(invalid(format_args!(
                    "reward daemon failed after {attempts} attempts ({failure}); aborting without step"
                )));
            };
            eprintln!(
                "warn: rl-train: reward attempt {attempt}/{attempts} failed ({failure}; stderr_tail={tail}); restarting daemon"
            );
            let wake = Instant::now() + Duration::from_millis(backoff_ms);
            loop {
                check_interrupt()?;
                let remaining = wake.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                std::thread::sleep(remaining.min(Duration::from_millis(100)));
            }
        }
        Err(Error::Internal("unreachable reward retry limit".into()))
    }
}

pub(super) fn check_interrupt() -> Result<()> {
    if interrupt_requested() {
        Err(invalid("interrupted; aborting without step"))
    } else {
        Ok(())
    }
}
