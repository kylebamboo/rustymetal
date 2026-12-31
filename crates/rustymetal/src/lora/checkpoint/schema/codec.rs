use super::*;

impl TrainerState {
    /// Serialize as deterministic, pretty-printed RFC 8259 JSON with sorted keys.
    pub fn to_json(&self) -> String {
        let s = |v: &str| Json::String(v.to_string());
        let u = |v: u64| Json::from_u64(v);
        let lr_obj = Json::Object(vec![
            ("kind".into(), s(self.lr_schedule.kind.as_str())),
            (
                "max_lr_bits".into(),
                u(u64::from(self.lr_schedule.max_lr_bits)),
            ),
            (
                "min_lr_bits".into(),
                u(u64::from(self.lr_schedule.min_lr_bits)),
            ),
            ("total_steps".into(), u(self.lr_schedule.total_steps as u64)),
            (
                "warmup_steps".into(),
                u(self.lr_schedule.warmup_steps as u64),
            ),
        ]);
        let adamw_obj = self.adamw.as_ref().map_or(Json::Null, |adamw| {
            Json::Object(vec![
                ("b1_bits".into(), u(u64::from(adamw.b1_bits))),
                ("b2_bits".into(), u(u64::from(adamw.b2_bits))),
                ("eps_bits".into(), u(u64::from(adamw.eps_bits))),
                (
                    "loraplus_lr_ratio_bits".into(),
                    u(u64::from(adamw.loraplus_lr_ratio_bits)),
                ),
                (
                    "lr_mults_bits".into(),
                    Json::Array(
                        adamw
                            .lr_mults_bits
                            .iter()
                            .map(|&b| u(u64::from(b)))
                            .collect(),
                    ),
                ),
                (
                    "wd_mults_bits".into(),
                    Json::Array(
                        adamw
                            .wd_mults_bits
                            .iter()
                            .map(|&b| u(u64::from(b)))
                            .collect(),
                    ),
                ),
                (
                    "weight_decay_bits".into(),
                    u(u64::from(adamw.weight_decay_bits)),
                ),
            ])
        });
        let params_arr = Json::Array(
            self.params
                .iter()
                .map(|p| {
                    Json::Object(vec![
                        ("dtype".into(), s(&p.dtype)),
                        ("name".into(), s(&p.name)),
                        (
                            "saved_storage_dtype".into(),
                            p.saved_storage_dtype.as_deref().map_or(Json::Null, s),
                        ),
                        (
                            "shape".into(),
                            Json::Array(p.shape.iter().map(|&d| u(d as u64)).collect()),
                        ),
                    ])
                })
                .collect(),
        );
        let mut fields: Vec<(String, Json)> = vec![
            ("accum".into(), u(self.accum as u64)),
            (
                "adapter_config_sha256".into(),
                s(&self.adapter_config_sha256),
            ),
            ("adapter_model_sha256".into(), s(&self.adapter_model_sha256)),
            ("adamw".into(), adamw_obj),
            ("base_model_sha256".into(), s(&self.base_model_sha256)),
            ("batch".into(), u(self.batch as u64)),
            ("checkpoint_id".into(), s(&self.checkpoint_id)),
            ("completed_steps".into(), u(u64::from(self.completed_steps))),
            ("dataset_len".into(), u(self.dataset_len as u64)),
            ("dataset_sha256".into(), s(&self.dataset_sha256)),
            ("dropout_bits".into(), u(self.dropout_bits)),
            ("dropout_step".into(), u(u64::from(self.dropout_step))),
            ("epoch".into(), u(self.epoch as u64)),
            ("format".into(), s(TRAINER_STATE_FORMAT)),
            ("lr_schedule".into(), lr_obj),
            (
                "model_arch_fingerprint".into(),
                s(&self.model_arch_fingerprint),
            ),
            ("next_example_idx".into(), u(self.next_example_idx as u64)),
            ("no_append_eos".into(), Json::Bool(self.no_append_eos)),
            ("optimizer_kind".into(), s(&self.optimizer_kind)),
            (
                "optimizer_state_sha256".into(),
                s(&self.optimizer_state_sha256),
            ),
            ("params".into(), params_arr),
            ("peft_experts".into(), Json::Bool(self.peft_experts)),
            ("peft_type".into(), s(&self.peft_type)),
            ("raw_mode".into(), Json::Bool(self.raw_mode)),
            ("seed".into(), u(self.seed)),
            ("shuffle_state".into(), Json::Null),
            ("tokenizer_sha256".into(), s(&self.tokenizer_sha256)),
            (
                "uses_external_data".into(),
                Json::Bool(self.uses_external_data),
            ),
            ("version".into(), u(TRAINER_STATE_VERSION)),
            (
                "wsp_patch_digest".into(),
                self.wsp_patch_digest.as_deref().map_or(Json::Null, s),
            ),
        ];
        if let Some(r) = &self.riemannion {
            fields.push(("riemannion".into(), r.to_json()));
        }
        if let Some(nb) = &self.nb_lora {
            fields.push(("nb_lora".into(), nb.to_json_value()));
        }
        if let Some(ema) = &self.ema {
            fields.push(("ema".into(), ema.to_json_value()));
        }
        if let Some(reason) = self.save_reason {
            fields.push(("save_reason".into(), s(reason.as_str())));
        }
        if let Some(plan) = &self.train_plan {
            fields.push(("train_plan".into(), plan.to_json_value()));
        }
        if let Some(objective) = &self.preference_objective {
            fields.push((PREFERENCE_OBJECTIVE.into(), objective.to_json()));
        }
        if let Some(objective) = &self.rl_objective {
            fields.push((RL_OBJECTIVE.into(), objective.to_json()));
        }
        fields.sort_by(|a, b| a.0.cmp(&b.0));
        let mut out = String::from("{\n");
        for (i, (k, v)) in fields.iter().enumerate() {
            out.push_str("  ");
            json::write_string(k, &mut out);
            out.push_str(": ");
            out.push_str(&v.to_json());
            out.push_str(if i + 1 < fields.len() { ",\n" } else { "\n" });
        }
        out.push_str("}\n");
        out
    }

    /// Strict RFC 8259 deserialization: rejects any missing required key or unknown key at any
    /// nesting level while accepting legacy v1 manifests that omit `wsp_patch_digest`.
    pub fn from_json(j: &Json) -> Result<Self> {
        let (state, _) = Self::from_json_with_presence(j)?;
        state.verify_optimizer_tag(false)?;
        Ok(state)
    }

    pub(in crate::lora::checkpoint) fn from_json_with_presence(j: &Json) -> Result<(Self, bool)> {
        const TOP_KEYS: &[&str] = &[
            "accum",
            "adapter_config_sha256",
            "adapter_model_sha256",
            "adamw",
            "base_model_sha256",
            "batch",
            "checkpoint_id",
            "completed_steps",
            "dataset_len",
            "dataset_sha256",
            "dropout_bits",
            "dropout_step",
            "epoch",
            "format",
            "lr_schedule",
            "model_arch_fingerprint",
            "next_example_idx",
            "no_append_eos",
            "optimizer_state_sha256",
            "params",
            "peft_experts",
            "peft_type",
            "raw_mode",
            "seed",
            "shuffle_state",
            "tokenizer_sha256",
            "uses_external_data",
            "version",
        ];
        const OPT_TOP_KEYS: &[&str] = &[
            "ema",
            "nb_lora",
            "optimizer_kind",
            PREFERENCE_OBJECTIVE,
            "riemannion",
            RL_OBJECTIVE,
            "save_reason",
            "train_plan",
            "wsp_patch_digest",
        ];
        const LR_KEYS: &[&str] = &[
            "kind",
            "max_lr_bits",
            "min_lr_bits",
            "total_steps",
            "warmup_steps",
        ];
        const ADAMW_KEYS: &[&str] = &[
            "b1_bits",
            "b2_bits",
            "eps_bits",
            "loraplus_lr_ratio_bits",
            "lr_mults_bits",
            "wd_mults_bits",
            "weight_decay_bits",
        ];
        const PARAM_KEYS: &[&str] = &["dtype", "name", "saved_storage_dtype", "shape"];

        let check_obj = |val: &Json, known: &[&str], opt: &[&str], pfx: &str| -> Result<()> {
            let obj = val
                .as_object()
                .ok_or_else(|| Error::Format("trainer_state.json: expected JSON object".into()))?;
            for (k, _) in obj {
                if !known.contains(&k.as_str()) && !opt.contains(&k.as_str()) {
                    let full = if pfx.is_empty() {
                        k.clone()
                    } else {
                        format!("{pfx}.{k}")
                    };
                    return Err(Error::Format(format!(
                        "trainer_state.json: unknown field '{full}'"
                    )));
                }
            }
            for &req in known {
                if val.get(req).is_none() {
                    let full = if pfx.is_empty() {
                        req.to_string()
                    } else {
                        format!("{pfx}.{req}")
                    };
                    return Err(Error::Format(format!(
                        "trainer_state.json: missing field '{full}'"
                    )));
                }
            }
            Ok(())
        };

        let req_str = |val: &Json, key: &str| -> Result<String> {
            val.get(key)
                .and_then(Json::as_str)
                .map(str::to_string)
                .ok_or_else(|| {
                    Error::Format(format!(
                        "trainer_state.json: field '{key}' must be a string"
                    ))
                })
        };
        let req_bool = |val: &Json, key: &str| -> Result<bool> {
            val.get(key).and_then(Json::as_bool).ok_or_else(|| {
                Error::Format(format!(
                    "trainer_state.json: field '{key}' must be a boolean"
                ))
            })
        };
        let req_u64 = |val: &Json, key: &str| -> Result<u64> {
            val.get(key).and_then(Json::as_u64).ok_or_else(|| {
                Error::Format(format!(
                    "trainer_state.json: field '{key}' must be a non-negative integer"
                ))
            })
        };
        let req_u32 = |val: &Json, key: &str| -> Result<u32> {
            u32::try_from(req_u64(val, key)?).map_err(|_| {
                Error::Format(format!("trainer_state.json: field '{key}' overflows u32"))
            })
        };
        let req_usize = |val: &Json, key: &str| -> Result<usize> {
            usize::try_from(req_u64(val, key)?).map_err(|_| {
                Error::Format(format!("trainer_state.json: field '{key}' overflows usize"))
            })
        };
        let req_sha = |val: &Json, key: &str| -> Result<String> {
            let s = req_str(val, key)?;
            if s.len() != 64 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
                return Err(Error::Format(format!(
                    "trainer_state.json: field '{key}' must be 64 lowercase hex characters"
                )));
            }
            Ok(s)
        };

        check_obj(j, TOP_KEYS, OPT_TOP_KEYS, "")?;
        let fmt = req_str(j, "format")?;
        if fmt != TRAINER_STATE_FORMAT {
            return Err(Error::Format(format!(
                "trainer_state.json: unsupported format {fmt:?} (expected {TRAINER_STATE_FORMAT:?})"
            )));
        }
        let ver = req_u64(j, "version")?;
        if ver != TRAINER_STATE_VERSION {
            return Err(Error::Format(format!(
                "trainer_state.json: unsupported version {ver} (expected {TRAINER_STATE_VERSION})"
            )));
        }
        if !j.get("shuffle_state").is_some_and(Json::is_null) {
            return Err(Error::Format(
                "trainer_state.json: non-null shuffle_state is not supported".into(),
            ));
        }
        let optimizer_kind = match j.get("optimizer_kind") {
            None => OPTIMIZER_KIND_ADAMW.to_string(),
            Some(Json::String(s)) if s.parse::<crate::optim::OptimizerKind>().is_ok() => s.clone(),
            Some(Json::String(s)) => {
                return Err(Error::Format(format!(
                    "trainer_state.json: unsupported optimizer_kind {s:?} (expected adamw or riemannion)"
                )));
            }
            Some(_) => {
                return Err(Error::Format(
                    "trainer_state.json: field 'optimizer_kind' must be a string".into(),
                ));
            }
        };
        let save_reason = match j.get("save_reason") {
            None | Some(Json::Null) => None,
            Some(Json::String(s)) => Some(SaveReason::parse(s)?),
            Some(_) => {
                return Err(Error::Format(
                    "trainer_state.json: field 'save_reason' must be a string or null".into(),
                ));
            }
        };
        let train_plan = match j.get("train_plan") {
            None => None,
            Some(val) => Some(SavedTrainPlan::from_json(val)?),
        };
        let (wsp_patch_digest, wsp_patch_digest_present) = match j.get("wsp_patch_digest") {
            None => (None, false),
            Some(Json::Null) => (None, true),
            Some(Json::String(s))
                if s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) =>
            {
                (Some(s.clone()), true)
            }
            Some(_) => {
                return Err(Error::Format(
                    "trainer_state.json: field 'wsp_patch_digest' must be null or 64 lowercase hex characters".into(),
                ));
            }
        };

        let lr_j = j.get("lr_schedule").ok_or_else(|| {
            Error::Format("trainer_state.json: missing field 'lr_schedule'".into())
        })?;
        check_obj(lr_j, LR_KEYS, &[], "lr_schedule")?;
        let kind: LrScheduleKind = req_str(lr_j, "kind")?
            .parse()
            .map_err(|e| Error::Format(format!("trainer_state.json: {e}")))?;
        let lr_schedule = LrScheduleState {
            kind,
            max_lr_bits: req_u32(lr_j, "max_lr_bits")?,
            min_lr_bits: req_u32(lr_j, "min_lr_bits")?,
            warmup_steps: req_usize(lr_j, "warmup_steps")?,
            total_steps: req_usize(lr_j, "total_steps")?,
        };
        // Validate schedule floats immediately (fail closed on NaN/Inf/negative/min>max).
        lr_schedule
            .to_schedule()
            .map_err(|e| Error::Format(format!("trainer_state.json: invalid lr_schedule: {e}")))?;

        let adamw_j = j
            .get("adamw")
            .ok_or_else(|| Error::Format("trainer_state.json: missing field 'adamw'".into()))?;
        let adamw = if adamw_j.is_null() {
            None
        } else {
            check_obj(adamw_j, ADAMW_KEYS, &[], "adamw")?;
            Some(AdamWState {
                b1_bits: req_u32(adamw_j, "b1_bits")?,
                b2_bits: req_u32(adamw_j, "b2_bits")?,
                eps_bits: req_u32(adamw_j, "eps_bits")?,
                weight_decay_bits: req_u32(adamw_j, "weight_decay_bits")?,
                loraplus_lr_ratio_bits: req_u32(adamw_j, "loraplus_lr_ratio_bits")?,
                lr_mults_bits: parse_bits_vec(adamw_j, "lr_mults_bits", "adamw")?,
                wd_mults_bits: parse_bits_vec(adamw_j, "wd_mults_bits", "adamw")?,
            })
        };
        let riemannion = j.get("riemannion").map(RiemannionState::from_json).transpose()?;
        if adamw.is_some() == riemannion.is_some() {
            return Err(Error::Format(
                "trainer_state.json: expected exactly one optimizer block".into(),
            ));
        }

        let params_j = j.get("params").and_then(Json::as_array).ok_or_else(|| {
            Error::Format("trainer_state.json: field 'params' must be an array".into())
        })?;
        let mut params = Vec::with_capacity(params_j.len());
        for (idx, pj) in params_j.iter().enumerate() {
            let pfx = format!("params[{idx}]");
            check_obj(pj, PARAM_KEYS, &[], &pfx)?;
            let shape_j = pj.get("shape").and_then(Json::as_array).ok_or_else(|| {
                Error::Format(format!(
                    "trainer_state.json: field '{pfx}.shape' must be an array"
                ))
            })?;
            let shape: Vec<usize> = shape_j
                .iter()
                .map(|d| {
                    d.as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or_else(|| {
                            Error::Format(format!(
                                "trainer_state.json: field '{pfx}.shape' entries must be integers"
                            ))
                        })
                })
                .collect::<Result<_>>()?;
            let saved_storage_dtype = match pj.get("saved_storage_dtype") {
                Some(Json::Null) => None,
                Some(Json::String(s)) => Some(s.clone()),
                _ => {
                    return Err(Error::Format(format!(
                        "trainer_state.json: field '{pfx}.saved_storage_dtype' must be string or null"
                    )));
                }
            };
            params.push(ParamManifestEntry {
                name: req_str(pj, "name")?,
                shape,
                dtype: req_str(pj, "dtype")?,
                saved_storage_dtype,
            });
        }

        let completed_steps = req_u32(j, "completed_steps")?;
        let ema = j
            .get("ema")
            .map(|v| EmaCheckpointState::from_json(v, completed_steps, lr_schedule.total_steps))
            .transpose()?;
        let peft_type = req_str(j, "peft_type")?;
        if !matches!(peft_type.as_str(), "LORA" | "IA3") {
            return Err(Error::Format(format!(
                "trainer_state.json: invalid peft_type {peft_type:?}"
            )));
        }
        let batch = req_usize(j, "batch")?;
        let accum = req_usize(j, "accum")?;
        let dataset_len = req_usize(j, "dataset_len")?;
        if batch == 0 || accum == 0 || dataset_len == 0 {
            return Err(Error::Format(format!(
                "trainer_state.json: batch ({batch}), accum ({accum}), and dataset_len ({dataset_len}) must be >= 1"
            )));
        }

        let state = TrainerState {
            checkpoint_id: req_sha(j, "checkpoint_id")?,
            adapter_model_sha256: req_sha(j, "adapter_model_sha256")?,
            adapter_config_sha256: req_sha(j, "adapter_config_sha256")?,
            optimizer_state_sha256: req_sha(j, "optimizer_state_sha256")?,
            base_model_sha256: req_sha(j, "base_model_sha256")?,
            wsp_patch_digest,
            tokenizer_sha256: req_sha(j, "tokenizer_sha256")?,
            model_arch_fingerprint: req_str(j, "model_arch_fingerprint")?,
            peft_type,
            peft_experts: req_bool(j, "peft_experts")?,
            seed: req_u64(j, "seed")?,
            dropout_bits: req_u64(j, "dropout_bits")?,
            completed_steps,
            dropout_step: req_u32(j, "dropout_step")?,
            next_example_idx: req_usize(j, "next_example_idx")?,
            dataset_len,
            epoch: req_usize(j, "epoch")?,
            dataset_sha256: req_sha(j, "dataset_sha256")?,
            uses_external_data: req_bool(j, "uses_external_data")?,
            raw_mode: req_bool(j, "raw_mode")?,
            no_append_eos: req_bool(j, "no_append_eos")?,
            batch,
            accum,
            lr_schedule,
            optimizer_kind,
            save_reason,
            train_plan,
            ema,
            preference_objective: j
                .get(PREFERENCE_OBJECTIVE)
                .map(PreferenceObjective::from_json)
                .transpose()?,
            rl_objective: j.get(RL_OBJECTIVE).map(RlObjective::from_json).transpose()?,
            nb_lora: j
                .get("nb_lora")
                .map(NbCheckpointState::from_json)
                .transpose()?,
            adamw,
            riemannion,
            params,
        };
        super::super::nb_state::check_extensions(&state)?;
        super::super::rl_objective::check_state(&state)?;
        Ok((state, wsp_patch_digest_present))
    }
}
