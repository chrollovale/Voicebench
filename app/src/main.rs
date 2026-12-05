use eframe::egui;
use generated_contracts::rewrite_request::{
    RewriteRequest, RewriteRequestIntensity, RewriteRequestScope,
};
use generated_contracts::rewrite_result::{RewriteResult, RewriteResultOutputStatus};
use generated_contracts::verification_report::{
    VerificationReport, VerificationReportCheckStatus, VerificationReportIssueSeverity,
    VerificationReportStatus,
};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

mod generated_contracts;
mod tokens;
use generated_contracts::{
    API_VERSION, MAX_PROFILE_CHARS, MAX_PROFILE_SAMPLE_CHARS, MAX_SOURCE_CHARS, SCHEMA_VERSION,
};

const APP_TITLE: &str = "Voicebench";
const SAMPLE_SEPARATOR: &str = "--- SAMPLE ---";

fn workspace_root() -> Option<PathBuf> {
    let env_root = std::env::var_os("VOICEBENCH_ROOT").map(PathBuf::from);
    let manifest_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(Path::to_path_buf);
    let executable_root = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf));
    let candidates = [env_root, manifest_root, executable_root];
    candidates
        .into_iter()
        .flatten()
        .flat_map(|candidate| {
            candidate
                .ancestors()
                .map(Path::to_path_buf)
                .collect::<Vec<_>>()
        })
        .find(|path| {
            path.join("pyproject.toml").is_file()
                && path.join("src/voicebench/local_worker.py").is_file()
        })
}

struct WorkerClient {
    child: Child,
    request_tx: Sender<String>,
    event_rx: Receiver<Value>,
}

fn report_can_be_verified(report: &VerificationReport) -> bool {
    let has_independent_meaning_check = report.checks.iter().any(|check| {
        check.check_id == "independent_meaning_verifier"
            && check.status == VerificationReportCheckStatus::Passed
    });
    let has_passing_red_team_suite = report.checks.iter().any(|check| {
        check.check_id == "red_team_suite" && check.status == VerificationReportCheckStatus::Passed
    });
    report.independent
        && report.red_team_gate_passed
        && has_independent_meaning_check
        && has_passing_red_team_suite
        && !report.checks.is_empty()
        && report
            .checks
            .iter()
            .all(|check| check.status == VerificationReportCheckStatus::Passed)
        && !report
            .issues
            .iter()
            .any(|issue| issue.severity == VerificationReportIssueSeverity::Critical)
}

fn report_matches_run(report: &VerificationReport, run_id: Option<&str>) -> bool {
    run_id.is_some_and(|id| report.run_id == id) && !report.candidate_id.trim().is_empty()
}

impl WorkerClient {
    fn spawn(root: &Path) -> Result<Self, String> {
        let python = root.join(".venv/bin/python");
        if !python.is_file() {
            return Err(format!(
                "Python runtime not found at {}. Install the project environment with `python3.12 -m venv .venv` and `pip install -e .`.",
                python.display()
            ));
        }

        let mut child = Command::new(&python)
            .args(["-m", "voicebench.local_worker"])
            .current_dir(root)
            .env("PYTHONPATH", root.join("src"))
            .env("VOICEBENCH_ROOT", root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|error| format!("Could not start local model worker: {error}"))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Could not connect to the local model worker input.".to_owned())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Could not connect to the local model worker output.".to_owned())?;

        let (request_tx, request_rx) = mpsc::channel::<String>();
        let (event_tx, event_rx) = mpsc::channel::<Value>();
        let writer_event_tx = event_tx.clone();
        thread::spawn(move || worker_writer(stdin, request_rx, writer_event_tx));
        thread::spawn(move || worker_reader(stdout, event_tx));

        Ok(Self {
            child,
            request_tx,
            event_rx,
        })
    }

    fn send(&self, value: &RewriteRequest) -> Result<(), String> {
        let line = serde_json::to_string(&value).map_err(|error| error.to_string())?;
        self.request_tx
            .send(line)
            .map_err(|_| "The local model worker is not accepting requests.".to_owned())
    }
}

fn worker_writer(mut stdin: ChildStdin, request_rx: Receiver<String>, event_tx: Sender<Value>) {
    while let Ok(line) = request_rx.recv() {
        if writeln!(stdin, "{line}")
            .and_then(|_| stdin.flush())
            .is_err()
        {
            let _ = event_tx.send(json!({"type": "worker_error", "code": "IPC_WRITE_FAILED", "message": "The local worker connection closed. Retry the rewrite."}));
            break;
        }
    }
}

fn worker_reader(stdout: impl std::io::Read, event_tx: Sender<Value>) {
    for line in BufReader::new(stdout).lines() {
        match line {
            Ok(line) => match serde_json::from_str::<Value>(&line) {
                Ok(event) => {
                    if event_tx.send(event).is_err() {
                        break;
                    }
                }
                Err(_) => {
                    let _ = event_tx.send(json!({
                        "type": "worker_error",
                        "code": "IPC_INVALID_RESPONSE",
                        "message": "The local worker returned an unreadable response. Restart Voicebench and retry."
                    }));
                }
            },
            Err(error) => {
                let _ = error;
                let _ = event_tx.send(json!({"type": "worker_error", "code": "IPC_READ_FAILED", "message": "The local worker connection ended unexpectedly. Restart Voicebench and retry."}));
                break;
            }
        }
    }
    let _ = event_tx.send(json!({"type": "worker_stopped"}));
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VoiceScope {
    Own,
    Consented,
    Fictional,
}

impl VoiceScope {
    fn attestation(self) -> &'static str {
        match self {
            Self::Own => "I confirm these writing samples are mine.",
            Self::Consented => {
                "I confirm I have explicit permission to use these samples for style adaptation."
            }
            Self::Fictional => {
                "I confirm this profile is fictional and is not intended to impersonate a real person."
            }
        }
    }

    fn short_label(self) -> &'static str {
        match self {
            Self::Own => "Own voice",
            Self::Consented => "Consented voice",
            Self::Fictional => "Fictional voice",
        }
    }

    fn worker_value(self) -> RewriteRequestScope {
        match self {
            Self::Own => RewriteRequestScope::MyOwnWriting,
            Self::Consented => RewriteRequestScope::ExplicitlyConsentedWriting,
            Self::Fictional => RewriteRequestScope::FictionalVoice,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Intensity {
    Light,
    Standard,
    Full,
}

impl Intensity {
    fn label(self) -> &'static str {
        match self {
            Self::Light => "Light",
            Self::Standard => "Standard",
            Self::Full => "Full",
        }
    }

    fn worker_value(self) -> RewriteRequestIntensity {
        match self {
            Self::Light => RewriteRequestIntensity::Light,
            Self::Standard => RewriteRequestIntensity::Standard,
            Self::Full => RewriteRequestIntensity::Full,
        }
    }
}

struct WritingSample {
    text: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResultView {
    Rewrite,
    Changes,
    Original,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StudioSection {
    Profile,
    Draft,
    Result,
}

struct VoicebenchApp {
    _root: Option<PathBuf>,
    worker: Option<WorkerClient>,
    worker_error: Option<String>,
    model_ready: bool,
    samples: Vec<WritingSample>,
    new_sample_text: String,
    add_sample_open: bool,
    attestation_open: bool,
    attestation_initial_scope: VoiceScope,
    attestation_recorded: bool,
    drop_message: Option<String>,
    example_loaded: bool,
    source_text: String,
    rewrite_source_text: String,
    output_text: String,
    edited_output_text: String,
    meaning_check: Option<Value>,
    meaning_check_stale: bool,
    result_view: ResultView,
    scope: VoiceScope,
    attested: bool,
    intensity: Intensity,
    minimal_edit: bool,
    busy: bool,
    next_request_id: u64,
    pending_request_id: Option<u64>,
    status: String,
    copy_message: String,
    selected_section: StudioSection,
    reset_stage_scroll: bool,
    dark_mode: bool,
    progress: Option<(u64, u64)>,
    rewrite_error: Option<String>,
    reset_confirmation_open: bool,
}

impl VoicebenchApp {
    fn new() -> Self {
        let root = workspace_root();
        let (worker, worker_error) = match root.as_deref() {
            Some(root) => match WorkerClient::spawn(root) {
                Ok(worker) => (Some(worker), None),
                Err(error) => (None, Some(error)),
            },
            None => (
                None,
                Some("Could not locate the Voicebench project runtime. Keep this app inside the project folder.".to_owned()),
            ),
        };
        Self {
            _root: root,
            worker,
            worker_error,
            model_ready: false,
            samples: Vec::new(),
            new_sample_text: String::new(),
            add_sample_open: false,
            attestation_open: true,
            attestation_initial_scope: VoiceScope::Own,
            attestation_recorded: false,
            drop_message: None,
            example_loaded: false,
            source_text: String::new(),
            rewrite_source_text: String::new(),
            output_text: String::new(),
            edited_output_text: String::new(),
            meaning_check: None,
            meaning_check_stale: false,
            result_view: ResultView::Rewrite,
            scope: VoiceScope::Own,
            attested: false,
            intensity: Intensity::Standard,
            minimal_edit: true,
            busy: false,
            next_request_id: 1,
            pending_request_id: None,
            status: "Starting the local model…".to_owned(),
            copy_message: String::new(),
            selected_section: StudioSection::Profile,
            reset_stage_scroll: true,
            dark_mode: false,
            progress: None,
            rewrite_error: None,
            reset_confirmation_open: false,
        }
    }

    fn sample_count(&self) -> usize {
        self.samples.len()
    }

    fn profile_payload(&self) -> String {
        join_profile_samples(self.samples.iter().map(|sample| sample.text.as_str()))
    }

    fn can_rewrite(&self) -> bool {
        self.model_ready
            && !self.busy
            && self.attested
            && (3..=10).contains(&self.sample_count())
            && self.profile_payload().chars().count() <= MAX_PROFILE_CHARS
            && self
                .samples
                .iter()
                .all(|sample| sample.text.chars().count() <= MAX_PROFILE_SAMPLE_CHARS)
            && !self.source_text.trim().is_empty()
            && self.source_text.chars().count() <= MAX_SOURCE_CHARS
    }

    fn start_rewrite(&mut self) {
        if !self.can_rewrite() {
            return;
        }
        let request_id = self.next_request_id;
        self.next_request_id += 1;
        self.rewrite_source_text.clone_from(&self.source_text);
        let request = RewriteRequest {
            schema_version: SCHEMA_VERSION.to_owned(),
            api_version: API_VERSION.to_owned(),
            r#type: "rewrite".to_owned(),
            request_id: request_id as i64,
            profile_text: self.profile_payload(),
            source_text: self.source_text.clone(),
            scope: self.scope.worker_value(),
            attested: self.attested,
            intensity: self.intensity.worker_value(),
            minimal_edit: self.minimal_edit,
        };
        match self.worker.as_ref().map(|worker| worker.send(&request)) {
            Some(Ok(())) => {
                self.busy = true;
                self.pending_request_id = Some(request_id);
                self.copy_message.clear();
                self.rewrite_error = None;
                self.meaning_check = None;
                self.meaning_check_stale = false;
                self.progress = None;
                self.result_view = ResultView::Rewrite;
                self.selected_section = StudioSection::Result;
                self.reset_stage_scroll = true;
                self.status = "Preparing the local rewrite…".to_owned();
            }
            Some(Err(error)) => self.status = error,
            None => self.status = "The local model worker is unavailable.".to_owned(),
        }
    }

    fn receive_worker_events(&mut self) {
        let Some(worker) = self.worker.as_ref() else {
            return;
        };
        for event in worker.event_rx.try_iter() {
            let kind = event
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default();
            match kind {
                "worker_status" => {
                    if let Some(message) = event.get("message").and_then(Value::as_str) {
                        self.status = message.to_owned();
                    }
                }
                "ready" => {
                    if event.get("api_version").and_then(Value::as_str) == Some(API_VERSION) {
                        self.model_ready = true;
                        self.status = if event
                            .get("independent_verifier_ready")
                            .and_then(Value::as_bool)
                            .unwrap_or(false)
                        {
                            "Local models ready"
                        } else {
                            "Local rewrite ready · independent verifier unavailable"
                        }
                        .to_owned();
                    } else {
                        self.model_ready = false;
                        self.worker_error = Some(
                            "The local worker uses an unsupported protocol version. Update Voicebench and its runtime together.".to_owned(),
                        );
                        self.status = "Local protocol mismatch".to_owned();
                    }
                }
                "progress" => {
                    let request_id = event.get("request_id").and_then(Value::as_u64);
                    if request_id == self.pending_request_id {
                        let current = event
                            .get("chunk_index")
                            .and_then(Value::as_u64)
                            .unwrap_or(0);
                        let total = event
                            .get("chunk_count")
                            .and_then(Value::as_u64)
                            .unwrap_or(0);
                        self.status = if event.get("stage").and_then(Value::as_str)
                            == Some("meaning_check")
                        {
                            format!("Checking meaning in section {current} of {total} locally…")
                        } else if matches!(
                            event.get("stage").and_then(Value::as_str),
                            Some("minimal_edit_fit" | "minimal_edit_rewrite")
                        ) {
                            format!(
                                "Preserving only the sentences that fit in section {current} of {total}…"
                            )
                        } else {
                            format!("Rewriting section {current} of {total} locally…")
                        };
                        self.progress = Some((current, total));
                    }
                }
                "response" => {
                    if event.get("request_id").and_then(Value::as_u64) != self.pending_request_id {
                        continue;
                    }
                    self.busy = false;
                    self.pending_request_id = None;
                    let response = match serde_json::from_value::<RewriteResult>(event.clone()) {
                        Ok(response)
                            if response.schema_version == SCHEMA_VERSION
                                && response.api_version == API_VERSION =>
                        {
                            response
                        }
                        _ => {
                            self.rewrite_error = Some(
                                "The local worker returned an unsupported or invalid response. The rewrite was discarded.".to_owned(),
                            );
                            self.status = "Invalid local response".to_owned();
                            continue;
                        }
                    };
                    if response.ok {
                        let mut output_status = response
                            .output_status
                            .clone()
                            .unwrap_or(RewriteResultOutputStatus::Unverified);
                        let mut verification_report = response.verification_report.clone();
                        let report_status_matches = response
                            .verification_report
                            .as_ref()
                            .filter(|report| report_matches_run(report, response.run_id.as_deref()))
                            .map(|report| match (&output_status, &report.status) {
                                (
                                    RewriteResultOutputStatus::Verified,
                                    VerificationReportStatus::Verified,
                                )
                                | (
                                    RewriteResultOutputStatus::Flagged,
                                    VerificationReportStatus::Flagged,
                                )
                                | (
                                    RewriteResultOutputStatus::Unverified,
                                    VerificationReportStatus::Unverified,
                                ) => true,
                                _ => false,
                            })
                            .unwrap_or(false);
                        let Some(output) = response
                            .output
                            .clone()
                            .filter(|text| !text.trim().is_empty())
                        else {
                            self.rewrite_error =
                                Some("The local model returned no rewrite text.".to_owned());
                            self.status = "Empty local response".to_owned();
                            continue;
                        };
                        if !report_status_matches {
                            self.rewrite_error = Some(
                                "The verification report was missing or inconsistent. The rewrite was discarded.".to_owned(),
                            );
                            self.status = "Invalid verification report".to_owned();
                            continue;
                        }
                        if output_status == RewriteResultOutputStatus::Verified
                            && !verification_report
                                .as_ref()
                                .is_some_and(report_can_be_verified)
                        {
                            if let Some(report) = verification_report.as_mut() {
                                let has_findings = !report.issues.is_empty()
                                    || report.checks.iter().any(|check| {
                                        check.status == VerificationReportCheckStatus::Flagged
                                    });
                                output_status = if has_findings {
                                    RewriteResultOutputStatus::Flagged
                                } else {
                                    RewriteResultOutputStatus::Unverified
                                };
                                report.status = if has_findings {
                                    VerificationReportStatus::Flagged
                                } else {
                                    VerificationReportStatus::Unverified
                                };
                                report.summary = if has_findings {
                                    "A check reported a possible issue, so the output is FLAGGED for review.".to_owned()
                                } else {
                                    "The worker did not provide the independent verifier and passing red-team evidence required for VERIFIED. Review this output manually.".to_owned()
                                };
                            }
                        } else if output_status == RewriteResultOutputStatus::Unverified {
                            if let Some(report) = verification_report.as_mut() {
                                if !report.issues.is_empty()
                                    || report.checks.iter().any(|check| {
                                        check.status == VerificationReportCheckStatus::Flagged
                                    })
                                {
                                    output_status = RewriteResultOutputStatus::Flagged;
                                    report.status = VerificationReportStatus::Flagged;
                                    report.summary = "A check reported a possible issue, so the output is FLAGGED for review.".to_owned();
                                }
                            }
                        }
                        self.output_text = output;
                        self.edited_output_text = self.output_text.clone();
                        self.meaning_check = verification_report
                            .as_ref()
                            .and_then(|report| serde_json::to_value(report).ok());
                        self.meaning_check_stale = false;
                        self.attestation_recorded = true;
                        let chunks = response.chunk_count.unwrap_or(1);
                        let seconds = response.latency_seconds.unwrap_or(0.0);
                        let cap_hits = response.cap_hit_count.unwrap_or(0);
                        let assurance = match output_status {
                            RewriteResultOutputStatus::Verified => "VERIFIED",
                            RewriteResultOutputStatus::Flagged => "FLAGGED · review required",
                            RewriteResultOutputStatus::Unverified => "UNVERIFIED · review manually",
                        };
                        self.status = if cap_hits > 0 {
                            format!(
                                "Draft ready in {seconds:.1}s · {chunks} sections · output cap reached in {cap_hits} section(s) · {assurance}"
                            )
                        } else {
                            format!(
                                "Draft ready in {seconds:.1}s · {chunks} section(s) · {assurance}"
                            )
                        };
                    } else {
                        self.rewrite_error = Some(response.error_message.unwrap_or_else(|| {
                            "Rewrite failed. Check the local runtime.".to_owned()
                        }));
                        self.status = "Rewrite could not finish".to_owned();
                    }
                }
                "worker_error" => {
                    self.worker_error = event
                        .get("message")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                    self.model_ready = false;
                    self.busy = false;
                    self.pending_request_id = None;
                    self.status = "Local worker error".to_owned();
                }
                "worker_stopped" => {
                    self.model_ready = false;
                    if self.busy {
                        self.rewrite_error = Some("The local worker stopped before the rewrite finished. No verification result was produced.".to_owned());
                    }
                    self.busy = false;
                    self.pending_request_id = None;
                    self.status = "Local model worker stopped".to_owned();
                }
                _ => {}
            }
        }
    }

    fn copy_output(&mut self) {
        if self.edited_output_text.trim().is_empty() {
            return;
        }
        self.copy_message = match copy_text_to_clipboard(&self.edited_output_text) {
            Ok(()) => "Copied".to_owned(),
            Err(error) => error,
        };
    }

    fn save_output(&mut self) {
        if self.edited_output_text.trim().is_empty() {
            return;
        }
        let result = Command::new("/usr/bin/osascript")
            .args([
                "-e",
                "POSIX path of (choose file name with prompt \"Save rewritten text\" default name \"voicebench-rewrite.txt\")",
            ])
            .output();
        self.copy_message = match result {
            Ok(output) if output.status.success() => {
                let path = String::from_utf8_lossy(&output.stdout).trim().to_owned();
                match std::fs::write(path, &self.edited_output_text) {
                    Ok(()) => "Saved .txt".to_owned(),
                    Err(error) => format!("Could not save: {error}"),
                }
            }
            Ok(output) if String::from_utf8_lossy(&output.stderr).contains("User canceled") => {
                "Save cancelled".to_owned()
            }
            Ok(output) => format!(
                "Save dialog failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ),
            Err(error) => format!("Could not open the save dialog: {error}"),
        };
    }
}

impl Drop for VoicebenchApp {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.as_mut() {
            let _ = worker.child.kill();
            let _ = worker.child.wait();
        }
    }
}

impl eframe::App for VoicebenchApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.receive_worker_events();
        tokens::apply(&ctx, self.dark_mode);
        self.handle_file_drops(&ctx);
        if self.busy {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(100));
        }

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(tokens::palette(self.dark_mode).canvas)
                    .inner_margin(0.0),
            )
            .show(ui, |ui| {
                let size = ui.available_size();
                let compact = size.x < 1_080.0;
                let sidebar_width = if compact { 72.0 } else { 220.0 };
                ui.horizontal_top(|ui| {
                    ui.allocate_ui_with_layout(
                        egui::vec2(sidebar_width, size.y),
                        egui::Layout::top_down(egui::Align::Min),
                        |sidebar| self.draw_sidebar(sidebar, compact),
                    );
                    ui.allocate_ui_with_layout(
                        egui::vec2((size.x - sidebar_width).max(0.0), size.y),
                        egui::Layout::top_down(egui::Align::Min),
                        |workspace| self.draw_workspace(workspace),
                    );
                });
            });

        if self.attestation_open {
            self.draw_attestation_sheet(&ctx);
        }
        if self.add_sample_open {
            self.draw_add_sample_sheet(&ctx);
        }
        if self.reset_confirmation_open {
            self.draw_reset_confirmation(&ctx);
        }
    }
}

impl VoicebenchApp {
    fn handle_file_drops(&mut self, ctx: &egui::Context) {
        let dropped = ctx.input(|input| input.raw.dropped_files.clone());
        for file in dropped {
            if self.samples.len() >= 10 {
                self.drop_message = Some("This voice already has 10 samples".to_owned());
                break;
            }
            let path = file.path().to_path_buf();
            if path.as_os_str().is_empty() {
                self.drop_message = Some("Drop a local .txt or .md file".to_owned());
                continue;
            }
            let extension = path
                .extension()
                .and_then(|extension| extension.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            if !matches!(extension.as_str(), "txt" | "md") {
                self.drop_message = Some("Voice samples must be .txt or .md files".to_owned());
                continue;
            }
            let size = std::fs::metadata(&path).map(|meta| meta.len()).unwrap_or(0);
            if size > 1_000_000 {
                self.drop_message = Some("That file is over the 1 MB sample limit".to_owned());
                continue;
            }
            match std::fs::read_to_string(&path) {
                Ok(text) if !text.trim().is_empty() => {
                    if text.chars().count() > MAX_PROFILE_SAMPLE_CHARS {
                        self.drop_message = Some(format!(
                            "That sample exceeds the {} character limit",
                            MAX_PROFILE_SAMPLE_CHARS
                        ));
                        continue;
                    }
                    let separator_chars = if self.samples.is_empty() {
                        0
                    } else {
                        SAMPLE_SEPARATOR.chars().count() + 2
                    };
                    if self.profile_payload().chars().count()
                        + text.chars().count()
                        + separator_chars
                        > MAX_PROFILE_CHARS
                    {
                        self.drop_message = Some(format!(
                            "Combined samples exceed the {MAX_PROFILE_CHARS} character limit"
                        ));
                        continue;
                    }
                    self.samples.push(WritingSample { text });
                    self.example_loaded = false;
                    self.drop_message = Some("Sample added".to_owned());
                }
                Ok(_) => self.drop_message = Some("That file is empty".to_owned()),
                Err(_) => self.drop_message = Some("Could not read that text file".to_owned()),
            }
        }
    }

    fn retry_worker(&mut self) {
        if let Some(mut worker) = self.worker.take() {
            let _ = worker.child.kill();
            let _ = worker.child.wait();
        }
        self.worker_error = None;
        self.model_ready = false;
        self.status = "Starting the local model…".to_owned();
        if let Some(root) = self._root.as_deref() {
            match WorkerClient::spawn(root) {
                Ok(worker) => self.worker = Some(worker),
                Err(error) => self.worker_error = Some(error),
            }
        } else {
            self.worker_error = Some(
                "Could not locate the Voicebench project. Open the app from inside its project folder."
                    .to_owned(),
            );
        }
    }

    fn new_voice(&mut self) {
        self.samples.clear();
        self.source_text.clear();
        self.rewrite_source_text.clear();
        self.output_text.clear();
        self.edited_output_text.clear();
        self.meaning_check = None;
        self.meaning_check_stale = false;
        self.attested = false;
        self.attestation_recorded = false;
        self.open_attestation();
        self.example_loaded = false;
        self.rewrite_error = None;
        self.copy_message.clear();
        self.selected_section = StudioSection::Profile;
        self.reset_stage_scroll = true;
    }

    fn open_attestation(&mut self) {
        self.attestation_initial_scope = self.scope;
        self.attestation_open = true;
    }

    fn cancel_attestation(&mut self) {
        self.scope = self.attestation_initial_scope;
        self.attested = false;
        self.attestation_recorded = false;
        self.attestation_open = false;
        self.reset_stage_scroll = true;
    }

    fn request_new_voice(&mut self) {
        if self.busy {
            self.status =
                "Wait for the current rewrite to finish before starting a new voice.".to_owned();
            return;
        }
        if !self.samples.is_empty()
            || !self.source_text.trim().is_empty()
            || !self.edited_output_text.trim().is_empty()
        {
            self.reset_confirmation_open = true;
        } else {
            self.new_voice();
        }
    }

    fn load_example(&mut self) {
        self.samples = vec![
            WritingSample {
                text: "A useful idea rarely arrives all at once. It usually begins as a small observation, then becomes clearer when we give it room to breathe. I prefer to follow that thread before deciding where it leads.".to_owned(),
            },
            WritingSample {
                text: "I tried a different routine this week, mostly to see what would happen. The change was modest, but I noticed that the quieter start made it easier to focus on the work in front of me.".to_owned(),
            },
            WritingSample {
                text: "The plan is simple: make one change, pay attention, and keep what helps. There is no need to turn a small improvement into a grand theory. A clear note is often enough.".to_owned(),
            },
        ];
        self.source_text = "A new project often feels difficult at the beginning. Breaking it into smaller steps can make the work easier to understand and complete.".to_owned();
        self.output_text.clear();
        self.edited_output_text.clear();
        self.scope = VoiceScope::Fictional;
        self.attested = false;
        self.attestation_recorded = false;
        self.open_attestation();
        self.example_loaded = true;
        self.selected_section = StudioSection::Profile;
        self.reset_stage_scroll = true;
        self.drop_message =
            Some("Example content loaded. It is invented for a preview.".to_owned());
    }

    fn sample_metrics(&self) -> (usize, usize, usize, usize, Vec<usize>) {
        let mut words = 0;
        let mut lengths = Vec::new();
        for sample in &self.samples {
            words += word_count(&sample.text);
            lengths.extend(sentence_word_counts(&sample.text));
        }
        let sentences = lengths.len();
        let average = if sentences == 0 { 0 } else { words / sentences };
        (self.samples.len(), words, sentences, average, lengths)
    }

    fn readiness_reason(&self) -> Option<&'static str> {
        if !self.attested {
            Some("Confirm the voice scope first")
        } else if !(3..=10).contains(&self.samples.len()) {
            Some("Add at least 3 writing samples")
        } else if self
            .samples
            .iter()
            .any(|sample| sample.text.chars().count() > MAX_PROFILE_SAMPLE_CHARS)
            || self.profile_payload().chars().count() > MAX_PROFILE_CHARS
        {
            Some("Shorten samples to fit the local profile size limit")
        } else if self.source_text.trim().is_empty() {
            Some("Add a draft to rewrite")
        } else if self.source_text.chars().count() > MAX_SOURCE_CHARS {
            Some("Shorten the draft to fit the local preview size limit")
        } else if !self.model_ready {
            Some("Wait for the local model to finish loading")
        } else if self.busy {
            Some("A rewrite is already in progress")
        } else {
            None
        }
    }

    fn draw_sidebar(&mut self, ui: &mut egui::Ui, compact: bool) {
        let p = tokens::palette(self.dark_mode);
        egui::Frame::new()
            .fill(p.sidebar)
            .inner_margin(egui::Margin::symmetric(if compact { 10 } else { 16 }, 18))
            .show(ui, |ui| {
                ui.set_min_height(ui.available_height());
                ui.horizontal(|ui| {
                    draw_brand_mark(ui, p.accent);
                    if !compact {
                        ui.label(egui::RichText::new("Voicebench").size(17.0).color(p.ink));
                    }
                });
                ui.add_space(tokens::SPACE_6);

                if !compact {
                    ui.label(
                        egui::RichText::new("Studio")
                            .size(13.0)
                            .color(p.ink_secondary),
                    );
                    ui.add_space(tokens::SPACE_2);
                }
                for (label, icon, section) in [
                    ("Voice profile", IconKind::Voice, StudioSection::Profile),
                    ("Your draft", IconKind::Draft, StudioSection::Draft),
                    ("Rewrite result", IconKind::Result, StudioSection::Result),
                ] {
                    let response = sidebar_button(
                        ui,
                        label,
                        icon,
                        self.selected_section == section,
                        compact,
                        p,
                    );
                    if response.clicked() {
                        self.selected_section = section;
                        self.reset_stage_scroll = true;
                    }
                    if response.hovered() && compact {
                        response.clone().on_hover_text(label);
                    }
                }

                ui.add_space(tokens::SPACE_2);
                let response = new_voice_button(ui, compact, p);
                if response.clicked() {
                    self.request_new_voice();
                }
                if compact {
                    response.on_hover_text("Start a new voice");
                }

                ui.add_space(tokens::SPACE_6);
                if !compact {
                    ui.separator();
                    ui.add_space(tokens::SPACE_4);
                    ui.label(
                        egui::RichText::new("Current session")
                            .size(12.0)
                            .color(p.ink_secondary),
                    );
                    ui.add_space(tokens::SPACE_2);
                    ui.label(
                        egui::RichText::new(format!("{} samples", self.samples.len()))
                            .size(13.0)
                            .color(p.ink),
                    );
                }

                ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
                    let theme_label = if self.dark_mode {
                        "Light appearance"
                    } else {
                        "Dark appearance"
                    };
                    let theme_response = theme_button(ui, compact, theme_label, p);
                    if theme_response.on_hover_text(theme_label).clicked() {
                        self.dark_mode = !self.dark_mode;
                    }
                    ui.add_space(tokens::SPACE_2);
                    let local = if self.model_ready {
                        "On-device model ready"
                    } else if self.worker_error.is_some() {
                        "Local model unavailable"
                    } else {
                        "Loading local model"
                    };
                    let chip = egui::Frame::new()
                        .fill(p.chrome)
                        .stroke(egui::Stroke::new(1.0, p.border))
                        .corner_radius(egui::CornerRadius::same(12))
                        .inner_margin(egui::Margin::symmetric(10, 8));
                    chip.show(ui, |ui| {
                        if compact {
                            let (rect, _) = ui
                                .allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                            ui.painter().circle_filled(
                                rect.center(),
                                4.0,
                                if self.model_ready {
                                    p.success
                                } else {
                                    p.warning
                                },
                            );
                        } else {
                            ui.label(
                                egui::RichText::new("Private on this Mac")
                                    .size(12.0)
                                    .color(p.ink),
                            );
                            ui.label(egui::RichText::new(local).size(12.0).color(p.ink_secondary));
                        }
                    });
                });
            });
    }

    fn draw_workspace(&mut self, ui: &mut egui::Ui) {
        let p = tokens::palette(self.dark_mode);
        egui::Frame::NONE
            .inner_margin(egui::Margin::symmetric(24, 18))
            .show(ui, |ui| {
                self.draw_header(ui, p);
                ui.add_space(tokens::SPACE_4);
                ui.separator();
                ui.add_space(tokens::SPACE_3);

                let dock_height = if self.selected_section == StudioSection::Profile {
                    84.0
                } else {
                    158.0
                };
                let body_height =
                    (ui.available_height() - dock_height - tokens::SPACE_3).max(120.0);
                let mut stage_scroll = egui::ScrollArea::vertical()
                    .id_salt("voicebench-stage-scroll")
                    .max_height(body_height)
                    .auto_shrink([false, false]);
                if self.reset_stage_scroll {
                    stage_scroll = stage_scroll.vertical_scroll_offset(0.0);
                }
                stage_scroll.show(ui, |body| match self.selected_section {
                    StudioSection::Profile => self.draw_voice_stage(body, p),
                    StudioSection::Draft => self.draw_draft_stage(body, p),
                    StudioSection::Result => self.draw_result_stage(body, p),
                });
                self.reset_stage_scroll = false;
                ui.add_space(tokens::SPACE_3);
                if self.selected_section == StudioSection::Profile {
                    self.draw_voice_footer(ui, p);
                } else {
                    self.draw_control_dock(ui, p);
                }
            });
    }

    fn draw_header(&mut self, ui: &mut egui::Ui, p: tokens::Palette) {
        let (title, subtitle) = match self.selected_section {
            StudioSection::Profile => ("Shape a voice", "Build a profile from writing samples"),
            StudioSection::Draft => ("Bring a draft", "Your draft supplies the facts and meaning"),
            StudioSection::Result => (
                "Review the rewrite",
                "Compare the new draft with your original",
            ),
        };
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.label(egui::RichText::new(title).size(30.0).color(p.ink));
                ui.label(
                    egui::RichText::new(subtitle)
                        .size(14.0)
                        .color(p.ink_secondary),
                );
            });
            let action_size = egui::vec2(ui.available_width(), 52.0);
            ui.allocate_ui_with_layout(
                action_size,
                egui::Layout::right_to_left(egui::Align::Center),
                |ui| {
                    if self.selected_section == StudioSection::Profile {
                        if ui
                            .add_enabled(
                                self.samples.len() < 10,
                                capsule_button("Add sample", p.accent, p.accent_ink),
                            )
                            .clicked()
                        {
                            self.add_sample_open = true;
                        }
                        if self.samples.is_empty()
                            && ui.add(subtle_button("Try example", p)).clicked()
                        {
                            self.load_example();
                        }
                    }
                    self.draw_model_status(ui, p);
                },
            );
        });
        ui.add_space(tokens::SPACE_4);
        ui.horizontal_wrapped(|ui| {
            self.stepper_item(ui, "Voice", StudioSection::Profile, p);
            self.stepper_item(ui, "Draft", StudioSection::Draft, p);
            self.stepper_item(ui, "Result", StudioSection::Result, p);
            let scope_width = ui.available_width();
            ui.allocate_ui_with_layout(
                egui::vec2(scope_width, 36.0),
                egui::Layout::right_to_left(egui::Align::Center),
                |ui| {
                    let scope_text = if self.attestation_recorded {
                        format!("{} · recorded locally", self.scope.short_label())
                    } else if self.attested {
                        format!("{} · confirmed", self.scope.short_label())
                    } else {
                        format!("{} · not confirmed", self.scope.short_label())
                    };
                    let pill = egui::Frame::new()
                        .fill(p.chrome)
                        .stroke(egui::Stroke::new(1.0, p.border))
                        .corner_radius(egui::CornerRadius::same(18))
                        .inner_margin(egui::Margin::symmetric(12, 6));
                    pill.show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(scope_text)
                                    .size(12.0)
                                    .color(p.ink_secondary),
                            );
                            if !self.attested && ui.small_button("Confirm").clicked() {
                                self.open_attestation();
                            }
                        });
                    });
                },
            );
        });
    }

    fn stepper_item(
        &mut self,
        ui: &mut egui::Ui,
        label: &str,
        section: StudioSection,
        p: tokens::Palette,
    ) {
        let selected = self.selected_section == section;
        let enabled = match section {
            StudioSection::Profile => true,
            StudioSection::Draft => true,
            StudioSection::Result => {
                !self.output_text.is_empty() || self.busy || self.rewrite_error.is_some()
            }
        };
        let button = egui::Button::new(egui::RichText::new(label).size(13.0).color(if selected {
            p.ink
        } else {
            p.ink_secondary
        }))
        .fill(if selected {
            p.paper
        } else {
            egui::Color32::TRANSPARENT
        })
        .stroke(if selected {
            egui::Stroke::new(1.0, p.border)
        } else {
            egui::Stroke::NONE
        })
        .corner_radius(egui::CornerRadius::same(18));
        if ui.add_enabled(enabled, button).clicked() {
            self.selected_section = section;
            self.reset_stage_scroll = true;
        }
    }

    fn draw_model_status(&mut self, ui: &mut egui::Ui, p: tokens::Palette) {
        let (label, dot) = if self.model_ready {
            ("Model ready", p.success)
        } else if self.worker_error.is_some() {
            ("Model needs attention", p.error)
        } else {
            ("Loading model", p.warning)
        };
        let frame = egui::Frame::new()
            .fill(p.chrome)
            .stroke(egui::Stroke::new(1.0, p.border))
            .corner_radius(egui::CornerRadius::same(18))
            .inner_margin(egui::Margin::symmetric(11, 7));
        frame.show(ui, |ui| {
            ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
                ui.painter().circle_filled(rect.center(), 3.5, dot);
                ui.label(egui::RichText::new(label).size(12.0).color(p.ink));
                if self.worker_error.is_some() && ui.small_button("Retry").clicked() {
                    self.retry_worker();
                }
            });
        });
    }

    fn draw_voice_stage(&mut self, ui: &mut egui::Ui, p: tokens::Palette) {
        self.draw_voice_card(ui, p);
        ui.add_space(tokens::SPACE_5);
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("Writing samples")
                    .size(19.0)
                    .color(p.ink),
            );
            ui.label(
                egui::RichText::new(format!("{} of 10", self.samples.len()))
                    .size(13.0)
                    .color(p.ink_secondary),
            );
        });
        ui.add_space(tokens::SPACE_2);
        ui.label(
            egui::RichText::new(
                "Add 3–10 pieces from the same voice. Each stays separate and labeled.",
            )
            .size(13.0)
            .color(p.ink_secondary),
        );
        if let Some(message) = self.drop_message.as_deref() {
            ui.add_space(tokens::SPACE_2);
            ui.label(egui::RichText::new(message).size(12.0).color(
                if message.contains("could")
                    || message.contains("limit")
                    || message.contains("must")
                {
                    p.error
                } else {
                    p.ink_secondary
                },
            ));
        }
        if self.copy_message.starts_with("Sample ") {
            ui.label(egui::RichText::new(&self.copy_message).size(12.0).color(
                if self.copy_message.ends_with("clipboard") {
                    p.success
                } else {
                    p.error
                },
            ));
        }
        ui.add_space(tokens::SPACE_3);
        egui::ScrollArea::horizontal()
            .id_salt("voice-specimens")
            .auto_shrink([false, true])
            .show(ui, |ui| {
                ui.horizontal_top(|ui| {
                    for index in 0..self.samples.len() {
                        self.draw_sample_card(ui, index, p);
                    }
                    if self.samples.len() < 10 {
                        let dropped = ui.ctx().input(|input| !input.raw.hovered_files.is_empty());
                        let fill = if dropped {
                            p.accent_soft
                        } else {
                            p.paper_subtle
                        };
                        let frame = egui::Frame::new()
                            .fill(fill)
                            .stroke(egui::Stroke::new(
                                if dropped { 2.0 } else { 1.0 },
                                if dropped { p.accent } else { p.border },
                            ))
                            .corner_radius(egui::CornerRadius::same(tokens::RADIUS_CARD))
                            .inner_margin(egui::Margin::same(16));
                        frame.show(ui, |ui| {
                            ui.set_min_size(egui::vec2(220.0, 210.0));
                            ui.vertical_centered(|ui| {
                                ui.add_space(32.0);
                                ui.label(egui::RichText::new("+").size(34.0).color(p.accent));
                                ui.label(
                                    egui::RichText::new("Add a specimen")
                                        .size(15.0)
                                        .color(p.ink),
                                );
                                ui.label(
                                    egui::RichText::new("Paste text or drop a .txt / .md file")
                                        .size(12.0)
                                        .color(p.ink_secondary),
                                );
                                ui.add_space(tokens::SPACE_3);
                                if ui
                                    .add(capsule_button("Choose text", p.accent_soft, p.ink))
                                    .clicked()
                                {
                                    self.add_sample_open = true;
                                }
                            });
                        });
                    }
                });
            });
        ui.add_space(tokens::SPACE_3);
        if self.samples.len() < 3 {
            ui.label(
                egui::RichText::new(format!(
                    "{} more sample{} to reach the minimum",
                    3 - self.samples.len(),
                    if 3 - self.samples.len() == 1 { "" } else { "s" }
                ))
                .size(13.0)
                .color(p.ink_secondary),
            );
        } else if self.samples.len() >= 3 {
            ui.label(
                egui::RichText::new("Sample minimum reached")
                    .size(13.0)
                    .color(p.success),
            );
        }
        if self.attested && !self.attestation_recorded {
            ui.add_space(tokens::SPACE_2);
            ui.label(
                egui::RichText::new("Recorded locally when you run a rewrite · not verified proof")
                    .size(12.0)
                    .color(p.ink_secondary),
            );
        }
    }

    fn draw_voice_card(&mut self, ui: &mut egui::Ui, p: tokens::Palette) {
        let (samples, words, sentences, average, lengths) = self.sample_metrics();
        let accent = voice_accent(samples, words, sentences, average, self.dark_mode);
        let tint = mix(p.paper, accent, if self.dark_mode { 0.18 } else { 0.10 });
        let frame = egui::Frame::new()
            .fill(tint)
            .stroke(egui::Stroke::new(1.0, p.border))
            .corner_radius(egui::CornerRadius::same(tokens::RADIUS_HERO))
            .inner_margin(egui::Margin::same(22));
        frame.show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(egui::RichText::new("Voice snapshot").size(21.0).color(p.ink));
                    let summary = if samples == 0 {
                        "Your sample rhythm will appear here".to_owned()
                    } else {
                        "Measured from these samples · local only".to_owned()
                    };
                    ui.label(egui::RichText::new(summary).size(13.0).color(p.ink_secondary));
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    draw_sample_ring(ui, samples, accent, p);
                });
            });
            ui.add_space(tokens::SPACE_4);
            ui.separator();
            ui.add_space(tokens::SPACE_3);
            ui.horizontal_wrapped(|ui| {
                metric(ui, "Samples", samples.to_string(), p);
                metric(ui, "Words", words.to_string(), p);
                metric(ui, "Sentences · est.", sentences.to_string(), p);
                metric(ui, "Words per sentence", if sentences == 0 { "—".to_owned() } else { average.to_string() }, p);
            });
            ui.add_space(tokens::SPACE_3);
            ui.label(egui::RichText::new("Sentence rhythm").size(12.0).color(p.ink_secondary));
            draw_dot_matrix(ui, &lengths, accent, p);
            if samples > 0 {
                ui.label(egui::RichText::new("Sentence boundaries are estimated from punctuation. These counts describe structure, not personality.").size(12.0).color(p.ink_secondary));
            }
        });
    }

    fn draw_sample_card(&mut self, ui: &mut egui::Ui, index: usize, p: tokens::Palette) {
        let mut remove = false;
        let mut copy = false;
        let sample_text = self.samples[index].text.clone();
        let copied_label = format!("Sample {} copied to clipboard", index + 1);
        paper_panel(p, 16, 14).show(ui, |ui| {
            ui.set_min_size(egui::vec2(232.0, 210.0));
            ui.horizontal(|ui| {
                let label = if self.example_loaded {
                    format!("Example {}", index + 1)
                } else {
                    format!("Sample {}", index + 1)
                };
                ui.label(egui::RichText::new(label).size(14.0).color(p.ink));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .small_button("Remove")
                        .on_hover_text("Remove this sample")
                        .clicked()
                    {
                        remove = true;
                    }
                    let copy_label = if self.copy_message == copied_label {
                        "Copied"
                    } else {
                        "Copy"
                    };
                    if ui
                        .small_button(copy_label)
                        .on_hover_text("Copy the full sample text")
                        .clicked()
                    {
                        copy = true;
                    }
                });
            });
            ui.add_space(tokens::SPACE_2);
            let sample = &mut self.samples[index];
            let excerpt = excerpt(&sample.text, 142);
            ui.label(
                egui::RichText::new(excerpt)
                    .font(reading_font())
                    .size(16.0)
                    .color(p.ink)
                    .line_height(Some(23.0)),
            );
            ui.add_space(tokens::SPACE_2);
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!("{} words", word_count(&sample.text)))
                        .size(12.0)
                        .color(p.ink_secondary),
                );
            });
            draw_sample_rhythm(ui, &sample.text, p.accent);
        });
        if copy {
            self.copy_message = match copy_text_to_clipboard(&sample_text) {
                Ok(()) => copied_label,
                Err(error) => format!("Sample copy failed: {error}"),
            };
        }
        if remove {
            self.samples.remove(index);
            self.example_loaded = false;
        }
    }

    fn draw_voice_footer(&mut self, ui: &mut egui::Ui, p: tokens::Palette) {
        glass_card(p, 18, 12).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                let disabled_reason = if !self.attested {
                    Some("Confirm the voice scope before continuing")
                } else if self.samples.len() < 3 {
                    Some("Add at least 3 samples first")
                } else {
                    None
                };
                let enabled = disabled_reason.is_none();
                let button = primary_button("Continue to draft", p);
                let response = ui.add_enabled(enabled, button);
                let response = if let Some(reason) = disabled_reason {
                    response.on_disabled_hover_text(reason)
                } else {
                    response
                };
                if enabled && response.clicked() {
                    self.selected_section = StudioSection::Draft;
                    self.reset_stage_scroll = true;
                }
                ui.label(
                    egui::RichText::new(if enabled {
                        "Next: add the text you want to rewrite"
                    } else {
                        disabled_reason.unwrap_or("Add samples to continue")
                    })
                    .size(13.0)
                    .color(p.ink_secondary),
                );
            });
        });
    }

    fn draw_draft_stage(&mut self, ui: &mut egui::Ui, p: tokens::Palette) {
        if let Some(message) = self.drop_message.as_deref() {
            ui.label(
                egui::RichText::new(message)
                    .size(12.0)
                    .color(p.ink_secondary),
            );
        }
        paper_panel(p, 18, 18).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        egui::RichText::new(if self.example_loaded {
                            "Example draft"
                        } else {
                            "Your draft"
                        })
                        .size(19.0)
                        .color(p.ink),
                    );
                    ui.label(
                        egui::RichText::new("The source text remains the authority for content")
                            .size(13.0)
                            .color(p.ink_secondary),
                    );
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(format!("{} words", word_count(&self.source_text)))
                            .size(13.0)
                            .color(p.ink_secondary),
                    );
                });
            });
            ui.add_space(tokens::SPACE_3);
            let editor_height = ui.available_height().max(360.0).min(520.0);
            ui.add_sized(
                [ui.available_width(), editor_height],
                egui::TextEdit::multiline(&mut self.source_text)
                    .font(reading_font())
                    .text_color(p.ink)
                    .background_color(p.paper)
                    .desired_rows(16)
                    .hint_text("Paste your article or rough draft here…")
                    .frame(egui::Frame::NONE),
            );
            let source_chars = self.source_text.chars().count();
            ui.label(
                egui::RichText::new(format!("{source_chars} / {MAX_SOURCE_CHARS} characters"))
                    .size(12.0)
                    .color(if source_chars > MAX_SOURCE_CHARS {
                        p.warning
                    } else {
                        p.ink_secondary
                    }),
            );
        });
        ui.add_space(tokens::SPACE_3);
        self.draw_warning(
            ui,
            p,
            "A second pass checks meaning with the same local model. It can miss errors; review every fact.",
        );
    }

    fn draw_result_stage(&mut self, ui: &mut egui::Ui, p: tokens::Palette) {
        if self.busy && self.output_text.is_empty() {
            glass_card(p, 18, 18).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.vertical(|ui| {
                        ui.label(
                            egui::RichText::new("Writing locally")
                                .size(18.0)
                                .color(p.ink),
                        );
                        ui.label(
                            egui::RichText::new(&self.status)
                                .size(13.0)
                                .color(p.ink_secondary),
                        );
                    });
                });
                if let Some((current, total)) = self.progress {
                    ui.add_space(tokens::SPACE_3);
                    ui.add(
                        egui::ProgressBar::new(if total == 0 {
                            0.0
                        } else {
                            current as f32 / total as f32
                        })
                        .text(format!("Section {current} of {total}")),
                    );
                }
            });
        } else if let Some(error) = self
            .rewrite_error
            .as_deref()
            .or(self.worker_error.as_deref())
            .map(str::to_owned)
        {
            self.draw_error(ui, p, &error);
        } else if self.edited_output_text.is_empty() {
            empty_state(
                ui,
                p,
                "No rewrite yet",
                "Add a draft, then shape it with the samples in your voice profile.",
            );
        } else {
            let match_count =
                exact_sentence_matches(&self.rewrite_source_text, &self.edited_output_text);
            let total_sentences = sentence_word_counts(&self.edited_output_text).len();
            paper_panel(p, 18, 18).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    result_tab(ui, &mut self.result_view, ResultView::Rewrite, "Rewrite");
                    result_tab(ui, &mut self.result_view, ResultView::Changes, "Changes");
                    result_tab(ui, &mut self.result_view, ResultView::Original, "Original");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(capsule_button("Copy text", p.accent, p.accent_ink))
                            .clicked()
                        {
                            self.copy_output();
                        }
                        if ui.add(subtle_button("Save .txt", p)).clicked() {
                            self.save_output();
                        }
                        if !self.copy_message.is_empty() {
                            ui.label(
                                egui::RichText::new(&self.copy_message)
                                    .size(12.0)
                                    .color(p.success),
                            );
                        }
                    });
                });
                ui.add_space(tokens::SPACE_3);
                if self.meaning_check.is_some() {
                    self.draw_meaning_check(ui, p);
                    ui.add_space(tokens::SPACE_3);
                }
                match self.result_view {
                    ResultView::Rewrite => {
                        ui.label(
                            egui::RichText::new("Rewrite")
                                .size(13.0)
                                .color(p.ink_secondary),
                        );
                        ui.add_space(tokens::SPACE_2);
                        let height = ui.available_height().max(320.0).min(520.0);
                        let before = self.edited_output_text.clone();
                        ui.add_sized(
                            [ui.available_width(), height],
                            egui::TextEdit::multiline(&mut self.edited_output_text)
                                .font(reading_font())
                                .text_color(p.ink)
                                .background_color(p.paper)
                                .desired_rows(12)
                                .frame(egui::Frame::NONE),
                        );
                        if before != self.edited_output_text {
                            self.copy_message.clear();
                            self.meaning_check_stale = true;
                        }
                    }
                    ResultView::Changes => {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "Exact sentence matches: {match_count} of {total_sentences}"
                                ))
                                .size(13.0)
                                .color(p.ink),
                            );
                            ui.label(
                                egui::RichText::new("Text comparison only · not a meaning check")
                                    .size(12.0)
                                    .color(p.ink_secondary),
                            );
                        });
                        ui.add_space(tokens::SPACE_3);
                        let matches = matching_output_sentences(
                            &self.rewrite_source_text,
                            &self.edited_output_text,
                        );
                        for (sentence, unchanged) in matches {
                            let text = if unchanged {
                                egui::RichText::new(sentence)
                                    .font(reading_font())
                                    .size(16.0)
                                    .color(p.ink_secondary)
                            } else {
                                egui::RichText::new(sentence)
                                    .font(reading_font())
                                    .size(16.0)
                                    .color(p.ink)
                                    .underline()
                            };
                            ui.add(egui::Label::new(text).wrap());
                            ui.add_space(tokens::SPACE_2);
                        }
                    }
                    ResultView::Original => {
                        ui.label(
                            egui::RichText::new("Original draft")
                                .size(13.0)
                                .color(p.ink_secondary),
                        );
                        ui.add_space(tokens::SPACE_2);
                        egui::ScrollArea::vertical()
                            .max_height(500.0)
                            .show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(&self.rewrite_source_text)
                                        .font(reading_font())
                                        .size(16.0)
                                        .color(p.ink)
                                        .line_height(Some(26.0)),
                                );
                            });
                    }
                }
            });
            ui.add_space(tokens::SPACE_3);
            self.draw_warning(
                ui,
                p,
                "Experimental output · review every name, number, quote, and caveat",
            );
        }
    }

    fn draw_control_dock(&mut self, ui: &mut egui::Ui, p: tokens::Palette) {
        glass_card(p, 20, 14).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        egui::RichText::new("Intensity")
                            .size(12.0)
                            .color(p.ink_secondary),
                    );
                    ui.horizontal(|ui| {
                        for intensity in [Intensity::Light, Intensity::Standard, Intensity::Full] {
                            ui.selectable_value(&mut self.intensity, intensity, intensity.label());
                        }
                    });
                });
                ui.add_space(tokens::SPACE_4);
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.minimal_edit, "Keep edits minimal")
                        .on_hover_text(
                            "An experimental local fit judge keeps sentences it considers on-voice exactly as written. Its judgment is not calibrated yet.",
                        );
                    ui.label(
                        egui::RichText::new("Experimental fit judge")
                            .size(11.0)
                            .color(p.ink_secondary),
                    );
                });
                ui.add_space(tokens::SPACE_4);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let label = if self.busy {
                        "Writing…"
                    } else if self.selected_section == StudioSection::Result {
                        "Rewrite again"
                    } else {
                        "Rewrite in my voice"
                    };
                    let reason = self.readiness_reason();
                    let response = ui.add_enabled(reason.is_none(), primary_button(label, p));
                    let response = if let Some(reason) = reason {
                        response.on_disabled_hover_text(reason)
                    } else {
                        response
                    };
                    if response.clicked() && reason.is_none() {
                        self.start_rewrite();
                    }
                });
            });
            if self.busy {
                ui.add_space(tokens::SPACE_2);
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(
                        egui::RichText::new(&self.status)
                            .size(12.0)
                            .color(p.ink_secondary),
                    );
                });
                if let Some((current, total)) = self.progress {
                    ui.add(
                        egui::ProgressBar::new(if total == 0 {
                            0.0
                        } else {
                            current as f32 / total as f32
                        })
                        .text(format!("Section {current} of {total}")),
                    );
                }
            }
        });
    }

    fn draw_warning(&self, ui: &mut egui::Ui, p: tokens::Palette, text: &str) {
        let frame = egui::Frame::new()
            .fill(p.warning_bg)
            .stroke(egui::Stroke::new(1.0, p.warning_bg))
            .corner_radius(egui::CornerRadius::same(12))
            .inner_margin(egui::Margin::symmetric(14, 10));
        frame.show(ui, |ui| {
            ui.label(egui::RichText::new(text).size(13.0).color(p.warning));
        });
    }

    fn draw_meaning_check(&self, ui: &mut egui::Ui, p: tokens::Palette) {
        let independent = self
            .meaning_check
            .as_ref()
            .and_then(|check| check.get("independent"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let status = self
            .meaning_check
            .as_ref()
            .and_then(|check| check.get("status"))
            .and_then(Value::as_str)
            .unwrap_or("unavailable");
        let (label, color, fill) = if self.meaning_check_stale {
            ("Text edited after check", p.warning, p.warning_bg)
        } else {
            match status {
                "VERIFIED" => ("VERIFIED", p.success, p.paper_subtle),
                "FLAGGED" => ("FLAGGED · review required", p.error, p.error_bg),
                _ => ("UNVERIFIED · review manually", p.warning, p.warning_bg),
            }
        };
        egui::Frame::new()
            .fill(fill)
            .stroke(egui::Stroke::new(1.0, p.border))
            .corner_radius(egui::CornerRadius::same(14))
            .inner_margin(egui::Margin::symmetric(14, 12))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(label).size(13.0).strong().color(color));
                    ui.label(
                        egui::RichText::new(if independent {
                            "Meaning review · independent NLI + local checks"
                        } else {
                            "Meaning review · local checks"
                        })
                            .size(12.0)
                            .color(p.ink_secondary),
                    );
                });
                let summary = if self.meaning_check_stale {
                    "This check covers the generated draft, not your edits. Review your changes manually."
                } else {
                    self.meaning_check
                        .as_ref()
                        .and_then(|check| check.get("summary"))
                        .and_then(Value::as_str)
                        .unwrap_or("Review the rewrite against the source.")
                };
                ui.label(egui::RichText::new(summary).size(12.0).color(p.ink));
                if !self.meaning_check_stale {
                    let issues = self
                        .meaning_check
                        .as_ref()
                        .and_then(|check| check.get("issues"))
                        .and_then(Value::as_array);
                    if let Some(issues) = issues.filter(|issues| !issues.is_empty()) {
                        ui.add_space(tokens::SPACE_2);
                        ui.label(
                            egui::RichText::new("Review signals")
                                .size(12.0)
                                .strong()
                                .color(p.ink),
                        );
                        egui::ScrollArea::vertical()
                            .max_height(280.0)
                            .show(ui, |ui| {
                                for (index, issue) in issues.iter().enumerate() {
                                    let section = issue
                                        .get("section")
                                        .and_then(Value::as_u64)
                                        .map(|value| format!("Section {value}"));
                                    let severity = issue
                                        .get("severity")
                                        .and_then(Value::as_str)
                                        .unwrap_or("review");
                                    let issue_color = if severity == "critical" {
                                        p.error
                                    } else {
                                        p.warning
                                    };
                                    let category = issue
                                        .get("category")
                                        .and_then(Value::as_str)
                                        .unwrap_or("Meaning difference");
                                    let explanation = issue
                                        .get("explanation")
                                        .and_then(Value::as_str)
                                        .unwrap_or("Review this section against the source.");
                                    let source_evidence = issue
                                        .get("source_evidence")
                                        .and_then(Value::as_str)
                                        .filter(|value| !value.trim().is_empty());
                                    let rewrite_evidence = issue
                                        .get("rewrite_evidence")
                                        .and_then(Value::as_str)
                                        .filter(|value| !value.trim().is_empty());
                                    let source_sentence = issue
                                        .get("source_sentence")
                                        .and_then(Value::as_u64);
                                    let rewrite_sentence = issue
                                        .get("rewrite_sentence")
                                        .and_then(Value::as_u64);

                                    egui::Frame::new()
                                        .fill(p.paper)
                                        .stroke(egui::Stroke::new(1.0, p.border))
                                        .corner_radius(egui::CornerRadius::same(10))
                                        .inner_margin(egui::Margin::symmetric(10, 8))
                                        .show(ui, |ui| {
                                            ui.horizontal_wrapped(|ui| {
                                                if let Some(section) = &section {
                                                    ui.label(
                                                        egui::RichText::new(section)
                                                            .size(11.0)
                                                            .color(p.ink_secondary),
                                                    );
                                                }
                                                ui.label(
                                                    egui::RichText::new(format!(
                                                        "{} · {}",
                                                        category,
                                                        severity.to_uppercase()
                                                    ))
                                                    .size(12.0)
                                                    .strong()
                                                    .color(issue_color),
                                                );
                                            });
                                            let location = match (source_sentence, rewrite_sentence) {
                                                (Some(source), Some(rewrite)) => Some(format!(
                                                    "Source sentence {source} · rewrite sentence {rewrite}"
                                                )),
                                                (Some(source), None) => {
                                                    Some(format!("Source sentence {source}"))
                                                }
                                                (None, Some(rewrite)) => {
                                                    Some(format!("Rewrite sentence {rewrite}"))
                                                }
                                                (None, None) => None,
                                            };
                                            if let Some(location) = location {
                                                ui.label(
                                                    egui::RichText::new(location)
                                                        .size(11.0)
                                                        .color(p.ink_secondary),
                                                );
                                            }
                                            ui.label(
                                                egui::RichText::new(explanation)
                                                    .size(12.0)
                                                    .color(p.ink),
                                            );
                                            for (label, evidence) in [
                                                ("Source", source_evidence),
                                                ("Rewrite", rewrite_evidence),
                                            ] {
                                                if let Some(evidence) = evidence {
                                                    ui.add_space(tokens::SPACE_1);
                                                    ui.label(
                                                        egui::RichText::new(label)
                                                            .size(10.0)
                                                            .strong()
                                                            .color(p.ink_secondary),
                                                    );
                                                    ui.label(
                                                        egui::RichText::new(evidence)
                                                            .size(12.0)
                                                            .color(p.ink),
                                                    );
                                                }
                                            }
                                        });
                                    if index + 1 < issues.len() {
                                        ui.add_space(tokens::SPACE_2);
                                    }
                                }
                            });
                        ui.label(
                            egui::RichText::new(
                                "Compare each signal with the original. These checks can miss errors or flag harmless rewrites.",
                            )
                            .size(11.0)
                            .color(p.ink_secondary),
                        );
                    }
                    ui.label(
                        egui::RichText::new(if independent {
                            "Independent NLI is available but not calibrated on human-reviewed rewrites. A clean report is not verification; check every fact, name, number, and qualification."
                        } else {
                            "The second-pass model review is not independent. A clean self-check does not verify meaning; review every fact, name, number, and qualification."
                        })
                        .size(11.0)
                        .color(p.ink_secondary),
                    );
                }
            });
    }

    fn draw_error(&mut self, ui: &mut egui::Ui, p: tokens::Palette, error: &str) {
        let frame = egui::Frame::new()
            .fill(p.error_bg)
            .stroke(egui::Stroke::new(1.0, p.border))
            .corner_radius(egui::CornerRadius::same(16))
            .inner_margin(egui::Margin::same(18));
        frame.show(ui, |ui| {
            ui.label(
                egui::RichText::new("The local rewrite stopped")
                    .size(18.0)
                    .color(p.error),
            );
            ui.add_space(tokens::SPACE_2);
            ui.label(egui::RichText::new(error).size(13.0).color(p.ink));
            ui.add_space(tokens::SPACE_3);
            if ui
                .add(capsule_button("Try again", p.accent, p.accent_ink))
                .clicked()
            {
                self.retry_worker();
            }
        });
    }

    fn draw_attestation_sheet(&mut self, ctx: &egui::Context) {
        let p = tokens::palette(self.dark_mode);
        let scope_before_frame = self.scope;
        let mut cancel_requested = false;
        let mut continue_requested = false;
        let modal =
            egui::Modal::new(egui::Id::NULL.with_salt(egui::IdSalt::new("voice-attestation")))
                .frame(paper_panel(p, 22, 24))
                .backdrop_color(egui::Color32::from_black_alpha(if self.dark_mode {
                    155
                } else {
                    90
                }))
                .show(ctx, |ui| {
                    ui.set_width(500.0);
                    ui.label(
                        egui::RichText::new("Before you build this voice")
                            .size(23.0)
                            .color(p.ink),
                    );
                    ui.add_space(tokens::SPACE_2);
                    ui.label(
                        egui::RichText::new("Choose what these samples represent")
                            .size(14.0)
                            .color(p.ink_secondary),
                    );
                    ui.add_space(tokens::SPACE_4);
                    ui.horizontal_wrapped(|ui| {
                        ui.selectable_value(&mut self.scope, VoiceScope::Own, "Mine");
                        ui.selectable_value(&mut self.scope, VoiceScope::Consented, "Consented");
                        ui.selectable_value(&mut self.scope, VoiceScope::Fictional, "Fictional");
                    });
                    ui.add_space(tokens::SPACE_3);
                    ui.checkbox(&mut self.attested, self.scope.attestation());
                    ui.add_space(tokens::SPACE_2);
                    ui.label(
                        egui::RichText::new(
                            "Recorded locally when you run a rewrite. Not verified proof.",
                        )
                        .size(13.0)
                        .color(p.ink_secondary),
                    );
                    ui.add_space(tokens::SPACE_5);
                    ui.horizontal(|ui| {
                        if ui.add(subtle_button("Cancel", p)).clicked() {
                            cancel_requested = true;
                        }
                        if ui
                            .add_enabled(self.attested, primary_button("Confirm and continue", p))
                            .clicked()
                        {
                            continue_requested = true;
                        }
                    });
                });
        let scope_changed = self.scope != scope_before_frame;
        if scope_changed {
            self.attested = false;
            self.attestation_recorded = false;
        }
        if cancel_requested || (modal.should_close() && !continue_requested) {
            self.cancel_attestation();
        } else if continue_requested && !scope_changed {
            self.attestation_open = false;
            self.reset_stage_scroll = true;
        }
    }

    fn draw_reset_confirmation(&mut self, ctx: &egui::Context) {
        let p = tokens::palette(self.dark_mode);
        let modal = egui::Modal::new(
            egui::Id::NULL.with_salt(egui::IdSalt::new("reset-voice-confirmation")),
        )
        .frame(paper_panel(p, 22, 24))
        .backdrop_color(egui::Color32::from_black_alpha(if self.dark_mode {
            155
        } else {
            90
        }))
        .show(ctx, |ui| {
            ui.set_width(430.0);
            ui.label(
                egui::RichText::new("Start a new voice?")
                    .size(22.0)
                    .color(p.ink),
            );
            ui.add_space(tokens::SPACE_2);
            ui.label(
                egui::RichText::new(
                    "Your current samples, draft, and rewrite will be cleared from this session.",
                )
                .size(14.0)
                .color(p.ink_secondary),
            );
            ui.add_space(tokens::SPACE_4);
            ui.horizontal(|ui| {
                if ui.add(subtle_button("Keep working", p)).clicked() {
                    self.reset_confirmation_open = false;
                }
                if ui
                    .add(capsule_button("Start new voice", p.error, p.accent_ink))
                    .clicked()
                {
                    self.reset_confirmation_open = false;
                    self.new_voice();
                }
            });
        });
        if modal.should_close() {
            self.reset_confirmation_open = false;
        }
    }

    fn draw_add_sample_sheet(&mut self, ctx: &egui::Context) {
        let p = tokens::palette(self.dark_mode);
        let modal =
            egui::Modal::new(egui::Id::NULL.with_salt(egui::IdSalt::new("add-writing-sample")))
                .frame(paper_panel(p, 20, 22))
                .backdrop_color(egui::Color32::from_black_alpha(if self.dark_mode {
                    155
                } else {
                    90
                }))
                .show(ctx, |ui| {
                    ui.set_width(570.0);
                    ui.label(
                        egui::RichText::new("Add a specimen")
                            .size(22.0)
                            .color(p.ink),
                    );
                    ui.label(
                        egui::RichText::new("Keep one piece of writing in each card")
                            .size(13.0)
                            .color(p.ink_secondary),
                    );
                    ui.label(
                        egui::RichText::new(format!(
                            "Up to {MAX_PROFILE_SAMPLE_CHARS} characters per sample · {MAX_PROFILE_CHARS} across the profile"
                        ))
                        .size(12.0)
                        .color(p.ink_secondary),
                    );
                    ui.add_space(tokens::SPACE_3);
                    let editor_height =
                        (ui.ctx().content_rect().height() - 360.0).clamp(140.0, 250.0);
                    let editor_width = ui.available_width();
                    egui::ScrollArea::vertical()
                        .id_salt("add-writing-sample-editor")
                        .max_height(editor_height)
                        .min_scrolled_height(editor_height)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.add_sized(
                                [editor_width, editor_height],
                                egui::TextEdit::multiline(&mut self.new_sample_text)
                                    .desired_rows(8)
                                    .font(reading_font())
                                    .text_color(p.ink)
                                    .background_color(p.paper)
                                    .hint_text("Paste one writing sample here…"),
                            );
                        });
                    ui.add_space(tokens::SPACE_3);
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("Text stays on this Mac")
                                .size(12.0)
                                .color(p.ink_secondary),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(subtle_button("Cancel", p)).clicked() {
                                self.add_sample_open = false;
                            }
                            let sample_chars = self.new_sample_text.chars().count();
                            let added_separator = if self.samples.is_empty() {
                                0
                            } else {
                                SAMPLE_SEPARATOR.chars().count() + 2
                            };
                            let combined_chars = self.profile_payload().chars().count()
                                + sample_chars
                                + added_separator;
                            let can_add = !self.new_sample_text.trim().is_empty()
                                && self.samples.len() < 10
                                && sample_chars <= MAX_PROFILE_SAMPLE_CHARS
                                && combined_chars <= MAX_PROFILE_CHARS;
                            if sample_chars > MAX_PROFILE_SAMPLE_CHARS {
                                ui.colored_label(
                                    p.warning,
                                    format!("This sample exceeds the {MAX_PROFILE_SAMPLE_CHARS} character limit."),
                                );
                            } else if combined_chars > MAX_PROFILE_CHARS {
                                ui.colored_label(
                                    p.warning,
                                    format!("Combined samples exceed the {MAX_PROFILE_CHARS} character limit."),
                                );
                            }
                            if ui
                                .add_enabled(
                                    can_add,
                                    capsule_button("Add sample", p.accent, p.accent_ink),
                                )
                                .clicked()
                            {
                                self.samples.push(WritingSample {
                                    text: std::mem::take(&mut self.new_sample_text),
                                });
                                self.example_loaded = false;
                                self.drop_message = None;
                                self.add_sample_open = false;
                            }
                        });
                    });
                });
        if modal.should_close() {
            self.add_sample_open = false;
            self.reset_stage_scroll = true;
        }
    }
}

fn copy_text_to_clipboard(text: &str) -> Result<(), String> {
    let mut child = Command::new("/usr/bin/pbcopy")
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|error| format!("Could not access clipboard: {error}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(text.as_bytes())
            .map_err(|error| format!("Could not write to clipboard: {error}"))?;
    }
    let status = child
        .wait()
        .map_err(|error| format!("Could not finish clipboard write: {error}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("Clipboard exited with {status}"))
    }
}

#[derive(Clone, Copy)]
enum IconKind {
    Voice,
    Draft,
    Result,
}

fn sidebar_button(
    ui: &mut egui::Ui,
    label: &str,
    icon: IconKind,
    selected: bool,
    compact: bool,
    p: tokens::Palette,
) -> egui::Response {
    let response = ui.add_sized(
        [ui.available_width(), 44.0],
        egui::Button::new(egui::RichText::new("").size(13.0).color(p.ink))
            .fill(if selected {
                p.accent_soft
            } else {
                egui::Color32::TRANSPARENT
            })
            .stroke(if selected {
                egui::Stroke::new(1.0, p.border)
            } else {
                egui::Stroke::NONE
            })
            .corner_radius(egui::CornerRadius::same(12)),
    );
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, label));
    let rect = response.rect;
    let icon_rect = egui::Rect::from_center_size(
        rect.left_center() + egui::vec2(22.0, 0.0),
        egui::vec2(18.0, 18.0),
    );
    draw_icon(
        ui.painter(),
        icon_rect,
        icon,
        if selected { p.accent } else { p.ink_secondary },
    );
    if !compact {
        let text_rect = egui::Rect::from_min_max(
            egui::pos2(rect.left() + 40.0, rect.top()),
            egui::pos2(rect.right() - 8.0, rect.bottom()),
        );
        ui.painter().text(
            text_rect.left_center(),
            egui::Align2::LEFT_CENTER,
            label,
            egui::FontId::proportional(13.0),
            p.ink,
        );
    }
    response
}

fn new_voice_button(ui: &mut egui::Ui, compact: bool, p: tokens::Palette) -> egui::Response {
    let label = if compact { "" } else { "New voice" };
    let response = ui.add_sized(
        [ui.available_width(), 42.0],
        egui::Button::new(egui::RichText::new(label).size(13.0).color(p.accent))
            .fill(p.accent_soft)
            .stroke(egui::Stroke::new(1.0, p.border))
            .corner_radius(egui::CornerRadius::same(18)),
    );
    response
        .widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, "Start a new voice"));
    let plus_center = if compact {
        response.rect.center()
    } else {
        response.rect.left_center() + egui::vec2(20.0, 0.0)
    };
    draw_plus(ui.painter(), plus_center, p.accent);
    response
}

fn theme_button(
    ui: &mut egui::Ui,
    compact: bool,
    label: &str,
    p: tokens::Palette,
) -> egui::Response {
    let response = ui.add_sized(
        [ui.available_width(), 42.0],
        subtle_button(if compact { "" } else { label }, p),
    );
    if compact {
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, label));
        draw_theme_icon(ui.painter(), response.rect, label == "Light appearance", p);
    }
    response
}

fn draw_plus(painter: &egui::Painter, center: egui::Pos2, color: egui::Color32) {
    let stroke = egui::Stroke::new(1.7, color);
    painter.line_segment(
        [center - egui::vec2(5.0, 0.0), center + egui::vec2(5.0, 0.0)],
        stroke,
    );
    painter.line_segment(
        [center - egui::vec2(0.0, 5.0), center + egui::vec2(0.0, 5.0)],
        stroke,
    );
}

fn draw_theme_icon(painter: &egui::Painter, rect: egui::Rect, show_sun: bool, p: tokens::Palette) {
    let center = rect.center();
    let color = p.ink_secondary;
    if show_sun {
        painter.circle_filled(center, 4.0, color);
        painter.circle_stroke(center, 7.0, egui::Stroke::new(1.3, color));
        for (x, y) in [
            (0.0, -10.0),
            (0.0, 10.0),
            (-10.0, 0.0),
            (10.0, 0.0),
            (-7.0, -7.0),
            (7.0, -7.0),
            (-7.0, 7.0),
            (7.0, 7.0),
        ] {
            let direction = egui::vec2(x, y).normalized();
            painter.line_segment(
                [center + direction * 9.0, center + direction * 11.0],
                egui::Stroke::new(1.3, color),
            );
        }
    } else {
        painter.circle_filled(center, 8.0, color);
        painter.circle_filled(center + egui::vec2(4.0, -3.0), 7.0, p.chrome);
    }
}

fn draw_icon(painter: &egui::Painter, rect: egui::Rect, icon: IconKind, color: egui::Color32) {
    let stroke = egui::Stroke::new(1.5, color);
    let c = rect.center();
    match icon {
        IconKind::Voice => {
            for (offset, height) in [(-5.0, 7.0), (0.0, 13.0), (5.0, 9.0)] {
                painter.line_segment(
                    [
                        egui::pos2(c.x + offset, c.y - height / 2.0),
                        egui::pos2(c.x + offset, c.y + height / 2.0),
                    ],
                    stroke,
                );
            }
        }
        IconKind::Draft => {
            painter.rect_stroke(rect.shrink(2.0), 3.0, stroke, egui::StrokeKind::Inside);
            painter.line_segment(
                [
                    egui::pos2(rect.left() + 5.0, rect.top() + 6.0),
                    egui::pos2(rect.right() - 5.0, rect.top() + 6.0),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    egui::pos2(rect.left() + 5.0, rect.top() + 10.0),
                    egui::pos2(rect.right() - 7.0, rect.top() + 10.0),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    egui::pos2(rect.left() + 5.0, rect.top() + 14.0),
                    egui::pos2(rect.right() - 9.0, rect.top() + 14.0),
                ],
                stroke,
            );
        }
        IconKind::Result => {
            painter.rect_stroke(rect.shrink(2.0), 3.0, stroke, egui::StrokeKind::Inside);
            painter.line_segment(
                [
                    egui::pos2(rect.left() + 5.0, rect.top() + 7.0),
                    egui::pos2(rect.left() + 8.0, rect.top() + 10.0),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    egui::pos2(rect.left() + 8.0, rect.top() + 10.0),
                    egui::pos2(rect.left() + 13.0, rect.top() + 5.0),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    egui::pos2(rect.left() + 5.0, rect.top() + 14.0),
                    egui::pos2(rect.right() - 4.0, rect.top() + 14.0),
                ],
                stroke,
            );
        }
    }
}

fn draw_brand_mark(ui: &mut egui::Ui, accent: egui::Color32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(28.0, 28.0), egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, 8.0, accent);
    let c = rect.center();
    for (offset, height) in [(-5.0, 7.0), (0.0, 14.0), (5.0, 10.0)] {
        painter.line_segment(
            [
                egui::pos2(c.x + offset, c.y - height / 2.0),
                egui::pos2(c.x + offset, c.y + height / 2.0),
            ],
            egui::Stroke::new(1.7, egui::Color32::WHITE),
        );
    }
}

fn glass_card(p: tokens::Palette, radius: u8, margin: i8) -> egui::Frame {
    egui::Frame::new()
        .fill(p.chrome)
        .stroke(egui::Stroke::new(1.0, p.border))
        .corner_radius(egui::CornerRadius::same(radius))
        .inner_margin(egui::Margin::same(margin))
}

fn paper_panel(p: tokens::Palette, radius: u8, margin: i8) -> egui::Frame {
    egui::Frame::new()
        .fill(p.paper)
        .stroke(egui::Stroke::new(1.0, p.border))
        .corner_radius(egui::CornerRadius::same(radius))
        .inner_margin(egui::Margin::same(margin))
}

fn subtle_button(label: &str, p: tokens::Palette) -> egui::Button<'_> {
    egui::Button::new(egui::RichText::new(label).size(13.0).color(p.ink))
        .fill(p.chrome)
        .stroke(egui::Stroke::new(1.0, p.border))
        .corner_radius(egui::CornerRadius::same(18))
        .min_size(egui::vec2(44.0, 42.0))
}

fn capsule_button(label: &str, fill: egui::Color32, ink: egui::Color32) -> egui::Button<'_> {
    egui::Button::new(egui::RichText::new(label).size(13.0).color(ink))
        .fill(fill)
        .stroke(egui::Stroke::NONE)
        .corner_radius(egui::CornerRadius::same(22))
        .min_size(egui::vec2(116.0, 44.0))
}

fn primary_button(label: &str, p: tokens::Palette) -> egui::Button<'_> {
    capsule_button(label, p.accent, p.accent_ink).min_size(egui::vec2(210.0, 48.0))
}

fn metric(ui: &mut egui::Ui, label: &str, value: String, p: tokens::Palette) {
    ui.vertical(|ui| {
        ui.label(egui::RichText::new(value).size(26.0).color(p.ink));
        ui.label(egui::RichText::new(label).size(12.0).color(p.ink_secondary));
    });
    ui.add_space(tokens::SPACE_4);
}

fn draw_sample_ring(ui: &mut egui::Ui, count: usize, accent: egui::Color32, p: tokens::Palette) {
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(egui::vec2(58.0, 58.0), egui::Sense::hover());
        let center = rect.center();
        ui.painter()
            .circle_stroke(center, 24.0, egui::Stroke::new(4.0, p.border));
        let fraction = (count.min(3) as f32 / 3.0).clamp(0.0, 1.0);
        if fraction > 0.0 {
            let steps = (fraction * 48.0).ceil() as usize;
            let points = (0..=steps)
                .map(|index| {
                    let t = index as f32 / 48.0;
                    let angle = -std::f32::consts::FRAC_PI_2 + t * std::f32::consts::TAU;
                    egui::pos2(center.x + angle.cos() * 24.0, center.y + angle.sin() * 24.0)
                })
                .collect::<Vec<_>>();
            ui.painter()
                .add(egui::Shape::line(points, egui::Stroke::new(4.0, accent)));
        }
        ui.vertical(|ui| {
            ui.label(
                egui::RichText::new(format!("{count} / 3"))
                    .size(16.0)
                    .color(p.ink),
            );
            ui.label(
                egui::RichText::new("minimum")
                    .size(12.0)
                    .color(p.ink_secondary),
            );
        });
    });
}

fn draw_dot_matrix(
    ui: &mut egui::Ui,
    lengths: &[usize],
    accent: egui::Color32,
    p: tokens::Palette,
) {
    let width = ui.available_width().max(80.0);
    let height = 54.0;
    let (rect, _) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::hover());
    let max_sentences = ((width / 10.0).floor() as usize).clamp(1, 64);
    let slice = if lengths.len() > max_sentences {
        &lengths[lengths.len() - max_sentences..]
    } else {
        lengths
    };
    let max_words = slice.iter().copied().max().unwrap_or(1).max(1) as f32;
    let count = slice.len().max(1);
    let slot = width / count as f32;
    for (index, words) in slice.iter().enumerate() {
        let dots = (((*words as f32 / max_words) * 6.0).ceil() as usize).clamp(1, 6);
        for dot in 0..dots {
            let x = rect.left() + slot * (index as f32 + 0.5);
            let y = rect.bottom() - 5.0 - dot as f32 * 7.0;
            ui.painter().circle_filled(egui::pos2(x, y), 2.4, accent);
        }
    }
    if lengths.is_empty() {
        ui.painter().text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "Add samples to see sentence rhythm",
            egui::FontId::proportional(12.0),
            p.ink_secondary,
        );
    } else if lengths.len() > max_sentences {
        ui.painter().text(
            rect.right_bottom(),
            egui::Align2::RIGHT_BOTTOM,
            format!("Last {max_sentences} sentences"),
            egui::FontId::proportional(11.0),
            p.ink_secondary,
        );
    }
}

fn draw_sample_rhythm(ui: &mut egui::Ui, text: &str, accent: egui::Color32) {
    let lengths = sentence_word_counts(text);
    let (rect, _) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), 24.0), egui::Sense::hover());
    let slot = 6.0;
    for (index, words) in lengths.iter().take(24).enumerate() {
        let dots = ((*words as f32 / 3.0).ceil() as usize).clamp(1, 4);
        for dot in 0..dots {
            ui.painter().circle_filled(
                egui::pos2(
                    rect.left() + 4.0 + index as f32 * slot,
                    rect.bottom() - 3.0 - dot as f32 * 5.0,
                ),
                1.8,
                accent,
            );
        }
    }
}

fn empty_state(ui: &mut egui::Ui, p: tokens::Palette, title: &str, body: &str) {
    glass_card(p, 18, 24).show(ui, |ui| {
        ui.set_min_height(230.0);
        ui.vertical_centered(|ui| {
            ui.add_space(tokens::SPACE_5);
            ui.label(egui::RichText::new(title).size(20.0).color(p.ink));
            ui.add_space(tokens::SPACE_2);
            ui.label(egui::RichText::new(body).size(13.0).color(p.ink_secondary));
        });
    });
}

fn result_tab(ui: &mut egui::Ui, selected: &mut ResultView, value: ResultView, label: &str) {
    ui.selectable_value(selected, value, label);
}

fn reading_font() -> egui::FontId {
    egui::FontId::new(17.0, egui::FontFamily::Name("voicebench-reading".into()))
}

fn word_count(text: &str) -> usize {
    text.split_whitespace().count()
}

fn sentence_word_counts(text: &str) -> Vec<usize> {
    let mut counts = Vec::new();
    let mut words = 0usize;
    let mut in_word = false;
    let chars = text.chars().collect::<Vec<_>>();
    for (index, ch) in chars.iter().enumerate() {
        if ch.is_whitespace() {
            in_word = false;
        } else if !in_word {
            words += 1;
            in_word = true;
        }
        if matches!(ch, '.' | '!' | '?') && words > 0 {
            let next_is_closer = chars
                .get(index + 1)
                .is_some_and(|next| matches!(next, '"' | '\'' | ')' | ']' | '”' | '’'));
            let next_is_end = chars
                .get(index + 1)
                .is_none_or(|next| next.is_whitespace() || next_is_closer);
            if next_is_end {
                counts.push(words);
                words = 0;
                in_word = false;
            }
        }
    }
    if words > 0 {
        counts.push(words);
    }
    counts
}

fn sentence_parts(text: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut start = 0;
    let chars = text.char_indices().collect::<Vec<_>>();
    let mut index = 0;
    while index < chars.len() {
        let (byte, ch) = chars[index];
        if matches!(ch, '.' | '!' | '?') {
            let mut boundary = byte + ch.len_utf8();
            let mut next_index = index + 1;
            while let Some((next_byte, next_ch)) = chars.get(next_index) {
                if matches!(next_ch, '"' | '\'' | ')' | ']' | '”' | '’') {
                    boundary = next_byte + next_ch.len_utf8();
                    next_index += 1;
                } else {
                    break;
                }
            }
            let boundary_is_sentence_end = chars
                .get(next_index)
                .is_none_or(|(_, next_ch)| next_ch.is_whitespace());
            if boundary_is_sentence_end {
                let part = text[start..boundary].trim();
                if !part.is_empty() {
                    parts.push(part.to_owned());
                }
                start = boundary;
            }
        }
        index += 1;
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        parts.push(tail.to_owned());
    }
    parts
}

fn matching_output_sentences(source: &str, output: &str) -> Vec<(String, bool)> {
    let mut remaining = sentence_parts(source);
    sentence_parts(output)
        .into_iter()
        .map(|sentence| {
            if let Some(index) = remaining.iter().position(|original| original == &sentence) {
                remaining.remove(index);
                (sentence, true)
            } else {
                (sentence, false)
            }
        })
        .collect()
}

fn exact_sentence_matches(source: &str, output: &str) -> usize {
    matching_output_sentences(source, output)
        .iter()
        .filter(|(_, unchanged)| *unchanged)
        .count()
}

fn join_profile_samples<'a>(samples: impl IntoIterator<Item = &'a str>) -> String {
    samples
        .into_iter()
        .map(str::trim)
        .filter(|sample| !sample.is_empty())
        .collect::<Vec<_>>()
        .join(&format!("\n{SAMPLE_SEPARATOR}\n"))
}

fn excerpt(text: &str, max_chars: usize) -> String {
    let mut chars = text.trim().chars();
    let excerpt = chars.by_ref().take(max_chars).collect::<String>();
    if chars.next().is_some() {
        format!("{excerpt}…")
    } else {
        excerpt
    }
}

fn voice_accent(
    samples: usize,
    words: usize,
    sentences: usize,
    average: usize,
    dark: bool,
) -> egui::Color32 {
    if samples == 0 {
        return tokens::palette(dark).accent;
    }
    let variants = if dark {
        [
            egui::Color32::from_rgb(198, 174, 244),
            egui::Color32::from_rgb(155, 198, 222),
            egui::Color32::from_rgb(218, 177, 157),
            egui::Color32::from_rgb(164, 206, 177),
        ]
    } else {
        [
            egui::Color32::from_rgb(92, 68, 139),
            egui::Color32::from_rgb(49, 101, 132),
            egui::Color32::from_rgb(137, 75, 57),
            egui::Color32::from_rgb(51, 111, 78),
        ]
    };
    variants[(samples.wrapping_mul(17)
        ^ words.wrapping_mul(7)
        ^ sentences.wrapping_mul(11)
        ^ average)
        % variants.len()]
}

fn mix(base: egui::Color32, accent: egui::Color32, amount: f32) -> egui::Color32 {
    let t = amount.clamp(0.0, 1.0);
    egui::Color32::from_rgb(
        (base.r() as f32 * (1.0 - t) + accent.r() as f32 * t) as u8,
        (base.g() as f32 * (1.0 - t) + accent.g() as f32 * t) as u8,
        (base.b() as f32 * (1.0 - t) + accent.b() as f32 * t) as u8,
    )
}

#[cfg(test)]
fn split_sample_blocks(raw: &str) -> Vec<String> {
    let mut blocks = vec![String::new()];
    for line in raw.lines() {
        if line.trim().eq_ignore_ascii_case(SAMPLE_SEPARATOR) {
            blocks.push(String::new());
        } else {
            if let Some(current) = blocks.last_mut() {
                if !current.is_empty() {
                    current.push('\n');
                }
                current.push_str(line);
            }
        }
    }
    blocks
        .into_iter()
        .map(|block| block.trim().to_owned())
        .filter(|block| !block.is_empty())
        .collect()
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 860.0])
            .with_min_inner_size([960.0, 640.0]),
        ..Default::default()
    };
    eframe::run_native(
        APP_TITLE,
        options,
        Box::new(|cc| {
            install_fonts(&cc.egui_ctx);
            tokens::apply(&cc.egui_ctx, false);
            Ok(Box::new(VoicebenchApp::new()))
        }),
    )
}

fn install_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    if let Ok(sf) = std::fs::read("/System/Library/Fonts/SFNS.ttf") {
        fonts.font_data.insert(
            "voicebench-sf".to_owned(),
            std::sync::Arc::new(egui::FontData::from_owned(sf)),
        );
        fonts
            .families
            .get_mut(&egui::FontFamily::Proportional)
            .unwrap()
            .insert(0, "voicebench-sf".to_owned());
    }
    if let Ok(new_york) = std::fs::read("/System/Library/Fonts/NewYork.ttf") {
        fonts.font_data.insert(
            "voicebench-reading-data".to_owned(),
            std::sync::Arc::new(egui::FontData::from_owned(new_york)),
        );
        fonts.families.insert(
            egui::FontFamily::Name("voicebench-reading".into()),
            vec!["voicebench-reading-data".to_owned()],
        );
    } else if let Some(proportional) = fonts.families.get(&egui::FontFamily::Proportional).cloned()
    {
        fonts.families.insert(
            egui::FontFamily::Name("voicebench-reading".into()),
            proportional,
        );
    }
    ctx.set_fonts(fonts);
}

#[cfg(test)]
mod tests {
    use super::generated_contracts::verification_report::{
        VerificationReport, VerificationReportCheck, VerificationReportCheckStatus,
        VerificationReportIssue, VerificationReportIssueSeverity, VerificationReportStatus,
    };
    use super::{
        Intensity, MAX_PROFILE_SAMPLE_CHARS, MAX_SOURCE_CHARS, ResultView, StudioSection,
        VoiceScope, VoicebenchApp, WritingSample, exact_sentence_matches, join_profile_samples,
        report_can_be_verified, report_matches_run, sentence_parts, sentence_word_counts,
        split_sample_blocks,
    };

    #[test]
    fn splits_three_blocks_and_ignores_case_and_padding() {
        let samples =
            " first sample \n\n--- SAMPLE ---\n second sample\n--- sample ---\nthird sample ";
        assert_eq!(
            split_sample_blocks(samples),
            vec!["first sample", "second sample", "third sample"]
        );
    }

    #[test]
    fn empty_delimiter_sections_are_ignored() {
        let samples = "one\n--- SAMPLE ---\n\n--- SAMPLE ---\ntwo";
        assert_eq!(split_sample_blocks(samples), vec!["one", "two"]);
    }

    #[test]
    fn separate_sample_cards_keep_the_worker_delimiter_contract() {
        assert_eq!(
            join_profile_samples([" first ", "", "second", "third"]),
            format!(
                "first\n{}\nsecond\n{}\nthird",
                super::SAMPLE_SEPARATOR,
                super::SAMPLE_SEPARATOR
            )
        );
    }

    #[test]
    fn sentence_stats_and_exact_changes_are_derived_from_text() {
        let source = "A short sentence. A longer original sentence!";
        let output = "A short sentence. A longer revised sentence!";
        assert_eq!(sentence_word_counts(source), vec![3, 4]);
        assert_eq!(sentence_parts(source).len(), 2);
        assert_eq!(exact_sentence_matches(source, output), 1);
    }

    #[test]
    fn cancelling_scope_confirmation_reverts_scope_and_clears_attestation() {
        let mut app = test_app();
        app.scope = VoiceScope::Own;
        app.open_attestation();
        app.scope = VoiceScope::Fictional;
        app.attested = true;
        app.attestation_recorded = true;

        app.cancel_attestation();

        assert!(app.scope == VoiceScope::Own);
        assert!(!app.attested);
        assert!(!app.attestation_recorded);
        assert!(!app.attestation_open);
        assert!(app.reset_stage_scroll);
        assert_eq!(
            app.readiness_reason(),
            Some("Confirm the voice scope first")
        );
    }

    #[test]
    fn independent_red_team_gate_is_required_for_verified_state() {
        let mut report = VerificationReport {
            schema_version: "1.0.0".to_owned(),
            run_id: "run-1".to_owned(),
            candidate_id: "candidate-1".to_owned(),
            status: VerificationReportStatus::Verified,
            summary: String::new(),
            verifier: "test".to_owned(),
            verifier_version: "test-v1".to_owned(),
            independent: false,
            red_team_gate_passed: false,
            section_count: 1,
            checks: vec![
                VerificationReportCheck {
                    check_id: "independent_meaning_verifier".to_owned(),
                    status: VerificationReportCheckStatus::Passed,
                    version: "1".to_owned(),
                    details: None,
                },
                VerificationReportCheck {
                    check_id: "red_team_suite".to_owned(),
                    status: VerificationReportCheckStatus::Passed,
                    version: "1".to_owned(),
                    details: None,
                },
            ],
            issues: vec![],
        };
        assert!(!report_can_be_verified(&report));
        report.independent = true;
        report.red_team_gate_passed = true;
        assert!(report_matches_run(&report, Some("run-1")));
        assert!(!report_matches_run(&report, Some("other-run")));
        assert!(!report_matches_run(&report, None));
        let red_team_check = report.checks.pop().expect("red-team check is present");
        assert!(!report_can_be_verified(&report));
        report.checks.push(red_team_check);
        assert!(report_can_be_verified(&report));
        report.issues.push(VerificationReportIssue {
            severity: VerificationReportIssueSeverity::Critical,
            category: "number".to_owned(),
            source_evidence: None,
            rewrite_evidence: None,
            explanation: "Mismatch".to_owned(),
            section: None,
            source_sentence: None,
            rewrite_sentence: None,
        });
        assert!(!report_can_be_verified(&report));
    }

    #[test]
    fn oversized_profile_and_draft_inputs_are_blocked_before_worker_send() {
        let mut app = test_app();
        app.samples[0].text = "x".repeat(MAX_PROFILE_SAMPLE_CHARS + 1);
        assert_eq!(
            app.readiness_reason(),
            Some("Shorten samples to fit the local profile size limit")
        );
        app.samples[0].text = "A normal writing sample.".to_owned();
        app.source_text = "x".repeat(MAX_SOURCE_CHARS + 1);
        assert_eq!(
            app.readiness_reason(),
            Some("Shorten the draft to fit the local preview size limit")
        );
    }

    #[test]
    fn rewrite_result_contract_rejects_unknown_fields() {
        let valid = serde_json::json!({
            "schema_version": "1.0.0",
            "api_version": "1.0.0",
            "type": "response",
            "request_id": 1,
            "ok": true,
            "run_id": "run-1",
            "output": "Draft",
            "output_status": "UNVERIFIED",
            "verification_report": {
                "schema_version": "1.0.0",
                "run_id": "run-1",
                "candidate_id": "run-1:candidate-1",
                "status": "UNVERIFIED",
                "summary": "Review manually.",
                "verifier": "same model",
                "verifier_version": "meaning-v1",
                "independent": false,
                "red_team_gate_passed": false,
                "section_count": 1,
                "checks": [{"check_id": "review", "status": "passed", "version": "v1"}],
                "issues": [{
                    "severity": "major",
                    "category": "Number",
                    "source_evidence": "9",
                    "rewrite_evidence": "10",
                    "explanation": "The value differs.",
                    "section": 1
                }]
            }
        });
        let decoded = serde_json::from_value::<
            super::generated_contracts::rewrite_result::RewriteResult,
        >(valid.clone());
        assert!(decoded.is_ok());
        let mut invalid = valid;
        invalid["unexpected"] = serde_json::json!(true);
        assert!(
            serde_json::from_value::<super::generated_contracts::rewrite_result::RewriteResult>(
                invalid
            )
            .is_err()
        );
    }

    #[test]
    fn studio_stages_render_at_compact_and_wide_sizes_in_both_themes() {
        let mut app = test_app();
        app.meaning_check = Some(serde_json::json!({
            "status": "FLAGGED",
            "summary": "The model flagged one possible meaning difference. Review the original before using this rewrite.",
            "issues": [{
                "section": 1,
                "severity": "major",
                "category": "Time",
                "source_evidence": "before noon",
                "rewrite_evidence": "at noon",
                "explanation": "The time may have shifted."
            }]
        }));
        let ctx = super::egui::Context::default();
        super::install_fonts(&ctx);

        for dark in [false, true] {
            app.dark_mode = dark;
            super::tokens::apply(&ctx, dark);
            for (width, height) in [(960.0, 640.0), (1280.0, 860.0), (1600.0, 1000.0)] {
                for section in [
                    StudioSection::Profile,
                    StudioSection::Draft,
                    StudioSection::Result,
                ] {
                    app.selected_section = section;
                    app.reset_stage_scroll = true;
                    let input = super::egui::RawInput {
                        screen_rect: Some(super::egui::Rect::from_min_size(
                            super::egui::Pos2::ZERO,
                            super::egui::vec2(width, height),
                        )),
                        ..Default::default()
                    };
                    let mut output = ctx.run_pass(input, |ctx| {
                        let mut root_ui = super::egui::Ui::new(
                            ctx.clone(),
                            super::egui::Id::NULL
                                .with_salt(super::egui::IdSalt::new("studio-render-test-root")),
                            super::egui::UiBuilder::new()
                                .max_rect(super::egui::Rect::from_min_size(
                                    super::egui::Pos2::ZERO,
                                    super::egui::vec2(width, height),
                                ))
                                .layout(super::egui::Layout::top_down(super::egui::Align::Min)),
                        );
                        super::egui::CentralPanel::default()
                            .frame(
                                super::egui::Frame::new()
                                    .fill(super::tokens::palette(dark).canvas)
                                    .inner_margin(0.0),
                            )
                            .show(&mut root_ui, |ui| {
                                let size = ui.available_size();
                                let compact = size.x < 1_080.0;
                                let sidebar_width = if compact { 72.0 } else { 220.0 };
                                ui.horizontal_top(|ui| {
                                    ui.allocate_ui_with_layout(
                                        super::egui::vec2(sidebar_width, size.y),
                                        super::egui::Layout::top_down(super::egui::Align::Min),
                                        |sidebar| app.draw_sidebar(sidebar, compact),
                                    );
                                    ui.allocate_ui_with_layout(
                                        super::egui::vec2(
                                            (size.x - sidebar_width).max(0.0),
                                            size.y,
                                        ),
                                        super::egui::Layout::top_down(super::egui::Align::Min),
                                        |workspace| app.draw_workspace(workspace),
                                    );
                                });
                            });
                    });
                    assert!(
                        output.shapes.len() > 20,
                        "expected visible {section:?} content at {width}×{height} in dark={dark}"
                    );
                    output.textures_delta.clear();
                }
            }
        }
    }

    fn test_app() -> VoicebenchApp {
        VoicebenchApp {
            _root: None,
            worker: None,
            worker_error: None,
            model_ready: true,
            samples: vec![
                WritingSample {
                    text: "The room was quiet before noon. I left the window open.".to_owned(),
                },
                WritingSample {
                    text: "I tried a new routine this morning. It made the first task easier."
                        .to_owned(),
                },
                WritingSample {
                    text: "We kept the plan simple, then changed it when the weather shifted."
                        .to_owned(),
                },
            ],
            new_sample_text: String::new(),
            add_sample_open: false,
            attestation_open: false,
            attestation_initial_scope: VoiceScope::Fictional,
            attestation_recorded: true,
            drop_message: None,
            example_loaded: false,
            source_text:
                "The community garden opens at nine on Saturday. Visitors should bring water."
                    .to_owned(),
            rewrite_source_text:
                "The community garden opens at nine on Saturday. Visitors should bring water."
                    .to_owned(),
            output_text:
                "The community garden opens at nine on Saturday. Bring water when you visit."
                    .to_owned(),
            edited_output_text:
                "The community garden opens at nine on Saturday. Bring water when you visit."
                    .to_owned(),
            meaning_check: None,
            meaning_check_stale: false,
            result_view: ResultView::Rewrite,
            scope: VoiceScope::Fictional,
            attested: true,
            intensity: Intensity::Standard,
            minimal_edit: true,
            busy: false,
            next_request_id: 1,
            pending_request_id: None,
            status: "Local model ready".to_owned(),
            copy_message: String::new(),
            selected_section: StudioSection::Profile,
            reset_stage_scroll: true,
            dark_mode: false,
            progress: None,
            rewrite_error: None,
            reset_confirmation_open: false,
        }
    }
}
