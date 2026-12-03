use eframe::egui;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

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
            .stderr(Stdio::inherit())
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

    fn send(&self, value: Value) -> Result<(), String> {
        let line = serde_json::to_string(&value).map_err(|error| error.to_string())?;
        self.request_tx
            .send(line)
            .map_err(|_| "The local model worker is not accepting requests.".to_owned())
    }
}

fn worker_writer(mut stdin: ChildStdin, request_rx: Receiver<String>, event_tx: Sender<Value>) {
    while let Ok(line) = request_rx.recv() {
        if let Err(error) = writeln!(stdin, "{line}").and_then(|_| stdin.flush()) {
            let _ = event_tx.send(json!({"type": "worker_error", "message": error.to_string()}));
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
                Err(error) => {
                    let _ = event_tx.send(json!({
                        "type": "worker_error",
                        "message": format!("Invalid worker response: {error}")
                    }));
                }
            },
            Err(error) => {
                let _ =
                    event_tx.send(json!({"type": "worker_error", "message": error.to_string()}));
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
    fn label(self) -> &'static str {
        match self {
            Self::Own => "My own writing",
            Self::Consented => "Explicitly consented writing",
            Self::Fictional => "Fictional voice",
        }
    }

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
}

#[derive(Clone, Copy, PartialEq, Eq)]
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
    profile_text: String,
    source_text: String,
    output_text: String,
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
    scroll_target: Option<StudioSection>,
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
            profile_text: String::new(),
            source_text: String::new(),
            output_text: String::new(),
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
            scroll_target: None,
        }
    }

    fn sample_count(&self) -> usize {
        split_sample_blocks(&self.profile_text).len()
    }

    fn can_rewrite(&self) -> bool {
        self.model_ready
            && !self.busy
            && self.attested
            && (3..=10).contains(&self.sample_count())
            && !self.source_text.trim().is_empty()
    }

    fn start_rewrite(&mut self) {
        if !self.can_rewrite() {
            return;
        }
        let request_id = self.next_request_id;
        self.next_request_id += 1;
        let request = json!({
            "type": "rewrite",
            "request_id": request_id,
            "profile_text": self.profile_text,
            "source_text": self.source_text,
            "scope": self.scope.label(),
            "attested": self.attested,
            "intensity": self.intensity.label(),
            "minimal_edit": self.minimal_edit,
        });
        match self.worker.as_ref().map(|worker| worker.send(request)) {
            Some(Ok(())) => {
                self.busy = true;
                self.pending_request_id = Some(request_id);
                self.copy_message.clear();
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
                "ready" => {
                    self.model_ready = true;
                    self.status = "Local model ready".to_owned();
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
                        self.status = format!("Rewriting section {current} of {total} locally…");
                    }
                }
                "response" => {
                    if event.get("request_id").and_then(Value::as_u64) != self.pending_request_id {
                        continue;
                    }
                    self.busy = false;
                    self.pending_request_id = None;
                    if event.get("ok").and_then(Value::as_bool).unwrap_or(false) {
                        self.output_text = event
                            .get("output")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned();
                        let chunks = event
                            .get("chunk_count")
                            .and_then(Value::as_u64)
                            .unwrap_or(1);
                        let seconds = event
                            .get("latency_seconds")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0);
                        let cap_hits = event
                            .get("cap_hit_count")
                            .and_then(Value::as_u64)
                            .unwrap_or(0);
                        self.status = if cap_hits > 0 {
                            format!(
                                "Draft ready in {seconds:.1}s · {chunks} sections · output cap reached in {cap_hits} section(s)"
                            )
                        } else {
                            format!("Draft ready in {seconds:.1}s · {chunks} section(s)")
                        };
                    } else {
                        self.status = event
                            .get("error")
                            .and_then(Value::as_str)
                            .unwrap_or("Rewrite failed. Check the local runtime.")
                            .to_owned();
                    }
                }
                "worker_error" => {
                    self.worker_error = event
                        .get("message")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                    self.model_ready = false;
                    self.status = "Local worker error".to_owned();
                }
                "worker_stopped" => {
                    if self.model_ready {
                        self.model_ready = false;
                        self.status = "Local model worker stopped".to_owned();
                    }
                }
                _ => {}
            }
        }
    }

    fn copy_output(&mut self) {
        if self.output_text.trim().is_empty() {
            return;
        }
        let result = Command::new("/usr/bin/pbcopy")
            .stdin(Stdio::piped())
            .spawn()
            .and_then(|mut child| {
                if let Some(mut stdin) = child.stdin.take() {
                    stdin.write_all(self.output_text.as_bytes())?;
                }
                child.wait()
            });
        self.copy_message = match result {
            Ok(status) if status.success() => "Copied".to_owned(),
            Ok(status) => format!("Clipboard exited with {status}"),
            Err(error) => format!("Could not access clipboard: {error}"),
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
        self.receive_worker_events();
        if self.busy {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(100));
        }

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(color(246, 245, 246))
                    .inner_margin(0.0),
            )
            .show(ui, |ui| {
                let height = ui.available_height();
                let sidebar_width = 240.0;
                let content_width = (ui.available_width() - sidebar_width).max(600.0);

                ui.horizontal_top(|ui| {
                    ui.allocate_ui_with_layout(
                        egui::vec2(sidebar_width, height),
                        egui::Layout::top_down(egui::Align::Min),
                        |sidebar| self.draw_sidebar(sidebar, height),
                    );
                    ui.allocate_ui_with_layout(
                        egui::vec2(content_width, height),
                        egui::Layout::top_down(egui::Align::Min),
                        |content| self.draw_workspace(content, height),
                    );
                });
            });
    }
}

impl VoicebenchApp {
    fn draw_sidebar(&mut self, ui: &mut egui::Ui, height: f32) {
        egui::Frame::new()
            .fill(color(250, 249, 248))
            .inner_margin(egui::Margin::same(16))
            .show(ui, |ui| {
                ui.set_min_height(height);
                ui.label(
                    egui::RichText::new("Voicebench")
                        .size(16.0)
                        .strong()
                        .color(color(35, 34, 39)),
                );

                ui.add_space(32.0);
                ui.label(
                    egui::RichText::new("Workspace")
                        .size(12.0)
                        .color(color(91, 88, 96)),
                );
                ui.add_space(8.0);
                self.sidebar_item(ui, "Voice profile", StudioSection::Profile);
                self.sidebar_item(ui, "Your draft", StudioSection::Draft);
                self.sidebar_item(ui, "Rewritten draft", StudioSection::Result);

                ui.add_space(24.0);
                ui.separator();
                ui.add_space(16.0);
                ui.label(
                    egui::RichText::new("Private by design")
                        .size(12.0)
                        .color(color(91, 88, 96)),
                );
                ui.add_space(8.0);
                ui.label(
                    egui::RichText::new("Samples and drafts stay on this Mac")
                        .size(13.0)
                        .color(color(78, 75, 83)),
                );
            });
    }

    fn sidebar_item(&mut self, ui: &mut egui::Ui, label: &str, section: StudioSection) {
        let selected = self.selected_section == section;
        let fill = if selected {
            color(235, 233, 237)
        } else {
            egui::Color32::TRANSPARENT
        };
        let text_color = if selected {
            color(53, 49, 60)
        } else {
            color(61, 59, 65)
        };
        let response = ui.add_sized(
            [ui.available_width(), 36.0],
            egui::Button::new(egui::RichText::new(label).size(13.0).color(text_color))
                .fill(fill)
                .stroke(if selected {
                    egui::Stroke::new(1.0, color(222, 219, 225))
                } else {
                    egui::Stroke::NONE
                })
                .corner_radius(egui::CornerRadius::same(8)),
        );
        if response.clicked() {
            self.selected_section = section;
            self.scroll_target = Some(section);
        }
        ui.add_space(4.0);
    }

    fn model_status(&self, ui: &mut egui::Ui) {
        let (dot, label) = if self.model_ready {
            (color(41, 125, 83), "Local model ready")
        } else if self.worker_error.is_some() {
            (color(164, 55, 49), "Worker needs attention")
        } else {
            (color(145, 97, 31), "Loading local model")
        };
        ui.horizontal(|ui| {
            let (dot_rect, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
            ui.painter().circle_filled(dot_rect.center(), 3.0, dot);
            ui.label(
                egui::RichText::new(label)
                    .size(12.0)
                    .color(color(74, 71, 79)),
            );
        });
    }

    fn draw_workspace(&mut self, ui: &mut egui::Ui, height: f32) {
        let background = ui.max_rect();
        ui.painter()
            .rect_filled(background, 0.0, color(246, 245, 246));
        ui.set_min_height(height);

        let mut profile_anchor = egui::Rect::NOTHING;
        let mut draft_anchor = egui::Rect::NOTHING;
        let mut result_anchor = egui::Rect::NOTHING;

        egui::Frame::NONE
            .inner_margin(egui::Margin::symmetric(24, 0))
            .show(ui, |content| {
                egui::ScrollArea::vertical()
                    .id_salt("voicebench-workspace")
                    .auto_shrink([false, false])
                    .show(content, |page| {
                page.add_space(24.0);
                page.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.heading(
                            egui::RichText::new("Use writing samples to shape a draft")
                                .size(30.0)
                                .strong()
                                .color(color(35, 34, 39)),
                        );
                        ui.add_space(4.0);
                        ui.label(
                            egui::RichText::new("Samples guide the voice. Your article supplies the content.")
                                .size(13.0)
                                .color(color(78, 75, 83)),
                        );
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        self.model_status(ui);
                    });
                });
                page.add_space(20.0);

                self.draw_consent(page);
                page.add_space(14.0);
                page.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("Voice samples")
                            .size(18.0)
                            .strong()
                            .color(color(35, 34, 39)),
                    );
                    ui.label(
                        egui::RichText::new(format!("{} / 3–10", self.sample_count()))
                            .size(12.0)
                            .color(color(91, 88, 96)),
                    );
                });
                page.add_space(8.0);
                page.columns(2, |columns| {
                    profile_anchor = self.draw_profile_input(&mut columns[0]);
                    draft_anchor = self.draw_source_input(&mut columns[1]);
                });

                page.add_space(16.0);
                self.draw_controls(page);
                page.add_space(16.0);
                result_anchor = self.draw_output(page);

                if let Some(error) = self.worker_error.as_deref() {
                    page.add_space(12.0);
                    egui::Frame::new()
                        .fill(color(250, 239, 237))
                        .corner_radius(egui::CornerRadius::same(12))
                        .inner_margin(egui::Margin::same(16))
                        .show(page, |ui| {
                            ui.label(egui::RichText::new(error).size(13.0).color(color(125, 43, 39)));
                        });
                }
                if self.busy || self.status != "Local model ready" {
                    page.add_space(12.0);
                    page.label(egui::RichText::new(&self.status).size(12.0).color(color(78, 75, 83)));
                }
                page.add_space(24.0);

                if let Some(target) = self.scroll_target.take() {
                    let rect = match target {
                        StudioSection::Profile => profile_anchor,
                        StudioSection::Draft => draft_anchor,
                        StudioSection::Result => result_anchor,
                    };
                    page.scroll_to_rect(rect, Some(egui::Align::Min));
                }
                    });
            });
    }

    fn draw_consent(&mut self, ui: &mut egui::Ui) {
        card(color(255, 255, 255))
            .show(ui, |ui| {
                ui.label(
                    egui::RichText::new("Voice profile scope")
                        .size(16.0)
                        .strong()
                        .color(color(35, 34, 39)),
                );
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new("Select who the writing samples represent")
                        .size(13.0)
                        .color(color(78, 75, 83)),
                );
                ui.add_space(8.0);
                let mut selected_scope = self.scope;
                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(&mut selected_scope, VoiceScope::Own, VoiceScope::Own.label());
                    ui.selectable_value(&mut selected_scope, VoiceScope::Consented, VoiceScope::Consented.label());
                    ui.selectable_value(&mut selected_scope, VoiceScope::Fictional, VoiceScope::Fictional.label());
                });
                if selected_scope != self.scope {
                    self.scope = selected_scope;
                    self.attested = false;
                }
                ui.add_space(8.0);
                ui.checkbox(
                    &mut self.attested,
                    egui::RichText::new(self.scope.attestation())
                        .size(13.0)
                        .color(color(47, 45, 51)),
                );
                ui.label(
                    egui::RichText::new("Your attestation, timestamp, and selected scope are recorded locally. This is not verified proof of ownership or consent.")
                        .size(12.0)
                        .color(color(78, 75, 83)),
                );
            });
    }

    fn draw_profile_input(&mut self, ui: &mut egui::Ui) -> egui::Rect {
        let mut editor_rect = egui::Rect::NOTHING;
        card(color(255, 255, 255)).show(ui, |ui| {
            ui.label(egui::RichText::new("Writing samples").size(15.0).strong().color(color(35, 34, 39)));
            ui.add_space(4.0);
            ui.label(egui::RichText::new("Paste 3–10 samples from this voice. Put `--- SAMPLE ---` on a line between samples.").size(12.0).color(color(78, 75, 83)));
            ui.add_space(8.0);
            editor_rect = ui.add_sized(
                [ui.available_width(), 208.0],
                egui::TextEdit::multiline(&mut self.profile_text)
                    .desired_rows(10)
                    .text_color(color(35, 34, 39))
                    .background_color(color(255, 255, 255))
                    .hint_text(format!("Sample 1…\n\n{SAMPLE_SEPARATOR}\n\nSample 2…\n\n{SAMPLE_SEPARATOR}\n\nSample 3…")),
            ).rect;
            ui.add_space(8.0);
            ui.label(egui::RichText::new("Samples guide style; your article remains the source").size(12.0).color(color(78, 75, 83)));
        });
        editor_rect
    }

    fn draw_source_input(&mut self, ui: &mut egui::Ui) -> egui::Rect {
        let mut editor_rect = egui::Rect::NOTHING;
        card(color(255, 255, 255)).show(ui, |ui| {
            ui.label(
                egui::RichText::new("Your article or draft")
                    .size(15.0)
                    .strong()
                    .color(color(35, 34, 39)),
            );
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new(
                    "Paste the draft to reshape. Long articles are processed in sections",
                )
                .size(12.0)
                .color(color(78, 75, 83)),
            );
            ui.add_space(8.0);
            editor_rect = ui
                .add_sized(
                    [ui.available_width(), 208.0],
                    egui::TextEdit::multiline(&mut self.source_text)
                        .text_color(color(35, 34, 39))
                        .background_color(color(255, 255, 255))
                        .desired_rows(10)
                        .hint_text("Paste your article or draft here…"),
                )
                .rect;
            ui.add_space(8.0);
            ui.label(
                egui::RichText::new(format!(
                    "{} words",
                    self.source_text.split_whitespace().count()
                ))
                .size(12.0)
                .color(color(83, 80, 88)),
            );
        });
        editor_rect
    }

    fn draw_controls(&mut self, ui: &mut egui::Ui) {
        card(color(255, 255, 255)).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(egui::RichText::new("Rewrite intensity").size(14.0).strong().color(color(35, 34, 39)));
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.intensity, Intensity::Light, "Light");
                        ui.selectable_value(&mut self.intensity, Intensity::Standard, "Standard");
                        ui.selectable_value(&mut self.intensity, Intensity::Full, "Full");
                    });
                });
                ui.add_space(24.0);
                ui.vertical(|ui| {
                    ui.label(egui::RichText::new("Editing preference").size(14.0).strong().color(color(35, 34, 39)));
                    ui.add_space(8.0);
                    ui.checkbox(&mut self.minimal_edit, egui::RichText::new("Keep edits minimal").size(13.0).color(color(47, 45, 51)));
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let rewrite_enabled = self.can_rewrite();
                let (button_text, button_fill) = if rewrite_enabled {
                    (egui::Color32::WHITE, color(85, 65, 107))
                } else {
                    (color(69, 66, 74), color(234, 232, 236))
                };
                let button = egui::Button::new(
                    egui::RichText::new(if self.busy {
                        "Rewriting…"
                    } else {
                        "Rewrite draft"
                    })
                    .size(14.0)
                    .strong()
                    .color(button_text),
                )
                .fill(button_fill)
                .min_size(egui::vec2(160.0, 44.0))
                .corner_radius(egui::CornerRadius::same(9))
                .stroke(egui::Stroke::NONE);
                if ui.add_enabled(rewrite_enabled, button).clicked() {
                    self.start_rewrite();
                }
                });
            });
            ui.add_space(8.0);
            ui.label(egui::RichText::new("Minimal edits is prompt guidance, not a sentence-level check. Review every rewrite for meaning and factual detail.").size(12.0).color(color(78, 75, 83)));
            if !self.can_rewrite() {
                let next = if !self.model_ready {
                    "Waiting for the local model to finish loading…"
                } else if !self.attested {
                    "Choose a profile scope and confirm the attestation to continue"
                } else if !(3..=10).contains(&self.sample_count()) {
                    "Add 3–10 voice samples to enable rewriting"
                } else if self.source_text.trim().is_empty() {
                    "Add your article or draft to enable rewriting"
                } else {
                    "Rewrite in progress…"
                };
                ui.add_space(8.0);
                ui.label(egui::RichText::new(next).size(12.0).color(color(78, 75, 83)));
            }
        });
    }

    fn draw_output(&mut self, ui: &mut egui::Ui) -> egui::Rect {
        let mut editor_rect = egui::Rect::NOTHING;
        card(color(255, 255, 255)).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        egui::RichText::new("Rewritten draft")
                            .size(18.0)
                            .strong()
                            .color(color(35, 34, 39)),
                    );
                    ui.label(
                        egui::RichText::new(
                            "Experimental output · review every fact, name, number, and caveat",
                        )
                        .size(12.0)
                        .color(color(94, 65, 40)),
                    );
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add_enabled(
                            !self.output_text.trim().is_empty(),
                            egui::Button::new("Copy draft").min_size(egui::vec2(104.0, 36.0)),
                        )
                        .clicked()
                    {
                        self.copy_output();
                    }
                    if !self.copy_message.is_empty() {
                        ui.label(
                            egui::RichText::new(&self.copy_message)
                                .size(12.0)
                                .color(color(78, 75, 83)),
                        );
                    }
                });
            });
            ui.add_space(8.0);
            editor_rect = ui
                .add_sized(
                    [ui.available_width(), 240.0],
                    egui::TextEdit::multiline(&mut self.output_text)
                        .text_color(color(35, 34, 39))
                        .background_color(color(255, 255, 255))
                        .desired_rows(12)
                        .hint_text("Your local rewrite will appear here…"),
                )
                .rect;
        });
        ui.add_space(8.0);
        ui.label(egui::RichText::new("Samples, source text, and output stay in memory. Only consent attestation metadata is recorded locally.").size(12.0).color(color(78, 75, 83)));
        editor_rect
    }
}

fn color(r: u8, g: u8, b: u8) -> egui::Color32 {
    egui::Color32::from_rgb(r, g, b)
}

fn card(fill: egui::Color32) -> egui::Frame {
    egui::Frame::new()
        .fill(fill)
        .stroke(egui::Stroke::new(1.0, color(224, 221, 224)))
        .corner_radius(egui::CornerRadius::same(14))
        .inner_margin(egui::Margin::same(20))
}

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
            .with_inner_size([1220.0, 900.0])
            .with_min_inner_size([1000.0, 760.0]),
        ..Default::default()
    };
    eframe::run_native(
        APP_TITLE,
        options,
        Box::new(|cc| {
            let mut visuals = egui::Visuals::light();
            visuals.disabled_alpha = 0.82;
            visuals.override_text_color = Some(color(35, 34, 39));
            visuals.weak_text_color = Some(color(91, 88, 96));
            visuals.panel_fill = color(246, 245, 246);
            visuals.window_fill = color(250, 249, 248);
            visuals.extreme_bg_color = color(255, 255, 255);
            visuals.text_edit_bg_color = Some(color(255, 255, 255));
            visuals.selection.bg_fill = color(229, 226, 231);
            visuals.selection.stroke = egui::Stroke::new(1.0, color(85, 65, 107));
            visuals.widgets.noninteractive.fg_stroke.color = color(35, 34, 39);
            visuals.widgets.inactive.fg_stroke.color = color(47, 45, 51);
            visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, color(224, 221, 224));
            visuals.widgets.inactive.weak_bg_fill = color(246, 245, 246);
            visuals.widgets.hovered.fg_stroke.color = color(35, 34, 39);
            visuals.widgets.hovered.weak_bg_fill = color(239, 237, 240);
            visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0, color(168, 157, 176));
            visuals.widgets.active.fg_stroke.color = color(35, 34, 39);
            visuals.widgets.active.bg_stroke = egui::Stroke::new(1.5, color(85, 65, 107));
            cc.egui_ctx.set_visuals(visuals);
            cc.egui_ctx.style_mut_of(egui::Theme::Light, |style| {
                style.spacing.item_spacing = egui::vec2(8.0, 8.0);
                style.spacing.button_padding = egui::vec2(12.0, 8.0);
                style.spacing.interact_size = egui::vec2(40.0, 36.0);
            });
            Ok(Box::new(VoicebenchApp::new()))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::split_sample_blocks;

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
}
