//! Вкладка «Реконструкция»: слоты камер по паспорту калибровки, синхронизация видео,
//! редактор области интереса ROI и предпросмотра сидов, расчёт с отменой и сводка `summary.yaml`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

use eframe::egui::{
    self, Align, Layout, ProgressBar, RichText, ScrollArea, Ui,
};
use lib_cv::calibration::{CalibrationBundle, load_calibration_bundle};
use lib_pipeline::config::{CameraConfig, ReconstructionConfig};
use lib_pipeline::runner::{ProgressUpdate, RunError, run_reconstruction_with_cancel};
use lib_pipeline::summary::ReconstructionSummary;
use lib_ui::icons::{Icon, ghost_icon_button};
use lib_ui::params_ui::show_reconstruction_params;
use lib_ui::quality_report::show_calibration_passport_compact;
use lib_ui::roi_editor::RoiEditor;
use lib_ui::summary_view::show_reconstruction_summary;
use lib_ui::theme::{
    Palette, accent_banner, camera_bar, caption, card, card_compact, card_title, danger_button,
    dashed_separator, font_mono, font_semibold, full_canvas_placeholder, heading,
    inspector_section_label, muted, primary_button, primary_button_full, secondary_button,
    segment_button, segmented_track,
};
use lib_ui::toast::ToastManager;
use lib_ui::video_sync::VideoSyncDeck;

/// Подрежим центральной области вкладки «Реконструкция».
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReconstructionView {
    #[default]
    Cameras,
    RoiAndSeeds,
    Summary,
}

#[derive(Default)]
struct ReconProgressState {
    fraction: f32,
    stage: String,
}

/// Действия вкладки «Реконструкция», передаваемые в `StudioApp`.
#[derive(Debug, Default)]
pub struct ReconstructionTabActions {
    pub go_to_calibration_3d: bool,
    pub open_in_viewer: Option<(PathBuf, Vec<CameraConfig>, Option<ReconstructionSummary>)>,
    pub loaded_calibration: Option<(Arc<CalibrationBundle>, PathBuf)>,
    pub config_dirty: bool,
}

pub struct ReconstructionTab {
    pub view: ReconstructionView,
    pub deck: VideoSyncDeck,
    pub roi_editor: RoiEditor,

    progress: Arc<Mutex<ReconProgressState>>,
    cancel_flag: Option<Arc<AtomicBool>>,
    result_rx: Option<mpsc::Receiver<Result<ReconstructionSummary, RunError>>>,
    started_at: Option<Instant>,
    pub last_summary: Option<ReconstructionSummary>,
    pub last_error: Option<String>,
}

impl Default for ReconstructionTab {
    fn default() -> Self {
        Self {
            view: ReconstructionView::Cameras,
            deck: VideoSyncDeck::new("recon"),
            roi_editor: RoiEditor::default(),
            progress: Arc::new(Mutex::new(ReconProgressState::default())),
            cancel_flag: None,
            result_rx: None,
            started_at: None,
            last_summary: None,
            last_error: None,
        }
    }
}

impl ReconstructionTab {
    pub fn is_running(&self) -> bool {
        self.result_rx.is_some()
    }

    pub fn running_summary(&self) -> Option<(f32, String)> {
        if !self.is_running() {
            return None;
        }
        let guard = self.progress.lock().ok()?;
        Some((guard.fraction, guard.stage.clone()))
    }

    pub fn request_cancel(&self) {
        if let Some(flag) = &self.cancel_flag {
            flag.store(true, Ordering::Relaxed);
        }
    }

    /// Подгоняет число слотов камер в `cfg.cameras` под число камер в активной калибровке.
    pub fn ensure_camera_slots(cfg: &mut ReconstructionConfig, num_cameras: usize) {
        while cfg.cameras.len() < num_cameras {
            cfg.cameras.push(CameraConfig {
                video_path: PathBuf::new(),
                start_time_in_seconds: 0.0,
            });
        }
        cfg.cameras.truncate(num_cameras);
    }

    pub fn poll_worker(&mut self, ctx: &egui::Context, toasts: &mut ToastManager) -> bool {
        let Some(rx) = self.result_rx.as_ref() else {
            return false;
        };
        match rx.try_recv() {
            Ok(Ok(summary)) => {
                self.result_rx = None;
                self.cancel_flag = None;
                self.started_at = None;
                self.last_error = None;
                let msg = format!(
                    "Реконструкция завершена: {} сэмплов, {} → {} треков",
                    summary.samples_processed, summary.initial_seeds, summary.final_live_tracks
                );
                self.last_summary = Some(summary);
                self.view = ReconstructionView::Summary;
                toasts.success(msg);
                true
            }
            Ok(Err(RunError::Cancelled)) => {
                self.result_rx = None;
                self.cancel_flag = None;
                self.started_at = None;
                toasts.info("Реконструкция отменена");
                false
            }
            Ok(Err(RunError::Failed(err))) => {
                self.result_rx = None;
                self.cancel_flag = None;
                self.started_at = None;
                self.last_error = Some(err.clone());
                toasts.error("Ошибка реконструкции", err);
                false
            }
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(80));
                false
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.result_rx = None;
                self.cancel_flag = None;
                self.started_at = None;
                let msg = "Поток реконструкции завершился без результата".to_owned();
                self.last_error = Some(msg.clone());
                toasts.error("Аварийное завершение", msg);
                false
            }
        }
    }

    pub fn start_reconstruction(
        &mut self,
        ctx: &egui::Context,
        cfg: &mut ReconstructionConfig,
        calib: &Arc<CalibrationBundle>,
    ) {
        if self.is_running() {
            return;
        }
        self.deck.sync_offsets_into(&mut cfg.cameras);
        let config_clone = cfg.clone();
        let calib_clone = Arc::clone(calib);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let progress = Arc::clone(&self.progress);
        if let Ok(mut g) = progress.lock() {
            g.fraction = 0.0;
            g.stage = "Подготовка…".to_owned();
        }
        let (tx, rx) = mpsc::channel();
        let ctx_bg = ctx.clone();

        std::thread::spawn(move || {
            let mut on_progress = |u: ProgressUpdate| {
                if let Ok(mut g) = progress.lock() {
                    g.fraction = u.fraction;
                    g.stage = u.stage;
                }
                ctx_bg.request_repaint();
            };
            let res =
                run_reconstruction_with_cancel(&config_clone, &calib_clone, &cancel_bg, &mut on_progress);
            let _ = tx.send(res);
            ctx_bg.request_repaint();
        });

        self.cancel_flag = Some(cancel);
        self.result_rx = Some(rx);
        self.started_at = Some(Instant::now());
        self.last_error = None;
    }

    /// Проверяет готовность конфига и соответствие разрешений видео паспорту калибровки.
    fn readiness_error(
        &self,
        cfg: &ReconstructionConfig,
        calib: Option<&CalibrationBundle>,
    ) -> Option<String> {
        let Some(calib) = calib else {
            return Some("Загрузите или выполните калибровку камер".to_owned());
        };
        let n = calib.export.cameras.len();
        if cfg.cameras.len() != n {
            return Some(format!("Ожидается {n} видео по числу камер в калибровке"));
        }
        for (i, cam) in cfg.cameras.iter().enumerate() {
            if cam.video_path.as_os_str().is_empty() {
                return Some(format!("Не выбрано видео для камеры {i}"));
            }
            for j in (i + 1)..cfg.cameras.len() {
                if cfg.cameras[j].video_path == cam.video_path {
                    return Some(format!(
                        "Один и тот же видеофайл выбран для камер {i} и {j}"
                    ));
                }
            }
            if let Some(err) = self.deck.open_error(i) {
                return Some(format!("Камера {i}: {err}"));
            }
            if let Some(dur) = self.deck.video_duration(i)
                && dur > 0.0
                && (cam.start_time_in_seconds < 0.0 || cam.start_time_in_seconds >= dur)
            {
                return Some(format!(
                    "Камера {i}: время старта {:.3} с вне длительности клипа ({dur:.3} с)",
                    cam.start_time_in_seconds
                ));
            }
            if let Some(meta) = calib.metadata.as_ref().and_then(|m| m.cameras.get(i))
                && let Some((w, h)) = self.deck.video_size(i)
                && (w, h) != (meta.width, meta.height)
            {
                return Some(format!(
                    "Камера {i}: разрешение {w}×{h} не совпадает с калибровкой {}×{}",
                    meta.width, meta.height
                ));
            }
        }
        if cfg.output_dir.as_os_str().is_empty() {
            return Some("Укажите папку для сохранения облаков точек".to_owned());
        }
        cfg.validate_for_run().err()
    }

    /// Центральная область вкладки «Реконструкция».
    pub fn show_center(
        &mut self,
        ui: &mut Ui,
        p: &Palette,
        cfg: &mut ReconstructionConfig,
        active_calib: &Option<Arc<CalibrationBundle>>,
        toasts: &mut ToastManager,
    ) -> ReconstructionTabActions {
        let mut actions = ReconstructionTabActions::default();

        let Some(calib) = active_calib else {
            self.show_no_calibration_placeholder(ui, p, toasts, &mut actions);
            return actions;
        };

        let num_cams = calib.export.cameras.len();
        Self::ensure_camera_slots(cfg, num_cams);

        // Верхняя полоса подрежимов.
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let roi_label = if cfg.roi.is_empty() {
                "ROI и сиды".to_owned()
            } else {
                format!("ROI ({}) и сиды", cfg.roi.total_vertices())
            };
            segmented_track(ui, p, |ui| {
                if segment_button(
                    ui,
                    p,
                    self.view == ReconstructionView::Cameras,
                    "Камеры и синхронизация",
                )
                .clicked()
                {
                    self.view = ReconstructionView::Cameras;
                }
                if segment_button(ui, p, self.view == ReconstructionView::RoiAndSeeds, &roi_label)
                    .clicked()
                {
                    self.deck.sync_offsets_into(&mut cfg.cameras);
                    self.view = ReconstructionView::RoiAndSeeds;
                }
                ui.add_enabled_ui(self.last_summary.is_some(), |ui| {
                    if segment_button(
                        ui,
                        p,
                        self.view == ReconstructionView::Summary,
                        "Сводка прогона",
                    )
                    .clicked()
                    {
                        self.view = ReconstructionView::Summary;
                    }
                });
            });

            if self.last_summary.is_some() && !cfg.output_dir.as_os_str().is_empty() {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if secondary_button(ui, p, "Открыть в 3D-просмотре").clicked() {
                        self.deck.sync_offsets_into(&mut cfg.cameras);
                        actions.open_in_viewer = Some((
                            cfg.output_dir.clone(),
                            cfg.cameras.clone(),
                            self.last_summary.clone(),
                        ));
                    }
                });
            }
        });

        ui.add_space(6.0);

        if self.is_running() {
            self.show_progress_banner(ui, p);
            ui.add_space(6.0);
        } else if let Some(err) = self.last_error.clone() {
            accent_banner(ui, p, p.err, p.err_soft, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Ошибка реконструкции:")
                            .font(font_semibold(12.5))
                            .color(p.err),
                    );
                    ui.label(RichText::new(err).size(12.0).color(p.text_primary));
                });
            });
            ui.add_space(6.0);
        }

        let expected_sizes: Option<Vec<(u32, u32)>> = calib
            .metadata
            .as_ref()
            .map(|m| m.cameras.iter().map(|c| (c.width, c.height)).collect());

        match self.view {
            ReconstructionView::Cameras => {
                let any_video = cfg
                    .cameras
                    .iter()
                    .any(|c| !c.video_path.as_os_str().is_empty());
                if !any_video {
                    self.show_pick_videos_placeholder(ui, p, cfg, calib, toasts, &mut actions);
                } else {
                    let deck_actions = self.deck.show(
                        ui,
                        p,
                        &mut cfg.cameras,
                        expected_sizes.as_deref(),
                        false,
                        None,
                    );
                    if deck_actions.offsets_changed {
                        self.roi_editor.invalidate_seeds();
                        actions.config_dirty = true;
                    }
                }
            }
            ReconstructionView::RoiAndSeeds => {
                let running = self.is_running();
                let roi_act =
                    self.roi_editor
                        .show(ui, p, cfg, calib, running, toasts);
                if roi_act.roi_changed || roi_act.depth_corridor_applied {
                    actions.config_dirty = true;
                }
            }
            ReconstructionView::Summary => {
                if let Some(summary) = &self.last_summary {
                    ScrollArea::vertical()
                        .id_salt("recon_summary_scroll")
                        .show(ui, |ui| {
                            show_reconstruction_summary(ui, p, summary);
                        });
                } else {
                    ui.centered_and_justified(|ui| {
                        ui.label(muted("Сводка появится после завершения реконструкции", p));
                    });
                }
            }
        }

        actions
    }

    fn show_progress_banner(&self, ui: &mut Ui, p: &Palette) {
        let (frac, stage) = self
            .progress
            .lock()
            .map(|g| (g.fraction, g.stage.clone()))
            .unwrap_or((0.0, String::new()));
        let elapsed = self
            .started_at
            .map(|t| t.elapsed().as_secs_f32())
            .unwrap_or(0.0);

        accent_banner(ui, p, p.accent, p.bg_card, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Реконструкция:")
                        .font(font_semibold(12.5))
                        .color(p.accent),
                );
                ui.label(RichText::new(stage).size(12.5).color(p.text_primary));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if danger_button(ui, p, "Отмена").clicked() {
                        self.request_cancel();
                    }
                    ui.label(
                        RichText::new(format!("{elapsed:.1} с"))
                            .font(font_mono(11.5))
                            .color(p.text_muted),
                    );
                });
            });
            ui.add_space(4.0);
            ui.add(
                ProgressBar::new(frac)
                    .text(format!("{:.0}%", frac * 100.0))
                    .animate(true)
                    .fill(p.accent_fill)
                    .desired_height(12.0),
            );
        });
    }

    fn show_no_calibration_placeholder(
        &mut self,
        ui: &mut Ui,
        p: &Palette,
        toasts: &mut ToastManager,
        actions: &mut ReconstructionTabActions,
    ) {
        full_canvas_placeholder(ui, p, 460.0, |ui| {
            ui.label(heading("Сначала нужна калибровка камер", p));
            ui.add_space(6.0);
            ui.add(
                egui::Label::new(muted(
                    "Загрузите готовый файл calibration.yaml или выполните калибровку \
                     на соседней вкладке — она автоматически передастся сюда.",
                    p,
                ))
                .wrap(),
            );
            ui.add_space(16.0);
            ui.horizontal(|ui| {
                if primary_button(ui, p, "Открыть calibration.yaml…", true).clicked()
                    && let Some(res) = pick_calibration_file(toasts)
                {
                    actions.loaded_calibration = Some(res);
                }
                if secondary_button(ui, p, "Перейти к Калибровке").clicked() {
                    actions.go_to_calibration_3d = true;
                }
            });
        });
    }

    fn show_pick_videos_placeholder(
        &mut self,
        ui: &mut Ui,
        p: &Palette,
        cfg: &mut ReconstructionConfig,
        calib: &CalibrationBundle,
        toasts: &mut ToastManager,
        actions: &mut ReconstructionTabActions,
    ) {
        let n = calib.export.cameras.len();
        full_canvas_placeholder(ui, p, 460.0, |ui| {
            ui.label(heading(format!("Выберите {n} видео эксперимента"), p));
            ui.add_space(6.0);
            ui.add(
                egui::Label::new(muted(
                    "Порядок видео должен совпадать с порядком камер в паспорте калибровки \
                     (можно выбрать все сразу или назначить по слотам в правом инспекторе).",
                    p,
                ))
                .wrap(),
            );
            ui.add_space(14.0);
            if primary_button(ui, p, "Выбрать видеофайлы…", true).clicked()
                && pick_all_recon_videos(cfg, n, toasts)
            {
                self.deck.sync_cameras(ui.ctx(), &cfg.cameras);
                self.deck.seek_to_config_offsets(&cfg.cameras);
                self.roi_editor.invalidate_seeds();
                actions.config_dirty = true;
            }
        });
    }

    /// Правый инспектор вкладки «Реконструкция».
    pub fn show_inspector(
        &mut self,
        ui: &mut Ui,
        p: &Palette,
        cfg: &mut ReconstructionConfig,
        active_calib: &Option<Arc<CalibrationBundle>>,
        toasts: &mut ToastManager,
    ) -> ReconstructionTabActions {
        let mut actions = ReconstructionTabActions::default();
        let running = self.is_running();

        // --- Паспорт активной калибровки ---
        if let Some(calib) = active_calib {
            show_calibration_passport_compact(ui, p, calib);
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.small_button("3D-сцена рига").clicked() {
                    actions.go_to_calibration_3d = true;
                }
                ui.add_enabled_ui(!running, |ui| {
                    if ui.small_button("Сменить файл…").clicked()
                        && let Some(res) = pick_calibration_file(toasts)
                    {
                        actions.loaded_calibration = Some(res);
                    }
                });
            });
        } else {
            card(ui, p, |ui| {
                ui.label(card_title("Калибровка не выбрана", p));
                ui.add_space(4.0);
                if secondary_button(ui, p, "Выбрать calibration.yaml…").clicked()
                    && let Some(res) = pick_calibration_file(toasts)
                {
                    actions.loaded_calibration = Some(res);
                }
            });
            return actions;
        }

        let calib = active_calib.as_ref().expect("проверено");
        let num_cams = calib.export.cameras.len();
        Self::ensure_camera_slots(cfg, num_cams);

        ui.add_space(10.0);

        // --- Слоты камер эксперимента (сверка с паспортом) ---
        inspector_section_label(ui, p, "Слоты камер видео", 0);
        ui.add_space(4.0);

        ui.add_enabled_ui(!running, |ui| {
            ui.horizontal(|ui| {
                if secondary_button(ui, p, "Выбрать все…").clicked()
                    && pick_all_recon_videos(cfg, num_cams, toasts)
                {
                    self.deck.sync_cameras(ui.ctx(), &cfg.cameras);
                    self.deck.seek_to_config_offsets(&cfg.cameras);
                    self.roi_editor.invalidate_seeds();
                    actions.config_dirty = true;
                }
                if num_cams == 2
                    && secondary_button(ui, p, "Поменять 0 ⇄ 1")
                        .on_hover_text("Поменять местами видео камер 0 и 1")
                        .clicked()
                {
                    cfg.cameras.swap(0, 1);
                    self.deck.sync_cameras(ui.ctx(), &cfg.cameras);
                    self.roi_editor.invalidate_seeds();
                    actions.config_dirty = true;
                }
            });
            ui.add_space(4.0);

            for i in 0..num_cams {
                let cam_color = p.camera_color(i);
                let passport_hint = calib
                    .metadata
                    .as_ref()
                    .and_then(|m| m.cameras.get(i))
                    .map(|c| format!("паспорт: {} ({}×{})", c.video_name, c.width, c.height));
                let actual_size = self.deck.video_size(i);
                let expected_size = calib
                    .metadata
                    .as_ref()
                    .and_then(|m| m.cameras.get(i))
                    .map(|c| (c.width, c.height));
                let mismatch = matches!((actual_size, expected_size), (Some(a), Some(e)) if a != e);

                card_compact(ui, p, |ui| {
                    ui.horizontal(|ui| {
                        camera_bar(ui, cam_color);
                        ui.label(
                            RichText::new(format!("Камера {i}"))
                                .font(font_semibold(12.0))
                                .color(p.text_primary),
                        );

                        let file_label = cfg.cameras[i]
                            .video_path
                            .file_name()
                            .and_then(|n| n.to_str())
                            .filter(|s| !s.is_empty())
                            .unwrap_or("не выбрано");
                        ui.label(
                            RichText::new(file_label)
                                .size(12.0)
                                .color(if mismatch { p.err } else { p.text_secondary }),
                        )
                        .on_hover_text(cfg.cameras[i].video_path.display().to_string());

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ghost_icon_button(ui, p, Icon::Folder, "Выбрать видео для этой камеры")
                                .clicked()
                                && let Some(path) = rfd::FileDialog::new()
                                    .set_title(format!("Выбрать видео для камеры {i}"))
                                    .add_filter("Видео", &["mp4", "avi", "mkv", "mov", "m4v"])
                                    .pick_file()
                            {
                                cfg.cameras[i].video_path = path;
                                cfg.cameras[i].start_time_in_seconds = 0.0;
                                self.deck.sync_cameras(ui.ctx(), &cfg.cameras);
                                self.deck.seek_to_config_offsets(&cfg.cameras);
                                self.roi_editor.invalidate_seeds();
                                actions.config_dirty = true;
                            }
                            if i + 1 < num_cams
                                && num_cams > 2
                                && ghost_icon_button(ui, p, Icon::ArrowDown, "Поменять со следующей")
                                    .clicked()
                            {
                                cfg.cameras.swap(i, i + 1);
                                self.deck.sync_cameras(ui.ctx(), &cfg.cameras);
                                self.roi_editor.invalidate_seeds();
                                actions.config_dirty = true;
                            }
                            if i > 0
                                && num_cams > 2
                                && ghost_icon_button(ui, p, Icon::ArrowUp, "Поменять с предыдущей")
                                    .clicked()
                            {
                                cfg.cameras.swap(i - 1, i);
                                self.deck.sync_cameras(ui.ctx(), &cfg.cameras);
                                self.roi_editor.invalidate_seeds();
                                actions.config_dirty = true;
                            }
                        });
                    });
                    if let Some(hint) = passport_hint {
                        let c = if mismatch { p.err } else { p.text_muted };
                        ui.label(RichText::new(hint).size(10.5).color(c));
                    }
                });
            }
        });

        ui.add_space(10.0);

        // --- Папка вывода и конфиги ---
        inspector_section_label(ui, p, "Вывод и конфигурация", 0);
        ui.add_space(4.0);
        ui.add_enabled_ui(!running, |ui| {
            ui.horizontal(|ui| {
                let out_label = if cfg.output_dir.as_os_str().is_empty() {
                    "Папка вывода не выбрана".to_owned()
                } else {
                    short_tail(&cfg.output_dir)
                };
                ui.label(muted(out_label, p))
                    .on_hover_text(cfg.output_dir.display().to_string());
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if secondary_button(ui, p, "Папка…").clicked()
                        && let Some(dir) = rfd::FileDialog::new()
                            .set_title("Папка для облаков точек")
                            .pick_folder()
                    {
                        cfg.output_dir = dir;
                        actions.config_dirty = true;
                    }
                });
            });

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if secondary_button(ui, p, "Загрузить конфиг…").clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .set_title("Открыть конфиг реконструкции")
                        .add_filter("YAML", &["yaml", "yml"])
                        .pick_file()
                {
                    match ReconstructionConfig::load_yaml_unchecked(&path) {
                        Ok(loaded) => {
                            let calib_path = loaded.calibration_path.clone();
                            *cfg = loaded;
                            if !calib_path.as_os_str().is_empty() && calib_path.is_file() {
                                match load_calibration_bundle(&calib_path) {
                                    Ok(bundle) => {
                                        actions.loaded_calibration =
                                            Some((Arc::new(bundle), calib_path));
                                    }
                                    Err(e) => {
                                        toasts.warn(
                                            "Калибровка из конфига не загружена",
                                            e.to_string(),
                                        );
                                    }
                                }
                            }
                            self.deck.sync_cameras(ui.ctx(), &cfg.cameras);
                            self.deck.seek_to_config_offsets(&cfg.cameras);
                            self.roi_editor.invalidate_seeds();
                            actions.config_dirty = true;
                            toasts.success(format!("Конфиг загружен: {}", path.display()));
                        }
                        Err(e) => toasts.error("Ошибка загрузки конфига", e.to_string()),
                    }
                }
                if secondary_button(ui, p, "Сохранить конфиг…").clicked() {
                    self.deck.sync_offsets_into(&mut cfg.cameras);
                    if let Some(path) = rfd::FileDialog::new()
                        .set_title("Сохранить конфиг реконструкции")
                        .add_filter("YAML", &["yaml", "yml"])
                        .set_file_name("reconstruction_config.yaml")
                        .save_file()
                    {
                        let path = path.with_extension("yaml");
                        match cfg.save_to_yaml(&path) {
                            Ok(()) => toasts.success(format!("Конфиг сохранён: {}", path.display())),
                            Err(e) => toasts.error("Ошибка сохранения конфига", e.to_string()),
                        }
                    }
                }
            });
        });

        ui.add_space(8.0);
        // --- Карточка статуса ROI ---
        card_compact(ui, p, |ui| {
            ui.horizontal(|ui| {
                ui.label(card_title("Область интереса (ROI)", p));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.small_button("Редактор…").clicked() {
                        self.deck.sync_offsets_into(&mut cfg.cameras);
                        self.view = ReconstructionView::RoiAndSeeds;
                    }
                });
            });
            if cfg.roi.is_empty() {
                ui.label(caption("Не задана (обрабатывается весь кадр)", p));
            } else {
                ui.label(caption(
                    format!(
                        "Полигонов: {}, вершин: {}, вырезов: {}",
                        cfg.roi.polygons.len(),
                        cfg.roi.total_vertices(),
                        cfg.roi.total_holes()
                    ),
                    p,
                ));
            }
        });

        ui.add_space(6.0);
        dashed_separator(ui, p);
        ui.add_space(4.0);

        // --- Параметры реконструкции ---
        ui.add_enabled_ui(!running, |ui| {
            let prev_min = cfg.params.depth_min_mm;
            let prev_max = cfg.params.depth_max_mm;
            let prev_conf = cfg.params.min_confidence;
            let prev_band = cfg.params.seed_band_px;
            let prev_ratio = cfg.params.seed_ratio;
            if show_reconstruction_params(ui, p, &mut cfg.params) {
                actions.config_dirty = true;
            }
            if (cfg.params.seed_band_px - prev_band).abs() > 1e-6
                || (cfg.params.seed_ratio - prev_ratio).abs() > 1e-6
            {
                self.roi_editor.invalidate_seeds();
            }
            if (cfg.params.depth_min_mm - prev_min).abs() > 1e-6
                || (cfg.params.depth_max_mm - prev_max).abs() > 1e-6
                || (cfg.params.min_confidence - prev_conf).abs() > 1e-6
            {
                self.roi_editor.refresh_seed_roi_flags(cfg);
            }
        });

        ui.add_space(8.0);
        dashed_separator(ui, p);
        ui.add_space(6.0);

        // --- Валидация и запуск ---
        let err_opt = self.readiness_error(cfg, Some(calib));
        if let Some(reason) = &err_opt {
            ui.add(egui::Label::new(RichText::new(reason).size(11.5).color(p.warn)).wrap());
            ui.add_space(6.0);
        }

        if running {
            if danger_button(ui, p, "Отменить реконструкцию").clicked() {
                self.request_cancel();
            }
        } else {
            let can_run = err_opt.is_none();
            if primary_button_full(ui, p, "Запустить реконструкцию", can_run).clicked() {
                self.start_reconstruction(ui.ctx(), cfg, calib);
            }
        }

        actions
    }
}

fn pick_calibration_file(toasts: &mut ToastManager) -> Option<(Arc<CalibrationBundle>, PathBuf)> {
    let path = rfd::FileDialog::new()
        .set_title("Выбрать файл калибровки (YAML)")
        .add_filter("YAML", &["yaml", "yml"])
        .pick_file()?;
    match load_calibration_bundle(&path) {
        Ok(bundle) => {
            toasts.success(format!("Калибровка загружена: {}", path.display()));
            Some((Arc::new(bundle), path))
        }
        Err(e) => {
            toasts.error("Ошибка загрузки калибровки", e.to_string());
            None
        }
    }
}

fn pick_all_recon_videos(
    cfg: &mut ReconstructionConfig,
    num_cams: usize,
    toasts: &mut ToastManager,
) -> bool {
    let Some(paths) = rfd::FileDialog::new()
        .set_title(format!("Выбрать {num_cams} видео эксперимента"))
        .add_filter("Видео", &["mp4", "avi", "mkv", "mov", "m4v"])
        .pick_files()
    else {
        return false;
    };
    if paths.len() != num_cams {
        toasts.warn(
            "Число выбранных файлов не совпадает с числом камер",
            format!("Ожидалось {num_cams}, выбрано {}", paths.len()),
        );
    }
    for slot in &mut cfg.cameras {
        slot.video_path.clear();
        slot.start_time_in_seconds = 0.0;
    }
    for (slot, path) in cfg.cameras.iter_mut().zip(paths) {
        slot.video_path = path;
        slot.start_time_in_seconds = 0.0;
    }
    true
}

fn short_tail(path: &std::path::Path) -> String {
    let parts: Vec<_> = path.components().rev().take(2).collect();
    let tail: PathBuf = parts.into_iter().rev().collect();
    format!("…/{}", tail.display())
}
