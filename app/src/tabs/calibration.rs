//! Вкладка «Калибровка»: выбор и синхронизация видео, запуск калибровки с отменой,
//! интерактивная 3D-сцена диспозиции камер и поз доски, и дашборд качества.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

use calib_targets::charuco::CharucoBoard;
use eframe::egui::{
    self, Align, Layout, ProgressBar, RichText, ScrollArea, Ui,
};
use lib_cv::calibration::{
    CalibrationBundle, QualityStatus, load_calibration_bundle, save_calibration_bundle,
};
use lib_pipeline::config::{CalibrationConfig, append_unique_cameras};
use lib_pipeline::runner::{ProgressUpdate, RunError, run_calibration_with_cancel};
use lib_ui::icons::{Icon, toggle_chip_icon};
use lib_ui::params_ui::show_calibration_params;
use lib_ui::quality_report::show_calibration_quality_dashboard;
use lib_ui::scene3d::CalibrationSceneState;
use lib_ui::theme::{
    Palette, accent_banner, caption, card, card_compact, card_title, danger_button,
    dashed_separator, font_mono, font_semibold, full_canvas_placeholder, heading,
    inspector_section_label, muted,
    primary_button, primary_button_full, secondary_button, segment_button, segmented_track,
    status_tag,
};
use lib_ui::toast::ToastManager;
use lib_ui::video_sync::{TargetOverlaySpec, VideoSyncDeck};

/// Подрежим центральной области вкладки «Калибровка».
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CalibrationView {
    #[default]
    Videos,
    Scene3d,
    Report,
}

#[derive(Default)]
struct RunProgressState {
    fraction: f32,
    stage: String,
}

/// Действия вкладки «Калибровка», передаваемые в `StudioApp`.
#[derive(Debug, Default)]
pub struct CalibrationTabActions {
    pub go_to_target: bool,
    pub send_to_reconstruction: Option<Arc<CalibrationBundle>>,
    pub saved_calibration_path: Option<PathBuf>,
    pub config_dirty: bool,
}

pub struct CalibrationTab {
    pub view: CalibrationView,
    pub deck: VideoSyncDeck,
    pub scene3d: CalibrationSceneState,

    progress: Arc<Mutex<RunProgressState>>,
    cancel_flag: Option<Arc<AtomicBool>>,
    result_rx: Option<mpsc::Receiver<Result<CalibrationBundle, RunError>>>,
    started_at: Option<Instant>,
    pub last_error: Option<String>,
    pub last_saved_path: Option<PathBuf>,
}

impl Default for CalibrationTab {
    fn default() -> Self {
        Self {
            view: CalibrationView::Videos,
            deck: VideoSyncDeck::new("calib"),
            scene3d: CalibrationSceneState::default(),
            progress: Arc::new(Mutex::new(RunProgressState::default())),
            cancel_flag: None,
            result_rx: None,
            started_at: None,
            last_error: None,
            last_saved_path: None,
        }
    }
}

impl CalibrationTab {
    pub fn is_running(&self) -> bool {
        self.result_rx.is_some()
    }

    /// Статус фоновой задачи для индикатора в шапке окна.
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

    /// Опрашивает фоновый поток калибровки; при завершении возвращает готовый `CalibrationBundle`.
    pub fn poll_worker(
        &mut self,
        ctx: &egui::Context,
        toasts: &mut ToastManager,
    ) -> Option<Arc<CalibrationBundle>> {
        let rx = self.result_rx.as_ref()?;
        match rx.try_recv() {
            Ok(Ok(bundle)) => {
                self.result_rx = None;
                self.cancel_flag = None;
                self.started_at = None;
                self.last_error = None;
                let arc = Arc::new(bundle);
                let status_label = arc
                    .quality
                    .as_ref()
                    .map(|q| q.status.label_ru())
                    .unwrap_or("готово");
                toasts.success(format!("Калибровка завершена: {status_label}"));
                // Сразу показываем 3D-сцену диспозиции камер после завершения!
                self.view = CalibrationView::Scene3d;
                Some(arc)
            }
            Ok(Err(RunError::Cancelled)) => {
                self.result_rx = None;
                self.cancel_flag = None;
                self.started_at = None;
                toasts.info("Калибровка отменена");
                None
            }
            Ok(Err(RunError::Failed(err))) => {
                self.result_rx = None;
                self.cancel_flag = None;
                self.started_at = None;
                self.last_error = Some(err.clone());
                toasts.error("Ошибка калибровки", err);
                None
            }
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(80));
                None
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.result_rx = None;
                self.cancel_flag = None;
                self.started_at = None;
                let msg = "Поток калибровки завершился без результата (возможна паника)".to_owned();
                self.last_error = Some(msg.clone());
                toasts.error("Аварийное завершение", msg);
                None
            }
        }
    }

    pub fn start_calibration(&mut self, ctx: &egui::Context, cfg: &mut CalibrationConfig) {
        if self.is_running() {
            return;
        }
        self.deck.sync_offsets_into(&mut cfg.cameras);
        let config_clone = cfg.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let progress = Arc::clone(&self.progress);
        {
            if let Ok(mut g) = progress.lock() {
                g.fraction = 0.0;
                g.stage = "Подготовка…".to_owned();
            }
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
            let res = run_calibration_with_cancel(&config_clone, &cancel_bg, &mut on_progress);
            let _ = tx.send(res);
            ctx_bg.request_repaint();
        });

        self.cancel_flag = Some(cancel);
        self.result_rx = Some(rx);
        self.started_at = Some(Instant::now());
        self.last_error = None;
    }

    /// Центральная область вкладки «Калибровка».
    pub fn show_center(
        &mut self,
        ui: &mut Ui,
        p: &Palette,
        cfg: &mut CalibrationConfig,
        active_calib: &Option<Arc<CalibrationBundle>>,
        default_save_path: Option<&PathBuf>,
        toasts: &mut ToastManager,
    ) -> CalibrationTabActions {
        let mut actions = CalibrationTabActions::default();

        // Верхняя полоса подрежимов центральной области.
        let running = self.is_running();
        let has_overlay_target =
            self.view == CalibrationView::Videos && !cfg.cameras.is_empty() && build_overlay_spec(cfg).is_some();
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            segmented_track(ui, p, |ui| {
                if segment_button(
                    ui,
                    p,
                    self.view == CalibrationView::Videos,
                    "Видео и синхронизация",
                )
                .clicked()
                {
                    self.view = CalibrationView::Videos;
                }
                ui.add_enabled_ui(active_calib.is_some(), |ui| {
                    if segment_button(
                        ui,
                        p,
                        self.view == CalibrationView::Scene3d,
                        "3D-сцена камер",
                    )
                    .clicked()
                    {
                        self.view = CalibrationView::Scene3d;
                    }
                    if segment_button(
                        ui,
                        p,
                        self.view == CalibrationView::Report,
                        "Отчёт качества",
                    )
                    .clicked()
                    {
                        self.view = CalibrationView::Report;
                    }
                });
            });

            if has_overlay_target {
                ui.separator();
                if toggle_chip_icon(
                    ui,
                    p,
                    Icon::Crosshair,
                    &mut self.deck.show_target_overlay,
                    "Детекция мишени",
                )
                .on_hover_text("Показать обнаруженные углы и маркеры мишени на текущих кадрах")
                .changed()
                    && self.deck.show_target_overlay
                {
                    self.deck.invalidate_overlay();
                }
            }

            if let Some(bundle) = active_calib {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.add_enabled_ui(!running, |ui| {
                        if secondary_button(ui, p, "Передать в Реконструкцию").clicked() {
                            actions.send_to_reconstruction = Some(Arc::clone(bundle));
                        }
                    });
                    let is_fail = bundle
                        .quality
                        .as_ref()
                        .is_some_and(|q| q.status == QualityStatus::Fail);
                    let save_text = if is_fail {
                        "Сохранить (брак)…"
                    } else {
                        "Сохранить YAML…"
                    };
                    ui.add_enabled_ui(!running, |ui| {
                        if secondary_button(ui, p, save_text).clicked() {
                        let mut dlg = rfd::FileDialog::new()
                            .set_title("Сохранить результат калибровки")
                            .add_filter("YAML", &["yaml", "yml"]);
                        if let Some(def) = default_save_path {
                            if let Some(dir) = def.parent() {
                                dlg = dlg.set_directory(dir);
                            }
                            if let Some(name) = def.file_name().and_then(|n| n.to_str()) {
                                dlg = dlg.set_file_name(name);
                            }
                        } else {
                            dlg = dlg.set_file_name("calibration.yaml");
                        }
                        if let Some(path) = dlg.save_file() {
                            let path = path.with_extension("yaml");
                            match save_calibration_bundle(&path, bundle) {
                                Ok(()) => {
                                    self.last_saved_path = Some(path.clone());
                                    actions.saved_calibration_path = Some(path.clone());
                                    toasts.success(format!(
                                        "Калибровка сохранена: {}",
                                        path.display()
                                    ));
                                }
                                Err(e) => {
                                    toasts.error("Ошибка сохранения калибровки", e.to_string());
                                }
                            }
                        }
                    }
                    });
                });
            }
        });

        ui.add_space(6.0);

        // Если идёт расчёт — показываем компактную ленту прогресса сверху, не блокируя осмотр!
        if self.is_running() {
            self.show_progress_banner(ui, p);
            ui.add_space(6.0);
        } else if let Some(err) = self.last_error.clone() {
            accent_banner(ui, p, p.err, p.err_soft, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Ошибка калибровки:")
                            .font(font_semibold(12.5))
                            .color(p.err),
                    );
                    ui.label(RichText::new(err).size(12.0).color(p.text_primary));
                });
            });
            ui.add_space(6.0);
        }

        match self.view {
            CalibrationView::Videos => {
                if cfg.cameras.is_empty() {
                    self.show_empty_videos_placeholder(ui, p, cfg, &mut actions);
                } else {
                    let overlay = build_overlay_spec(cfg);
                    let deck_actions = self.deck.show(
                        ui,
                        p,
                        &mut cfg.cameras,
                        None,
                        !self.is_running(),
                        overlay.as_ref(),
                    );
                    if deck_actions.offsets_changed {
                        actions.config_dirty = true;
                    }
                    if let Some(i) = deck_actions.move_up
                        && i > 0
                    {
                        cfg.cameras.swap(i - 1, i);
                        self.deck.sync_cameras(ui.ctx(), &cfg.cameras);
                        actions.config_dirty = true;
                    }
                    if let Some(i) = deck_actions.move_down
                        && i + 1 < cfg.cameras.len()
                    {
                        cfg.cameras.swap(i, i + 1);
                        self.deck.sync_cameras(ui.ctx(), &cfg.cameras);
                        actions.config_dirty = true;
                    }
                    if let Some(i) = deck_actions.remove
                        && i < cfg.cameras.len()
                    {
                        cfg.cameras.remove(i);
                        self.deck.sync_cameras(ui.ctx(), &cfg.cameras);
                        actions.config_dirty = true;
                    }
                }
            }
            CalibrationView::Scene3d => {
                if let Some(bundle) = active_calib {
                    self.scene3d.show(ui, p, bundle);
                } else {
                    ui.centered_and_justified(|ui| {
                        ui.label(muted("Сначала выполните калибровку или загрузите calibration.yaml", p));
                    });
                }
            }
            CalibrationView::Report => {
                if let Some(bundle) = active_calib {
                    ScrollArea::vertical()
                        .id_salt("calib_report_scroll")
                        .show(ui, |ui| {
                            show_calibration_quality_dashboard(ui, p, bundle);
                        });
                } else {
                    ui.centered_and_justified(|ui| {
                        ui.label(muted("Нет результатов калибровки", p));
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
                    RichText::new("Калибровка:")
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

    fn show_empty_videos_placeholder(
        &mut self,
        ui: &mut Ui,
        p: &Palette,
        cfg: &mut CalibrationConfig,
        actions: &mut CalibrationTabActions,
    ) {
        full_canvas_placeholder(ui, p, 440.0, |ui| {
            ui.label(heading("Добавьте видео калибровки", p));
            ui.add_space(6.0);
            ui.add(
                egui::Label::new(muted(
                    "Выберите 2 или более синхронизированных видео с калибровочной мишенью \
                     (или перетащите файлы прямо в окно).",
                    p,
                ))
                .wrap(),
            );
            ui.add_space(14.0);
            if primary_button(ui, p, "Выбрать видеофайлы…", true).clicked()
                && pick_calibration_videos(cfg)
            {
                actions.config_dirty = true;
            }
        });
    }

    /// Правый инспектор вкладки «Калибровка».
    #[allow(clippy::too_many_arguments)]
    pub fn show_inspector(
        &mut self,
        ui: &mut Ui,
        p: &Palette,
        cfg: &mut CalibrationConfig,
        active_calib: &mut Option<Arc<CalibrationBundle>>,
        toasts: &mut ToastManager,
    ) -> CalibrationTabActions {
        let mut actions = CalibrationTabActions::default();
        let running = self.is_running();

        // --- Карточка активной мишени ---
        card_compact(ui, p, |ui| {
            ui.horizontal(|ui| {
                ui.label(card_title("Мишень", p));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.small_button("Изменить…").clicked() {
                        actions.go_to_target = true;
                    }
                });
            });
            let summary = if let Some(s) = &cfg.chessboard {
                format!(
                    "Шахматная доска {}×{} угл., шаг {:.2} мм",
                    s.inner_cols, s.inner_rows, s.square_size_mm
                )
            } else if let Some(s) = &cfg.charuco_board {
                format!(
                    "ChArUco {}×{}, шаг {:.1} мм, {}",
                    s.cols,
                    s.rows,
                    s.square_size_mm,
                    s.dictionary.name()
                )
            } else {
                "Не выбрана".to_owned()
            };
            ui.label(muted(summary, p));
        });

        ui.add_space(8.0);

        // --- Видеофайлы и YAML ---
        inspector_section_label(ui, p, "Источники и конфиг", 0);
        ui.add_space(4.0);
        ui.add_enabled_ui(!running, |ui| {
            ui.horizontal(|ui| {
                if secondary_button(ui, p, "+ Видео…").clicked() && pick_calibration_videos(cfg) {
                    actions.config_dirty = true;
                    self.view = CalibrationView::Videos;
                }
                if secondary_button(ui, p, "Открыть YAML…").clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .set_title("Открыть конфиг или калибровку YAML")
                        .add_filter("YAML", &["yaml", "yml"])
                        .pick_file()
                {
                    if let Ok(loaded_cfg) = CalibrationConfig::load_yaml(&path) {
                        *cfg = loaded_cfg;
                        self.deck.sync_cameras(ui.ctx(), &cfg.cameras);
                        self.deck.seek_to_config_offsets(&cfg.cameras);
                        self.deck.invalidate_overlay();
                        self.last_error = None;
                        actions.config_dirty = true;
                        toasts.success(format!("Загружен конфиг: {}", path.display()));
                    } else if let Ok(bundle) = load_calibration_bundle(&path) {
                        *active_calib = Some(Arc::new(bundle));
                        self.last_saved_path = Some(path.clone());
                        actions.saved_calibration_path = Some(path.clone());
                        self.last_error = None;
                        self.view = CalibrationView::Scene3d;
                        toasts.success(format!("Загружена калибровка: {}", path.display()));
                    } else {
                        toasts.error(
                            "Не удалось прочитать YAML",
                            "Файл не является ни конфигом калибровки, ни calibration.yaml",
                        );
                    }
                }
            });
            ui.add_space(4.0);
            if secondary_button(ui, p, "Сохранить конфиг калибровки…").clicked() {
                self.deck.sync_offsets_into(&mut cfg.cameras);
                if let Some(path) = rfd::FileDialog::new()
                    .set_title("Сохранить конфиг калибровки")
                    .add_filter("YAML", &["yaml", "yml"])
                    .set_file_name("calibration_config.yaml")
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

        ui.add_space(6.0);
        dashed_separator(ui, p);
        ui.add_space(4.0);

        // --- Параметры калибровки ---
        ui.add_enabled_ui(!running, |ui| {
            if show_calibration_params(ui, p, cfg) {
                self.deck.invalidate_overlay();
                actions.config_dirty = true;
            }
        });

        ui.add_space(8.0);
        dashed_separator(ui, p);
        ui.add_space(6.0);

        // --- Валидация и запуск ---
        let validation = cfg.validate();
        if let Err(reason) = &validation {
            ui.add(egui::Label::new(RichText::new(reason).size(11.5).color(p.warn)).wrap());
            ui.add_space(6.0);
        }

        if running {
            if danger_button(ui, p, "Отменить калибровку").clicked() {
                self.request_cancel();
            }
        } else {
            let can_run = validation.is_ok();
            if primary_button_full(ui, p, "Запустить калибровку", can_run).clicked() {
                self.start_calibration(ui.ctx(), cfg);
            }
        }

        if let Some(bundle) = active_calib.as_ref()
            && let Some(q) = &bundle.quality
        {
            ui.add_space(10.0);
            card(ui, p, |ui| {
                let (fg, bg) = p.quality_colors(q.status);
                ui.horizontal(|ui| {
                    ui.label(card_title("Последний результат", p));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        status_tag(ui, fg, bg, q.status.label_ru());
                    });
                });
                if let Some(r) = &q.rig_reproj {
                    ui.label(caption(
                        format!("Rig p95: {:.3} px, видов: {}", r.p95, q.rig_views_used),
                        p,
                    ));
                }
            });
        }

        actions
    }
}

fn pick_calibration_videos(cfg: &mut CalibrationConfig) -> bool {
    if let Some(paths) = rfd::FileDialog::new()
        .set_title("Выбрать видео для калибровки")
        .add_filter("Видео", &["mp4", "avi", "mkv", "mov", "m4v"])
        .pick_files()
    {
        let before = cfg.cameras.len();
        append_unique_cameras(&mut cfg.cameras, paths);
        cfg.cameras.len() != before
    } else {
        false
    }
}

fn build_overlay_spec(cfg: &CalibrationConfig) -> Option<TargetOverlaySpec> {
    if let Some(spec) = &cfg.chessboard {
        Some(TargetOverlaySpec::Chessboard { spec: spec.clone() })
    } else if let Some(spec) = &cfg.charuco_board {
        let board = CharucoBoard::new(spec.to_board_spec()).ok()?;
        Some(TargetOverlaySpec::Charuco {
            board,
            params: cfg.detection.clone(),
        })
    } else {
        None
    }
}
