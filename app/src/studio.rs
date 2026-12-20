//! Главное окно `Forma Veridica`: единая верхняя навигация, менеджер проектов,
//! 4 рабочие вкладки, сворачиваемый правый инспектор, Drag & Drop и тосты.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use eframe::egui::{
    self, Align, CentralPanel, CornerRadius, Frame, Key, Layout, Margin, Modifiers,
    Panel, Rect, RichText, ScrollArea, Sense, Stroke, StrokeKind, Ui, Vec2, vec2,
};
use lib_cv::calibration::{CalibrationBundle, load_calibration_bundle, save_calibration_bundle};
use lib_pipeline::config::{CalibrationConfig, ReconstructionConfig, TrackerKind, append_unique_cameras};
use lib_pipeline::project::Project;
use lib_pipeline::summary::ReconstructionSummary;
use lib_ui::icons::{Icon, icon_button, paint_icon};
use lib_ui::quality_report::calibration_header_status;
use lib_ui::theme::{
    AccentPreset, Palette, ThemeMode, apply_theme, draw_dashed_vline, font_mono,
    font_mono_semibold, font_semibold, install_fonts,
};
use lib_ui::theme::{danger_button, primary_button, secondary_button};
use lib_ui::toast::ToastManager;

use crate::prefs::UserPrefs;
use crate::tabs::calibration::{CalibrationTab, CalibrationView};
use crate::tabs::reconstruction::{ReconstructionTab, ReconstructionView};
use crate::tabs::target::{TargetTab, default_charuco_spec};
use crate::tabs::viewer::{ViewerLaunchOptions, ViewerTab};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppTab {
    Target,
    Calibration,
    Reconstruction,
    Viewer,
}

impl AppTab {
    fn key(self) -> &'static str {
        match self {
            Self::Target => "target",
            Self::Calibration => "calibration",
            Self::Reconstruction => "reconstruction",
            Self::Viewer => "viewer",
        }
    }

    fn from_key(s: &str) -> Option<Self> {
        match s {
            "target" => Some(Self::Target),
            "calibration" => Some(Self::Calibration),
            "reconstruction" => Some(Self::Reconstruction),
            "viewer" => Some(Self::Viewer),
            _ => None,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Target => "Мишень",
            Self::Calibration => "Калибровка",
            Self::Reconstruction => "Реконструкция",
            Self::Viewer => "Просмотр 3D",
        }
    }

    fn icon(self) -> Icon {
        match self {
            Self::Target => Icon::Target,
            Self::Calibration => Icon::Camera,
            Self::Reconstruction => Icon::Layers,
            Self::Viewer => Icon::Cube,
        }
    }

    fn shortcut_key(self) -> &'static str {
        match self {
            Self::Target => "1",
            Self::Calibration => "2",
            Self::Reconstruction => "3",
            Self::Viewer => "4",
        }
    }
}

/// Начальные аргументы открытия GUI.
#[derive(Debug, Default)]
pub struct StartupAction {
    pub open_path: Option<PathBuf>,
    pub viewer: Option<ViewerLaunchOptions>,
}

/// Отложенное действие с проектом, ожидающее подтверждения при несохранённых изменениях.
#[derive(Debug, Clone)]
enum PendingProjectAction {
    NewInDir(PathBuf),
    OpenDir(PathBuf),
    OpenRecent(PathBuf),
    Close,
}

pub struct StudioApp {
    prefs: UserPrefs,
    active_tab: AppTab,
    project: Option<Project>,
    project_dirty: bool,
    pending_project_action: Option<PendingProjectAction>,

    // Общее состояние эксперимента, сквозное между вкладками.
    calibration_config: CalibrationConfig,
    active_calibration: Option<Arc<CalibrationBundle>>,
    active_calibration_path: Option<PathBuf>,
    reconstruction_config: ReconstructionConfig,

    // Состояние 4 вкладок.
    target_tab: TargetTab,
    calibration_tab: CalibrationTab,
    reconstruction_tab: ReconstructionTab,
    viewer_tab: ViewerTab,

    toasts: ToastManager,
}

impl StudioApp {
    pub fn new(ctx: &egui::Context, startup: StartupAction) -> Self {
        let prefs = UserPrefs::load();
        install_fonts(ctx);
        apply_theme(ctx, prefs.theme, prefs.accent);

        let mut recon_cfg = ReconstructionConfig::default();
        // Для новых экспериментов из GUI рекомендуем аффинный IC-GN по умолчанию.
        recon_cfg.params.tracker = TrackerKind::Icgn;

        let mut app = Self {
            prefs,
            active_tab: AppTab::Calibration,
            project: None,
            project_dirty: false,
            pending_project_action: None,
            calibration_config: CalibrationConfig::new_charuco(default_charuco_spec()),
            active_calibration: None,
            active_calibration_path: None,
            reconstruction_config: recon_cfg,
            target_tab: TargetTab::default(),
            calibration_tab: CalibrationTab::default(),
            reconstruction_tab: ReconstructionTab::default(),
            viewer_tab: ViewerTab::default(),
            toasts: ToastManager::default(),
        };

        if let Some(viewer_opts) = startup.viewer {
            app.active_tab = AppTab::Viewer;
            app.viewer_tab.apply_launch_options(ctx, viewer_opts, &mut app.toasts);
        } else if let Some(path) = startup.open_path {
            app.open_startup_path(ctx, &path);
        }

        app
    }

    fn open_startup_path(&mut self, ctx: &egui::Context, path: &Path) {
        if self.any_task_running() {
            self.toasts.warn(
                "Идёт расчёт",
                "Сначала завершите или отмените активную задачу",
            );
            return;
        }
        if path.is_dir() {
            if Project::is_project_dir(path) {
                self.open_project(ctx, path);
            } else if crate::ply::list_frames(path).is_ok() {
                self.active_tab = AppTab::Viewer;
                self.viewer_tab
                    .open_dir_fresh(ctx, path.to_path_buf(), &mut self.toasts);
            } else {
                self.toasts.warn(
                    "Папка не содержит project.yaml или PLY",
                    path.display().to_string(),
                );
            }
        } else if path.is_file() {
            if path.file_name().and_then(|n| n.to_str()) == Some("project.yaml") {
                self.open_project(ctx, path);
            } else if let Ok(bundle) = load_calibration_bundle(path) {
                self.set_active_calibration(Arc::new(bundle), Some(path.to_path_buf()));
                self.active_tab = AppTab::Calibration;
                self.calibration_tab.view = CalibrationView::Scene3d;
                self.toasts.success(format!("Загружена калибровка: {}", path.display()));
            } else if let Ok(cfg) = CalibrationConfig::load_yaml(path) {
                self.calibration_config = cfg;
                self.calibration_tab
                    .deck
                    .sync_cameras(ctx, &self.calibration_config.cameras);
                self.calibration_tab
                    .deck
                    .seek_to_config_offsets(&self.calibration_config.cameras);
                self.project_dirty = true;
                self.active_tab = AppTab::Calibration;
                self.toasts.success(format!("Загружен конфиг калибровки: {}", path.display()));
            } else if let Ok(cfg) = ReconstructionConfig::load_yaml_unchecked(path) {
                let calib_path = cfg.calibration_path.clone();
                self.reconstruction_config = cfg;
                if !calib_path.as_os_str().is_empty()
                    && calib_path.is_file()
                    && let Ok(bundle) = load_calibration_bundle(&calib_path)
                {
                    self.set_active_calibration(Arc::new(bundle), Some(calib_path));
                }
                self.reconstruction_tab
                    .deck
                    .sync_cameras(ctx, &self.reconstruction_config.cameras);
                self.reconstruction_tab
                    .deck
                    .seek_to_config_offsets(&self.reconstruction_config.cameras);
                self.reconstruction_tab.roi_editor.invalidate_seeds();
                self.project_dirty = true;
                self.active_tab = AppTab::Reconstruction;
                self.toasts.success(format!("Загружен конфиг реконструкции: {}", path.display()));
            }
        }
    }

    fn set_active_calibration(&mut self, bundle: Arc<CalibrationBundle>, path: Option<PathBuf>) {
        let num_cams = bundle.export.cameras.len();
        self.active_calibration = Some(bundle);
        match path {
            Some(p) => {
                self.active_calibration_path = Some(p.clone());
                self.reconstruction_config.calibration_path = p.clone();
                if let Some(project) = &mut self.project {
                    project.manifest.calibration_result = Some(project.relativize(&p));
                    self.project_dirty = true;
                }
            }
            None => {
                // Новая калибровка в памяти не должна ссылаться на старый файл на диске.
                self.active_calibration_path = None;
                self.reconstruction_config.calibration_path.clear();
            }
        }
        ReconstructionTab::ensure_camera_slots(&mut self.reconstruction_config, num_cams);
        self.reconstruction_tab.roi_editor.invalidate_seeds();
    }

    fn any_task_running(&self) -> bool {
        self.calibration_tab.is_running() || self.reconstruction_tab.is_running()
    }

    /// Полностью сбрасывает рабочее состояние приложения (все вкладки, видео,
    /// калибровку, ROI, сводку и 3D-просмотрщик) до чистого состояния.
    fn reset_workspace(&mut self) {
        let mut recon_cfg = ReconstructionConfig::default();
        recon_cfg.params.tracker = TrackerKind::Icgn;

        self.project = None;
        self.project_dirty = false;
        self.calibration_config = CalibrationConfig::new_charuco(default_charuco_spec());
        self.active_calibration = None;
        self.active_calibration_path = None;
        self.reconstruction_config = recon_cfg;
        self.target_tab = TargetTab::default();
        self.calibration_tab = CalibrationTab::default();
        self.reconstruction_tab = ReconstructionTab::default();
        self.viewer_tab = ViewerTab::default();
        self.active_tab = AppTab::Calibration;
    }

    /// Открывает проект эксперимента из папки (или файла `project.yaml`) и восстанавливает состояние.
    fn open_project(&mut self, ctx: &egui::Context, path: &Path) {
        if self.any_task_running() {
            self.toasts.warn(
                "Идёт расчёт",
                "Сначала завершите или отмените активную задачу перед сменой проекта",
            );
            return;
        }
        let project = match Project::open(path) {
            Ok(p) => p,
            Err(e) => {
                self.toasts.error("Не удалось открыть проект", e);
                return;
            }
        };

        // Полный сброс, чтобы данные предыдущего проекта не «протекали» в новый.
        self.reset_workspace();

        // 1. Конфиг калибровки.
        if let Some(rel) = &project.manifest.calibration_config {
            let full = project.resolve(rel);
            if full.is_file() {
                match CalibrationConfig::load_yaml_unchecked(&full) {
                    Ok(mut cfg) => {
                        project.resolve_calibration_config(&mut cfg);
                        self.calibration_config = cfg;
                        self.calibration_tab.deck.sync_cameras(ctx, &self.calibration_config.cameras);
                        self.calibration_tab.deck.seek_to_config_offsets(&self.calibration_config.cameras);
                    }
                    Err(e) => self.toasts.warn("Конфиг калибровки не загружен", e.to_string()),
                }
            } else {
                self.toasts.warn(
                    "Файл конфига калибровки не найден",
                    full.display().to_string(),
                );
            }
        }

        // 2. Результат калибровки.
        self.active_calibration = None;
        self.active_calibration_path = None;
        if let Some(rel) = &project.manifest.calibration_result {
            let full = project.resolve(rel);
            if full.is_file() {
                match load_calibration_bundle(&full) {
                    Ok(bundle) => {
                        let arc = Arc::new(bundle);
                        self.active_calibration = Some(arc);
                        self.active_calibration_path = Some(full.clone());
                        self.reconstruction_config.calibration_path = full;
                    }
                    Err(e) => self.toasts.warn("Калибровка проекта не загружена", e.to_string()),
                }
            } else {
                self.toasts.warn(
                    "Файл калибровки проекта не найден",
                    full.display().to_string(),
                );
            }
        }

        // 3. Конфиг реконструкции.
        if let Some(rel) = &project.manifest.reconstruction_config {
            let full = project.resolve(rel);
            if full.is_file() {
                match ReconstructionConfig::load_yaml_unchecked(&full) {
                    Ok(mut cfg) => {
                        project.resolve_reconstruction_config(&mut cfg);
                        self.reconstruction_config = cfg;
                        self.reconstruction_tab.deck.sync_cameras(ctx, &self.reconstruction_config.cameras);
                        self.reconstruction_tab.deck.seek_to_config_offsets(&self.reconstruction_config.cameras);
                    }
                    Err(e) => self.toasts.warn("Конфиг реконструкции не загружен", e.to_string()),
                }
            } else {
                self.toasts.warn(
                    "Файл конфига реконструкции не найден",
                    full.display().to_string(),
                );
            }
        }
        // Синхронизируем путь калибровки с реально загруженной калибровкой проекта.
        if let Some(calib_path) = &self.active_calibration_path {
            self.reconstruction_config.calibration_path = calib_path.clone();
        }
        if self.reconstruction_config.output_dir.as_os_str().is_empty() {
            self.reconstruction_config.output_dir = project.output_dir_path();
        }
        if let Some(calib) = &self.active_calibration {
            ReconstructionTab::ensure_camera_slots(
                &mut self.reconstruction_config,
                calib.export.cameras.len(),
            );
        }

        // 4. Облака и сводка в 3D-просмотрщике (если уже существуют).
        let out_dir = if !self.reconstruction_config.output_dir.as_os_str().is_empty() {
            self.reconstruction_config.output_dir.clone()
        } else {
            project.output_dir_path()
        };
        if out_dir.is_dir() {
            if let Ok(summary) = ReconstructionSummary::load_yaml(&out_dir.join("summary.yaml")) {
                self.reconstruction_tab.last_summary = Some(summary);
            }
            if crate::ply::list_frames(&out_dir).is_ok() {
                let sum = self.reconstruction_tab.last_summary.clone();
                let cams = self.reconstruction_config.cameras.clone();
                self.viewer_tab
                    .open_dataset(ctx, out_dir, cams, sum, &mut self.toasts);
            }
        }

        // 5. Активная вкладка.
        if let Some(tab) = project.manifest.active_tab.as_deref().and_then(AppTab::from_key) {
            self.active_tab = tab;
        } else if self.active_calibration.is_some() {
            self.active_tab = AppTab::Reconstruction;
        } else {
            self.active_tab = AppTab::Calibration;
        }

        self.prefs.push_recent_project(&project.root_dir);
        let name = project.manifest.name.clone();
        self.project = Some(project);
        self.project_dirty = false;
        self.toasts.success(format!("Открыт проект «{name}»"));
    }

    /// Создаёт абсолютно чистый новый проект в указанной папке (полностью сбрасывая текущую работу).
    fn create_fresh_project_in_dir(&mut self, dir: &Path) {
        if self.any_task_running() {
            self.toasts.warn(
                "Идёт расчёт",
                "Сначала завершите или отмените активную задачу перед созданием нового проекта",
            );
            return;
        }
        match Project::create_empty(dir, None) {
            Ok(project) => {
                self.reset_workspace();
                self.reconstruction_config.output_dir = project.output_dir_path();
                self.prefs.push_recent_project(&project.root_dir);
                let name = project.manifest.name.clone();
                self.project = Some(project);
                self.project_dirty = false;
                self.toasts.success(format!("Создан новый проект «{name}»"));
            }
            Err(e) => self.toasts.error("Не удалось создать проект", e),
        }
    }

    /// Открывает существующую папку: если в ней есть `project.yaml` — загружает его,
    /// иначе инициализирует проект в этой папке, подхватывая уже лежащие там артефакты.
    fn open_or_init_project_dir(&mut self, ctx: &egui::Context, dir: &Path) {
        if self.any_task_running() {
            self.toasts.warn(
                "Идёт расчёт",
                "Сначала завершите или отмените активную задачу перед открытием проекта",
            );
            return;
        }
        if Project::is_project_dir(dir) {
            self.open_project(ctx, dir);
        } else {
            match Project::create(dir, None) {
                Ok(project) => {
                    let root = project.root_dir.clone();
                    self.open_project(ctx, &root);
                }
                Err(e) => self.toasts.error("Не удалось открыть папку как проект", e),
            }
        }
    }

    /// Сохраняет текущее состояние рабочего пространства в выбранную папку как проект.
    /// Возвращает `true`, если проект и манифест успешно записаны на диск.
    fn save_workspace_as_project(&mut self, dir: &Path) -> bool {
        if self.any_task_running() {
            self.toasts.warn(
                "Идёт расчёт",
                "Сначала завершите или отмените активную задачу перед сохранением копии проекта",
            );
            return false;
        }
        match Project::create_empty(dir, None) {
            Ok(project) => {
                self.prefs.push_recent_project(&project.root_dir);
                // Перебазируем пути вывода на новую папку проекта, чтобы копия
                // никогда не затирала облака и калибровку исходного проекта.
                self.reconstruction_config.output_dir = project.output_dir_path();
                self.calibration_config.output_path = project.calibration_result_path();
                // Если активная калибровка уже была в старой папке — копируем в новую папку проекта.
                self.active_calibration_path = None;
                self.project = Some(project);
                self.project_dirty = true;
                self.save_project()
            }
            Err(e) => {
                self.toasts.error("Не удалось сохранить как проект", e);
                false
            }
        }
    }

    /// Запрашивает действие, сбрасывающее рабочее пространство: если есть несохранённые
    /// изменения (в открытом проекте или отдельной сессии) — сначала показывает подтверждение.
    fn request_project_action(&mut self, ctx: &egui::Context, action: PendingProjectAction) {
        if self.any_task_running() {
            self.toasts.warn(
                "Идёт расчёт",
                "Сначала завершите или отмените активную задачу",
            );
            return;
        }
        if self.project_dirty {
            self.pending_project_action = Some(action);
        } else {
            self.execute_project_action(ctx, action);
        }
    }

    fn execute_project_action(&mut self, ctx: &egui::Context, action: PendingProjectAction) {
        match action {
            PendingProjectAction::NewInDir(dir) => self.create_fresh_project_in_dir(&dir),
            PendingProjectAction::OpenDir(dir) => self.open_or_init_project_dir(ctx, &dir),
            PendingProjectAction::OpenRecent(dir) => self.open_project(ctx, &dir),
            PendingProjectAction::Close => self.close_project(),
        }
    }

    fn show_unsaved_confirm_modal(&mut self, ctx: &egui::Context, p: &Palette) {
        let Some(action) = self.pending_project_action.clone() else {
            return;
        };
        let open_project_name = self.project.as_ref().map(|pr| pr.manifest.name.clone());

        egui::Window::new("Несохранённые изменения")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.set_max_width(400.0);
                let prompt = match &open_project_name {
                    Some(name) => format!(
                        "В проекте «{name}» есть несохранённые изменения. \
                         Сохранить их перед продолжением?"
                    ),
                    None => "В текущей сессии без проекта есть несохранённые изменения. \
                         Сохранить их в папку проекта перед продолжением?"
                        .to_owned(),
                };
                ui.add(
                    egui::Label::new(RichText::new(prompt).size(13.0).color(p.text_primary)).wrap(),
                );
                ui.add_space(12.0);
                ui.horizontal(|ui| {
                    if open_project_name.is_some() {
                        if primary_button(ui, p, "Сохранить и продолжить", true).clicked()
                            && self.save_project()
                        {
                            self.pending_project_action = None;
                            self.execute_project_action(ctx, action.clone());
                        }
                    } else if primary_button(ui, p, "Сохранить как проект…", true).clicked()
                        && let Some(dir) = rfd::FileDialog::new()
                            .set_title("Выберите папку для сохранения проекта")
                            .pick_folder()
                        && self.save_workspace_as_project(&dir)
                    {
                        self.pending_project_action = None;
                        self.execute_project_action(ctx, action.clone());
                    }
                    if danger_button(ui, p, "Не сохранять").clicked() {
                        self.pending_project_action = None;
                        self.execute_project_action(ctx, action.clone());
                    }
                    if secondary_button(ui, p, "Отмена").clicked() {
                        self.pending_project_action = None;
                    }
                });
            });
    }

    fn close_project(&mut self) {
        if self.any_task_running() {
            self.toasts.warn(
                "Идёт расчёт",
                "Сначала завершите или отмените активную задачу перед закрытием проекта",
            );
            return;
        }
        let closed_name = self.project.as_ref().map(|p| p.manifest.name.clone());
        self.reset_workspace();
        if let Some(name) = closed_name {
            self.toasts.info(format!("Проект «{name}» закрыт"));
        }
    }

    /// Сохраняет `project.yaml` и актуальные конфиги/калибровку внутри папки проекта.
    /// Возвращает `true`, если все файлы и манифест успешно записаны.
    fn save_project(&mut self) -> bool {
        let Some(project) = &mut self.project else {
            return false;
        };

        self.calibration_tab
            .deck
            .sync_offsets_into(&mut self.calibration_config.cameras);
        self.reconstruction_tab
            .deck
            .sync_offsets_into(&mut self.reconstruction_config.cameras);

        // Сохраняем конфиг калибровки, если есть хотя бы одна камера.
        if !self.calibration_config.cameras.is_empty() {
            let cfg_path = project.calibration_config_path();
            let rel_cfg = project.relativize_calibration_config(&self.calibration_config);
            if let Err(e) = rel_cfg.save_to_yaml(&cfg_path) {
                self.toasts
                    .error("Ошибка сохранения конфига калибровки", e.to_string());
                return false;
            }
            project.manifest.calibration_config = Some(project.relativize(&cfg_path));
        }

        // Если активная калибровка ещё не сохранена на диск — сохраняем в папку проекта.
        if let Some(bundle) = &self.active_calibration
            && self.active_calibration_path.is_none()
        {
            let target_path = project.calibration_result_path();
            if let Err(e) = save_calibration_bundle(&target_path, bundle) {
                self.toasts
                    .error("Ошибка сохранения калибровки", e.to_string());
                return false;
            }
            self.active_calibration_path = Some(target_path.clone());
            self.reconstruction_config.calibration_path = target_path.clone();
            project.manifest.calibration_result = Some(project.relativize(&target_path));
        } else if let Some(p) = &self.active_calibration_path {
            project.manifest.calibration_result = Some(project.relativize(p));
        }

        // Сохраняем конфиг реконструкции, если выбраны видео или ROI.
        let has_recon_data = self
            .reconstruction_config
            .cameras
            .iter()
            .any(|c| !c.video_path.as_os_str().is_empty())
            || !self.reconstruction_config.roi.is_empty();
        if has_recon_data {
            let cfg_path = project.reconstruction_config_path();
            let rel_cfg = project.relativize_reconstruction_config(&self.reconstruction_config);
            if let Err(e) = rel_cfg.save_to_yaml(&cfg_path) {
                self.toasts
                    .error("Ошибка сохранения конфига реконструкции", e.to_string());
                return false;
            }
            project.manifest.reconstruction_config = Some(project.relativize(&cfg_path));
        }

        if !self.reconstruction_config.output_dir.as_os_str().is_empty() {
            project.manifest.output_dir =
                Some(project.relativize(&self.reconstruction_config.output_dir));
        }
        project.manifest.active_tab = Some(self.active_tab.key().to_owned());

        match project.save_manifest() {
            Ok(()) => {
                self.project_dirty = false;
                self.toasts
                    .success(format!("Проект «{}» сохранён", project.manifest.name));
                true
            }
            Err(e) => {
                self.toasts.error("Ошибка сохранения проекта", e);
                false
            }
        }
    }

    fn handle_global_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let (save, t1, t2, t3, t4) = ctx.input(|i| {
            (
                i.modifiers.matches_logically(Modifiers::COMMAND) && i.key_pressed(Key::S),
                i.modifiers.matches_logically(Modifiers::COMMAND) && i.key_pressed(Key::Num1),
                i.modifiers.matches_logically(Modifiers::COMMAND) && i.key_pressed(Key::Num2),
                i.modifiers.matches_logically(Modifiers::COMMAND) && i.key_pressed(Key::Num3),
                i.modifiers.matches_logically(Modifiers::COMMAND) && i.key_pressed(Key::Num4),
            )
        });
        if save && self.project.is_some() {
            self.save_project();
        }
        if t1 {
            self.active_tab = AppTab::Target;
        } else if t2 {
            self.active_tab = AppTab::Calibration;
        } else if t3 {
            self.active_tab = AppTab::Reconstruction;
        } else if t4 {
            self.active_tab = AppTab::Viewer;
        }
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .filter(|p| !p.as_os_str().is_empty())
                .collect()
        });
        if dropped.is_empty() {
            return;
        }

        // 1. Если перетащили папку проекта или `project.yaml` — открываем проект.
        if dropped.len() == 1 && (Project::is_project_dir(&dropped[0]) || dropped[0].file_name().and_then(|n| n.to_str()) == Some("project.yaml")) {
            self.request_project_action(ctx, PendingProjectAction::OpenRecent(dropped[0].clone()));
            return;
        }

        // 2. Если перетащили папку с PLY — открываем в 3D-просмотре.
        if dropped.len() == 1 && dropped[0].is_dir() && crate::ply::list_frames(&dropped[0]).is_ok() {
            self.active_tab = AppTab::Viewer;
            self.viewer_tab
                .open_dir_fresh(ctx, dropped[0].clone(), &mut self.toasts);
            return;
        }

        // 3. Если перетащили видеофайлы — добавляем в активную вкладку.
        let videos: Vec<PathBuf> = dropped
            .iter()
            .filter(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "mp4" | "avi" | "mkv" | "mov" | "m4v"))
            })
            .cloned()
            .collect();
        if !videos.is_empty() {
            match self.active_tab {
                AppTab::Calibration if !self.calibration_tab.is_running() => {
                    append_unique_cameras(&mut self.calibration_config.cameras, videos);
                    self.calibration_tab.view = CalibrationView::Videos;
                    self.project_dirty = true;
                    self.toasts.info("Видео добавлены в калибровку");
                }
                AppTab::Reconstruction if !self.reconstruction_tab.is_running() => {
                    if let Some(calib) = &self.active_calibration {
                        let n = calib.export.cameras.len();
                        ReconstructionTab::ensure_camera_slots(&mut self.reconstruction_config, n);
                        let existing: std::collections::HashSet<PathBuf> = self
                            .reconstruction_config
                            .cameras
                            .iter()
                            .map(|c| c.video_path.clone())
                            .filter(|p| !p.as_os_str().is_empty())
                            .collect();
                        let mut v_iter = videos
                            .into_iter()
                            .filter(|p| !existing.contains(p));
                        let mut assigned = 0usize;
                        for slot in &mut self.reconstruction_config.cameras {
                            if slot.video_path.as_os_str().is_empty()
                                && let Some(v) = v_iter.next()
                            {
                                slot.video_path = v;
                                slot.start_time_in_seconds = 0.0;
                                assigned += 1;
                            }
                        }
                        if assigned > 0 {
                            self.reconstruction_tab
                                .deck
                                .sync_cameras(ctx, &self.reconstruction_config.cameras);
                            self.reconstruction_tab.roi_editor.invalidate_seeds();
                            self.reconstruction_tab.view = ReconstructionView::Cameras;
                            self.project_dirty = true;
                            self.toasts
                                .info(format!("Назначено видео слотам: {assigned}"));
                        } else {
                            self.toasts.warn(
                                "Видео не добавлены",
                                "Все слоты уже заняты или файлы дублируют выбранные камеры",
                            );
                        }
                    }
                }
                AppTab::Viewer => {
                    self.viewer_tab
                        .open_video_for_current_camera(ctx, &videos[0], &mut self.toasts);
                }
                _ => {}
            }
            return;
        }

        // 4. Одиночный YAML-файл — пробуем как калибровку или конфиг.
        if dropped.len() == 1 {
            self.open_startup_path(ctx, &dropped[0]);
        }
    }

    fn show_top_bar(&mut self, ui: &mut Ui, p: &Palette) {
        let ctx = ui.ctx().clone();
        let bar_resp = Frame::new()
            .fill(p.bg_panel)
            .inner_margin(Margin {
                left: 12,
                right: 12,
                top: 0,
                bottom: 0,
            })
            .show(ui, |ui| {
                ui.set_height(38.0);
                ui.horizontal_centered(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;

                    // --- Меню Проекта (ровно по вертикальному центру шапки) ---
                    let project_label = match &self.project {
                        Some(pr) => {
                            let mark = if self.project_dirty { " *" } else { "" };
                            format!("{}{mark}", pr.manifest.name)
                        }
                        None => "Проект".to_owned(),
                    };
                    let proj_popup_id = ui.make_persistent_id("fv_project_menu_popup");
                    let proj_open = egui::Popup::is_id_open(&ctx, proj_popup_id);
                    let proj_resp = project_menu_button(ui, p, &project_label, proj_open);
                    egui::Popup::menu(&proj_resp)
                        .id(proj_popup_id)
                        .align(egui::RectAlign::BOTTOM_START)
                        .show(|ui| {
                            ui.set_min_width(220.0);
                            let busy = self.any_task_running();
                            if ui
                                .add_enabled(!busy, egui::Button::new("Новый проект…"))
                                .on_hover_text("Сбросить текущую работу и создать пустой проект в выбранной папке")
                                .clicked()
                            {
                                ui.close();
                                if let Some(dir) = rfd::FileDialog::new()
                                    .set_title("Выберите пустую папку для нового проекта")
                                    .pick_folder()
                                {
                                    self.request_project_action(
                                        &ctx,
                                        PendingProjectAction::NewInDir(dir),
                                    );
                                }
                            }
                            if ui
                                .add_enabled(!busy, egui::Button::new("Открыть папку проекта…"))
                                .on_hover_text("Открыть папку с project.yaml (или инициализировать проект по файлам в папке)")
                                .clicked()
                            {
                                ui.close();
                                if let Some(dir) = rfd::FileDialog::new()
                                    .set_title("Открыть папку с project.yaml")
                                    .pick_folder()
                                {
                                    self.request_project_action(
                                        &ctx,
                                        PendingProjectAction::OpenDir(dir),
                                    );
                                }
                            }
                            ui.separator();
                            if ui
                                .add_enabled(
                                    self.project.is_some(),
                                    egui::Button::new("Сохранить проект  (Ctrl+S)"),
                                )
                                .clicked()
                            {
                                ui.close();
                                self.save_project();
                            }
                            let save_as_label = if self.project.is_some() {
                                "Сохранить копию проекта в папку…"
                            } else {
                                "Сохранить текущую работу как проект…"
                            };
                            if ui
                                .add_enabled(!busy, egui::Button::new(save_as_label))
                                .clicked()
                            {
                                ui.close();
                                if let Some(dir) = rfd::FileDialog::new()
                                    .set_title("Сохранить проект в папку")
                                    .pick_folder()
                                {
                                    self.save_workspace_as_project(&dir);
                                }
                            }
                            if self.project.is_some()
                                && ui
                                    .add_enabled(!busy, egui::Button::new("Закрыть проект"))
                                    .on_hover_text("Закрыть проект и полностью очистить рабочее пространство")
                                    .clicked()
                            {
                                ui.close();
                                self.request_project_action(&ctx, PendingProjectAction::Close);
                            }

                            if !self.prefs.recent_projects.is_empty() {
                                ui.separator();
                                ui.label(
                                    RichText::new("Недавние проекты")
                                        .size(11.0)
                                        .color(p.text_muted),
                                );
                                let recents = self.prefs.recent_projects.clone();
                                for dir in recents {
                                    let name = dir
                                        .file_name()
                                        .and_then(|n| n.to_str())
                                        .unwrap_or("проект");
                                    if ui
                                        .add_enabled(!busy, egui::Button::new(name))
                                        .on_hover_text(dir.display().to_string())
                                        .clicked()
                                    {
                                        ui.close();
                                        self.request_project_action(
                                            &ctx,
                                            PendingProjectAction::OpenRecent(dir),
                                        );
                                    }
                                }
                            }
                        });

                    // Пунктирный вертикальный разделитель на всю высоту шапки.
                    let (sep_rect, _) = ui.allocate_exact_size(vec2(10.0, 38.0), Sense::hover());
                    if ui.is_rect_visible(sep_rect) {
                        draw_dashed_vline(
                            ui.painter(),
                            sep_rect.center().x,
                            sep_rect.top() + 5.0,
                            sep_rect.bottom() - 5.0,
                            Stroke::new(1.0, p.border_subtle),
                            3.0,
                            3.0,
                        );
                    }

                    // --- 4 основные вкладки рабочего цикла ---
                    for tab in [
                        AppTab::Target,
                        AppTab::Calibration,
                        AppTab::Reconstruction,
                        AppTab::Viewer,
                    ] {
                        let selected = self.active_tab == tab;
                        if nav_tab_button(
                            ui,
                            p,
                            tab.icon(),
                            tab.label(),
                            tab.shortcut_key(),
                            selected,
                        )
                        .clicked()
                        {
                            if tab == AppTab::Viewer {
                                self.reconstruction_tab
                                    .deck
                                    .sync_offsets_into(&mut self.reconstruction_config.cameras);
                                self.viewer_tab
                                    .sync_camera_configs(&self.reconstruction_config.cameras);
                            }
                            self.active_tab = tab;
                        }
                    }

                    // --- Правая часть шапки: статус калибровки, фон, тема, инспектор ---
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        // Кнопка показа/скрытия правого инспектора.
                        if icon_button(
                            ui,
                            p,
                            Icon::PanelRight,
                            self.prefs.inspector_open,
                            if self.prefs.inspector_open {
                                "Скрыть панель параметров"
                            } else {
                                "Показать панель параметров"
                            },
                        )
                        .clicked()
                        {
                            self.prefs.inspector_open = !self.prefs.inspector_open;
                            self.prefs.save();
                        }

                        // Переключатель темы Dark / Light.
                        let theme_icon = match self.prefs.theme {
                            ThemeMode::Dark => Icon::Sun,
                            ThemeMode::Light => Icon::Moon,
                        };
                        if icon_button(
                            ui,
                            p,
                            theme_icon,
                            false,
                            match self.prefs.theme {
                                ThemeMode::Dark => "Светлая тема",
                                ThemeMode::Light => "Тёмная тема",
                            },
                        )
                        .clicked()
                        {
                            self.prefs.theme = self.prefs.theme.toggle();
                            apply_theme(&ctx, self.prefs.theme, self.prefs.accent);
                            self.prefs.save();
                        }

                        // Выбор акцентного цвета интерфейса.
                        if let Some(new_accent) =
                            accent_picker_button(ui, p, self.prefs.theme, self.prefs.accent)
                        {
                            self.prefs.accent = new_accent;
                            apply_theme(&ctx, self.prefs.theme, self.prefs.accent);
                            self.prefs.save();
                        }

                        // Статус активной калибровки.
                        if let Some(calib) = &self.active_calibration {
                            let (summary, status) = calibration_header_status(calib);
                            let bar_color = match status {
                                Some(st) => p.quality_colors(st).0,
                                None => p.border_strong,
                            };
                            let status_hint = match status {
                                Some(st) => format!(
                                    "Статус калибровки: {} — нажмите, чтобы открыть отчёт качества",
                                    st.label_ru()
                                ),
                                None => "Активная калибровка (без отчёта качества)".to_owned(),
                            };
                            if header_calib_chip(ui, p, bar_color, &summary, &status_hint).clicked()
                            {
                                self.active_tab = AppTab::Calibration;
                                self.calibration_tab.view = CalibrationView::Report;
                            }
                        }

                        // Живой индикатор фоновой задачи, если идёт на другой вкладке.
                        if let Some((frac, _)) = self.calibration_tab.running_summary()
                            && self.active_tab != AppTab::Calibration
                            && ui
                                .small_button(
                                    RichText::new(format!("Калибровка {:.0}%", frac * 100.0))
                                        .font(font_mono(11.5))
                                        .color(p.accent),
                                )
                                .clicked()
                        {
                            self.active_tab = AppTab::Calibration;
                        }
                        if let Some((frac, _)) = self.reconstruction_tab.running_summary()
                            && self.active_tab != AppTab::Reconstruction
                            && ui
                                .small_button(
                                    RichText::new(format!("Реконструкция {:.0}%", frac * 100.0))
                                        .font(font_mono(11.5))
                                        .color(p.accent),
                                )
                                .clicked()
                        {
                            self.active_tab = AppTab::Reconstruction;
                        }
                    });
                });
            });
        let r = bar_resp.response.rect;
        ui.painter().line_segment(
            [egui::pos2(r.left(), r.bottom()), egui::pos2(r.right(), r.bottom())],
            Stroke::new(1.0, p.border_subtle),
        );
    }
}

/// Нейтральная плашка активной калибровки в шапке с тонкой семантической риской слева.
/// Не путается с акцентным цветом темы и по клику открывает отчёт качества.
fn header_calib_chip(
    ui: &mut Ui,
    p: &Palette,
    bar_color: egui::Color32,
    text: &str,
    tooltip: &str,
) -> egui::Response {
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_owned(), font_mono(11.5), p.text_primary);
    let desired = vec2(galley.size().x + 18.0, 26.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let fill = if resp.hovered() { p.bg_hover } else { p.bg_card };
        let border = if resp.hovered() {
            p.border_strong
        } else {
            p.border_subtle
        };
        painter.rect(
            rect,
            CornerRadius::ZERO,
            fill,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        let bar = Rect::from_min_max(rect.left_top(), egui::pos2(rect.left() + 3.0, rect.bottom()));
        painter.rect_filled(bar, CornerRadius::ZERO, bar_color);
        let text_pos = egui::pos2(
            rect.left() + 10.0,
            rect.center().y - galley.size().y * 0.5,
        );
        painter.galley(text_pos, galley, p.text_primary);
    }
    resp.on_hover_text(tooltip)
}

/// Строгая кнопка меню проекта в шапке (выровнена по вертикальному центру).
fn project_menu_button(
    ui: &mut Ui,
    p: &Palette,
    label: &str,
    is_open: bool,
) -> egui::Response {
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font_mono_semibold(12.0), p.text_primary);
    let desired = vec2(galley.size().x + 30.0, 26.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let fill = if is_open {
            p.bg_active
        } else if resp.hovered() {
            p.bg_hover
        } else {
            p.bg_card
        };
        let border = if is_open {
            p.accent
        } else if resp.hovered() {
            p.border_strong
        } else {
            p.border_subtle
        };
        painter.rect(
            rect,
            CornerRadius::ZERO,
            fill,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        let text_pos = egui::pos2(rect.left() + 9.0, rect.center().y - galley.size().y * 0.5);
        painter.galley(text_pos, galley, p.text_primary);
        // Геометрический шеврон вниз справа.
        let cx = rect.right() - 10.0;
        let cy = rect.center().y;
        let chev = Stroke::new(1.25, if is_open { p.accent } else { p.text_muted });
        painter.line_segment([egui::pos2(cx - 3.0, cy - 1.5), egui::pos2(cx, cy + 2.0)], chev);
        painter.line_segment([egui::pos2(cx, cy + 2.0), egui::pos2(cx + 3.0, cy - 1.5)], chev);
    }
    resp.on_hover_text("Меню проекта (Ctrl+S — сохранить)")
}

/// Компактная кнопка-образец в шапке для выбора акцентного цвета.
fn accent_picker_button(
    ui: &mut Ui,
    p: &Palette,
    mode: ThemeMode,
    current: AccentPreset,
) -> Option<AccentPreset> {
    let mut picked = None;
    let popup_id = ui.make_persistent_id("fv_accent_picker_popup");
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(26.0), Sense::click());
    let is_open = egui::Popup::is_id_open(ui.ctx(), popup_id);

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let fill = if is_open {
            p.bg_active
        } else if resp.hovered() {
            p.bg_hover
        } else {
            p.bg_input
        };
        let border = if is_open {
            p.accent
        } else if resp.hovered() {
            p.border_strong
        } else {
            p.border_subtle
        };
        painter.rect(
            rect,
            CornerRadius::ZERO,
            fill,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        let swatch = Rect::from_center_size(rect.center(), Vec2::splat(10.0));
        painter.rect_filled(swatch, CornerRadius::ZERO, current.swatch_color(mode));
    }

    let resp = resp.on_hover_text(format!("Акцентный цвет: {}", current.label_ru()));

    egui::Popup::from_toggle_button_response(&resp)
        .id(popup_id)
        .align(egui::RectAlign::BOTTOM_END)
        .show(|ui| {
            ui.set_min_width(136.0);
            ui.label(
                RichText::new("Акцентный цвет")
                    .font(font_semibold(11.5))
                    .color(p.text_secondary),
            );
            ui.add_space(4.0);
            for preset in AccentPreset::ALL {
                let active = preset == current;
                let (row_rect, row_resp) =
                    ui.allocate_exact_size(vec2(ui.available_width().max(128.0), 24.0), Sense::click());
                if ui.is_rect_visible(row_rect) {
                    let painter = ui.painter();
                    if active {
                        painter.rect_filled(row_rect, CornerRadius::ZERO, p.accent_soft);
                    } else if row_resp.hovered() {
                        painter.rect_filled(row_rect, CornerRadius::ZERO, p.bg_hover);
                    }
                    let sw = Rect::from_center_size(
                        egui::pos2(row_rect.left() + 12.0, row_rect.center().y),
                        Vec2::splat(10.0),
                    );
                    painter.rect_filled(sw, CornerRadius::ZERO, preset.swatch_color(mode));
                    let fg = if active { p.text_primary } else { p.text_secondary };
                    let font = if active {
                        font_semibold(12.0)
                    } else {
                        egui::FontId::proportional(12.0)
                    };
                    let galley = painter.layout_no_wrap(preset.label_ru().to_owned(), font, fg);
                    painter.galley(
                        egui::pos2(row_rect.left() + 24.0, row_rect.center().y - galley.size().y * 0.5),
                        galley,
                        fg,
                    );
                    if active {
                        let check_rect = Rect::from_center_size(
                            egui::pos2(row_rect.right() - 12.0, row_rect.center().y),
                            Vec2::splat(12.0),
                        );
                        paint_icon(painter, check_rect, Icon::Check, p.accent);
                    }
                }
                if row_resp.clicked() {
                    picked = Some(preset);
                    ui.close();
                }
            }
        });

    picked
}

/// Кнопка вкладки в верхней панели навигации с векторной иконкой, кейкапом `1..4` и нижней полоской.
fn nav_tab_button(
    ui: &mut Ui,
    p: &Palette,
    icon: Icon,
    label: &str,
    shortcut: &str,
    selected: bool,
) -> egui::Response {
    let font = if selected {
        font_semibold(12.5)
    } else {
        egui::FontId::proportional(12.5)
    };
    let fg = if selected {
        p.text_primary
    } else {
        p.text_secondary
    };
    // Ширина всегда измеряется по SemiBold, чтобы соседние вкладки не сдвигались при переключении.
    let measure_w = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font_semibold(12.5), fg)
        .size()
        .x;
    let galley = ui.painter().layout_no_wrap(label.to_owned(), font, fg);
    let key_w = 15.0;
    let desired = vec2(measure_w + 36.0 + key_w + 6.0, 38.0);
    let (rect, response) = ui.allocate_exact_size(desired, Sense::click());

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        if selected {
            painter.rect_filled(rect, CornerRadius::ZERO, p.bg_card);
            let bar = Rect::from_min_max(
                egui::pos2(rect.left(), rect.bottom() - 2.0),
                egui::pos2(rect.right(), rect.bottom()),
            );
            painter.rect_filled(bar, CornerRadius::ZERO, p.accent);
        } else if response.hovered() {
            painter.rect_filled(rect.shrink2(vec2(0.0, 4.0)), CornerRadius::ZERO, p.bg_hover);
        }

        let icon_rect = Rect::from_center_size(
            egui::pos2(rect.left() + 14.0, rect.center().y),
            Vec2::splat(13.5),
        );
        paint_icon(
            painter,
            icon_rect,
            icon,
            if selected { p.accent } else if response.hovered() { p.text_primary } else { fg },
        );
        let text_pos = egui::pos2(rect.left() + 26.0, rect.center().y - galley.size().y * 0.5);
        let text_col = if selected || response.hovered() {
            p.text_primary
        } else {
            p.text_secondary
        };
        painter.galley(text_pos, galley, text_col);

        // Компактный кейкап горячей клавиши (Ctrl+1..4) в духе Zed/Delta.
        let key_rect = Rect::from_center_size(
            egui::pos2(rect.right() - 12.0, rect.center().y),
            vec2(key_w, 15.0),
        );
        painter.rect(
            key_rect,
            CornerRadius::ZERO,
            if selected { p.bg_track } else { p.bg_panel },
            Stroke::new(1.0, if selected { p.border_strong } else { p.border_subtle }),
            StrokeKind::Inside,
        );
        let key_fg = if selected { p.text_secondary } else { p.text_muted };
        let key_galley = painter.layout_no_wrap(shortcut.to_owned(), font_mono(9.5), key_fg);
        painter.galley(
            key_rect.center() - key_galley.size() * 0.5,
            key_galley,
            key_fg,
        );
    }

    response
}

impl eframe::App for StudioApp {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let p = self.prefs.theme.palette_with_accent(self.prefs.accent);

        self.handle_global_shortcuts(&ctx);
        self.handle_dropped_files(&ctx);

        // Опрос фоновых воркеров на каждом кадре вне зависимости от текущей вкладки.
        if let Some(new_calib) = self.calibration_tab.poll_worker(&ctx, &mut self.toasts) {
            self.set_active_calibration(new_calib, None);
            self.project_dirty = true;
            // Автосохранение нового результата строго внутрь папки проекта (`calibration.yaml`),
            // чтобы никогда не перезаписывать внешний файл калибровки.
            if let Some(project) = &mut self.project {
                project.manifest.calibration_result = Some(PathBuf::from("calibration.yaml"));
                self.save_project();
            }
        }
        if self.reconstruction_tab.poll_worker(&ctx, &mut self.toasts) && self.project.is_some() {
            self.project_dirty = true;
            self.save_project();
        }

        // --- Верхняя панель навигации ---
        Panel::top("fv_top_bar")
            .frame(Frame::NONE)
            .show_separator_line(false)
            .show(ui, |ui| {
                self.show_top_bar(ui, &p);
            });
        // Перечитываем палитру на случай, если в шапке переключили тему или акцентный цвет.
        let p = self.prefs.theme.palette_with_accent(self.prefs.accent);

        // --- Правый сворачиваемый инспектор ---
        if self.prefs.inspector_open {
            Panel::right("fv_inspector")
                .resizable(true)
                .default_size(360.0)
                .min_size(300.0)
                .max_size(480.0)
                .show_separator_line(false)
                .frame(
                    Frame::new()
                        .fill(p.bg_panel)
                        .inner_margin(Margin::symmetric(12, 10)),
                )
                .show(ui, |ui| {
                    let panel_rect = ui.max_rect();
                    ui.painter().line_segment(
                        [
                            egui::pos2(panel_rect.left() - 12.0, panel_rect.top() - 10.0),
                            egui::pos2(panel_rect.left() - 12.0, panel_rect.bottom() + 10.0),
                        ],
                        Stroke::new(1.0, p.border_subtle),
                    );
                    ScrollArea::vertical()
                        .id_salt("fv_inspector_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| match self.active_tab {
                            AppTab::Target => {
                                let act = self.target_tab.show_inspector(
                                    ui,
                                    &p,
                                    &mut self.calibration_config,
                                    &mut self.toasts,
                                );
                                if act.target_changed {
                                    self.calibration_tab.deck.invalidate_overlay();
                                    self.project_dirty = true;
                                }
                                if act.go_to_calibration {
                                    self.active_tab = AppTab::Calibration;
                                }
                            }
                            AppTab::Calibration => {
                                let act = self.calibration_tab.show_inspector(
                                    ui,
                                    &p,
                                    &mut self.calibration_config,
                                    &mut self.active_calibration,
                                    &mut self.toasts,
                                );
                                if act.config_dirty {
                                    self.project_dirty = true;
                                }
                                if let Some(saved_path) = act.saved_calibration_path {
                                    self.active_calibration_path = Some(saved_path.clone());
                                    self.reconstruction_config.calibration_path = saved_path;
                                    self.project_dirty = true;
                                }
                                if act.go_to_target {
                                    self.active_tab = AppTab::Target;
                                }
                            }
                            AppTab::Reconstruction => {
                                let act = self.reconstruction_tab.show_inspector(
                                    ui,
                                    &p,
                                    &mut self.reconstruction_config,
                                    &self.active_calibration,
                                    &mut self.toasts,
                                );
                                if act.config_dirty {
                                    self.project_dirty = true;
                                }
                                if let Some((bundle, path)) = act.loaded_calibration {
                                    self.set_active_calibration(bundle, Some(path));
                                }
                                if act.go_to_calibration_3d {
                                    self.active_tab = AppTab::Calibration;
                                    self.calibration_tab.view = CalibrationView::Scene3d;
                                }
                            }
                            AppTab::Viewer => {
                                self.viewer_tab.show_inspector(
                                    ui,
                                    &p,
                                    self.active_calibration.as_ref(),
                                    &mut self.toasts,
                                );
                            }
                        });
                });
        }

        // --- Центральная рабочая область ---
        CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(p.bg_panel)
                    .inner_margin(Margin::same(10)),
            )
            .show(ui, |ui| match self.active_tab {
                AppTab::Target => {
                    self.target_tab
                        .show_center(ui, &p, &self.calibration_config);
                }
                AppTab::Calibration => {
                    let default_save = self
                        .project
                        .as_ref()
                        .map(Project::calibration_result_path);
                    let act = self.calibration_tab.show_center(
                        ui,
                        &p,
                        &mut self.calibration_config,
                        &self.active_calibration,
                        default_save.as_ref(),
                        &mut self.toasts,
                    );
                    if act.config_dirty {
                        self.project_dirty = true;
                    }
                    if let Some(saved) = act.saved_calibration_path {
                        self.active_calibration_path = Some(saved.clone());
                        self.reconstruction_config.calibration_path = saved;
                        self.project_dirty = true;
                    }
                    if let Some(bundle) = act.send_to_reconstruction {
                        self.set_active_calibration(bundle, self.active_calibration_path.clone());
                        if let Some(project) = &self.project
                            && self.reconstruction_config.output_dir.as_os_str().is_empty()
                        {
                            self.reconstruction_config.output_dir = project.output_dir_path();
                        }
                        self.active_tab = AppTab::Reconstruction;
                        self.reconstruction_tab.view = ReconstructionView::Cameras;
                    }
                }
                AppTab::Reconstruction => {
                    let act = self.reconstruction_tab.show_center(
                        ui,
                        &p,
                        &mut self.reconstruction_config,
                        &self.active_calibration,
                        &mut self.toasts,
                    );
                    if act.config_dirty {
                        self.project_dirty = true;
                    }
                    if let Some((bundle, path)) = act.loaded_calibration {
                        self.set_active_calibration(bundle, Some(path));
                    }
                    if act.go_to_calibration_3d {
                        self.active_tab = AppTab::Calibration;
                        self.calibration_tab.view = CalibrationView::Scene3d;
                    }
                    if let Some((out_dir, cams, summary)) = act.open_in_viewer {
                        self.viewer_tab
                            .open_dataset(&ctx, out_dir, cams, summary, &mut self.toasts);
                        self.active_tab = AppTab::Viewer;
                    }
                }
                AppTab::Viewer => {
                    self.viewer_tab.show_center(
                        ui,
                        &p,
                        self.active_calibration.as_ref(),
                        &mut self.toasts,
                    );
                }
            });

        // --- Модал подтверждения несохранённых изменений и тосты ---
        self.show_unsaved_confirm_modal(&ctx, &p);
        self.toasts.show(&ctx, &p);
    }
}
