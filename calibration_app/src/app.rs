use std::path::PathBuf;
use std::sync::{Arc, Mutex, mpsc};

use calib_targets::{
    aruco::builtins::DICT_6X6_100,
    charuco::{CharucoBoard, MarkerLayout::OpenCvCharuco},
    printable::{
        CharucoTargetSpec, ChessboardTargetSpec, GeneratedTargetBundle, PageSpec,
        PrintableTargetDocument, TargetSpec, render_target_bundle,
    },
};
use eframe::{
    App,
    egui::{Context, TextureHandle, TextureOptions},
};
use image::load_from_memory;
use lib_pipeline::config::CalibrationConfig;
use lib_pipeline::runner::run_calibration;
use lib_ui::utils::dynamic_image_to_color_image;
use vision_calibration::{
    core::{NoMeta, RigView},
    rig_extrinsics::RigExtrinsicsExport,
};

use crate::ui::render_content;
use crate::ui::align_videos_screen::TargetPreview;
use lib_cv::video::VideoPlayer;

pub(crate) struct CalibrationApp {
    pub(crate) calibration_config: CalibrationConfig,
    pub(crate) state: CalibrationStep,
    pub(crate) video_players: Vec<VideoPlayer>,
    pub(crate) video_texture_handles: Vec<TextureHandle>,
    /// Пути, для которых сейчас открыты плееры и текстуры (инвалидация кэша 17.2).
    pub(crate) video_cache_paths: Vec<PathBuf>,
    pub(crate) _rigs: Vec<RigView<NoMeta>>,
    pub(crate) charuco_board: CharucoBoard,
    pub(crate) charuco_board_texture_handle: Option<TextureHandle>,
    pub(crate) last_detected_frame_with_charuco: Vec<Option<FrameWithCharucoData>>,
    pub(crate) draw_charuco_results: bool,

    pub(crate) calibration_progress: Arc<Mutex<CalibrationProgress>>,
    pub(crate) calibration_result_rx: Option<mpsc::Receiver<Result<RigExtrinsicsExport, String>>>,
    pub(crate) calibration_thread: Option<std::thread::JoinHandle<()>>,
    pub(crate) calibration_result: Option<RigExtrinsicsExport>,
    pub(crate) calibration_error: Option<String>,
    pub(crate) advanced_params_open: bool,
}

#[derive(Default)]
pub(crate) struct CalibrationProgress {
    pub(crate) percent: f32,
    pub(crate) is_running: bool,
}

pub(crate) struct FrameWithCharucoData {
    pub(crate) frame: u64,
    pub(crate) preview: Option<TargetPreview>,
}

pub(crate) enum CalibrationStep {
    SetupCharucoBoard,
    PickVideos,
    AlignVideos,
    Calibration,
}

impl Default for CalibrationApp {
    fn default() -> Self {
        let charuco_target_spec = default_charuco_spec();
        let charuco_board = CharucoBoard::new(charuco_target_spec.to_board_spec())
            .expect("Неправильные даненые по умолчанию для Charuco");

        Self {
            calibration_config: CalibrationConfig::new_charuco(charuco_target_spec),
            state: CalibrationStep::SetupCharucoBoard,
            video_players: Vec::new(),
            _rigs: Vec::new(),
            video_texture_handles: Vec::new(),
            video_cache_paths: Vec::new(),
            charuco_board,
            charuco_board_texture_handle: None,
            last_detected_frame_with_charuco: Vec::new(),
            draw_charuco_results: false,
            calibration_progress: Default::default(),
            calibration_result_rx: None,
            calibration_thread: None,
            calibration_result: None,
            calibration_error: None,
            advanced_params_open: false,
        }
    }
}

impl CalibrationApp {
    /// Сбросить состояние прогона калибровки, чтобы её можно было запустить заново.
    pub(crate) fn reset_run_state(&mut self) {
        self.calibration_thread = None;
        self.calibration_result_rx = None;
        self.calibration_result = None;
        self.calibration_error = None;
        self.calibration_progress = Default::default();
    }

    pub(crate) fn num_cameras(&self) -> usize {
        self.calibration_config.cameras.len()
    }

    pub(crate) fn init_videos(&mut self, ctx: &Context) -> Result<(), Box<dyn std::error::Error>> {
        let paths: Vec<PathBuf> = self
            .calibration_config
            .cameras
            .iter()
            .map(|camera| camera.video_path.clone())
            .collect();
        if self.video_players.len() == paths.len()
            && self.video_texture_handles.len() == paths.len()
            && self.video_cache_paths == paths
        {
            return Ok(());
        }

        // Сначала открываем все видео локально: при ошибке любой камеры прежние
        // плееры и текстуры остаются нетронутыми (17.3, атомарность).
        let mut players = Vec::with_capacity(paths.len());
        for path in &paths {
            match VideoPlayer::new(path) {
                Ok(vp) => players.push(vp),
                Err(e) => return Err(format!("Проблема при создании плеера: {e}").into()),
            }
        }

        let textures = players
            .iter()
            .enumerate()
            .map(|(i, vp)| {
                ctx.load_texture(
                    format!("video_frame_{i}"),
                    dynamic_image_to_color_image(vp.dynamic_image()),
                    TextureOptions::default(),
                )
            })
            .collect();

        self.video_players = players;
        self.last_detected_frame_with_charuco =
            (0..self.video_players.len()).map(|_| None).collect();
        self.video_texture_handles = textures;
        self.video_cache_paths = paths;

        Ok(())
    }

    pub(crate) fn update_board_from_spec(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if let Some(spec) = &self.calibration_config.charuco_board {
            self.charuco_board = CharucoBoard::new(spec.to_board_spec())?;
        }
        Ok(())
    }

    pub(crate) fn start_calibration_thread(&mut self) {
        let progress = Arc::clone(&self.calibration_progress);

        // Создаём канал для результата
        let (tx, rx) = mpsc::channel();
        self.calibration_result_rx = Some(rx);

        // Берём данные для калибровки
        let config = self.calibration_config.clone();

        // Запускаем поток
        let handle = std::thread::spawn(move || {
            // Устанавливаем начальный статус
            {
                let mut p = progress
                    .lock()
                    .expect("Вызвали почему то два раза lock. Ошибка в коде");
                p.is_running = true;
                p.percent = 0.0;
            }

            let mut on_progress = |percent: f32| {
                progress.lock().unwrap().percent = percent;
            };

            // Вызываем тяжёлую функцию калибровки
            let result = run_calibration(&config, &mut on_progress);

            // Отправляем результат назад
            let _ = tx.send(result);

            // Отмечаем завершение
            {
                let mut p = progress.lock().unwrap();
                p.is_running = false;
            }
        });

        self.calibration_thread = Some(handle);
    }

    pub(crate) fn sync_offsets_from_players(&mut self) {
        for (camera, player) in self
            .calibration_config
            .cameras
            .iter_mut()
            .zip(self.video_players.iter())
        {
            camera.start_time_in_seconds = player.current_time_in_seconds;
        }
    }
}

impl App for CalibrationApp {
    fn ui(&mut self, ui: &mut eframe::egui::Ui, _frame: &mut eframe::Frame) {
        render_content(self, ui);
    }
}

pub(crate) fn charuco_target_spec_to_bundle(
    charuco_target_spec: &CharucoTargetSpec,
    dpi: u32,
    page_spec: PageSpec,
) -> Result<GeneratedTargetBundle, Box<dyn std::error::Error>> {
    // Создаём документ для печати (размеры в мм)
    let mut document =
        PrintableTargetDocument::from_charuco_board_spec_mm(&charuco_target_spec.to_board_spec());
    document.render.png_dpi = dpi;
    document.page = page_spec;
    // Рендерим - получаем PNG байты, SVG и JSON
    Ok(render_target_bundle(&document)?)
}

pub(crate) fn default_charuco_spec() -> CharucoTargetSpec {
    CharucoTargetSpec::new(11, 8, 20.0, 0.55, DICT_6X6_100)
        .with_marker_layout(OpenCvCharuco)
        .with_border_bits(1)
}

pub(crate) fn default_chessboard_spec() -> ChessboardTargetSpec {
    ChessboardTargetSpec::new(8, 11, 20.0)
}

pub(crate) fn chessboard_target_spec_to_bundle(
    chessboard_target_spec: &ChessboardTargetSpec,
    dpi: u32,
    page_spec: PageSpec,
) -> Result<GeneratedTargetBundle, Box<dyn std::error::Error>> {
    let mut document =
        PrintableTargetDocument::new(TargetSpec::Chessboard(chessboard_target_spec.clone()));
    document.render.png_dpi = dpi;
    document.page = page_spec;
    Ok(render_target_bundle(&document)?)
}

pub(crate) fn chessboard_target_spec_to_dynamic_image(
    chessboard_target_spec: &ChessboardTargetSpec,
    dpi: u32,
    page_spec: PageSpec,
) -> Result<image::DynamicImage, Box<dyn std::error::Error>> {
    // Для превью pHYs не нужен: сохранять на диск надо bundle.png_bytes.
    let bundle = chessboard_target_spec_to_bundle(chessboard_target_spec, dpi, page_spec)?;
    Ok(load_from_memory(&bundle.png_bytes)?)
}

pub(crate) fn charuco_target_spec_to_dynamic_image(
    charuco_target_spec: &CharucoTargetSpec,
    dpi: u32,
    page_spec: PageSpec,
) -> Result<image::DynamicImage, Box<dyn std::error::Error>> {
    // Только для превью: декодирование в DynamicImage теряет pHYs (DPI),
    // поэтому сохранять на диск надо bundle.png_bytes, а не этот образ.
    let bundle = charuco_target_spec_to_bundle(charuco_target_spec, dpi, page_spec)?;
    Ok(load_from_memory(&bundle.png_bytes)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use calib_targets::printable::{PageOrientation, PageSize};

    /// 5.2: PNG паттерна обязан нести pHYs (физический масштаб), иначе при печати
    /// размер квадрата «плывёт». Проверяем именно те байты, которые пишутся на диск.
    #[test]
    fn rendered_png_carries_physical_scale() {
        let spec = CharucoTargetSpec::new(11, 8, 20.0, 0.55, DICT_6X6_100)
            .with_marker_layout(OpenCvCharuco)
            .with_border_bits(1);

        let mut page = PageSpec::default();
        let margin_mm = 10.0;
        page.size = PageSize::Custom {
            width_mm: spec.square_size_mm * spec.cols as f64 + 2.0 * margin_mm,
            height_mm: spec.square_size_mm * spec.rows as f64 + 2.0 * margin_mm,
        };
        page.orientation = PageOrientation::Portrait;
        page.margin_mm = margin_mm;

        let bundle = charuco_target_spec_to_bundle(&spec, 300, page).expect("рендер паттерна");
        let png = bundle.png_bytes;

        assert_eq!(&png[1..4], b"PNG", "не PNG-сигнатура");
        let has_phys = png.windows(4).any(|w| w == b"pHYs");
        assert!(has_phys, "в PNG нет pHYs — печать потеряет физический масштаб");
    }

    #[test]
    fn chessboard_png_carries_physical_scale() {
        let spec = ChessboardTargetSpec::new(8, 11, 1.5);

        let mut page = PageSpec::default();
        let margin_mm = 10.0;
        page.size = PageSize::Custom {
            width_mm: spec.square_size_mm * (spec.inner_cols as f64 + 1.0) + 2.0 * margin_mm,
            height_mm: spec.square_size_mm * (spec.inner_rows as f64 + 1.0) + 2.0 * margin_mm,
        };
        page.orientation = PageOrientation::Portrait;
        page.margin_mm = margin_mm;

        let bundle =
            chessboard_target_spec_to_bundle(&spec, 300, page).expect("рендер шахматки");
        let png = bundle.png_bytes;

        assert_eq!(&png[1..4], b"PNG", "не PNG-сигнатура");
        let has_phys = png.windows(4).any(|w| w == b"pHYs");
        assert!(
            has_phys,
            "в PNG шахматки нет pHYs — печать потеряет физический масштаб"
        );
    }
}
