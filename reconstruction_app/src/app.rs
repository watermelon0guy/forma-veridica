use eframe::App;
use eframe::egui::{TextureHandle, TextureOptions};
use lib_cv::video::VideoPlayer;
use lib_pipeline::config::ReconstructionConfig;
use lib_pipeline::runner::run_reconstruction;
use lib_ui::utils::dynamic_image_to_color_image;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, mpsc};
use vision_calibration::rig_extrinsics::RigExtrinsicsExport;

use crate::ui::render_content;

pub(crate) struct ReconstructionApp {
    pub reconstruction_config: ReconstructionConfig,
    pub calibration_data: Option<Arc<RigExtrinsicsExport>>,
    pub state: PipelineState,
    pub pipeline_thread: Option<std::thread::JoinHandle<()>>,
    pub pipeline_result_rx: Option<mpsc::Receiver<Result<(), String>>>,
    pub pipeline_result: Option<Result<(), String>>,
    pub reconstruction_progress: Arc<Mutex<ReconstructionProgress>>,
    pub advanced_params_open: bool,
    // Для экрана выравнивания
    pub video_players: Vec<VideoPlayer>,
    pub video_texture_handles: Vec<TextureHandle>,
    /// Пути, для которых сейчас открыты плееры и текстуры (инвалидация кэша 17.2).
    pub video_cache_paths: Vec<PathBuf>,
}

#[derive(Default)]
pub(crate) struct ReconstructionProgress {
    pub(crate) percent: f32,
    pub(crate) is_running: bool,
}

impl Default for ReconstructionApp {
    fn default() -> Self {
        Self {
            reconstruction_config: ReconstructionConfig::default(),
            calibration_data: None,
            state: Default::default(),
            pipeline_thread: None,
            pipeline_result_rx: None,
            pipeline_result: None,
            video_players: Vec::new(),
            video_texture_handles: Vec::new(),
            video_cache_paths: Vec::new(),
            reconstruction_progress: Default::default(),
            advanced_params_open: false,
        }
    }
}

#[derive(Default)]
pub(crate) enum PipelineState {
    #[default]
    PickCalibrationData,
    PickVideos,
    AlignVideos,
    ReadyToProcess,
}

impl App for ReconstructionApp {
    fn ui(&mut self, ui: &mut eframe::egui::Ui, _frame: &mut eframe::Frame) {
        render_content(self, ui);
    }
}

impl ReconstructionApp {
    pub fn new() -> Self {
        Self::default()
    }

    /// Сбросить состояние прогона реконструкции, чтобы его можно было запустить заново.
    pub(crate) fn reset_run_state(&mut self) {
        self.pipeline_thread = None;
        self.pipeline_result_rx = None;
        self.pipeline_result = None;
        self.reconstruction_progress = Default::default();
    }

    pub(crate) fn num_cameras(&self) -> Option<usize> {
        match &self.calibration_data {
            Some(cd) => Some(cd.cameras.len()),
            None => None,
        }
    }

    pub(crate) fn init_videos(&mut self, ctx: &eframe::egui::Context) -> Result<(), String> {
        let paths: Vec<PathBuf> = self
            .reconstruction_config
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

        // Сначала открываем все видео и готовим текстуры локально: при ошибке
        // любой камеры прежнее согласованное состояние остаётся нетронутым (17.2/17.3).
        let mut players = Vec::with_capacity(paths.len());
        for path in &paths {
            let vp = VideoPlayer::new(path).map_err(|e| e.to_string())?;
            players.push(vp);
        }
        let textures = players
            .iter()
            .enumerate()
            .map(|(i, vp)| {
                ctx.load_texture(
                    format!("recon_video_{i}"),
                    dynamic_image_to_color_image(vp.dynamic_image()),
                    TextureOptions::default(),
                )
            })
            .collect();

        self.video_players = players;
        self.video_texture_handles = textures;
        self.video_cache_paths = paths;
        Ok(())
    }

    pub(crate) fn start_pipeline_thread(&mut self) {
        let progress = Arc::clone(&self.reconstruction_progress);

        let (tx, rx) = mpsc::channel();
        self.pipeline_result_rx = Some(rx);

        let config = self.reconstruction_config.clone();
        let calib = match &self.calibration_data {
            Some(c) => Arc::clone(c),
            None => {
                self.pipeline_result = Some(Err("Нет данных калибровки".into()));
                self.pipeline_result_rx = None;
                return;
            }
        };

        let handle = std::thread::spawn(move || {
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

            let result = run_reconstruction(&config, &calib, &mut on_progress);

            let _ = tx.send(result);

            {
                let mut p = progress.lock().unwrap();
                p.is_running = false;
            }
        });

        self.pipeline_thread = Some(handle);
    }

    pub(crate) fn sync_offsets_from_players(&mut self) {
        for (camera, player) in self
            .reconstruction_config
            .cameras
            .iter_mut()
            .zip(self.video_players.iter())
        {
            camera.start_time_in_seconds = player.current_time_in_seconds;
        }
    }
}
