use std::path::{Path, PathBuf};

use calib_targets::printable::CharucoTargetSpec;
use lib_cv::calibration::{DatasetParams, DetectionParams, SolverParams};
use serde::{Deserialize, Serialize};

fn default_pair_search_frames() -> f64 {
    1.5
}

fn default_max_pair_skew_ms() -> f64 {
    25.0
}

fn default_seed_band_px() -> f64 {
    3.0
}

fn default_seed_ratio() -> f32 {
    0.5625
}

fn default_anchor_fb_threshold_px() -> f32 {
    1.0
}

fn default_max_lost_samples() -> u32 {
    10
}

fn default_anchor_lk_error_max() -> f32 {
    30.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationConfig {
    pub cameras: Vec<CameraConfig>,
    pub output_path: PathBuf,
    pub frame_step: u64,
    /// Радиус поиска пары кадров второй камеры, в кадрах номинальной частоты.
    #[serde(default = "default_pair_search_frames")]
    pub pair_search_frames: f64,
    /// Порог приёмки пары по скосу времени между кадрами камер, мс.
    #[serde(default = "default_max_pair_skew_ms")]
    pub max_pair_skew_ms: f64,
    pub charuco_board: CharucoTargetSpec,
    pub detection: DetectionParams,
    pub dataset: DatasetParams,
    pub solver: SolverParams,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraConfig {
    pub video_path: PathBuf,
    pub start_time_in_seconds: f64,
}

impl CameraConfig {
    pub fn new(video_path: &Path) -> Self {
        Self {
            video_path: video_path.to_path_buf(),
            start_time_in_seconds: 0.0,
        }
    }
}

impl CalibrationConfig {
    pub fn new(charuco_board: CharucoTargetSpec) -> Self {
        Self {
            charuco_board,
            detection: DetectionParams::default(),
            dataset: DatasetParams::default(),
            solver: SolverParams::default(),
            cameras: Vec::new(),
            output_path: PathBuf::default(),
            frame_step: 5,
            pair_search_frames: default_pair_search_frames(),
            max_pair_skew_ms: default_max_pair_skew_ms(),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.cameras.len() < 2 {
            return Err("Нужно минимум две камеры".to_owned());
        }

        if self.frame_step == 0 {
            return Err("frame_step должен быть больше нуля".to_owned());
        }

        if !(self.pair_search_frames > 0.0) || !self.pair_search_frames.is_finite() {
            return Err("pair_search_frames должен быть положительным числом".to_owned());
        }

        if !(self.max_pair_skew_ms > 0.0) || !self.max_pair_skew_ms.is_finite() {
            return Err("max_pair_skew_ms должен быть положительным числом".to_owned());
        }

        if self.dataset.min_corners_per_view < 4 {
            return Err("min_corners_per_view должен быть не меньше 4".to_owned());
        }

        if self.dataset.min_cameras_per_frame < 2 {
            return Err("min_cameras_per_frame должен быть не меньше 2".to_owned());
        }

        if self.solver.max_reproj_error <= 0.0 {
            return Err("max_reproj_error должен быть больше нуля".to_owned());
        }

        if self.solver.min_points_per_view < 4 {
            return Err("min_points_per_view должен быть не меньше 4".to_owned());
        }

        let det = &self.detection;
        if det.border_px < 0.0 {
            return Err("border_px не может быть отрицательным".to_owned());
        }

        if det.min_size_rel > det.max_size_rel {
            return Err("min_size_rel не может быть больше max_size_rel".to_owned());
        }

        if !(0.0..=1.0).contains(&det.min_border_score) {
            return Err("min_border_score должен быть в диапазоне [0, 1]".to_owned());
        }

        for (index, camera) in self.cameras.iter().enumerate() {
            if camera.video_path.as_os_str().is_empty() {
                return Err(format!("Не указан путь для камеры {index}"));
            }

            if !camera.start_time_in_seconds.is_finite() || camera.start_time_in_seconds < 0.0 {
                return Err(format!("Некорректное начальное время камеры {index}"));
            }
        }

        Ok(())
    }

    pub fn save_to_yaml(&self, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
        let yaml = serde_yml::to_string(self)?;
        std::fs::write(path, yaml)?;
        Ok(())
    }

    pub fn load_yaml(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let file = std::fs::File::open(path)?;
        let config: Self = serde_yml::from_reader(file)?;
        config.validate()?;
        Ok(config)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconstructionConfig {
    pub cameras: Vec<CameraConfig>,
    pub calibration_path: PathBuf,
    pub output_dir: PathBuf,
    pub params: ReconstructionParams,
}

impl Default for ReconstructionConfig {
    fn default() -> Self {
        Self {
            cameras: Vec::new(),
            calibration_path: PathBuf::default(),
            output_dir: PathBuf::default(),
            params: ReconstructionParams::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconstructionParams {
    pub frame_step: u64,
    /// Радиус поиска пары кадров второй камеры, в кадрах номинальной частоты.
    #[serde(default = "default_pair_search_frames")]
    pub pair_search_frames: f64,
    /// Порог приёмки пары по скосу времени между кадрами камер, мс.
    #[serde(default = "default_max_pair_skew_ms")]
    pub max_pair_skew_ms: f64,
    /// Порог эпиполярной фильтрации при трекинге (LK), px.
    pub epipolar_threshold_px: f64,
    /// Порог Lowe-ratio для приёмки сида, по КВАДРАТАМ расстояний (0.5625 = 0.75²).
    #[serde(default = "default_seed_ratio")]
    pub seed_ratio: f32,
    /// Полуширина полосы для приёмки СИДА при матчинге, px.
    #[serde(default = "default_seed_band_px")]
    pub seed_band_px: f64,
    /// Порог прямой-обратной проверки LK, px.
    #[serde(default = "default_anchor_fb_threshold_px")]
    pub anchor_fb_threshold_px: f32,
    /// Порог среднего фотометрического остатка LK; 0 — выключено.
    #[serde(default = "default_anchor_lk_error_max")]
    pub anchor_lk_error_max: f32,
    /// Сколько подряд провалов LK переживает трек до состояния Dead.
    #[serde(default = "default_max_lost_samples")]
    pub max_lost_samples: u32,
    /// Коридор глубин по оси камеры 0, мм. 0 в обоих полях — выключено.
    #[serde(default)]
    pub depth_min_mm: f64,
    #[serde(default)]
    pub depth_max_mm: f64,
    pub lk_window: usize,
    pub lk_max_iterations: usize,
    pub lk_pyramid_levels: usize,
    pub min_confidence: f32,
}

impl Default for ReconstructionParams {
    fn default() -> Self {
        Self {
            frame_step: 5,
            pair_search_frames: default_pair_search_frames(),
            max_pair_skew_ms: default_max_pair_skew_ms(),
            epipolar_threshold_px: 15.0,
            seed_band_px: default_seed_band_px(),
            seed_ratio: default_seed_ratio(),
            anchor_fb_threshold_px: default_anchor_fb_threshold_px(),
            anchor_lk_error_max: default_anchor_lk_error_max(),
            max_lost_samples: default_max_lost_samples(),
            depth_min_mm: 0.0,
            depth_max_mm: 0.0,
            lk_window: 13,
            lk_max_iterations: 30,
            lk_pyramid_levels: 3,
            min_confidence: 0.05,
        }
    }
}

impl ReconstructionConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.cameras.len() < 2 {
            return Err("Нужно минимум две камеры".to_owned());
        }

        if self.calibration_path.as_os_str().is_empty() {
            return Err("Не указан путь к файлу калибровки".to_owned());
        }

        if self.output_dir.as_os_str().is_empty() {
            return Err("Не указана папка для облаков точек".to_owned());
        }

        if self.params.frame_step == 0 {
            return Err("frame_step должен быть больше нуля".to_owned());
        }

        if !(self.params.epipolar_threshold_px > 0.0)
            || !self.params.epipolar_threshold_px.is_finite()
        {
            return Err("epipolar_threshold_px должен быть положительным числом".to_owned());
        }

        // NaN прошёл бы сравнение `d >= NaN == false` и молча выключил гейт.
        if !(self.params.seed_band_px > 0.0) || !self.params.seed_band_px.is_finite() {
            return Err("seed_band_px должен быть положительным числом".to_owned());
        }
        // Полнота обхода сетки гарантирована при полосе уже половины ячейки;
        // шире — часть точек В ПОЛОСЕ молча теряется.
        if self.params.seed_band_px >= 7.0 {
            return Err("seed_band_px должен быть меньше 7 px (ячейка сетки 8 px)".to_owned());
        }
        if !(self.params.seed_ratio > 0.0)
            || !(self.params.seed_ratio < 1.0)
            || !self.params.seed_ratio.is_finite()
        {
            return Err("seed_ratio должен быть в интервале (0, 1)".to_owned());
        }
        if !(self.params.anchor_fb_threshold_px > 0.0)
            || !self.params.anchor_fb_threshold_px.is_finite()
        {
            return Err("anchor_fb_threshold_px должен быть положительным числом".to_owned());
        }
        if self.params.max_lost_samples == 0 {
            return Err("max_lost_samples должен быть больше нуля".to_owned());
        }

        if !(self.params.pair_search_frames > 0.0) || !self.params.pair_search_frames.is_finite() {
            return Err("pair_search_frames должен быть положительным числом".to_owned());
        }

        if !(self.params.max_pair_skew_ms > 0.0) || !self.params.max_pair_skew_ms.is_finite() {
            return Err("max_pair_skew_ms должен быть положительным числом".to_owned());
        }

        for (name, value) in [
            ("depth_min_mm", self.params.depth_min_mm),
            ("depth_max_mm", self.params.depth_max_mm),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(format!("{name} должен быть неотрицательным числом"));
            }
        }
        if self.params.depth_min_mm > 0.0
            && self.params.depth_max_mm > 0.0
            && self.params.depth_min_mm >= self.params.depth_max_mm
        {
            return Err("depth_min_mm должен быть меньше depth_max_mm".to_owned());
        }

        if self.params.lk_window < 3 || self.params.lk_window % 2 == 0 {
            return Err("lk_window должен быть нечётным и не меньше 3".to_owned());
        }

        if self.params.lk_max_iterations == 0 {
            return Err("lk_max_iterations должен быть больше нуля".to_owned());
        }

        if self.params.lk_pyramid_levels == 0 {
            return Err("lk_pyramid_levels должен быть больше нуля".to_owned());
        }

        if !(0.0..=1.0).contains(&self.params.min_confidence) {
            return Err("min_confidence должен быть в диапазоне [0, 1]".to_owned());
        }

        for (index, camera) in self.cameras.iter().enumerate() {
            if camera.video_path.as_os_str().is_empty() {
                return Err(format!("Не указан путь для камеры {index}"));
            }

            if !camera.start_time_in_seconds.is_finite() || camera.start_time_in_seconds < 0.0 {
                return Err(format!("Некорректное начальное время камеры {index}"));
            }
        }

        Ok(())
    }
    pub fn save_to_yaml(&self, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
        let yaml = serde_yml::to_string(self)?;
        std::fs::write(path, yaml)?;
        Ok(())
    }

    pub fn load_yaml(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let file = std::fs::File::open(path)?;
        let config: Self = serde_yml::from_reader(file)?;
        config.validate()?;
        Ok(config)
    }
}
