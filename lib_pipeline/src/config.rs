use std::collections::HashSet;
use std::path::{Path, PathBuf};

use calib_targets::{
    charuco::CharucoBoard,
    printable::{CharucoTargetSpec, ChessboardTargetSpec},
};
use lib_cv::calibration::{CalibrationTarget, DatasetParams, DetectionParams, SolverParams};
use lib_cv::dic::IcgnParams;
use lib_cv::roi::RoiRegion;
use serde::{Deserialize, Serialize};





/// Параметры спаривания кадров камер по времени.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SamplingParams {
    /// Радиус поиска пары кадров второй камеры, в кадрах номинальной частоты.
    pub pair_search_frames: f64,
    /// Порог приёмки пары по скосу времени между кадрами, мс.
    pub max_pair_skew_ms: f64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            pair_search_frames: 1.5,
            max_pair_skew_ms: 25.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationConfig {
    pub cameras: Vec<CameraConfig>,
    #[serde(default)]
    pub output_path: PathBuf,
    pub frame_step: u64,
    /// Как спаривать кадры камер по времени.
    #[serde(default)]
    pub sampling: SamplingParams,
    /// ChArUco-мишень. Ровно одна из мишеней (`charuco_board`/`chessboard`)
    /// должна быть задана.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub charuco_board: Option<CharucoTargetSpec>,
    /// Шахматная доска. Ровно одна из мишеней должна быть задана.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chessboard: Option<ChessboardTargetSpec>,
    #[serde(default)]
    pub detection: DetectionParams,
    #[serde(default)]
    pub dataset: DatasetParams,
    #[serde(default)]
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

/// Дополняет список камер только новыми путями, не трогая уже выбранные.
///
/// Существующие камеры сохраняют свои офсеты `start_time_in_seconds` (N5:
/// повторный выбор видео раньше заменял список целиком и сбрасывал офсеты).
pub fn append_unique_cameras(
    cameras: &mut Vec<CameraConfig>,
    new_paths: impl IntoIterator<Item = PathBuf>,
) {
    let mut known: HashSet<PathBuf> = cameras
        .iter()
        .map(|camera| camera.video_path.clone())
        .collect();
    for path in new_paths {
        if known.insert(path.clone()) {
            cameras.push(CameraConfig::new(&path));
        }
    }
}

impl CalibrationConfig {
    pub fn new(charuco_board: CharucoTargetSpec) -> Self {
        Self::new_charuco(charuco_board)
    }

    pub fn new_charuco(charuco_board: CharucoTargetSpec) -> Self {
        Self {
            charuco_board: Some(charuco_board),
            chessboard: None,
            detection: DetectionParams::default(),
            dataset: DatasetParams::default(),
            solver: SolverParams::default(),
            cameras: Vec::new(),
            output_path: PathBuf::default(),
            frame_step: 5,
            sampling: SamplingParams::default(),
        }
    }

    pub fn new_chessboard(chessboard: ChessboardTargetSpec) -> Self {
        Self {
            charuco_board: None,
            chessboard: Some(chessboard),
            detection: DetectionParams::default(),
            dataset: DatasetParams::default(),
            solver: SolverParams::default(),
            cameras: Vec::new(),
            output_path: PathBuf::default(),
            frame_step: 5,
            sampling: SamplingParams::default(),
        }
    }

    pub fn build_target(&self) -> Result<CalibrationTarget, String> {
        match (&self.charuco_board, &self.chessboard) {
            (Some(spec), None) => {
                let board = CharucoBoard::new(spec.to_board_spec())
                    .map_err(|e| format!("Неправильные данные Charuco-доски: {e}"))?;
                Ok(CalibrationTarget::Charuco(board))
            }
            (None, Some(spec)) => {
                lib_cv::calibration::chessboard::validate_chessboard_spec(spec)?;
                Ok(CalibrationTarget::Chessboard(spec.clone()))
            }
            (Some(_), Some(_)) => {
                Err("В конфиге указаны две мишени сразу: оставьте только одну".to_owned())
            }
            (None, None) => {
                Err("В конфиге не указана калибровочная мишень".to_owned())
            }
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        match (&self.charuco_board, &self.chessboard) {
            (Some(_), Some(_)) => {
                return Err(
                    "В конфиге указаны две мишени сразу: нужна ровно одна (ChArUco или шахматная доска)"
                        .to_owned(),
                );
            }
            (None, None) => {
                return Err(
                    "Не выбрана калибровочная мишень: нужна ChArUco-доска или шахматная доска"
                        .to_owned(),
                );
            }
            (Some(spec), None) => {
                CharucoBoard::new(spec.to_board_spec())
                    .map_err(|e| format!("Неправильные данные Charuco-доски: {e}"))?;
            }
            (None, Some(spec)) => {
                lib_cv::calibration::chessboard::validate_chessboard_spec(spec)?;
            }
        }

        if self.detection.refine_window_px == 0 {
            return Err("refine_window_px должен быть больше нуля".to_owned());
        }

        if self.cameras.len() < 2 {
            return Err("Нужно минимум две камеры".to_owned());
        }

        if self.frame_step == 0 {
            return Err("frame_step должен быть больше нуля".to_owned());
        }

        if !(self.sampling.pair_search_frames > 0.0) || !self.sampling.pair_search_frames.is_finite() {
            return Err("pair_search_frames должен быть положительным числом".to_owned());
        }

        if !(self.sampling.max_pair_skew_ms > 0.0) || !self.sampling.max_pair_skew_ms.is_finite() {
            return Err("max_pair_skew_ms должен быть положительным числом".to_owned());
        }

        if self.dataset.min_corners_per_view < 4 {
            return Err("min_corners_per_view должен быть не меньше 4".to_owned());
        }

        if self.dataset.min_cameras_per_frame < 2 {
            return Err("min_cameras_per_frame должен быть не меньше 2".to_owned());
        }

        if self.dataset.min_cameras_per_frame > self.cameras.len() {
            return Err(format!(
                "min_cameras_per_frame не может превышать число камер: {} > {}",
                self.dataset.min_cameras_per_frame,
                self.cameras.len()
            ));
        }

        if !self.dataset.min_board_motion_px.is_finite()
            || self.dataset.min_board_motion_px < 0.0
        {
            return Err("min_board_motion_px должен быть неотрицательным числом".to_owned());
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

    /// Загружает YAML без валидации (для CLI, где путь вывода подставляется после чтения).
    pub fn load_yaml_unchecked(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let file = std::fs::File::open(path)?;
        let config: Self = serde_yml::from_reader(file)?;
        Ok(config)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconstructionConfig {
    pub cameras: Vec<CameraConfig>,
    #[serde(default)]
    pub calibration_path: PathBuf,
    #[serde(default)]
    pub output_dir: PathBuf,
    pub params: ReconstructionParams,
    /// Единая полигональная область интереса в пикселях камеры 0 (пустая — весь кадр).
    #[serde(default, skip_serializing_if = "RoiRegion::is_empty")]
    pub roi: RoiRegion,
}

impl Default for ReconstructionConfig {
    fn default() -> Self {
        Self {
            cameras: Vec::new(),
            calibration_path: PathBuf::default(),
            output_dir: PathBuf::default(),
            params: ReconstructionParams::default(),
            roi: RoiRegion::default(),
        }
    }
}

/// Трекер, которым ведут сиды между сэмплами.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TrackerKind {
    #[default]
    Lk,
    Icgn,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ReconstructionParams {
    pub frame_step: u64,
    /// Как спаривать кадры камер по времени.
    #[serde(default)]
    pub sampling: SamplingParams,
    /// Порог эпиполярной фильтрации при трекинге (LK), px.
    pub epipolar_threshold_px: f64,
    /// Порог Lowe-ratio для приёмки сида, по КВАДРАТАМ расстояний (0.5625 = 0.75²).
    pub seed_ratio: f32,
    /// Полуширина полосы для приёмки СИДА при матчинге, px.
    pub seed_band_px: f64,
    /// Порог прямой-обратной проверки LK, px.
    pub anchor_fb_threshold_px: f32,
    /// Порог среднего фотометрического остатка LK; 0 — выключено.
    pub anchor_lk_error_max: f32,
    /// Коридор глубин по оси камеры 0, мм. 0 в обоих полях — выключено.
    pub depth_min_mm: f64,
    pub depth_max_mm: f64,
    pub lk_window: usize,
    pub lk_max_iterations: usize,
    pub lk_pyramid_levels: usize,
    pub min_confidence: f32,
    /// Какой трекер использовать: LK или IC-GN.
    pub tracker: TrackerKind,
    /// Параметры трекера IC-GN.
    pub icgn: IcgnParams,
}

impl Default for ReconstructionParams {
    fn default() -> Self {
        Self {
            frame_step: 5,
            sampling: SamplingParams::default(),
            epipolar_threshold_px: 15.0,
            seed_band_px: 3.0,
            seed_ratio: 0.5625,
            anchor_fb_threshold_px: 1.0,
            anchor_lk_error_max: 30.0,
            depth_min_mm: 0.0,
            depth_max_mm: 0.0,
            lk_window: 13,
            lk_max_iterations: 30,
            lk_pyramid_levels: 3,
            min_confidence: 0.05,
            tracker: TrackerKind::Lk,
            icgn: IcgnParams::default(),
        }
    }
}

impl ReconstructionConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.calibration_path.as_os_str().is_empty() {
            return Err("Не указан путь к файлу калибровки".to_owned());
        }
        if self.output_dir.as_os_str().is_empty() {
            return Err("Не указана папка для облаков точек".to_owned());
        }
        self.validate_params_and_cameras()
    }

    /// Проверка для запуска реконструкции, когда `CalibrationBundle` уже передан
    /// в памяти (не требует заполненного `calibration_path`).
    pub fn validate_for_run(&self) -> Result<(), String> {
        if self.output_dir.as_os_str().is_empty() {
            return Err("Не указана папка для облаков точек".to_owned());
        }
        self.validate_params_and_cameras()
    }

    /// Проверка камер и параметров без требования `calibration_path` и `output_dir`
    /// (используется для предпросмотра сидов кадра 0).
    pub fn validate_params_and_cameras(&self) -> Result<(), String> {
        if self.cameras.len() < 2 {
            return Err("Нужно минимум две камеры".to_owned());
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
        if !(self.params.sampling.pair_search_frames > 0.0) || !self.params.sampling.pair_search_frames.is_finite() {
            return Err("pair_search_frames должен быть положительным числом".to_owned());
        }

        if !(self.params.sampling.max_pair_skew_ms > 0.0) || !self.params.sampling.max_pair_skew_ms.is_finite() {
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

        // Параметры IC-GN проверяются всегда: дефолты валидны, а
        // переключение трекера не должно скрывать ошибку в его секции.
        let icgn = &self.params.icgn;
        if !(3..=64).contains(&icgn.window_radius) {
            return Err("window_radius должен быть в диапазоне [3, 64]".to_owned());
        }
        if !(0..=64).contains(&icgn.search_radius) {
            return Err("search_radius должен быть в диапазоне [0, 64]".to_owned());
        }
        if !icgn.z_fail.is_finite() || icgn.z_fail <= 0.0 || icgn.z_fail >= 1.0 {
            return Err("z_fail должен быть в интервале (0, 1)".to_owned());
        }
        if !icgn.z_update.is_finite() || icgn.z_update < icgn.z_fail || icgn.z_update > 1.0 {
            return Err("z_update должен быть не меньше z_fail и не больше 1".to_owned());
        }
        if icgn.max_iterations == 0 {
            return Err("max_iterations должен быть больше нуля".to_owned());
        }
        if !icgn.min_peak_margin.is_finite()
            || icgn.min_peak_margin < 0.0
            || icgn.min_peak_margin >= 1.0
        {
            return Err("min_peak_margin должен быть в интервале [0, 1)".to_owned());
        }

        for (index, camera) in self.cameras.iter().enumerate() {
            if camera.video_path.as_os_str().is_empty() {
                return Err(format!("Не указан путь для камеры {index}"));
            }

            if !camera.start_time_in_seconds.is_finite() || camera.start_time_in_seconds < 0.0 {
                return Err(format!("Некорректное начальное время камеры {index}"));
            }
        }

        self.roi.validate()?;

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

    /// Загружает YAML без валидации (для CLI, где `output_dir` задаётся аргументом).
    pub fn load_yaml_unchecked(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let file = std::fs::File::open(path)?;
        let config: Self = serde_yml::from_reader(file)?;
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CalibrationConfig, CameraConfig, ReconstructionConfig, TrackerKind,
        append_unique_cameras,
    };
    use lib_cv::calibration::CalibrationTarget;
    use lib_cv::dic::IcgnMode;
    use std::path::PathBuf;

    #[test]
    fn append_unique_cameras_keeps_existing_offsets_and_skips_duplicates() {
        let mut cameras = vec![CameraConfig {
            video_path: PathBuf::from("/tmp/cam1.avi"),
            start_time_in_seconds: 1.25,
        }];

        append_unique_cameras(
            &mut cameras,
            vec![
                PathBuf::from("/tmp/cam1.avi"),
                PathBuf::from("/tmp/cam2.avi"),
                PathBuf::from("/tmp/cam2.avi"),
                PathBuf::from("/tmp/cam3.avi"),
            ],
        );

        assert_eq!(cameras.len(), 3);
        assert_eq!(cameras[0].video_path, PathBuf::from("/tmp/cam1.avi"));
        assert_eq!(cameras[0].start_time_in_seconds, 1.25);
        assert_eq!(cameras[1].video_path, PathBuf::from("/tmp/cam2.avi"));
        assert_eq!(cameras[1].start_time_in_seconds, 0.0);
        assert_eq!(cameras[2].video_path, PathBuf::from("/tmp/cam3.avi"));
        assert_eq!(cameras[2].start_time_in_seconds, 0.0);
    }

    fn load_from_yaml(name: &str, yaml: &str) -> Result<CalibrationConfig, Box<dyn std::error::Error>> {
        let dir = std::env::temp_dir().join(format!(
            "forma_veridica_config_test_{}_{}",
            std::process::id(),
            name
        ));
        std::fs::create_dir_all(&dir).expect("временный каталог");
        let path: PathBuf = dir.join("config.yaml");
        std::fs::write(&path, yaml).expect("запись YAML");
        let result = CalibrationConfig::load_yaml(&path);
        let _ = std::fs::remove_dir_all(&dir);
        result
    }

    fn charuco_yaml(refine_window_px: u32) -> String {
        format!(
            r#"cameras:
  - video_path: /tmp/cam1.avi
    start_time_in_seconds: 0.0
  - video_path: /tmp/cam2.avi
    start_time_in_seconds: 0.0
output_path: ""
frame_step: 5
charuco_board:
  rows: 11
  cols: 8
  square_size_mm: 20.0
  marker_size_rel: 0.55
  dictionary: DICT_6X6_100
  marker_layout: opencv_charuco
  border_bits: 1
detection:
  border_px: 3.0
  min_size_rel: 0.6000000238418579
  max_size_rel: 1.399999976158142
  refine_window_px: {refine_window_px}
  refine_iterations: 30
  refine_epsilon: 0.10000000149011612
  min_border_score: 0.75
  min_markers_per_corner: 2
  corner_border_margin_px: 2.0
dataset:
  min_corners_per_view: 20
  min_cameras_per_frame: 2
solver:
  max_reproj_error: 2.0
  min_points_per_view: 4
  remove_sparse_views: true
"#
        )
    }

    fn chessboard_yaml(inner_rows: u32, inner_cols: u32) -> String {
        format!(
            r#"cameras:
  - video_path: /tmp/cam1.avi
    start_time_in_seconds: 0.0
  - video_path: /tmp/cam2.avi
    start_time_in_seconds: 0.0
output_path: ""
frame_step: 5
chessboard:
  inner_rows: {inner_rows}
  inner_cols: {inner_cols}
  square_size_mm: 1.5
"#
        )
    }

    #[test]
    fn loads_legacy_charuco_yaml_without_sampling() {
        let config = load_from_yaml("legacy_charuco", &charuco_yaml(5))
            .expect("старый формат ChArUco YAML должен загружаться");
        assert!(config.charuco_board.is_some());
        assert!(config.chessboard.is_none());
        let spec = config.charuco_board.as_ref().expect("ChArUco-спека");
        assert_eq!(spec.rows, 11);
        assert_eq!(spec.cols, 8);
        assert_eq!(config.dataset.min_corners_per_view, 20);
        assert_eq!(config.detection.refine_window_px, 5);
        assert!(matches!(
            config.build_target(),
            Ok(CalibrationTarget::Charuco(_))
        ));
    }

    #[test]
    fn loads_chessboard_yaml_without_detection() {
        let config = load_from_yaml("chessboard_no_detection", &chessboard_yaml(8, 11))
            .expect("новый формат шахматки должен загружаться без секции detection");
        assert!(config.charuco_board.is_none());
        let spec = config.chessboard.as_ref().expect("шахматная спека");
        assert_eq!(spec.inner_rows, 8);
        assert_eq!(spec.inner_cols, 11);
        assert!((spec.square_size_mm - 1.5).abs() < 1e-12);
        // Отсутствующие секции заполняются значениями по умолчанию.
        assert_eq!(config.detection.refine_window_px, 5);
        assert_eq!(config.dataset.min_cameras_per_frame, 2);
        assert_eq!(config.solver.max_reproj_error, 2.0);
        assert!(matches!(
            config.build_target(),
            Ok(CalibrationTarget::Chessboard(_))
        ));
    }

    #[test]
    fn rejects_config_with_both_or_no_targets() {
        let both = format!(
            "{}\n{}",
            chessboard_yaml(8, 11),
            "charuco_board:\n  rows: 11\n  cols: 8\n  square_size_mm: 20.0\n  marker_size_rel: 0.55\n  dictionary: DICT_6X6_100\n  marker_layout: opencv_charuco\n  border_bits: 1\n"
        );
        let both_err = load_from_yaml("both_targets", &both).expect_err("две мишени недопустимы");
        assert!(both_err.to_string().contains("две мишени"));

        let none = r#"cameras:
  - video_path: /tmp/cam1.avi
    start_time_in_seconds: 0.0
  - video_path: /tmp/cam2.avi
    start_time_in_seconds: 0.0
output_path: ""
frame_step: 5
"#;
        let none_err = load_from_yaml("no_target", none).expect_err("без мишени нельзя");
        assert!(none_err.to_string().contains("Не выбрана"));
    }

    #[test]
    fn rejects_symmetric_chessboard() {
        for (rows, cols, name) in [(8, 8, "square_8x8"), (10, 8, "even_10x8")] {
            let err = load_from_yaml(name, &chessboard_yaml(rows, cols))
                .expect_err("симметричная шахматка недопустима");
            assert!(
                err.to_string().contains("чётност"),
                "ожидалась ошибка о разной чётности, получено: {err}"
            );
        }
    }

    #[test]
    fn rejects_zero_refine_window_n17() {
        let err = load_from_yaml("n17_refine_window", &charuco_yaml(0))
            .expect_err("refine_window_px = 0 должен отклоняться");
        assert!(
            err.to_string().contains("refine_window_px"),
            "ожидалась ошибка N17, получено: {err}"
        );
    }

    #[test]
    fn validates_min_board_motion_px_with_default_and_zero_disable() {
        let mut config = load_from_yaml("board_motion_default", &charuco_yaml(5))
            .expect("валидный конфиг");
        assert_eq!(config.dataset.min_board_motion_px, 4.0);

        config.dataset.min_board_motion_px = 0.0;
        config.validate().expect("0 отключает фильтр");

        for bad in [-0.1, f32::NAN, f32::INFINITY] {
            config.dataset.min_board_motion_px = bad;
            let err = config
                .validate()
                .expect_err("некорректный min_board_motion_px должен отклоняться");
            assert!(
                err.contains("min_board_motion_px"),
                "ожидалась ошибка min_board_motion_px, получено: {err}"
            );
        }
    }

    #[test]
    fn rejects_min_cameras_per_frame_above_camera_count() {
        let mut config = load_from_yaml("min_cameras_above_count", &charuco_yaml(5))
            .expect("валидный конфиг");
        config.dataset.min_cameras_per_frame = 3;
        let err = config
            .validate()
            .expect_err("min_cameras_per_frame > числа камер должен отклоняться");
        assert!(
            err.contains("min_cameras_per_frame не может превышать число камер"),
            "ожидалась ошибка о min_cameras_per_frame, получено: {err}"
        );
    }

    fn load_reconstruction_from_yaml(
        name: &str,
        yaml: &str,
    ) -> Result<ReconstructionConfig, Box<dyn std::error::Error>> {
        let dir = std::env::temp_dir().join(format!(
            "forma_veridica_reconstruction_config_test_{}_{}",
            std::process::id(),
            name
        ));
        std::fs::create_dir_all(&dir).expect("временный каталог");
        let path: PathBuf = dir.join("config.yaml");
        std::fs::write(&path, yaml).expect("запись YAML");
        let result = ReconstructionConfig::load_yaml(&path);
        let _ = std::fs::remove_dir_all(&dir);
        result
    }

    fn reconstruction_config_yaml(params: &str) -> String {
        format!(
            r#"cameras:
  - video_path: /tmp/cam1.avi
    start_time_in_seconds: 0.0
  - video_path: /tmp/cam2.avi
    start_time_in_seconds: 0.0
calibration_path: /tmp/calibration.yaml
output_dir: /tmp/out
params:
{params}"#
        )
    }

    #[test]
    fn reconstruction_tracker_defaults_to_lk_without_field() {
        let config = load_reconstruction_from_yaml(
            "tracker_default",
            &reconstruction_config_yaml("  epipolar_threshold_px: 15.0\n"),
        )
        .expect("старый конфиг без tracker должен загружаться");
        assert_eq!(config.params.tracker, TrackerKind::Lk);
        let icgn = config.params.icgn;
        assert_eq!(icgn.mode, IcgnMode::Reference);
        assert_eq!(icgn.window_radius, 12);
        assert_eq!(icgn.search_radius, 12);
        assert_eq!(icgn.z_fail, 0.8);
        assert_eq!(icgn.z_update, 0.95);
        assert_eq!(icgn.max_iterations, 30);
        assert_eq!(icgn.min_peak_margin, 0.05);
    }

    #[test]
    fn reconstruction_loads_icgn_tracker_with_custom_params() {
        let yaml = reconstruction_config_yaml(
            "  tracker: icgn\n\
             \x20 icgn:\n\
             \x20   mode: chain\n\
             \x20   window_radius: 16\n\
             \x20   search_radius: 9\n\
             \x20   z_fail: 0.7\n\
             \x20   z_update: 0.9\n\
             \x20   max_iterations: 40\n\
             \x20   min_peak_margin: 0.1\n",
        );
        let config = load_reconstruction_from_yaml("tracker_icgn", &yaml)
            .expect("конфиг с IC-GN должен загружаться");
        assert_eq!(config.params.tracker, TrackerKind::Icgn);
        let icgn = config.params.icgn;
        assert_eq!(icgn.mode, IcgnMode::Chain);
        assert_eq!(icgn.window_radius, 16);
        assert_eq!(icgn.search_radius, 9);
        assert_eq!(icgn.z_fail, 0.7);
        assert_eq!(icgn.z_update, 0.9);
        assert_eq!(icgn.max_iterations, 40);
        assert_eq!(icgn.min_peak_margin, 0.1);
    }

    #[test]
    fn reconstruction_rejects_invalid_icgn_params() {
        let bad_update = reconstruction_config_yaml(
            "  tracker: icgn\n\
             \x20 icgn:\n\
             \x20   z_fail: 0.9\n\
             \x20   z_update: 0.8\n",
        );
        let err = load_reconstruction_from_yaml("icgn_bad_update", &bad_update)
            .expect_err("z_update < z_fail должен отклоняться");
        assert!(
            err.to_string().contains("z_update"),
            "ожидалась ошибка z_update, получено: {err}"
        );

        let bad_window = reconstruction_config_yaml(
            "  tracker: icgn\n\
             \x20 icgn:\n\
             \x20   window_radius: 2\n",
        );
        let err = load_reconstruction_from_yaml("icgn_bad_window", &bad_window)
            .expect_err("window_radius < 3 должен отклоняться");
        assert!(
            err.to_string().contains("window_radius"),
            "ожидалась ошибка window_radius, получено: {err}"
        );
    }
}
