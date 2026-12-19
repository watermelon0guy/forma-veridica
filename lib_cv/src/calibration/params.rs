use serde::{Deserialize, Serialize};
use vision_calibration::core::CameraFix;

/// Параметры детекции ArUco-маркеров и интерполяции углов ChArUco.
///
/// Значения по умолчанию повторяют ранее захардкоженные константы.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DetectionParams {
    /// Отступ от границы кадра: маркеры, касающиеся края ближе этого
    /// расстояния, отбрасываются (px).
    pub border_px: f32,
    /// Нижняя граница периметра маркера относительно медианного.
    pub min_size_rel: f32,
    /// Верхняя граница периметра маркера относительно медианного.
    pub max_size_rel: f32,
    /// Размер окна cornerSubPix для углов маркеров (px).
    pub refine_window_px: u32,
    /// Максимальное число итераций cornerSubPix.
    pub refine_iterations: usize,
    /// Критерий остановки cornerSubPix.
    pub refine_epsilon: f32,
    /// Минимальная «чистота границы» маркера для принятия декодирования.
    pub min_border_score: f32,
    /// Минимальное число маркеров, по которым интерполируется угол ChArUco.
    pub min_markers_per_corner: usize,
    /// Отступ от границы кадра для интерполированных углов (px).
    pub corner_border_margin_px: f32,
}

impl Default for DetectionParams {
    fn default() -> Self {
        Self {
            border_px: 3.0,
            min_size_rel: 0.6,
            max_size_rel: 1.4,
            refine_window_px: 5,
            refine_iterations: 30,
            refine_epsilon: 0.1,
            min_border_score: 0.75,
            min_markers_per_corner: 2,
            corner_border_margin_px: 2.0,
        }
    }
}

/// Параметры отбора кадров в калибровочный датасет (admission criteria).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetParams {
    /// Минимальное число углов ChArUco на камеру, чтобы детекция попала
    /// в датасет калибровки.
    pub min_corners_per_view: usize,
    /// Минимальное число камер с валидной детекцией, чтобы кадр попал
    /// в rig-датасет.
    pub min_cameras_per_frame: usize,
    /// Минимальное смещение доски между соседними принятыми видами, px (4.4).
    ///
    /// Вид, в котором доска сдвинулась меньше этого порога, отбрасывается как
    /// статичный дубль (8.2+8.3). `0.0` отключает фильтр.
    #[serde(default = "default_min_board_motion_px")]
    pub min_board_motion_px: f32,
}

fn default_min_board_motion_px() -> f32 {
    4.0
}

impl Default for DatasetParams {
    fn default() -> Self {
        Self {
            min_corners_per_view: 8,
            min_cameras_per_frame: 2,
            min_board_motion_px: default_min_board_motion_px(),
        }
    }
}

/// Параметры solver'а индивидуальной калибровки камеры.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SolverParams {
    /// Порог reproj-ошибки (px): точки с ошибкой выше отбрасываются.
    pub max_reproj_error: f64,
    /// Минимальное число точек на view после фильтрации.
    pub min_points_per_view: usize,
    /// Удалять view целиком, если после фильтрации в нём осталось меньше
    /// `min_points_per_view` точек.
    pub remove_sparse_views: bool,
    /// Маска фиксируемых параметров камеры на пер-камерном этапе.
    ///
    /// `None` — дефолт крейта: свободно всё, кроме k3. Для узкоугольных ригов
    /// старшие члены дисторсии не идентифицируются: при малом радиальном
    /// носителе k1 и k2 почти коллинеарны, и k2 уезжает в шум. В этом случае
    /// их фиксируют — апстрим советует оставлять свободными (k1, p1, p2).
    ///
    /// ВНИМАНИЕ: фиксация держит значение, пришедшее из линейной инициализации,
    /// а не оптимум свободного фита. Замораживать k2 «как в свободном прогоне»
    /// этой маской нельзя — получится мусор (проверено на exp_2: замороженный
    /// k2 = -6.5 у cam0 против -0.07 в свободном фите). Для такого сценария
    /// нужен двухпроходный прогон с явной подстановкой значений.
    #[serde(default)]
    pub fix_camera: Option<CameraFix>,
}

impl Default for SolverParams {
    fn default() -> Self {
        Self {
            max_reproj_error: 2.0,
            min_points_per_view: 4,
            remove_sparse_views: true,
            fix_camera: None,
        }
    }
}
