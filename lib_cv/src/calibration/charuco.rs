use calib_targets::{
    Coord,
    aruco::{MarkerCell, MarkerDetection, Matcher, ScanDecodeConfig, scan_decode_markers_in_cells},
    charuco::CharucoBoard,
    core::{GrayImageView, Homography, homography_from_4pt},
};
use image::GrayImage;
use imageproc::{
    contours::find_contours, contrast::adaptive_threshold, geometry::approximate_polygon_dp,
};
use log::trace;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

use nalgebra::Point2;

use crate::calibration::params::DetectionParams;

/// Quad с ассоциированным контуром
#[derive(Debug, Clone)]
pub struct QuadWithContour {
    pub corners: [Point2<f32>; 4],
    pub contour: Vec<Point2<i32>>,
}

/// Фиксированный масштаб сэмплирования клеток при декодировании маркеров.
///
/// В calib-targets-aruco 0.18 сэмплирование нормализуется гомографией клетки,
/// поэтому масштаб не должен зависеть от медианы периметров всех quads в кадре:
/// фон и крупные объекты больше не могут обнулить декодирование маркеров.
const DECODE_PX_PER_SQUARE: f32 = 60.0;

/// Родители ChArUco-угла: (индекс маркера, углы маркера в кадре).
type CornerMarkers = HashMap<usize, Vec<(usize, [Point2<f32>; 4])>>;

/// Родители ChArUco-угла: (marker_id, гомография, центр маркера в кадре).
type CornerHomographies<'a> = HashMap<usize, Vec<(u32, &'a Homography, Point2<f32>)>>;

fn quad_perimeter(corners: &[Point2<f32>; 4]) -> f32 {
    let d01 = (corners[1] - corners[0]).norm();
    let d12 = (corners[2] - corners[1]).norm();
    let d23 = (corners[3] - corners[2]).norm();
    let d30 = (corners[0] - corners[3]).norm();
    d01 + d12 + d23 + d30
}

/// Оставляет по одному детекту на каждый marker.id.
///
/// Декодирование идёт чанками, и `dedup_by_id` внутри
/// `scan_decode_markers_in_cells` видит только свой чанк, поэтому одинаковый id
/// может прийти из разных чанков. Лучший детект выбирается по `hamming`
/// (меньше — лучше), затем по `border_score` (больше — лучше), затем по
/// `gc.u` (меньше — лучше) для детерминированности.
fn dedup_decoded_markers(mut markers: Vec<MarkerDetection>) -> Vec<MarkerDetection> {
    markers.sort_by(|a, b| {
        a.hamming
            .cmp(&b.hamming)
            .then_with(|| b.border_score.total_cmp(&a.border_score))
            .then_with(|| a.gc.u.cmp(&b.gc.u))
    });
    let mut seen: HashSet<u32> = HashSet::with_capacity(markers.len());
    markers.into_iter().filter(|m| seen.insert(m.id)).collect()
}

/// Возвращает все внутренние ChArUco-углы, прилегающие к клетке маркера.
///
/// `CharucoBoard::marker_surrounding_charuco_corners` подходит только для
/// маркеров, окружённых четырьмя внутренними пересечениями, и возвращает
/// `None` для маркеров на границе. Для интерполяции нам нужны и граничные
/// маркеры, поскольку у них всё равно есть один или два внутренних угла.
fn marker_adjacent_charuco_corner_ids(board: &CharucoBoard, marker_id: i32) -> Vec<usize> {
    let Some((col, row)) = board.marker_cell(marker_id) else {
        return Vec::new();
    };

    [
        (col as i32, row as i32),
        (col as i32 + 1, row as i32),
        (col as i32 + 1, row as i32 + 1),
        (col as i32, row as i32 + 1),
    ]
    .into_iter()
    .filter_map(|(col, row)| {
        board
            .charuco_corner_id_from_board_corner(col, row)
            .map(|id| id as usize)
    })
    .collect()
}

/// Консервативный предел коррекции битов (OpenCV `errorCorrectionRate = 0.6`, 6.8):
/// для крупных словарей (например, DICT_6X6_100: 5 -> 3 бита) снижает риск
/// ложных срабатываний на фоне, сохраняя 1-битную коррекцию для словарей с max=1.
fn effective_max_correction_bits(dict: &calib_targets::aruco::Dictionary) -> u8 {
    let max_bits = dict.max_correction_bits();
    if max_bits <= 1 {
        max_bits
    } else {
        ((max_bits as f32) * 0.6).floor().max(1.0) as u8
    }
}

/// Убирает дубликаты контуров одного и того же квадрата внутри одного масштаба
/// бинаризации (6.6).
///
/// В отличие от прежнего first-wins по одному центру:
/// 1) сначала идут контуры с большим числом точек и большим периметром (качественнее);
/// 2) концентрические квадраты разного размера (например, белая клетка доски
///    вокруг вписанного в неё маркера) не подавляют друг друга — сравниваем
///    только пары с близкими периметрами (`max / min <= 1.25`).
///
/// Между разными масштабами бинаризации выбор победителя делает
/// `dedup_decoded_markers` уже по реальному качеству декодирования
/// `(hamming, border_score)`.
fn dedup_quads(quads: &mut Vec<QuadWithContour>) {
    quads.sort_by(|a, b| {
        b.contour
            .len()
            .cmp(&a.contour.len())
            .then_with(|| quad_perimeter(&b.corners).total_cmp(&quad_perimeter(&a.corners)))
    });

    let mut kept: Vec<(QuadWithContour, Point2<f32>, f32)> = Vec::with_capacity(quads.len());
    for quad in quads.drain(..) {
        let center = quad
            .corners
            .iter()
            .fold(Point2::origin(), |a, p| a + p.coords)
            / 4.0;
        let perimeter = quad_perimeter(&quad.corners);

        let is_dup = kept.iter().any(|(_, kc, kp)| {
            let min_p = perimeter.min(*kp);
            let max_p = perimeter.max(*kp);
            max_p <= min_p * 1.25 && (center - *kc).norm() < min_p * 0.125
        });

        if !is_dup {
            kept.push((quad, center, perimeter));
        }
    }
    *quads = kept.into_iter().map(|(q, _, _)| q).collect();
}

/// Билинейная интерполяция значения пикселя в субпиксельных координатах.
fn interpolate_pixel(gray: &GrayImage, x: f32, y: f32) -> f32 {
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let x1 = x0 + 1;
    let y1 = y0 + 1;

    let wx = x - x0 as f32;
    let wy = y - y0 as f32;

    let x0 = x0.clamp(0, gray.width() as i32 - 1) as u32;
    let y0 = y0.clamp(0, gray.height() as i32 - 1) as u32;
    let x1 = x1.clamp(0, gray.width() as i32 - 1) as u32;
    let y1 = y1.clamp(0, gray.height() as i32 - 1) as u32;

    let i00 = gray.get_pixel(x0, y0).0[0] as f32;
    let i01 = gray.get_pixel(x0, y1).0[0] as f32;
    let i10 = gray.get_pixel(x1, y0).0[0] as f32;
    let i11 = gray.get_pixel(x1, y1).0[0] as f32;

    let i0 = i00 * (1.0 - wy) + i01 * wy;
    let i1 = i10 * (1.0 - wy) + i11 * wy;

    i0 * (1.0 - wx) + i1 * wx
}

/// Sub-pixel уточнение угла по алгоритму OpenCV cornerSubPix.
/// Решает систему уравнений на основе градиентов с Гауссовым взвешиванием.
fn refine_corner(
    gray: &GrayImage,
    pt: &mut Point2<f32>,
    win_size: u32,
    zero_zone: i32,
    max_iters: usize,
    eps: f32,
) {
    let win_w = (win_size * 2 + 1) as usize;
    let win_h = win_w;
    let win = win_size as i32;

    // Создаём Гауссову маску
    let mut mask: Vec<f32> = vec![0.0; win_w * win_h];
    for i in 0..win_h {
        let y = (i as f32 - win as f32) / win as f32;
        let vy = (-y * y).exp();
        for j in 0..win_w {
            let x = (j as f32 - win as f32) / win as f32;
            mask[i * win_w + j] = vy * (-x * x).exp();
        }
    }

    // Применяем zero_zone (мертвую зону в центре)
    if zero_zone >= 0 {
        let zz = zero_zone as usize;
        for i in (win as usize - zz)..=(win as usize + zz) {
            for j in (win as usize - zz)..=(win as usize + zz) {
                if i < win_h && j < win_w {
                    mask[i * win_w + j] = 0.0;
                }
            }
        }
    }

    let c_initial = *pt;
    let mut c_current = *pt;

    for _ in 0..max_iters {
        // Буфер для субпиксельной интерполяции (окно + 2 для градиентов)
        let buf_w = win_w + 2;
        let buf_h = win_h + 2;
        let mut subpix_buf: Vec<f32> = vec![0.0; buf_w * buf_h];

        // Заполняем буфер через билинейную интерполяцию
        for i in 0..buf_h {
            for j in 0..buf_w {
                let y = c_current.y + (i as f32 - win as f32 - 1.0);
                let x = c_current.x + (j as f32 - win as f32 - 1.0);
                subpix_buf[i * buf_w + j] = interpolate_pixel(gray, x, y);
            }
        }

        // Вычисляем градиенты и накапливаем систему уравнений
        let mut a = 0.0f64; // Σ(gx² * mask)
        let mut b = 0.0f64; // Σ(gx*gy * mask)
        let mut c = 0.0f64; // Σ(gy² * mask)
        let mut bb1 = 0.0f64;
        let mut bb2 = 0.0f64;

        for i in 0..win_h {
            let py = i as f32 - win as f32;
            for j in 0..win_w {
                let px = j as f32 - win as f32;
                let idx = (i + 1) * buf_w + (j + 1);

                // Центральные разности для градиентов
                let tgx = subpix_buf[idx + 1] - subpix_buf[idx - 1];
                let tgy = subpix_buf[idx + buf_w] - subpix_buf[idx - buf_w];

                let m = mask[i * win_w + j] as f64;
                let gxx = (tgx * tgx) as f64 * m;
                let gxy = (tgx * tgy) as f64 * m;
                let gyy = (tgy * tgy) as f64 * m;

                a += gxx;
                b += gxy;
                c += gyy;

                bb1 += gxx * px as f64 + gxy * py as f64;
                bb2 += gxy * px as f64 + gyy * py as f64;
            }
        }

        // Решаем систему 2×2
        let det = a * c - b * b;
        if det.abs() <= f64::EPSILON * f64::EPSILON {
            break;
        }

        let scale = 1.0 / det;
        let c_new = Point2::new(
            (c_current.x as f64 + c * scale * bb1 - b * scale * bb2) as f32,
            (c_current.y as f64 - b * scale * bb1 + a * scale * bb2) as f32,
        );

        // Проверяем сходимость
        let err = (c_new.x - c_current.x).powi(2) + (c_new.y - c_current.y).powi(2);

        // Проверяем выход за границы изображения
        if c_new.x < 0.0
            || c_new.x >= gray.width() as f32
            || c_new.y < 0.0
            || c_new.y >= gray.height() as f32
        {
            break;
        }

        c_current = c_new;

        if err < eps * eps {
            break;
        }
    }

    // Проверяем, не ушли ли слишком далеко от начальной точки
    if (c_current.x - c_initial.x).abs() > win as f32
        || (c_current.y - c_initial.y).abs() > win as f32
    {
        // Плохая сходимость, возвращаем начальную точку
        return;
    }

    *pt = c_current;
}

pub fn detect_aruco_markers(
    img: &GrayImage,
    dict: &calib_targets::aruco::Dictionary,
    params: &DetectionParams,
    // Ширина кольца вокруг маркера — физическое свойство напечатанной доски.
    // Должна совпадать со спекой доски, иначе border-score гейт считает не те клетки.
    border_bits: usize,
) -> Vec<MarkerDetection> {
    // Находим четырехугольники
    let mut quads = find_marker_quads(img);
    trace!(
        "detect_aruco_markers: image={}x{}, quads_found={}",
        img.width(),
        img.height(),
        quads.len()
    );

    if quads.is_empty() {
        return Vec::new();
    }

    // Отбрасываем quads, касающиеся границы изображения
    let (iw, ih) = (img.width() as f32, img.height() as f32);
    let border = params.border_px;
    quads.retain(|q| {
        q.corners
            .iter()
            .all(|c| c.x >= border && c.y >= border && c.x < iw - border && c.y < ih - border)
    });

    if quads.is_empty() {
        return Vec::new();
    }

    // Уточняем геометрию вершин по линиям контура ДО декодирования:
    // Douglas-Peucker (eps = 3% периметра) может сдвигать вершины на 2–4 px,
    // что ломает гомографию декодера на мелких маркерах. Это дешёвый МНК по
    // точкам контура без чтения пикселей. Тяжёлый cornerSubPix и размерный
    // фильтр идут уже после декодирования — только на настоящих маркерах.
    for quad in &mut quads {
        refine_corner_lines(&mut quad.corners, &quad.contour);
    }

    let cells: Vec<MarkerCell> = quads
        .iter()
        .enumerate()
        .map(|(quad_idx, q)| MarkerCell::new(Coord::new(quad_idx as i32, 0), q.corners))
        .collect();

    let view = GrayImageView {
        width: img.width() as usize,
        height: img.height() as usize,
        data: img.as_raw(),
    };
    let matcher = Matcher::new(*dict, effective_max_correction_bits(dict));

    let cfg = ScanDecodeConfig::default()
        .with_border_bits(border_bits)
        .with_inset_frac(0.04)
        .with_marker_size_rel(1.0)
        .with_min_border_score(params.min_border_score)
        .with_dedup_by_id(true)
        .with_multi_threshold(true);

    let decoded: Vec<MarkerDetection> = cells
        .par_chunks(32)
        .flat_map(|chunk| {
            scan_decode_markers_in_cells(&view, chunk, DECODE_PX_PER_SQUARE, &cfg, &matcher)
        })
        .collect();
    let mut markers = dedup_decoded_markers(decoded);
    trace!(
        "detect_aruco_markers: {} decoded markers from {} quads",
        markers.len(),
        quads.len()
    );
    if markers.is_empty() {
        return Vec::new();
    }

    // Размерный фильтр по медиане периметров ТОЛЬКО декодированных маркеров.
    // При < 3 маркерах медиану не считаем: пара маркеров не должна отбросить
    // сама себя.
    let mut perimeters: Vec<f32> = markers
        .iter()
        .filter_map(|m| m.corners_img.as_ref().map(quad_perimeter))
        .collect();
    if markers.len() >= 3 && perimeters.len() >= 3 {
        perimeters.sort_by(|a, b| a.total_cmp(b));
        let median = perimeters[perimeters.len() / 2];
        let min_perimeter = median * params.min_size_rel;
        let max_perimeter = median * params.max_size_rel;
        markers.retain(|m| match m.corners_img {
            Some(corners) => {
                let p = quad_perimeter(&corners);
                p >= min_perimeter && p <= max_perimeter
            }
            None => true,
        });
        trace!(
            "detect_aruco_markers: {} markers after size filter (min={:.1}, max={:.1})",
            markers.len(),
            min_perimeter,
            max_perimeter
        );
    }
    if markers.is_empty() {
        return Vec::new();
    }

    // Subpixel-уточнение только для выживших декодированных маркеров.
    // Окно cornerSubPix адаптивное: на мелких маркерах оно не захватывает
    // внутренний битовый паттерн, на крупных ограничено refine_window_px.
    for marker in &mut markers {
        if let Some(mut corners) = marker.corners_img {
            let d01 = (corners[1] - corners[0]).norm();
            let d12 = (corners[2] - corners[1]).norm();
            let d23 = (corners[3] - corners[2]).norm();
            let d30 = (corners[0] - corners[3]).norm();
            let min_side = d01.min(d12).min(d23).min(d30);
            let win =
                ((min_side * 0.2).floor() as u32).clamp(1, params.refine_window_px.max(1));
            for corner in corners.iter_mut() {
                refine_corner(
                    img,
                    corner,
                    win,
                    -1,
                    params.refine_iterations,
                    params.refine_epsilon,
                );
            }
            marker.corners_img = Some(corners);
        }
        marker.gc = Coord::new(0, 0);
    }
    markers
}

pub fn build_marker_homographies(
    board: &CharucoBoard,
    markers: &[MarkerDetection],
) -> HashMap<u32, Homography> {
    let spec = board.spec();
    let cell_size = spec.cell_size;
    let marker_size = cell_size * spec.marker_size_rel;
    let half = marker_size / 2.0;

    let mut transforms = HashMap::new();

    for marker in markers {
        let (sx, sy) = match board.marker_cell(marker.id as i32) {
            Some(cell) => cell,
            None => {
                trace!(
                    "build_marker_homographies: marker id={} not on board",
                    marker.id
                );
                continue;
            }
        };

        let cx = (sx as f32 + 0.5) * cell_size;
        let cy = (sy as f32 + 0.5) * cell_size;
        let src: [Point2<f32>; 4] = [
            Point2::new(cx - half, cy - half), // TL
            Point2::new(cx + half, cy - half), // TR
            Point2::new(cx + half, cy + half), // BR
            Point2::new(cx - half, cy + half), // BL
        ];
        let dst = match marker.corners_img {
            Some(img_corners) => {
                // observed_code == rotate(dict_code, rotation), где rotation = 1 —
                // поворот на 90° по часовой стрелке в экранных координатах.
                // corners_img упорядочены по геометрии кадра (TL, TR, BR, BL),
                // поэтому канонический TL маркера лежит в img_corners[rot].
                let rot = (marker.rotation as usize) % 4;
                [
                    img_corners[rot],
                    img_corners[(rot + 1) % 4],
                    img_corners[(rot + 2) % 4],
                    img_corners[(rot + 3) % 4],
                ]
            }
            None => {
                trace!(
                    "build_marker_homographies: marker id={} has no corners_img",
                    marker.id
                );
                continue;
            }
        };

        if let Some(h) = homography_from_4pt(&src, &dst) {
            let det = h.h.determinant().abs();
            if det > 1e-6 {
                transforms.insert(marker.id, h);
            } else {
                trace!(
                    "build_marker_homographies: marker id={} singular homography (det={:.2e})",
                    marker.id, det
                );
            }
        } else {
            trace!(
                "build_marker_homographies: marker id={} homography_from_4pt returned None",
                marker.id
            );
        }
    }
    trace!(
        "build_marker_homographies: {} valid transforms from {} markers",
        transforms.len(),
        markers.len()
    );
    transforms
}

/// Субпиксельное уточнение интерполированных углов доски ChArUco с помощью cornerSubPix.
/// Вычисляет адаптивный размер окна на основе расстояния до ближайшего угла маркера,
/// следуя логике OpenCV getMaximumSubPixWindowSizes + selectAndRefineChessboardCorners.
/// Отбрасывает углы за пределами изображения (с отступом в 2 пикселя).
pub fn refine_charuco_corners(
    board: &CharucoBoard,
    corners: Vec<(usize, Point2<f32>)>,
    markers: &[MarkerDetection],
    img: &GrayImage,
    params: &DetectionParams,
) -> Vec<(usize, Point2<f32>)> {
    let (w, h) = (img.width() as f32, img.height() as f32);
    let min_dist_to_border = params.corner_border_margin_px;

    // Build mapping: corner_id -> Vec<marker_corners> from all detected markers
    let mut corner_to_marker_corners: HashMap<usize, Vec<[Point2<f32>; 4]>> = HashMap::new();
    for marker in markers {
        let marker_corners = match marker.corners_img {
            Some(c) => c,
            None => continue,
        };
        for c_id in marker_adjacent_charuco_corner_ids(board, marker.id as i32) {
            corner_to_marker_corners
                .entry(c_id)
                .or_default()
                .push(marker_corners);
        }
    }

    let raw_count = corners.len();
    let mut refined: Vec<(usize, Point2<f32>)> = Vec::with_capacity(raw_count);

    for (corner_id, mut pt) in corners {
        // Compute min distance to nearest marker corner
        let min_dist = corner_to_marker_corners
            .get(&corner_id)
            .map(|marker_list| {
                let mut md = f32::MAX;
                for mc in marker_list {
                    for corner in mc {
                        let d = ((pt.x - corner.x).powi(2) + (pt.y - corner.y).powi(2)).sqrt();
                        if d < md {
                            md = d;
                        }
                    }
                }
                md
            })
            .unwrap_or(f32::MAX);

        // WinSize = max(1, min(10, floor(minDist - 2)))
        let win_size = if min_dist < f32::MAX {
            let ws = (min_dist - 2.0) as i32;
            ws.clamp(1, 10) as u32
        } else {
            // fallback when no surrounding markers found
            params.refine_window_px
        };

        // Apply cornerSubPix
        refine_corner(
            img,
            &mut pt,
            win_size,
            -1,
            params.refine_iterations,
            params.refine_epsilon,
        );

        // Filter: must be inside image with border margin
        if pt.x >= min_dist_to_border
            && pt.y >= min_dist_to_border
            && pt.x < w - min_dist_to_border
            && pt.y < h - min_dist_to_border
        {
            refined.push((corner_id, pt));
        }
    }

    trace!(
        "refine_charuco_corners: {} refined (from {} raw)",
        refined.len(),
        raw_count
    );
    refined
}

/// Фильтрует геометрически непоследовательные углы ChArUco, следуя алгоритму
/// checkBoard из OpenCV. Удаляет углы, которые находятся ближе к постороннему
/// маркеру, чем к собственным родительским маркерам, или у которых ближайшая
/// точка маркера является средней точкой стороны, а не углом.
pub fn filter_bad_charuco_corners(
    board: &CharucoBoard,
    corners: &mut Vec<(usize, Point2<f32>)>,
    markers: &[MarkerDetection],
) {
    if corners.len() < 4 || markers.len() < 2 {
        corners.clear();
        return;
    }

    // Build reverse mapping: corner_id → Vec<(marker_index, marker_corners)>
    let mut corner_to_markers: CornerMarkers = HashMap::new();
    for (m_idx, marker) in markers.iter().enumerate() {
        let mc = match marker.corners_img {
            Some(c) => c,
            None => continue,
        };
        for c_id in marker_adjacent_charuco_corner_ids(board, marker.id as i32) {
            corner_to_markers.entry(c_id).or_default().push((m_idx, mc));
        }
    }

    let before = corners.len();
    corners.retain(|(corner_id, pt)| {
        let parents = match corner_to_markers.get(corner_id) {
            Some(v) if v.len() >= 2 => v,
            _ => return true, // keep corners with too few parents (can't validate)
        };

        // Родители сортируются по расстоянию от угла до ближайшего угла
        // маркера (tie-break по индексу маркера), берём двух ближайших.
        let mut candidates: Vec<(f32, usize, [Point2<f32>; 4])> = parents
            .iter()
            .map(|(m_idx, mc)| {
                let min_d = mc
                    .iter()
                    .map(|corner| ((pt.x - corner.x).powi(2) + (pt.y - corner.y).powi(2)).sqrt())
                    .fold(f32::MAX, f32::min);
                (min_d, *m_idx, *mc)
            })
            .collect();
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let selected = &candidates[..2.min(candidates.len())];

        // ── 1. max distance to two parent marker corners ──
        let mut max_dist_to_parents = 0.0f32;
        let mut nearest_info: Vec<([Point2<f32>; 4], usize)> = Vec::new();

        for (_, _, mc) in selected {
            let mut min_d = f32::MAX;
            let mut best_c_idx = 0usize;
            for (c_idx, corner) in mc.iter().enumerate() {
                let d = ((pt.x - corner.x).powi(2) + (pt.y - corner.y).powi(2)).sqrt();
                if d < min_d {
                    min_d = d;
                    best_c_idx = c_idx;
                }
            }
            max_dist_to_parents = max_dist_to_parents.max(min_d);
            nearest_info.push((*mc, best_c_idx));
        }

        // ── 2. min distance to OTHER markers' centers ──
        let parent_indices: Vec<usize> =
            selected.iter().map(|(_, m_idx, _)| *m_idx).collect();
        let mut min_dist_to_others = f32::MAX;
        for (m_idx, marker) in markers.iter().enumerate() {
            if parent_indices.contains(&m_idx) {
                continue;
            }
            // Маркеры вне доски — не посторонние на доске: они не должны
            // удалять корректно интерполированный угол.
            if board.marker_cell(marker.id as i32).is_none() {
                continue;
            }
            let mc = match marker.corners_img {
                Some(c) => c,
                None => continue,
            };
            let cx: f32 = mc.iter().map(|c| c.x).sum::<f32>() / 4.0;
            let cy: f32 = mc.iter().map(|c| c.y).sum::<f32>() / 4.0;
            let d = ((pt.x - cx).powi(2) + (pt.y - cy).powi(2)).sqrt();
            if d < min_dist_to_others {
                min_dist_to_others = d;
            }
        }

        // ── 3. OpenCV check: closer to a stranger than to parents? ──
        if max_dist_to_parents > min_dist_to_others {
            return false; // remove this corner
        }

        // ── 4. Midpoint-of-side check ──
        for (mc, c_idx) in &nearest_info {
            let nc = mc[*c_idx];
            let prev = mc[(*c_idx + 3) % 4];
            let next = mc[(*c_idx + 1) % 4];

            let mid_prev = Point2::new((nc.x + prev.x) / 2.0, (nc.y + prev.y) / 2.0);
            let mid_next = Point2::new((nc.x + next.x) / 2.0, (nc.y + next.y) / 2.0);

            let d_corner = ((pt.x - nc.x).powi(2) + (pt.y - nc.y).powi(2)).sqrt();
            let d_mid_p = ((pt.x - mid_prev.x).powi(2) + (pt.y - mid_prev.y).powi(2)).sqrt();
            let d_mid_n = ((pt.x - mid_next.x).powi(2) + (pt.y - mid_next.y).powi(2)).sqrt();

            if d_mid_p < d_corner || d_mid_n < d_corner {
                return false; // midpoint of a side is closer than the corner itself
            }
        }

        true // corner is good, keep it
    });

    let removed = before - corners.len();
    if removed > 0 {
        trace!(
            "filter_bad_charuco_corners: removed {}/{} bad corners",
            removed, before
        );
    }
}

pub fn interpolate_charuco_corners(
    board: &CharucoBoard,
    transforms: &HashMap<u32, Homography>,
    min_markers: usize,
) -> Vec<(usize, Point2<f32>)> {
    let mut corners = Vec::new();

    // (marker_id, гомография, проекция центра маркера в кадр)
    let mut corner_to_homographies: CornerHomographies<'_> = HashMap::new();
    let cell_size = board.spec().cell_size;
    for (marker_id, h) in transforms {
        let Some((sx, sy)) = board.marker_cell(*marker_id as i32) else {
            continue;
        };
        let marker_center_xy = Point2::new(
            (sx as f32 + 0.5) * cell_size,
            (sy as f32 + 0.5) * cell_size,
        );
        let marker_center_img = h.apply(marker_center_xy);
        for c_id in marker_adjacent_charuco_corner_ids(board, *marker_id as i32) {
            corner_to_homographies
                .entry(c_id)
                .or_default()
                .push((*marker_id, h, marker_center_img));
        }
    }

    for row in 1..=board.expected_inner_rows() as i32 {
        for col in 1..=board.expected_inner_cols() as i32 {
            let corner_id = match board.charuco_corner_id_from_board_corner(col, row) {
                Some(id) => id as usize,
                None => continue,
            };

            let obj_xy = match board.charuco_object_xy(corner_id as u32) {
                Some(pt) => Point2::new(pt.x, pt.y),
                None => continue,
            };

            // Проекции родителей сортируем по расстоянию в кадре от проекции
            // угла до проекции центра родительского маркера: чем ближе центр
            // в кадре, тем точнее локальная экстраполяция гомографии.
            if let Some(hs) = corner_to_homographies.get(&corner_id) {
                let mut projections: Vec<(f32, u32, Point2<f32>)> = hs
                    .iter()
                    .map(|(mid, h, marker_center_img)| {
                        let projected = h.apply(obj_xy);
                        let dist_sq = (projected - *marker_center_img).norm_squared();
                        (dist_sq, *mid, projected)
                    })
                    .collect();
                projections
                    .sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

                // Use at most 2 closest projections (matching OpenCV's nearestMarkerIdx[:2])
                if projections.len() >= min_markers {
                    let n = projections.len().min(2);
                    let sum: Point2<f32> = projections[..n]
                        .iter()
                        .fold(Point2::origin(), |acc, p| acc + p.2.coords);
                    let avg = Point2::new(sum.x / n as f32, sum.y / n as f32);
                    corners.push((corner_id, avg));
                }
            }
        }
    }
    trace!(
        "interpolate_charuco_corners: {} corners (from {} transforms)",
        corners.len(),
        transforms.len()
    );
    corners
}

/// Уточнение углов через аппроксимацию линий контура (OpenCV _refineCandidateLines).
/// Использует все точки контура для МНК-аппроксимации 4 сторон и находит пересечения.
fn refine_corner_lines(quad: &mut [Point2<f32>; 4], contour: &[Point2<i32>]) {
    if contour.len() < 8 {
        return; // Недостаточно точек
    }

    // Конвертируем контур в f32
    let contour_f32: Vec<Point2<f32>> = contour
        .iter()
        .map(|p| Point2::new(p.x as f32, p.y as f32))
        .collect();

    // Группы точек для каждой стороны (4 стороны + временная группа)
    let mut side_points: [Vec<Point2<f32>>; 5] =
        [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];

    // Находим индексы углов в контуре
    let mut corner_indices: [usize; 4] = [0; 4];
    for j in 0..4 {
        let corner = quad[j];
        // Находим ближайшую точку контура к углу
        let mut min_dist = f32::MAX;
        let mut min_idx = 0;
        for (i, pt) in contour_f32.iter().enumerate() {
            let d = (pt.x - corner.x).powi(2) + (pt.y - corner.y).powi(2);
            if d < min_dist {
                min_dist = d;
                min_idx = i;
            }
        }
        corner_indices[j] = min_idx;
    }

    // Группируем точки контура по сторонам.
    // current_side = 4 - временная группа для точек до первого встреченного угла.
    let mut current_side = 4;
    for i in 0..contour_f32.len() {
        for j in 0..4 {
            if i == corner_indices[j] {
                current_side = j;
                break;
            }
        }
        side_points[current_side].push(contour_f32[i]);
    }

    // Переносим временную группу в сторону последнего угла (по порядку обхода контура).
    if !side_points[4].is_empty() {
        let last_quad = corner_indices
            .iter()
            .enumerate()
            .max_by_key(|&(_, &idx)| idx)
            .map(|(q, _)| q)
            .unwrap_or(0);
        let temp_points: Vec<Point2<f32>> = side_points[4].drain(..).collect();
        side_points[last_quad].extend(temp_points);
    }

    // Определяем направление контура (по порядку индексов углов)
    let inc = if corner_indices[0] > corner_indices[1] && corner_indices[3] > corner_indices[0] {
        -1
    } else if corner_indices[2] > corner_indices[3] && corner_indices[1] > corner_indices[2] {
        -1
    } else {
        1
    };

    // Аппроксимируем линии для каждой стороны методом наименьших квадратов
    let mut lines: [(f32, f32, f32); 4] = [(0.0, 0.0, 0.0); 4];
    for i in 0..4 {
        lines[i] = fit_line_lsq(&side_points[i]);
    }

    // Находим пересечения соседних линий
    for i in 0..4 {
        let line1 = lines[i];
        let line2 = if inc < 0 {
            lines[(i + 1) % 4] // следующая линия
        } else {
            lines[(i + 3) % 4] // предыдущая линия
        };

        if let Some(intersection) = line_intersection(line1, line2) {
            quad[i] = intersection;
        }
    }
}

/// МНК-аппроксимация линии ax + by + c = 0 в центрированных координатах (f64, 6.10).
fn fit_line_lsq(points: &[Point2<f32>]) -> (f32, f32, f32) {
    if points.len() < 2 {
        return (1.0, 0.0, 0.0);
    }

    let mut min_x = points[0].x;
    let mut max_x = points[0].x;
    let mut min_y = points[0].y;
    let mut max_y = points[0].y;
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;

    for p in points {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
        sum_x += p.x as f64;
        sum_y += p.y as f64;
    }

    let n = points.len() as f64;
    let mean_x = sum_x / n;
    let mean_y = sum_y / n;
    let dx = max_x - min_x;
    let dy = max_y - min_y;

    let mut sxx = 0.0f64;
    let mut syy = 0.0f64;
    let mut sxy = 0.0f64;
    for p in points {
        let ux = p.x as f64 - mean_x;
        let uy = p.y as f64 - mean_y;
        sxx += ux * ux;
        syy += uy * uy;
        sxy += ux * uy;
    }

    if dx > dy {
        // Линия ближе к горизонтальной: y = k * x + b => kx - y + b = 0
        if sxx <= 1e-12 {
            // Все x совпали — вертикальная линия x - mean_x = 0 (6.10).
            return (1.0, 0.0, -mean_x as f32);
        }
        let k = sxy / sxx;
        let b = mean_y - k * mean_x;
        (k as f32, -1.0, b as f32)
    } else {
        // Линия ближе к вертикальной: x = k * y + b => x - ky - b = 0
        if syy <= 1e-12 {
            // Все y совпали — горизонтальная линия y - mean_y = 0 (6.10).
            return (0.0, 1.0, -mean_y as f32);
        }
        let k = sxy / syy;
        let b = mean_x - k * mean_y;
        (1.0, -k as f32, -b as f32)
    }
}

/// Находит пересечение двух линий ax + by + c = 0.
fn line_intersection(line1: (f32, f32, f32), line2: (f32, f32, f32)) -> Option<Point2<f32>> {
    let (a1, b1, c1) = line1;
    let (a2, b2, c2) = line2;

    let det = a1 * b2 - a2 * b1;
    if det.abs() < 1e-6 {
        return None; // Параллельны
    }

    let x = (b1 * c2 - b2 * c1) / det;
    let y = (a2 * c1 - a1 * c2) / det;

    Some(Point2::new(x, y))
}

pub fn find_marker_quads(gray: &GrayImage) -> Vec<QuadWithContour> {
    let mut all_quads = Vec::new();
    let max_dim = gray.width().max(gray.height()) as f64;
    let min_perimeter = (0.03 * max_dim) as usize;
    let max_perimeter = (4.0 * max_dim) as usize;

    // imageproc::adaptive_threshold принимает именно радиус (6.4):
    // фактическое окно = 2 * block_radius + 1 (13x13, 23x23, 47x47 px).
    for block_radius in [6u32, 11, 23] {
        let binary = adaptive_threshold(gray, block_radius, 7);

        let contours: Vec<imageproc::contours::Contour<i32>> = find_contours(&binary);
        trace!(
            "find_marker_quads: block_radius={} (win={}), {} raw contours",
            block_radius,
            2 * block_radius + 1,
            contours.len()
        );
        let mut scale_quads = Vec::new();

        for c in &contours {
            let n = c.points.len();
            if n < min_perimeter || n > max_perimeter {
                continue;
            }

            // Конвертация imageproc::Point<i32> → Vec<imageproc::point::Point<i32>>
            let pts: Vec<imageproc::point::Point<i32>> = c
                .points
                .iter()
                .map(|p| imageproc::point::Point::new(p.x, p.y))
                .collect();

            let epsilon = n as f64 * 0.03;
            let approx = approximate_polygon_dp(&pts, epsilon, true);

            if approx.len() != 4 || !is_contour_convex(&approx) {
                continue;
            }

            // Мин. расстояние между углами
            let min_dist = min_corner_distance_sq(&approx);
            let threshold = (n as f64 * 0.05).powi(2);
            if min_dist < threshold {
                continue;
            }

            // → [Point2<f32>; 4]
            let corners: [Point2<f32>; 4] = reorder_corners(&[
                Point2::new(approx[0].x as f32, approx[0].y as f32),
                Point2::new(approx[1].x as f32, approx[1].y as f32),
                Point2::new(approx[2].x as f32, approx[2].y as f32),
                Point2::new(approx[3].x as f32, approx[3].y as f32),
            ]);

            // Сохраняем оригинальный контур
            let contour: Vec<Point2<i32>> =
                c.points.iter().map(|p| Point2::new(p.x, p.y)).collect();

            scale_quads.push(QuadWithContour { corners, contour });
        }
        dedup_quads(&mut scale_quads);
        trace!(
            "find_marker_quads: block_radius={}, kept={} quads",
            block_radius,
            scale_quads.len()
        );
        all_quads.extend(scale_quads);
    }
    trace!("find_marker_quads: total quads={}", all_quads.len());
    all_quads
}

/// Переупорядочить 4 угла в порядок TL, TR, BR, BL (как OpenCV _reorderCandidatesCorners).
/// Работает для произвольной ориентации доски.
fn reorder_corners(c: &[Point2<f32>; 4]) -> [Point2<f32>; 4] {
    let mut pts = *c;
    // Центр масс
    let cx: f32 = pts.iter().map(|p| p.x).sum::<f32>() / 4.0;
    let cy: f32 = pts.iter().map(|p| p.y).sum::<f32>() / 4.0;
    // Сортируем по углу относительно центра
    pts.sort_by(|a, b| {
        let aa = (a.y - cy).atan2(a.x - cx);
        let ab = (b.y - cy).atan2(b.x - cx);
        aa.partial_cmp(&ab).unwrap_or(std::cmp::Ordering::Equal)
    });
    // TL = минимальная сумма x+y (ближе к началу координат)
    let tl_idx = (0..4)
        .min_by(|&i, &j| {
            let si = pts[i].x + pts[i].y;
            let sj = pts[j].x + pts[j].y;
            si.partial_cmp(&sj).unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap();
    [
        pts[tl_idx],
        pts[(tl_idx + 1) % 4],
        pts[(tl_idx + 2) % 4],
        pts[(tl_idx + 3) % 4],
    ]
}

fn is_contour_convex(poly: &[imageproc::point::Point<i32>]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut sign = 0i64;
    let n = poly.len();
    for i in 0..n {
        let p0 = poly[i];
        let p1 = poly[(i + 1) % n];
        let p2 = poly[(i + 2) % n];
        let dx1 = (p1.x - p0.x) as i64;
        let dy1 = (p1.y - p0.y) as i64;
        let dx2 = (p2.x - p1.x) as i64;
        let dy2 = (p2.y - p1.y) as i64;
        let cross = dx1 * dy2 - dy1 * dx2;
        if cross != 0 {
            if sign == 0 {
                sign = cross;
            } else if sign.signum() != cross.signum() {
                return false;
            }
        }
    }
    true
}

fn min_corner_distance_sq(poly: &[imageproc::point::Point<i32>]) -> f64 {
    let n = poly.len();
    let mut min_d = f64::MAX;
    for i in 0..n {
        let p0 = poly[i];
        let p1 = poly[(i + 1) % n];
        let dx = (p1.x - p0.x) as f64;
        let dy = (p1.y - p0.y) as f64;
        min_d = min_d.min(dx * dx + dy * dy);
    }
    min_d
}

#[cfg(test)]
mod tests {
    use super::{
        QuadWithContour, build_marker_homographies, dedup_decoded_markers, dedup_quads,
        effective_max_correction_bits, filter_bad_charuco_corners, fit_line_lsq,
        interpolate_charuco_corners, marker_adjacent_charuco_corner_ids,
    };
    use calib_targets::{
        Coord,
        aruco::{MarkerDetection, builtins},
        charuco::{CharucoBoard, CharucoBoardSpec},
    };
    use nalgebra::Point2;
    use std::collections::HashMap;

    const ROWS: u32 = 5;
    const COLS: u32 = 4;
    const CELL: f32 = 20.0;
    const MARKER_SIZE_REL: f32 = 0.55;

    fn test_board() -> CharucoBoard {
        CharucoBoard::new(CharucoBoardSpec::new(
            ROWS,
            COLS,
            CELL,
            MARKER_SIZE_REL,
            builtins::DICT_4X4_100,
        ))
        .expect("тестовая доска")
    }

    fn unit_square() -> [Point2<f32>; 4] {
        [
            Point2::new(0.0, 0.0),
            Point2::new(1.0, 0.0),
            Point2::new(1.0, 1.0),
            Point2::new(0.0, 1.0),
        ]
    }

    fn centered_square(center: Point2<f32>, half: f32) -> [Point2<f32>; 4] {
        [
            Point2::new(center.x - half, center.y - half),
            Point2::new(center.x + half, center.y - half),
            Point2::new(center.x + half, center.y + half),
            Point2::new(center.x - half, center.y + half),
        ]
    }

    /// Аффинная проекция точки доски в кадр: поворот на `quarter_turns * 90°`
    /// по часовой стрелке (экранные координаты), масштаб и сдвиг.
    fn project_board_point(
        board: &CharucoBoard,
        quarter_turns: usize,
        scale: f32,
        offset: Point2<f32>,
        p: Point2<f32>,
    ) -> Point2<f32> {
        let spec = board.spec();
        let width = spec.cols as f32 * spec.cell_size;
        let height = spec.rows as f32 * spec.cell_size;
        let rotated = match quarter_turns % 4 {
            0 => Point2::new(p.x, p.y),
            1 => Point2::new(height - p.y, p.x),
            2 => Point2::new(width - p.x, height - p.y),
            _ => Point2::new(p.y, width - p.x),
        };
        Point2::new(rotated.x * scale + offset.x, rotated.y * scale + offset.y)
    }

    /// Углы маркера в порядке кадра (TL, TR, BR, BL), как их выдаёт
    /// `reorder_corners` после нахождения quads.
    fn projected_marker_corners(
        board: &CharucoBoard,
        marker_id: u32,
        quarter_turns: usize,
        scale: f32,
        offset: Point2<f32>,
    ) -> [Point2<f32>; 4] {
        let (sx, sy) = board
            .marker_cell(marker_id as i32)
            .expect("маркер есть на доске");
        let spec = board.spec();
        let half = spec.cell_size * spec.marker_size_rel / 2.0;
        let cx = (sx as f32 + 0.5) * spec.cell_size;
        let cy = (sy as f32 + 0.5) * spec.cell_size;
        let board_corners = [
            Point2::new(cx - half, cy - half),
            Point2::new(cx + half, cy - half),
            Point2::new(cx + half, cy + half),
            Point2::new(cx - half, cy + half),
        ];
        let img = board_corners.map(|p| project_board_point(board, quarter_turns, scale, offset, p));
        let tl = (0..4)
            .min_by(|&i, &j| {
                let si = img[i].x + img[i].y;
                let sj = img[j].x + img[j].y;
                si.total_cmp(&sj)
            })
            .expect("четыре угла");
        [
            img[tl],
            img[(tl + 1) % 4],
            img[(tl + 2) % 4],
            img[(tl + 3) % 4],
        ]
    }

    #[test]
    fn build_marker_homographies_handles_all_four_rotations_6_11() {
        let board = test_board();
        let spec = board.spec();
        let marker_id = 0u32;
        let (sx, sy) = board
            .marker_cell(marker_id as i32)
            .expect("маркер 0 есть на доске");
        let half = spec.cell_size * spec.marker_size_rel / 2.0;
        let canonical_tl = Point2::new(
            (sx as f32 + 0.5) * spec.cell_size - half,
            (sy as f32 + 0.5) * spec.cell_size - half,
        );

        let adjacent = marker_adjacent_charuco_corner_ids(&board, marker_id as i32);
        assert!(!adjacent.is_empty(), "у маркера 0 есть внутренний угол");
        let corner_id = adjacent[0];
        let adjacent_xy = board
            .charuco_object_xy(corner_id as u32)
            .expect("угол доски");
        let adjacent_xy = Point2::new(adjacent_xy.x, adjacent_xy.y);

        let scale = 2.0f32;
        let offset = Point2::new(17.0, 23.0);

        for rotation in 0..4usize {
            let corners_img =
                projected_marker_corners(&board, marker_id, rotation, scale, offset);
            let marker = MarkerDetection::new(
                marker_id,
                Coord::new(0, 0),
                rotation as u8,
                0,
                0,
                unit_square(),
            )
            .with_scores(1.0, 1.0)
            .with_corners_img(corners_img);

            let transforms = build_marker_homographies(&board, &[marker]);
            let h = transforms
                .get(&marker_id)
                .unwrap_or_else(|| panic!("rotation={rotation}: гомография не построена"));

            let expected_tl = project_board_point(&board, rotation, scale, offset, canonical_tl);
            let err_tl = (h.apply(canonical_tl) - expected_tl).norm();
            assert!(
                err_tl < 1e-3,
                "rotation={rotation}: канонический TL, ошибка {err_tl} px"
            );

            let expected_corner =
                project_board_point(&board, rotation, scale, offset, adjacent_xy);
            let err_corner = (h.apply(adjacent_xy) - expected_corner).norm();
            assert!(
                err_corner < 1e-3,
                "rotation={rotation}: ChArUco-угол, ошибка {err_corner} px"
            );

            if rotation == 1 || rotation == 3 {
                let mut transforms_map = HashMap::new();
                transforms_map.insert(marker_id, *h);
                let interpolated = interpolate_charuco_corners(&board, &transforms_map, 1);
                let (_, got) = interpolated
                    .iter()
                    .find(|(id, _)| *id == corner_id)
                    .unwrap_or_else(|| {
                        panic!("rotation={rotation}: угол не проинтерполирован")
                    });
                let err_interp = (*got - expected_corner).norm();
                assert!(
                    err_interp < 1e-3,
                    "rotation={rotation}: интерполяция, ошибка {err_interp} px"
                );
            }
        }
    }

    fn marker_detection(marker_id: u32, corners_img: [Point2<f32>; 4]) -> MarkerDetection {
        MarkerDetection::new(
            marker_id,
            Coord::new(0, 0),
            0,
            0,
            0,
            unit_square(),
        )
        .with_scores(1.0, 1.0)
        .with_corners_img(corners_img)
    }

    fn corners_for_test(c_id: usize, pt: Point2<f32>) -> Vec<(usize, Point2<f32>)> {
        vec![
            (c_id, pt),
            (9999, Point2::new(500.0, 500.0)),
            (9998, Point2::new(500.0, 600.0)),
            (9997, Point2::new(600.0, 500.0)),
        ]
    }

    fn has_corner(corners: &[(usize, Point2<f32>)], c_id: usize) -> bool {
        corners.iter().any(|(id, _)| *id == c_id)
    }

    #[test]
    fn filter_bad_charuco_corners_ignores_off_board_strangers_6_9() {
        let board = test_board();
        let c_id = board
            .charuco_corner_id_from_board_corner(1, 1)
            .expect("внутренний угол") as usize;
        let pt = board.charuco_object_xy(c_id as u32).expect("точка угла");
        let pt = Point2::new(pt.x, pt.y);

        let parent_ids: Vec<u32> = board
            .iter_marker_positions()
            .map(|(id, _)| id)
            .filter(|&id| {
                marker_adjacent_charuco_corner_ids(&board, id as i32).contains(&c_id)
            })
            .collect();
        assert!(parent_ids.len() >= 2, "у угла два родительских маркера");
        let parent_ids = [parent_ids[0], parent_ids[1]];

        let parent_markers: Vec<MarkerDetection> = parent_ids
            .iter()
            .map(|&id| {
                let corners = projected_marker_corners(
                    &board,
                    id,
                    0,
                    1.0,
                    Point2::new(0.0, 0.0),
                );
                marker_detection(id, corners)
            })
            .collect();

        // Чужой off-board маркер прямо у угла — ближе родителей.
        let off_board_stranger =
            marker_detection(999, centered_square(Point2::new(pt.x + 1.0, pt.y + 1.0), 3.0));
        let mut markers = parent_markers.clone();
        markers.push(off_board_stranger);
        let mut corners = corners_for_test(c_id, pt);
        filter_bad_charuco_corners(&board, &mut corners, &markers);
        assert!(
            has_corner(&corners, c_id),
            "off-board маркер не должен удалять валидный угол"
        );

        // Реальный посторонний маркер доски рядом с тем же углом.
        let stranger_id = board
            .iter_marker_positions()
            .map(|(id, _)| id)
            .find(|&id| {
                !parent_ids.contains(&id)
                    && !marker_adjacent_charuco_corner_ids(&board, id as i32).contains(&c_id)
            })
            .expect("маркер доски вне родителей");
        let real_stranger = marker_detection(
            stranger_id,
            centered_square(Point2::new(pt.x + 1.0, pt.y + 1.0), 3.0),
        );
        let mut markers = parent_markers;
        markers.push(real_stranger);
        let mut corners = corners_for_test(c_id, pt);
        filter_bad_charuco_corners(&board, &mut corners, &markers);
        assert!(
            !has_corner(&corners, c_id),
            "реальный посторонний маркер доски должен удалять угол"
        );
    }

    fn detection_with_quality(
        id: u32,
        hamming: u8,
        border_score: f32,
        gc_u: i32,
    ) -> MarkerDetection {
        MarkerDetection::new(id, Coord::new(gc_u, 0), 0, hamming, 0, unit_square())
            .with_scores(border_score, border_score)
    }

    #[test]
    fn dedup_decoded_markers_keeps_best_across_chunks() {
        let worse_hamming = detection_with_quality(7, 1, 0.9, 40);
        let better_hamming = detection_with_quality(7, 0, 0.5, 5);
        let deduped = dedup_decoded_markers(vec![worse_hamming, better_hamming]);
        assert_eq!(deduped.len(), 1);
        assert_eq!(deduped[0].id, 7);
        assert_eq!(deduped[0].hamming, 0);

        let lower_border = detection_with_quality(9, 1, 0.80, 2);
        let higher_border = detection_with_quality(9, 1, 0.95, 70);
        let deduped = dedup_decoded_markers(vec![lower_border, higher_border]);
        assert_eq!(deduped.len(), 1);
        assert_eq!(deduped[0].id, 9);
        assert_eq!(deduped[0].hamming, 1);
        assert!((deduped[0].border_score - 0.95).abs() < 1e-6);

        let first = detection_with_quality(1, 0, 0.9, 0);
        let second = detection_with_quality(2, 1, 0.8, 1);
        assert_eq!(dedup_decoded_markers(vec![first, second]).len(), 2);
    }

    #[test]
    fn dedup_quads_keeps_concentric_and_prefers_better_contour_6_6() {
        let center = Point2::new(100.0, 100.0);
        // Концентрический внешний квадрат (белая клетка доски вокруг маркера)
        let outer_cell = QuadWithContour {
            corners: centered_square(center, 40.0),
            contour: vec![Point2::new(0, 0); 160],
        };
        // Два дубликата самого маркера: первый хуже (короче контур), второй лучше
        let weak_marker = QuadWithContour {
            corners: centered_square(Point2::new(100.5, 99.5), 20.0),
            contour: vec![Point2::new(0, 0); 40],
        };
        let strong_marker = QuadWithContour {
            corners: centered_square(center, 21.0),
            contour: vec![Point2::new(0, 0); 84],
        };

        let mut quads = vec![outer_cell, weak_marker, strong_marker];
        dedup_quads(&mut quads);
        assert_eq!(
            quads.len(),
            2,
            "внешняя клетка не должна подавлять вписанный маркер, а дубликаты маркера должны схлопнуться"
        );
        assert_eq!(quads[0].contour.len(), 160);
        assert_eq!(quads[1].contour.len(), 84);
    }

    #[test]
    fn effective_max_correction_bits_is_conservative_6_8() {
        assert_eq!(effective_max_correction_bits(&builtins::DICT_6X6_100), 3);
        assert_eq!(effective_max_correction_bits(&builtins::DICT_4X4_100), 1);
        assert_eq!(effective_max_correction_bits(&builtins::DICT_4X4_1000), 0);
    }

    #[test]
    fn fit_line_lsq_handles_horizontal_vertical_and_degenerate_6_10() {
        // Горизонтальная линия y = 500 на больших координатах
        let horiz = [
            Point2::new(1000.0, 500.0),
            Point2::new(1020.0, 500.0),
            Point2::new(1040.0, 500.0),
        ];
        let (a, b, c) = fit_line_lsq(&horiz);
        for p in horiz {
            assert!((a * p.x + b * p.y + c).abs() < 1e-4);
        }

        // Вертикальная линия x = 900
        let vert = [
            Point2::new(900.0, 100.0),
            Point2::new(900.0, 150.0),
            Point2::new(900.0, 200.0),
        ];
        let (a, b, c) = fit_line_lsq(&vert);
        for p in vert {
            assert!((a * p.x + b * p.y + c).abs() < 1e-4);
        }

        // Вырожденный случай: все точки совпали (dx == dy == 0, syy == 0)
        // должен вернуть горизонтальную линию y = mean_y, проходящую через точку.
        let same = [Point2::new(42.0, 77.0), Point2::new(42.0, 77.0)];
        let (a, b, c) = fit_line_lsq(&same);
        assert!((a * 42.0 + b * 77.0 + c).abs() < 1e-4);
        assert!((a.abs() < 1e-6 && (b - 1.0).abs() < 1e-6), "got ({a}, {b}, {c})");
    }
}
