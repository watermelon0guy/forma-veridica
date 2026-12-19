use std::collections::{HashMap, HashSet};

use calib_targets::{
    Coord,
    chessboard::{ChessboardCorner, ChessboardDetection, ChessboardParams},
    detect::{default_chess_config, detect_chessboard_best, gray_view},
    printable::ChessboardTargetSpec,
};
use image::GrayImage;
use log::debug;
use nalgebra::{Point2, Vector2};
use vision_calibration::core::CorrespondenceView;

/// Проверка параметров шахматной доски, нужная и детектору, и конфигу.
///
/// Для стереокалибровки доска обязана быть несимметричной: иначе поворот на
/// 180° не отличает одну фазу сетки от другой, и канонизация теряет смысл.
pub fn validate_chessboard_spec(spec: &ChessboardTargetSpec) -> Result<(), String> {
    if spec.inner_cols < 2 || spec.inner_rows < 2 {
        return Err(
            "Шахматная доска: inner_cols и inner_rows должны быть не меньше 2".to_owned(),
        );
    }
    if !spec.square_size_mm.is_finite() || spec.square_size_mm <= 0.0 {
        return Err(
            "Шахматная доска: square_size_mm должен быть положительным конечным числом"
                .to_owned(),
        );
    }
    // inner_cols != inner_rows и разная чётность; сравниваем остатки, чтобы не
    // зависеть от переполнения суммы.
    if spec.inner_cols == spec.inner_rows || spec.inner_cols % 2 == spec.inner_rows % 2 {
        return Err(
            "Для стереокалибровки нужна шахматная доска с разной чётностью числа внутренних \
             углов: inner_cols и inner_rows должны быть не равны и иметь разную чётность"
                .to_owned(),
        );
    }
    Ok(())
}

fn build_position_map(
    labels: &[(i32, i32)],
    corners: &[ChessboardCorner],
) -> HashMap<(i32, i32), Point2<f32>> {
    labels
        .iter()
        .zip(corners.iter())
        .map(|(&grid, corner)| (grid, corner.position))
        .collect()
}

/// Средний кросс-вектор шагов сетки: > 0 означает правую ориентацию в
/// экранных координатах (+x вправо, +y вниз).
fn mean_cross(
    positions: &HashMap<(i32, i32), Point2<f32>>,
    cols: i32,
    rows: i32,
) -> Option<f64> {
    let mut du = Vector2::<f64>::zeros();
    let mut dv = Vector2::<f64>::zeros();
    let mut n_du = 0usize;
    let mut n_dv = 0usize;

    for v in 0..rows {
        for u in 0..cols - 1 {
            let p0 = positions.get(&(u, v))?;
            let p1 = positions.get(&(u + 1, v))?;
            du += Vector2::new((p1.x - p0.x) as f64, (p1.y - p0.y) as f64);
            n_du += 1;
        }
    }
    for v in 0..rows - 1 {
        for u in 0..cols {
            let p0 = positions.get(&(u, v))?;
            let p1 = positions.get(&(u, v + 1))?;
            dv += Vector2::new((p1.x - p0.x) as f64, (p1.y - p0.y) as f64);
            n_dv += 1;
        }
    }
    if n_du == 0 || n_dv == 0 {
        return None;
    }
    let du = du / n_du as f64;
    let dv = dv / n_dv as f64;
    Some(du.x * dv.y - du.y * dv.x)
}

/// Средняя яркость 3×3 вокруг точки с клампом к границам кадра.
fn sample_mean_3x3(img: &GrayImage, x: f32, y: f32) -> f64 {
    let width = img.width() as i64;
    let height = img.height() as i64;
    let cx = x.round() as i64;
    let cy = y.round() as i64;
    let mut sum = 0.0;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let px = (cx + dx).clamp(0, width - 1) as u32;
            let py = (cy + dy).clamp(0, height - 1) as u32;
            sum += img.get_pixel(px, py)[0] as f64;
        }
    }
    sum / 9.0
}

/// Находит шахматную доску и приводит её сетку к единому канону:
/// длинная ось — по `u`, правая ориентация, чётные внутренние клетки светлее
/// нечётных. Возвращает `None`, если доска не найдена, неполна или неоднозначна.
pub fn detect_chessboard_canonical(
    spec: &ChessboardTargetSpec,
    img: &GrayImage,
) -> Option<ChessboardDetection> {
    if validate_chessboard_spec(spec).is_err() {
        debug!("detect_chessboard_canonical: невалидные параметры доски");
        return None;
    }
    if img.width() == 0 || img.height() == 0 {
        return None;
    }

    let det = match detect_chessboard_best(
        &gray_view(img),
        &default_chess_config(),
        &ChessboardParams::sweep_default(),
    ) {
        Ok(det) => det,
        Err(e) => {
            debug!("detect_chessboard_canonical: доска не найдена — {e}");
            return None;
        }
    };

    let expected_cols = match i32::try_from(spec.inner_cols) {
        Ok(value) => value,
        Err(_) => return None,
    };
    let expected_rows = match i32::try_from(spec.inner_rows) {
        Ok(value) => value,
        Err(_) => return None,
    };
    let expected_count = expected_cols as usize * expected_rows as usize;
    if det.corners.len() != expected_count {
        debug!(
            "detect_chessboard_canonical: найдено {} углов, ожидалось {}",
            det.corners.len(),
            expected_count
        );
        return None;
    }

    let min_u = det.corners.iter().map(|c| c.grid.u).min()?;
    let max_u = det.corners.iter().map(|c| c.grid.u).max()?;
    let min_v = det.corners.iter().map(|c| c.grid.v).min()?;
    let max_v = det.corners.iter().map(|c| c.grid.v).max()?;
    let width = max_u - min_u + 1;
    let height = max_v - min_v + 1;
    let dims_ok = (width, height) == (expected_cols, expected_rows)
        || (width, height) == (expected_rows, expected_cols);
    if !dims_ok {
        debug!(
            "detect_chessboard_canonical: сетка {width}x{height} не совпадает с ожидаемой"
        );
        return None;
    }

    let mut labels: Vec<(i32, i32)> = det
        .corners
        .iter()
        .map(|c| (c.grid.u - min_u, c.grid.v - min_v))
        .collect();
    let mut seen = HashSet::with_capacity(labels.len());
    if labels.iter().any(|&label| !seen.insert(label)) {
        debug!("detect_chessboard_canonical: в сетке есть дубликаты координат");
        return None;
    }

    // Квадратная доска запрещена валидацией, поэтому у длинной оси есть
    // однозначное направление. Поворот на 90° сохраняет det = +1.
    if (width, height) == (expected_rows, expected_cols) {
        for label in &mut labels {
            let (u, v) = *label;
            *label = (v, (width - 1) - u);
        }
    }

    let positions = build_position_map(&labels, &det.corners);
    let cross = mean_cross(&positions, expected_cols, expected_rows)?;
    if cross.abs() < 1e-6 {
        debug!("detect_chessboard_canonical: вырожденная сетка (нулевая площадь)");
        return None;
    }
    if cross < 0.0 {
        // Отражение по v меняет знак кросс-вектора.
        for label in &mut labels {
            label.1 = (expected_rows - 1) - label.1;
        }
    }

    // Канонизация 0° vs 180° по чётности яркости внутренних клеток. При
    // нечётной сумме размеров поворот на 180° меняет чётность каждой клетки.
    let positions = build_position_map(&labels, &det.corners);
    let mut even_sum = 0.0;
    let mut odd_sum = 0.0;
    let mut even_count = 0usize;
    let mut odd_count = 0usize;
    for cv in 0..expected_rows - 1 {
        for cu in 0..expected_cols - 1 {
            let p00 = *positions.get(&(cu, cv))?;
            let p10 = *positions.get(&(cu + 1, cv))?;
            let p01 = *positions.get(&(cu, cv + 1))?;
            let p11 = *positions.get(&(cu + 1, cv + 1))?;
            let cx = (p00.x + p10.x + p01.x + p11.x) / 4.0;
            let cy = (p00.y + p10.y + p01.y + p11.y) / 4.0;
            let brightness = sample_mean_3x3(img, cx, cy);
            if (cu + cv) % 2 == 0 {
                even_sum += brightness;
                even_count += 1;
            } else {
                odd_sum += brightness;
                odd_count += 1;
            }
        }
    }
    if even_count == 0 || odd_count == 0 {
        return None;
    }
    let even_mean = even_sum / even_count as f64;
    let odd_mean = odd_sum / odd_count as f64;
    if (even_mean - odd_mean).abs() < 5.0 {
        debug!(
            "detect_chessboard_canonical: слабый контраст клеток ({even_mean:.1} vs {odd_mean:.1})"
        );
        return None;
    }
    if even_mean < odd_mean {
        for label in &mut labels {
            label.0 = (expected_cols - 1) - label.0;
            label.1 = (expected_rows - 1) - label.1;
        }
    }

    let mut ordered: Vec<(&ChessboardCorner, (i32, i32))> =
        det.corners.iter().zip(labels.iter().copied()).collect();
    ordered.sort_by_key(|&(_, (u, v))| (v, u));
    let corners: Vec<ChessboardCorner> = ordered
        .into_iter()
        .map(|(corner, (u, v))| {
            let mut canonical = ChessboardCorner::new(
                corner.position,
                Coord::new(u, v),
                corner.input_index,
                corner.score,
            );
            if let Some(cov) = corner.position_covariance {
                canonical = canonical.with_position_covariance(cov);
            }
            canonical
        })
        .collect();

    let mut result = ChessboardDetection::new(corners);
    if let Some(cell_size) = det.cell_size {
        result = result.with_cell_size(cell_size);
    }
    Some(result)
}

pub fn correspondence_view_from_chessboard(
    spec: &ChessboardTargetSpec,
    img: &GrayImage,
) -> Option<CorrespondenceView> {
    let detection = detect_chessboard_canonical(spec, img)?;
    let square = spec.square_size_mm;
    let mut points_3d = Vec::with_capacity(detection.corners.len());
    let mut points_2d = Vec::with_capacity(detection.corners.len());
    for corner in &detection.corners {
        points_3d.push(nalgebra::Point3::new(
            corner.grid.u as f64 * square,
            corner.grid.v as f64 * square,
            0.0,
        ));
        points_2d.push(Point2::new(
            corner.position.x as f64,
            corner.position.y as f64,
        ));
    }
    CorrespondenceView::new(points_3d, points_2d).ok()
}

#[cfg(test)]
mod tests {
    use super::{
        build_position_map, correspondence_view_from_chessboard, detect_chessboard_canonical,
        mean_cross,
    };
    use calib_targets::printable::{
        ChessboardTargetSpec, PageOrientation, PageSize, PageSpec, PrintableTargetDocument,
        TargetSpec, render_target_bundle,
    };
    use image::GrayImage;
    use std::collections::HashSet;

    const INNER_COLS: i32 = 11;
    const INNER_ROWS: i32 = 8;
    const SQUARE_MM: f64 = 1.5;
    const DPI: u32 = 600;
    const MARGIN_MM: f64 = 10.0;

    fn test_spec() -> ChessboardTargetSpec {
        ChessboardTargetSpec::new(INNER_ROWS as u32, INNER_COLS as u32, SQUARE_MM)
    }

    fn render_board(spec: &ChessboardTargetSpec) -> GrayImage {
        let mut page = PageSpec::default();
        page.size = PageSize::Custom {
            width_mm: spec.square_size_mm * (spec.inner_cols as f64 + 1.0) + 2.0 * MARGIN_MM,
            height_mm: spec.square_size_mm * (spec.inner_rows as f64 + 1.0) + 2.0 * MARGIN_MM,
        };
        page.orientation = PageOrientation::Portrait;
        page.margin_mm = MARGIN_MM;

        let mut document =
            PrintableTargetDocument::new(TargetSpec::Chessboard(spec.clone()));
        document.page = page;
        document.render.png_dpi = DPI;
        let bundle = render_target_bundle(&document).expect("рендер доски");
        image::load_from_memory(&bundle.png_bytes)
            .expect("декодирование PNG")
            .to_luma8()
    }

    #[test]
    fn detects_full_chessboard_and_is_right_handed() {
        let spec = test_spec();
        let img = render_board(&spec);
        let det = detect_chessboard_canonical(&spec, &img).expect("доска найдена");

        assert_eq!(det.corners.len(), (INNER_COLS * INNER_ROWS) as usize);
        let mut seen = HashSet::new();
        for corner in &det.corners {
            assert!(
                (0..INNER_COLS).contains(&corner.grid.u)
                    && (0..INNER_ROWS).contains(&corner.grid.v),
                "угол вне ожидаемой сетки: {:?}",
                corner.grid
            );
            assert!(
                seen.insert((corner.grid.u, corner.grid.v)),
                "дубликат сетки: {:?}",
                corner.grid
            );
        }
        for pair in det.corners.windows(2) {
            assert!(
                (pair[0].grid.v, pair[0].grid.u) < (pair[1].grid.v, pair[1].grid.u),
                "углы должны быть отсортированы по (v, u)"
            );
        }

        let labels: Vec<(i32, i32)> = det
            .corners
            .iter()
            .map(|c| (c.grid.u, c.grid.v))
            .collect();
        let positions = build_position_map(&labels, &det.corners);
        let cross = mean_cross(&positions, INNER_COLS, INNER_ROWS).expect("сетка полна");
        assert!(cross > 0.0, "ожидалась правая ориентация, cross = {cross}");

        let view = correspondence_view_from_chessboard(&spec, &img).expect("correspondence");
        assert_eq!(view.points_3d.len(), det.corners.len());
        assert_eq!(view.points_2d.len(), det.corners.len());
        for (corner, point_3d) in det.corners.iter().zip(view.points_3d.iter()) {
            let expected_x = corner.grid.u as f64 * SQUARE_MM;
            let expected_y = corner.grid.v as f64 * SQUARE_MM;
            assert!((point_3d.x - expected_x).abs() < 1e-9);
            assert!((point_3d.y - expected_y).abs() < 1e-9);
            assert!(point_3d.z.abs() < 1e-9);
        }
    }

    #[test]
    fn canonicalizes_180_degree_rotation_to_same_physical_origin() {
        let spec = test_spec();
        let img = render_board(&spec);
        let base = detect_chessboard_canonical(&spec, &img).expect("исходная доска");
        let base_origin = base
            .corners
            .iter()
            .find(|c| c.grid.u == 0 && c.grid.v == 0)
            .expect("угол (0, 0)")
            .position;

        let rotated = image::imageops::rotate180(&img);
        let det = detect_chessboard_canonical(&spec, &rotated).expect("повёрнутая доска");
        assert_eq!(det.corners.len(), (INNER_COLS * INNER_ROWS) as usize);
        let rotated_origin = det
            .corners
            .iter()
            .find(|c| c.grid.u == 0 && c.grid.v == 0)
            .expect("угол (0, 0) после поворота")
            .position;

        let expected_x = img.width() as f32 - 1.0 - base_origin.x;
        let expected_y = img.height() as f32 - 1.0 - base_origin.y;
        assert!(
            (rotated_origin.x - expected_x).abs() < 1.5
                && (rotated_origin.y - expected_y).abs() < 1.5,
            "физический угол (0, 0) после поворота 180°: ожидалось ({expected_x:.2}, {expected_y:.2}), получено ({:.2}, {:.2})",
            rotated_origin.x,
            rotated_origin.y
        );
    }

    #[test]
    fn canonicalizes_90_degree_rotation_to_same_physical_origin() {
        let spec = test_spec();
        let img = render_board(&spec);
        let base = detect_chessboard_canonical(&spec, &img).expect("исходная доска");
        let base_origin = base
            .corners
            .iter()
            .find(|c| c.grid.u == 0 && c.grid.v == 0)
            .expect("угол (0, 0)")
            .position;

        let rotated = image::imageops::rotate90(&img);
        let det = detect_chessboard_canonical(&spec, &rotated).expect("повёрнутая доска");
        assert_eq!(det.corners.len(), (INNER_COLS * INNER_ROWS) as usize);
        for corner in &det.corners {
            assert!((0..INNER_COLS).contains(&corner.grid.u));
            assert!((0..INNER_ROWS).contains(&corner.grid.v));
        }
        let rotated_origin = det
            .corners
            .iter()
            .find(|c| c.grid.u == 0 && c.grid.v == 0)
            .expect("угол (0, 0) после поворота")
            .position;

        // rotate90 в image поворачивает по часовой стрелке:
        // (x, y) -> (height - 1 - y, x).
        let expected_x = img.height() as f32 - 1.0 - base_origin.y;
        let expected_y = base_origin.x;
        assert!(
            (rotated_origin.x - expected_x).abs() < 1.5
                && (rotated_origin.y - expected_y).abs() < 1.5,
            "физический угол (0, 0) после поворота 90°: ожидалось ({expected_x:.2}, {expected_y:.2}), получено ({:.2}, {:.2})",
            rotated_origin.x,
            rotated_origin.y
        );
    }

    #[test]
    fn rejects_incomplete_chessboard() {
        let spec = test_spec();
        let mut img = render_board(&spec);
        let (width, height) = img.dimensions();
        assert!(width > 0 && height > 0);

        // Закрашиваем квадрат вокруг внутреннего угла (0, 0) белым: один угол
        // сетки пропадает, полной доски для канонизации больше нет.
        let px_per_mm = DPI as f64 / 25.4;
        let cell_px = SQUARE_MM * px_per_mm;
        let origin_x = MARGIN_MM * px_per_mm + cell_px;
        let origin_y = MARGIN_MM * px_per_mm + cell_px;
        let half = (cell_px * 0.6) as i32;
        let cx = origin_x.round() as i32;
        let cy = origin_y.round() as i32;
        for y in (cy - half).max(0)..=(cy + half).min(height as i32 - 1) {
            for x in (cx - half).max(0)..=(cx + half).min(width as i32 - 1) {
                img.put_pixel(x as u32, y as u32, image::Luma([255]));
            }
        }

        assert!(
            detect_chessboard_canonical(&spec, &img).is_none(),
            "неполная доска не должна проходить полную сетку"
        );
    }
}
