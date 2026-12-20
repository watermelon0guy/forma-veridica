//! Дашборд отчёта качества калибровки и карточка паспорта калибровки.

use eframe::egui::{
    self, Align, Color32, CornerRadius, Layout, Rect, RichText, Sense, Stroke, StrokeKind, Ui,
    Vec2, pos2, vec2,
};
use lib_cv::calibration::{
    COVERAGE_GRID_COLS, COVERAGE_GRID_ROWS, CalibrationBundle, CameraQualitySummary,
    QualityStatus, ReprojSummary, compute_rig_pair_geometries,
};

use crate::theme::{
    MetricCell, Palette, camera_bar, caption, card, card_compact, card_title, dashed_separator,
    font_mono, font_semibold, kv_row, metric_strip, mono, mono_muted, muted, status_tag,
};

fn fmt_reproj_short(r: &Option<ReprojSummary>) -> String {
    match r {
        Some(r) => format!("{:.3} / {:.3} px", r.median, r.p95),
        None => "н/д".to_owned(),
    }
}

fn fmt_reproj_full(r: &Option<ReprojSummary>) -> String {
    match r {
        Some(r) => format!(
            "med {:.3} · p95 {:.3} · max {:.3} px (n={})",
            r.median, r.p95, r.max, r.count
        ),
        None => "нет данных".to_owned(),
    }
}

/// Полный структурированный отчёт качества калибровки (вкладка «Калибровка»).
pub fn show_calibration_quality_dashboard(ui: &mut Ui, p: &Palette, bundle: &CalibrationBundle) {
    let Some(report) = &bundle.quality else {
        card(ui, p, |ui| {
            ui.label(card_title("Отчёт о качестве отсутствует", p));
            ui.label(muted(
                "Файл калибровки сохранён без отчёта (старый формат). Геометрия камер доступна в 3D-сцене.",
                p,
            ));
        });
        return;
    };

    // --- Верхняя монолитная метрическая лента ---
    let (st_fg, _) = p.quality_colors(report.status);
    let checks_sub = format!("{} проверок", report.checks.len());
    let rig_p95 = report
        .rig_reproj
        .as_ref()
        .map(|r| format!("{:.3} px", r.p95))
        .unwrap_or_else(|| "н/д".to_owned());
    let rig_med = report
        .rig_reproj
        .as_ref()
        .map(|r| format!("med {:.3} px", r.median));
    let holdout_val = report
        .holdout
        .as_ref()
        .and_then(|h| h.reproj.as_ref())
        .map(|r| format!("{:.3} px", r.p95))
        .unwrap_or_else(|| "—".to_owned());
    let holdout_sub = report
        .holdout
        .as_ref()
        .map(|h| format!("{} / {} видов", h.evaluated_views, h.holdout_views));
    let metro_val = report
        .metrology
        .as_ref()
        .map(|m| format!("{:.4} мм", m.step_abs_error_p95_mm))
        .unwrap_or_else(|| "—".to_owned());
    let metro_sub = report
        .metrology
        .as_ref()
        .map(|m| format!("bias {:+.4} мм ({:.2}%)", m.step_bias_mm, m.step_rel_error_p95_pct));
    let views_str = format!("{}", report.rig_views_used);
    let views_sub = format!(
        "сэмпл. {}, стат. {}",
        report.samples_processed, report.samples_skipped_static
    );
    let base_pair = report.baseline_mm.map(|base| {
        let pairs = compute_rig_pair_geometries(&bundle.export);
        let sub = pairs.first().map(|g| format!("схождение {:.1}°", g.vergence_deg));
        (format!("{base:.2} мм"), sub)
    });

    let mut cells = vec![
        MetricCell {
            label: "Статус калибровки",
            value: report.status.label_ru(),
            sub: Some(&checks_sub),
            accent: Some(st_fg),
        },
        MetricCell {
            label: "Репроекция рига p95",
            value: &rig_p95,
            sub: rig_med.as_deref(),
            accent: None,
        },
        MetricCell {
            label: "Holdout p95",
            value: &holdout_val,
            sub: holdout_sub.as_deref(),
            accent: None,
        },
        MetricCell {
            label: "Метрология |err| p95",
            value: &metro_val,
            sub: metro_sub.as_deref(),
            accent: None,
        },
        MetricCell {
            label: "Видов рига",
            value: &views_str,
            sub: Some(&views_sub),
            accent: None,
        },
    ];
    if let Some((ref base_str, ref sub)) = base_pair {
        cells.push(MetricCell {
            label: "База камер 0–1",
            value: base_str,
            sub: sub.as_deref(),
            accent: None,
        });
    }
    metric_strip(ui, p, &cells);

    ui.add_space(10.0);

    // --- Список проверок ---
    card(ui, p, |ui| {
        ui.label(card_title("Проверки качества", p));
        ui.add_space(6.0);
        for (idx, check) in report.checks.iter().enumerate() {
            if idx > 0 {
                dashed_separator(ui, p);
            }
            let (fg, bg) = p.quality_colors(check.status);
            ui.horizontal_wrapped(|ui| {
                status_tag(ui, fg, bg, check.status.label_ru());
                ui.label(
                    RichText::new(&check.name)
                        .font(font_semibold(12.5))
                        .color(p.text_primary),
                );
                ui.label(muted(&check.message, p));
            });
        }
    });

    ui.add_space(10.0);

    // --- Камеры и теплокарты покрытия 8x6 ---
    card(ui, p, |ui| {
        ui.label(card_title("Камеры и покрытие поля зрения (8×6)", p));
        ui.add_space(6.0);
        for cam in &report.per_camera {
            show_camera_quality_card(ui, p, cam, bundle);
            ui.add_space(6.0);
        }
    });

    // --- Парная геометрия камер (особенно наглядно при 3+ камерах) ---
    let pairs = compute_rig_pair_geometries(&bundle.export);
    if !pairs.is_empty() {
        ui.add_space(10.0);
        card(ui, p, |ui| {
            ui.label(card_title("Геометрия пар камер", p));
            ui.add_space(4.0);
            for pair in &pairs {
                kv_row(
                    ui,
                    p,
                    &format!("Камера {} — Камера {}", pair.cam_a, pair.cam_b),
                    &format!(
                        "база {:>7.2} мм  ·  схождение {:>5.1}°",
                        pair.baseline_mm, pair.vergence_deg
                    ),
                );
            }
        });
    }

    // --- Детали Holdout и Метрологии ---
    if report.holdout.is_some() || report.metrology.is_some() {
        ui.add_space(10.0);
        ui.columns(2, |cols| {
            if let Some(h) = &report.holdout {
                card(&mut cols[0], p, |ui| {
                    ui.label(card_title("Holdout-валидация", p));
                    ui.add_space(4.0);
                    kv_row(
                        ui,
                        p,
                        "Train / Holdout",
                        &format!("{} / {} (оценено {})", h.train_views, h.holdout_views, h.evaluated_views),
                    );
                    kv_row(ui, p, "Риг целиком", &fmt_reproj_short(&h.reproj));
                    for (idx, cam_r) in h.per_camera.iter().enumerate() {
                        kv_row(ui, p, &format!("Камера {idx}"), &fmt_reproj_short(cam_r));
                    }
                });
            }
            if let Some(m) = &report.metrology {
                card(&mut cols[1], p, |ui| {
                    ui.label(card_title("Метрология мишени в мм", p));
                    ui.add_space(4.0);
                    kv_row(
                        ui,
                        p,
                        "Номинальный шаг",
                        &format!(
                            "{:.3} мм ({})",
                            m.nominal_step_mm,
                            if m.from_holdout { "holdout" } else { "все виды" }
                        ),
                    );
                    kv_row(
                        ui,
                        p,
                        "Измерено видов / рёбер",
                        &format!("{} / {}", m.views_measured, m.edges_measured),
                    );
                    kv_row(ui, p, "Смещение шага (bias)", &format!("{:+.4} мм", m.step_bias_mm));
                    kv_row(
                        ui,
                        p,
                        "|Ошибка| med / p95 / max",
                        &format!(
                            "{:.4} / {:.4} / {:.4} мм",
                            m.step_abs_error_median_mm,
                            m.step_abs_error_p95_mm,
                            m.step_abs_error_max_mm
                        ),
                    );
                    kv_row(
                        ui,
                        p,
                        "Плоскостность RMS med / p95",
                        &format!(
                            "{:.4} / {:.4} мм",
                            m.flatness_rms_median_mm, m.flatness_rms_p95_mm
                        ),
                    );
                });
            }
        });
    }
}

fn show_camera_quality_card(
    ui: &mut Ui,
    p: &Palette,
    cam: &CameraQualitySummary,
    bundle: &CalibrationBundle,
) {
    let cam_color = p.camera_color(cam.camera_index);
    let meta_line = bundle
        .metadata
        .as_ref()
        .and_then(|m| m.cameras.get(cam.camera_index))
        .map(|m| format!("{} ({}×{}, {:.0} fps)", m.video_name, m.width, m.height, m.fps));

    card_compact(ui, p, |ui| {
        ui.horizontal(|ui| {
            // Левая часть: числовые параметры.
            ui.vertical(|ui| {
                ui.set_min_width(240.0);
                ui.horizontal(|ui| {
                    let (dot, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                    ui.painter().circle_filled(dot.center(), 4.0, cam_color);
                    ui.label(
                        RichText::new(format!("Камера {}", cam.camera_index))
                            .font(font_semibold(13.0))
                            .color(p.text_primary),
                    );
                    if let Some(meta) = &meta_line {
                        ui.label(caption(meta, p));
                    }
                });
                ui.add_space(2.0);
                ui.label(mono_muted(
                    format!("Видов: {} · Углов: {}", cam.views, cam.corners),
                    p,
                ));
                ui.label(mono_muted(
                    format!("Репроекция: {}", fmt_reproj_full(&cam.reproj)),
                    p,
                ));
                let pp_color = if cam.principal_point_in_frame {
                    p.text_secondary
                } else {
                    p.warn
                };
                ui.label(
                    RichText::new(format!(
                        "fx={:.1}  fy={:.1}  cx={:.1}  cy={:.1}{}",
                        cam.fx,
                        cam.fy,
                        cam.cx,
                        cam.cy,
                        if cam.principal_point_in_frame {
                            ""
                        } else {
                            "  (вне кадра!)"
                        }
                    ))
                    .font(font_mono(11.5))
                    .color(pp_color),
                );
                ui.label(mono_muted(
                    format!(
                        "Покрытие: {:.1}%  (bbox {:.0}% × {:.0}%)",
                        cam.coverage_fraction * 100.0,
                        cam.bbox_coverage_x * 100.0,
                        cam.bbox_coverage_y * 100.0,
                    ),
                    p,
                ));
            });

            // Правая часть: мини-теплокарта покрытия кадра 8x6.
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                draw_coverage_heatmap(ui, p, &cam.coverage_grid, cam_color);
            });
        });
    });
}

/// Рисует 2D-теплокарту плотности углов по сетке `8×6`.
pub fn draw_coverage_heatmap(ui: &mut Ui, p: &Palette, grid: &[u32], accent: Color32) {
    let cell = 13.0;
    let gap = 2.0;
    let total_w = COVERAGE_GRID_COLS as f32 * cell + (COVERAGE_GRID_COLS - 1) as f32 * gap + 8.0;
    let total_h = COVERAGE_GRID_ROWS as f32 * cell + (COVERAGE_GRID_ROWS - 1) as f32 * gap + 8.0;

    let (rect, response) = ui.allocate_exact_size(vec2(total_w, total_h), Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::ZERO, p.bg_canvas);
    painter.rect_stroke(
        rect,
        CornerRadius::ZERO,
        Stroke::new(1.0, p.border_subtle),
        StrokeKind::Inside,
    );

    if grid.len() != COVERAGE_GRID_COLS * COVERAGE_GRID_ROWS {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "нет сетки 8×6",
            font_mono(9.5),
            p.text_muted,
        );
        return;
    }

    let max_val = grid.iter().copied().max().unwrap_or(0).max(1) as f32;
    let hover_pos = response.hover_pos();
    let mut hovered_info: Option<(usize, usize, u32)> = None;

    for row in 0..COVERAGE_GRID_ROWS {
        for col in 0..COVERAGE_GRID_COLS {
            let count = grid[row * COVERAGE_GRID_COLS + col];
            let min = pos2(
                rect.left() + 4.0 + col as f32 * (cell + gap),
                rect.top() + 4.0 + row as f32 * (cell + gap),
            );
            let cell_rect = Rect::from_min_size(min, Vec2::splat(cell));
            let fill = if count == 0 {
                p.bg_input
            } else {
                let t = (count as f32 / max_val).sqrt().clamp(0.18, 1.0);
                let alpha = (60.0 + 195.0 * t) as u8;
                Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), alpha)
            };
            painter.rect_filled(cell_rect, CornerRadius::ZERO, fill);
            if count == 0 {
                painter.rect_stroke(
                    cell_rect,
                    CornerRadius::ZERO,
                    Stroke::new(0.6, p.border_subtle),
                    StrokeKind::Inside,
                );
            }
            if let Some(hp) = hover_pos
                && cell_rect.contains(hp)
            {
                hovered_info = Some((col, row, count));
                painter.rect_stroke(
                    cell_rect,
                    CornerRadius::ZERO,
                    Stroke::new(1.2, p.text_primary),
                    StrokeKind::Outside,
                );
            }
        }
    }

    if let Some((col, row, count)) = hovered_info {
        response.on_hover_text(format!("Ячейка ({col}, {row}): {count} углов"));
    } else {
        response.on_hover_text("Плотность обнаруженных углов по сетке 8×6");
    }
}

/// Компактная карточка паспорта активной калибровки (для инспектора вкладки «Реконструкция»).
pub fn show_calibration_passport_compact(ui: &mut Ui, p: &Palette, bundle: &CalibrationBundle) {
    card_compact(ui, p, |ui| {
        ui.horizontal(|ui| {
            ui.label(card_title(
                format!("Калибровка ({} кам.)", bundle.export.cameras.len()),
                p,
            ));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if let Some(q) = &bundle.quality {
                    let (fg, bg) = p.quality_colors(q.status);
                    status_tag(ui, fg, bg, q.status.label_ru());
                } else {
                    status_tag(ui, p.text_muted, p.bg_input, "Без отчёта");
                }
            });
        });

        if let Some(meta) = &bundle.metadata {
            ui.add(egui::Label::new(caption(&meta.target_summary, p)).wrap());
            ui.add_space(4.0);
            for cam in &meta.cameras {
                let c = p.camera_color(cam.index);
                ui.horizontal(|ui| {
                    camera_bar(ui, c);
                    ui.label(mono(format!("Камера {}", cam.index), p));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(mono_muted(format!("{}×{}", cam.width, cam.height), p));
                    });
                });
                if !cam.video_name.is_empty() {
                    ui.add(
                        egui::Label::new(caption(format!("  {}", cam.video_name), p))
                            .truncate(),
                    )
                    .on_hover_text(&cam.video_name);
                }
            }
        }
        if let Some(q) = &bundle.quality {
            ui.add_space(2.0);
            if let Some(r) = &q.rig_reproj {
                kv_row(ui, p, "Репроекция рига p95", &format!("{:.3} px", r.p95));
            }
            if let Some(m) = &q.metrology {
                kv_row(
                    ui,
                    p,
                    "Метрология p95",
                    &format!("{:.4} мм", m.step_abs_error_p95_mm),
                );
            }
        }
    });
}

/// Краткая однострочная сводка статуса калибровки для шапки окна.
pub fn calibration_header_status(bundle: &CalibrationBundle) -> (String, Option<QualityStatus>) {
    let n = bundle.export.cameras.len();
    let res = bundle
        .metadata
        .as_ref()
        .and_then(|m| m.cameras.first())
        .map(|c| format!("  {}×{}", c.width, c.height))
        .unwrap_or_default();
    let status = bundle.quality.as_ref().map(|q| q.status);
    (format!("{n} кам.{res}"), status)
}
