//! Вкладка «Мишень»: конструктор ChArUco и шахматной доски, кэшированное превью,
//! расчёт физических габаритов и экспорт PNG (300 DPI с pHYs) и SVG.

use std::ops::RangeInclusive;

use calib_targets::aruco::builtins::{BUILTIN_DICTIONARY_NAMES, DICT_6X6_100, builtin_dictionary};
use calib_targets::charuco::MarkerLayout::OpenCvCharuco;
use calib_targets::printable::{
    CharucoTargetSpec, ChessboardTargetSpec, GeneratedTargetBundle, PageOrientation, PageSize,
    PageSpec, PrintableTargetDocument, TargetSpec, render_target_bundle,
};
use eframe::egui::{
    self, Align, Align2, ComboBox, CornerRadius, Layout, Rect, Sense, Stroke, StrokeKind,
    TextureHandle, TextureOptions, Ui, pos2, vec2,
};
use image::load_from_memory;
use lib_cv::calibration::chessboard::validate_chessboard_spec;
use lib_pipeline::config::CalibrationConfig;
use lib_ui::theme::{
    Palette, caption, card, card_title, dashed_separator, draw_corner_ticks, draw_dashed_hline,
    draw_dashed_vline, draw_dot_grid, font_mono, full_canvas_frame, inspector_section_label,
    kv_row, muted, precision_slider_row_f64, precision_slider_row_u32, primary_button_full,
    secondary_button, segment_button, segmented_track,
};
use lib_ui::toast::ToastManager;
use lib_ui::utils::dynamic_image_to_color_image;

const PAGE_MARGIN_MM: f64 = 10.0;

pub fn default_charuco_spec() -> CharucoTargetSpec {
    CharucoTargetSpec::new(11, 8, 20.0, 0.55, DICT_6X6_100)
        .with_marker_layout(OpenCvCharuco)
        .with_border_bits(1)
}

pub fn default_chessboard_spec() -> ChessboardTargetSpec {
    ChessboardTargetSpec::new(8, 11, 1.5)
}

/// Небольшой запас к габаритам листа (мм), чтобы f64 -> f32 округление внутри
/// `calib-targets-print` никогда не давало ложное `BoardDoesNotFit` на дробных `square_size_mm`.
const PAGE_FIT_EPSILON_MM: f64 = 0.5;

fn charuco_page_spec(spec: &CharucoTargetSpec, margin_mm: f64) -> PageSpec {
    let mut page = PageSpec::default();
    page.size = PageSize::Custom {
        width_mm: spec.square_size_mm * spec.cols as f64 + margin_mm * 2.0 + PAGE_FIT_EPSILON_MM,
        height_mm: spec.square_size_mm * spec.rows as f64 + margin_mm * 2.0 + PAGE_FIT_EPSILON_MM,
    };
    page.orientation = PageOrientation::Portrait;
    page.margin_mm = margin_mm;
    page
}

fn chessboard_page_spec(spec: &ChessboardTargetSpec, margin_mm: f64) -> PageSpec {
    let mut page = PageSpec::default();
    page.size = PageSize::Custom {
        width_mm: spec.square_size_mm * (spec.inner_cols as f64 + 1.0)
            + margin_mm * 2.0
            + PAGE_FIT_EPSILON_MM,
        height_mm: spec.square_size_mm * (spec.inner_rows as f64 + 1.0)
            + margin_mm * 2.0
            + PAGE_FIT_EPSILON_MM,
    };
    page.orientation = PageOrientation::Portrait;
    page.margin_mm = margin_mm;
    page
}

/// Подбирает DPI для экранного превью так, чтобы длинная сторона листа была ~1200 px
/// независимо от физического размера мишени (и для 1.5 мм, и для A3).
fn preview_dpi_for_mm(width_mm: f64, height_mm: f64) -> u32 {
    let max_mm = width_mm.max(height_mm).max(1.0);
    ((1200.0 * 25.4 / max_mm).round() as u32).clamp(15, 2400)
}

pub fn charuco_spec_to_bundle(
    spec: &CharucoTargetSpec,
    dpi: u32,
    page_spec: PageSpec,
) -> Result<GeneratedTargetBundle, Box<dyn std::error::Error>> {
    let mut document = PrintableTargetDocument::from_charuco_board_spec_mm(&spec.to_board_spec());
    document.render.png_dpi = dpi;
    document.page = page_spec;
    Ok(render_target_bundle(&document)?)
}

pub fn chessboard_spec_to_bundle(
    spec: &ChessboardTargetSpec,
    dpi: u32,
    page_spec: PageSpec,
) -> Result<GeneratedTargetBundle, Box<dyn std::error::Error>> {
    let mut document = PrintableTargetDocument::new(TargetSpec::Chessboard(spec.clone()));
    document.render.png_dpi = dpi;
    document.page = page_spec;
    Ok(render_target_bundle(&document)?)
}

/// Действие вкладки «Мишень», возвращаемое в главный контроллер.
#[derive(Debug, Default)]
pub struct TargetTabActions {
    pub go_to_calibration: bool,
    pub target_changed: bool,
}

/// Кэшируемый ключ превью, чтобы мишень НЕ рендерилась заново на каждом кадре UI.
#[derive(Debug, Clone, PartialEq)]
enum PreviewKey {
    Charuco {
        rows: u32,
        cols: u32,
        square_bits: u64,
        marker_bits: u64,
        dict: String,
        border_bits: usize,
        inner_sq_bits: Option<u64>,
    },
    Chessboard {
        inner_rows: u32,
        inner_cols: u32,
        square_bits: u64,
        inner_sq_bits: Option<u64>,
    },
}

impl PreviewKey {
    fn from_config(cfg: &CalibrationConfig) -> Option<Self> {
        if let Some(s) = &cfg.chessboard {
            Some(Self::Chessboard {
                inner_rows: s.inner_rows,
                inner_cols: s.inner_cols,
                square_bits: s.square_size_mm.to_bits(),
                inner_sq_bits: s.inner_square_rel.map(f64::to_bits),
            })
        } else {
            cfg.charuco_board.as_ref().map(|s| Self::Charuco {
                rows: s.rows,
                cols: s.cols,
                square_bits: s.square_size_mm.to_bits(),
                marker_bits: s.marker_size_rel.to_bits(),
                dict: s.dictionary.name().to_owned(),
                border_bits: s.border_bits,
                inner_sq_bits: s.inner_square_rel.map(f64::to_bits),
            })
        }
    }
}

pub struct TargetTab {
    preview_texture: Option<TextureHandle>,
    preview_key: Option<PreviewKey>,
    preview_error: Option<String>,
    export_dpi: u32,
}

impl Default for TargetTab {
    fn default() -> Self {
        Self {
            preview_texture: None,
            preview_key: None,
            preview_error: None,
            export_dpi: 300,
        }
    }
}

impl TargetTab {
    /// Обеспечивает актуальность кэшированного превью мишени (перегенерация только при смене параметров).
    fn ensure_preview(&mut self, ctx: &egui::Context, cfg: &CalibrationConfig) {
        let key = PreviewKey::from_config(cfg);
        if key == self.preview_key && (self.preview_texture.is_some() || self.preview_error.is_some())
        {
            return;
        }
        self.preview_key = key;
        self.preview_error = None;

        let bundle_res = if let Some(spec) = &cfg.chessboard {
            let page = chessboard_page_spec(spec, PAGE_MARGIN_MM);
            let w_mm = spec.square_size_mm * (spec.inner_cols as f64 + 1.0) + PAGE_MARGIN_MM * 2.0;
            let h_mm = spec.square_size_mm * (spec.inner_rows as f64 + 1.0) + PAGE_MARGIN_MM * 2.0;
            let dpi = preview_dpi_for_mm(w_mm, h_mm);
            chessboard_spec_to_bundle(spec, dpi, page)
        } else if let Some(spec) = &cfg.charuco_board {
            let page = charuco_page_spec(spec, PAGE_MARGIN_MM);
            let w_mm = spec.square_size_mm * spec.cols as f64 + PAGE_MARGIN_MM * 2.0;
            let h_mm = spec.square_size_mm * spec.rows as f64 + PAGE_MARGIN_MM * 2.0;
            let dpi = preview_dpi_for_mm(w_mm, h_mm);
            charuco_spec_to_bundle(spec, dpi, page)
        } else {
            self.preview_texture = None;
            return;
        };

        match bundle_res.and_then(|b| Ok(load_from_memory(&b.png_bytes)?)) {
            Ok(img) => {
                let color = dynamic_image_to_color_image(&img);
                match &mut self.preview_texture {
                    Some(tex) => tex.set(color, TextureOptions::LINEAR),
                    None => {
                        self.preview_texture =
                            Some(ctx.load_texture("target_preview", color, TextureOptions::LINEAR));
                    }
                }
            }
            Err(e) => {
                self.preview_error = Some(format!("Ошибка превью: {e}"));
                self.preview_texture = None;
            }
        }
    }

    /// Центральная область вкладки «Мишень»: чертёжное поле с листом и размерными линиями в мм.
    pub fn show_center(&mut self, ui: &mut Ui, p: &Palette, cfg: &CalibrationConfig) {
        self.ensure_preview(ui.ctx(), cfg);

        let dims = if let Some(s) = &cfg.chessboard {
            let bw = s.square_size_mm * (s.inner_cols as f64 + 1.0);
            let bh = s.square_size_mm * (s.inner_rows as f64 + 1.0);
            Some((
                bw,
                bh,
                bw + 2.0 * PAGE_MARGIN_MM + PAGE_FIT_EPSILON_MM,
                bh + 2.0 * PAGE_MARGIN_MM + PAGE_FIT_EPSILON_MM,
            ))
        } else {
            cfg.charuco_board.as_ref().map(|s| {
                let bw = s.square_size_mm * s.cols as f64;
                let bh = s.square_size_mm * s.rows as f64;
                (
                    bw,
                    bh,
                    bw + 2.0 * PAGE_MARGIN_MM + PAGE_FIT_EPSILON_MM,
                    bh + 2.0 * PAGE_MARGIN_MM + PAGE_FIT_EPSILON_MM,
                )
            })
        };

        full_canvas_frame(ui, p, 0, |ui, inner| {
            let (rect, _) = ui.allocate_exact_size(inner, Sense::hover());
            let painter = ui.painter_at(rect);

            // Тонкая чертёжная сетка под листом мишени.
            draw_dot_grid(&painter, rect, 18.0, 1.4, p.grid_minor);
            draw_corner_ticks(&painter, rect.shrink(10.0), 10.0, p.border_strong);

            if let Some(err) = &self.preview_error {
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    err,
                    font_mono(12.5),
                    p.err,
                );
                return;
            }
            let Some(tex) = &self.preview_texture else {
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    "Мишень не настроена",
                    font_mono(12.5),
                    p.text_secondary,
                );
                return;
            };

            let pad_x = 76.0f32;
            let pad_y = 48.0f32;
            let avail_w = (rect.width() - pad_x * 2.0).max(80.0);
            let avail_h = (rect.height() - pad_y * 2.0).max(80.0);
            let tex_sz = tex.resolution_vec2();
            let scale = (avail_w / tex_sz.x.max(1.0)).min(avail_h / tex_sz.y.max(1.0));
            let sheet_size = tex_sz * scale;
            let sheet_rect = Rect::from_center_size(rect.center(), sheet_size);

            // Лист мишени и чёткая рамка.
            painter.image(
                tex.id(),
                sheet_rect,
                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
            painter.rect_stroke(
                sheet_rect,
                CornerRadius::ZERO,
                Stroke::new(1.0, p.border_strong),
                StrokeKind::Outside,
            );

            // Инженерные размерные линии в миллиметрах.
            if let Some((bw, bh, pw, ph)) = dims {
                let dim_stroke = Stroke::new(1.0, p.text_muted);
                let ext_stroke = Stroke::new(1.0, p.border_strong);
                let tick = 5.0f32;

                // Верхняя размерная линия — полная ширина листа.
                let top_y = sheet_rect.top() - 18.0;
                draw_dashed_vline(&painter, sheet_rect.left(), top_y, sheet_rect.top(), ext_stroke, 2.0, 2.0);
                draw_dashed_vline(&painter, sheet_rect.right(), top_y, sheet_rect.top(), ext_stroke, 2.0, 2.0);
                draw_dashed_hline(&painter, sheet_rect.left(), sheet_rect.right(), top_y, dim_stroke, 4.0, 3.0);
                painter.line_segment([pos2(sheet_rect.left(), top_y - tick), pos2(sheet_rect.left(), top_y + tick)], dim_stroke);
                painter.line_segment([pos2(sheet_rect.right(), top_y - tick), pos2(sheet_rect.right(), top_y + tick)], dim_stroke);
                let top_lbl = format!("{pw:.1} мм");
                let top_galley = painter.layout_no_wrap(top_lbl, font_mono(11.0), p.text_secondary);
                let top_bg = Rect::from_center_size(
                    pos2(sheet_rect.center().x, top_y),
                    top_galley.size() + vec2(10.0, 4.0),
                );
                painter.rect_filled(top_bg, CornerRadius::ZERO, p.bg_canvas);
                painter.galley(
                    top_bg.center() - top_galley.size() * 0.5,
                    top_galley,
                    p.text_secondary,
                );

                // Правая размерная линия — полная высота листа.
                let right_x = sheet_rect.right() + 18.0;
                draw_dashed_hline(&painter, sheet_rect.right(), right_x, sheet_rect.top(), ext_stroke, 2.0, 2.0);
                draw_dashed_hline(&painter, sheet_rect.right(), right_x, sheet_rect.bottom(), ext_stroke, 2.0, 2.0);
                draw_dashed_vline(&painter, right_x, sheet_rect.top(), sheet_rect.bottom(), dim_stroke, 4.0, 3.0);
                painter.line_segment([pos2(right_x - tick, sheet_rect.top()), pos2(right_x + tick, sheet_rect.top())], dim_stroke);
                painter.line_segment([pos2(right_x - tick, sheet_rect.bottom()), pos2(right_x + tick, sheet_rect.bottom())], dim_stroke);
                let right_lbl = format!("{ph:.1} мм");
                let right_galley = painter.layout_no_wrap(right_lbl, font_mono(11.0), p.text_secondary);
                let right_bg = Rect::from_min_size(
                    pos2(right_x + 6.0, sheet_rect.center().y - right_galley.size().y * 0.5 - 2.0),
                    right_galley.size() + vec2(8.0, 4.0),
                );
                painter.rect_filled(right_bg, CornerRadius::ZERO, p.bg_canvas);
                painter.galley(
                    pos2(right_bg.left() + 4.0, right_bg.center().y - right_galley.size().y * 0.5),
                    right_galley,
                    p.text_secondary,
                );

                // Нижняя акцентная размерная линия — рабочее поле доски.
                let frac_w = (bw / pw.max(1e-6)).clamp(0.1, 1.0) as f32;
                let work_w = sheet_rect.width() * frac_w;
                let work_l = sheet_rect.center().x - work_w * 0.5;
                let work_r = sheet_rect.center().x + work_w * 0.5;
                let bot_y = sheet_rect.bottom() + 18.0;
                let acc_stroke = Stroke::new(1.0, p.accent);
                draw_dashed_vline(&painter, work_l, sheet_rect.bottom(), bot_y, acc_stroke, 2.0, 2.0);
                draw_dashed_vline(&painter, work_r, sheet_rect.bottom(), bot_y, acc_stroke, 2.0, 2.0);
                draw_dashed_hline(&painter, work_l, work_r, bot_y, acc_stroke, 4.0, 3.0);
                painter.line_segment([pos2(work_l, bot_y - tick), pos2(work_l, bot_y + tick)], acc_stroke);
                painter.line_segment([pos2(work_r, bot_y - tick), pos2(work_r, bot_y + tick)], acc_stroke);
                let bot_lbl = format!("поле {bw:.1} × {bh:.1} мм");
                let bot_galley = painter.layout_no_wrap(bot_lbl, font_mono(11.0), p.accent);
                let bot_bg = Rect::from_center_size(
                    pos2(sheet_rect.center().x, bot_y),
                    bot_galley.size() + vec2(10.0, 4.0),
                );
                painter.rect_filled(bot_bg, CornerRadius::ZERO, p.bg_canvas);
                painter.galley(
                    bot_bg.center() - bot_galley.size() * 0.5,
                    bot_galley,
                    p.accent,
                );
            }
        });
    }

    /// Правый инспектор вкладки «Мишень»: параметры доски, габариты и экспорт.
    pub fn show_inspector(
        &mut self,
        ui: &mut Ui,
        p: &Palette,
        cfg: &mut CalibrationConfig,
        toasts: &mut ToastManager,
    ) -> TargetTabActions {
        let mut actions = TargetTabActions::default();
        let is_chessboard = cfg.chessboard.is_some();

        inspector_section_label(ui, p, "Тип мишени", 0);
        ui.add_space(4.0);
        segmented_track(ui, p, |ui| {
            if segment_button(ui, p, !is_chessboard, "ChArUco").clicked() && is_chessboard {
                cfg.chessboard = None;
                cfg.charuco_board = Some(default_charuco_spec());
                actions.target_changed = true;
            }
            if segment_button(ui, p, is_chessboard, "Шахматная доска").clicked() && !is_chessboard {
                cfg.charuco_board = None;
                cfg.chessboard = Some(default_chessboard_spec());
                actions.target_changed = true;
            }
        });

        ui.add_space(10.0);
        inspector_section_label(ui, p, "Геометрия", 0);
        ui.add_space(4.0);

        let mut target_valid = true;
        let mut board_w_mm = 0.0f64;
        let mut board_h_mm = 0.0f64;
        let mut square_mm = 0.0f64;

        if let Some(spec) = &mut cfg.chessboard {
            if precision_slider_row_u32(
                ui,
                p,
                "Внутр. столбцы",
                &mut spec.inner_cols,
                RangeInclusive::new(2, 24),
                "",
            ) {
                actions.target_changed = true;
            }
            if precision_slider_row_u32(
                ui,
                p,
                "Внутр. строки",
                &mut spec.inner_rows,
                RangeInclusive::new(2, 24),
                "",
            ) {
                actions.target_changed = true;
            }
            if precision_slider_row_f64(
                ui,
                p,
                "Квадрат",
                &mut spec.square_size_mm,
                RangeInclusive::new(0.5, 100.0),
                0.1,
                " мм",
            ) {
                actions.target_changed = true;
            }
            board_w_mm = spec.square_size_mm * (spec.inner_cols as f64 + 1.0);
            board_h_mm = spec.square_size_mm * (spec.inner_rows as f64 + 1.0);
            square_mm = spec.square_size_mm;
            if let Err(err) = validate_chessboard_spec(spec) {
                target_valid = false;
                ui.add_space(4.0);
                ui.colored_label(p.err, err);
            }
        } else if let Some(spec) = &mut cfg.charuco_board {
            let dict_len = spec.dictionary.codes().len() as u32;
            let rows = spec.rows.max(1);
            let cols = spec.cols.max(1);
            let max_cols = (dict_len * 2 / rows).clamp(3, 24);
            let max_rows = (dict_len * 2 / cols).clamp(3, 24);

            if precision_slider_row_u32(
                ui,
                p,
                "Столбцы",
                &mut spec.cols,
                RangeInclusive::new(3, max_cols),
                "",
            ) {
                actions.target_changed = true;
            }
            if precision_slider_row_u32(
                ui,
                p,
                "Строки",
                &mut spec.rows,
                RangeInclusive::new(3, max_rows),
                "",
            ) {
                actions.target_changed = true;
            }
            if precision_slider_row_f64(
                ui,
                p,
                "Доля маркера",
                &mut spec.marker_size_rel,
                RangeInclusive::new(0.2, 0.9),
                0.01,
                "",
            ) {
                actions.target_changed = true;
            }
            if precision_slider_row_f64(
                ui,
                p,
                "Квадрат",
                &mut spec.square_size_mm,
                RangeInclusive::new(2.0, 100.0),
                0.5,
                " мм",
            ) {
                actions.target_changed = true;
            }

            ui.add_space(4.0);
            ComboBox::from_label("Словарь ArUco")
                .selected_text(spec.dictionary.name())
                .show_ui(ui, |ui| {
                    for name in BUILTIN_DICTIONARY_NAMES {
                        if ui
                            .selectable_label(spec.dictionary.name() == *name, *name)
                            .clicked()
                            && let Some(new_dict) = builtin_dictionary(name)
                        {
                            spec.dictionary = new_dict;
                            actions.target_changed = true;
                        }
                    }
                });

            board_w_mm = spec.square_size_mm * spec.cols as f64;
            board_h_mm = spec.square_size_mm * spec.rows as f64;
            square_mm = spec.square_size_mm;
            if let Err(err) = cfg.build_target() {
                target_valid = false;
                ui.add_space(4.0);
                ui.colored_label(p.err, err);
            }
        }

        ui.add_space(10.0);
        let page_w_mm = board_w_mm + 2.0 * PAGE_MARGIN_MM + PAGE_FIT_EPSILON_MM;
        let page_h_mm = board_h_mm + 2.0 * PAGE_MARGIN_MM + PAGE_FIT_EPSILON_MM;
        let png_w_px = (page_w_mm / 25.4 * self.export_dpi as f64).round() as u32;
        let png_h_px = (page_h_mm / 25.4 * self.export_dpi as f64).round() as u32;
        let sq_px = square_mm / 25.4 * self.export_dpi as f64;
        card(ui, p, |ui| {
            ui.label(card_title("Физические размеры", p));
            ui.add_space(4.0);
            kv_row(
                ui,
                p,
                "Рабочее поле",
                &format!("{board_w_mm:.1} × {board_h_mm:.1} мм"),
            );
            kv_row(
                ui,
                p,
                "Лист (поля 10 мм)",
                &format!("{page_w_mm:.1} × {page_h_mm:.1} мм"),
            );
            kv_row(
                ui,
                p,
                &format!("PNG ({} DPI)", self.export_dpi),
                &format!("{png_w_px} × {png_h_px} px"),
            );
            if sq_px > 0.0 && sq_px < 20.0 {
                ui.add_space(2.0);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(format!(
                            "При {} DPI квадрат займёт всего {:.0} px — для микро-мишеней лучше 600–1200 DPI или SVG.",
                            self.export_dpi, sq_px
                        ))
                        .size(11.0)
                        .color(p.warn),
                    )
                    .wrap(),
                );
            }
        });

        ui.add_space(10.0);
        inspector_section_label(ui, p, "Печать и экспорт", 0);
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(muted("Разрешение PNG", p));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add_sized(
                    vec2(78.0, 22.0),
                    egui::DragValue::new(&mut self.export_dpi)
                        .range(150..=2400)
                        .suffix(" DPI"),
                );
            });
        });
        ui.add(
            egui::Label::new(caption(
                "PNG записывается с чанком pHYs для точного физического масштаба при печати.",
                p,
            ))
            .wrap(),
        );
        ui.add_space(6.0);

        ui.add_enabled_ui(target_valid, |ui| {
            ui.horizontal(|ui| {
                if secondary_button(ui, p, "Экспорт PNG…").clicked() {
                    self.export_target(cfg, false, toasts);
                }
                if secondary_button(ui, p, "Экспорт SVG…").clicked() {
                    self.export_target(cfg, true, toasts);
                }
            });
        });

        ui.add_space(12.0);
        dashed_separator(ui, p);
        ui.add_space(6.0);
        if primary_button_full(ui, p, "Перейти к Калибровке", target_valid).clicked() {
            actions.go_to_calibration = true;
        }

        actions
    }

    fn export_target(&self, cfg: &CalibrationConfig, as_svg: bool, toasts: &mut ToastManager) {
        let is_chess = cfg.chessboard.is_some();
        let ext = if as_svg { "svg" } else { "png" };
        let default_name = format!(
            "{}.{ext}",
            if is_chess { "chessboard" } else { "charuco_board" }
        );
        let Some(path) = rfd::FileDialog::new()
            .set_title(if as_svg {
                "Сохранить мишень как SVG"
            } else {
                "Сохранить мишень как PNG"
            })
            .add_filter(ext.to_uppercase(), &[ext])
            .set_file_name(&default_name)
            .save_file()
        else {
            return;
        };
        let path = path.with_extension(ext);

        let bundle = if let Some(spec) = &cfg.chessboard {
            chessboard_spec_to_bundle(spec, self.export_dpi, chessboard_page_spec(spec, PAGE_MARGIN_MM))
        } else if let Some(spec) = &cfg.charuco_board {
            charuco_spec_to_bundle(spec, self.export_dpi, charuco_page_spec(spec, PAGE_MARGIN_MM))
        } else {
            toasts.error("Мишень не выбрана", "Настройте ChArUco или шахматную доску");
            return;
        };

        match bundle {
            Ok(bundle) => {
                let write_res = if as_svg {
                    std::fs::write(&path, bundle.svg_text.as_bytes())
                } else {
                    std::fs::write(&path, &bundle.png_bytes)
                };
                match write_res {
                    Ok(()) => toasts.success(format!("Мишень сохранена: {}", path.display())),
                    Err(e) => toasts.error("Ошибка сохранения мишени", e.to_string()),
                }
            }
            Err(e) => toasts.error("Ошибка генерации мишени", e.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 5.2: PNG паттерна обязан нести pHYs (физический масштаб), иначе при печати
    /// размер квадрата «плывёт».
    #[test]
    fn rendered_png_carries_physical_scale() {
        let spec = default_charuco_spec();
        let page = charuco_page_spec(&spec, PAGE_MARGIN_MM);
        let bundle = charuco_spec_to_bundle(&spec, 300, page).expect("рендер ChArUco");
        assert_eq!(&bundle.png_bytes[1..4], b"PNG", "не PNG-сигнатура");
        assert!(
            bundle.png_bytes.windows(4).any(|w| w == b"pHYs"),
            "в PNG нет pHYs — печать потеряет физический масштаб"
        );
    }

    #[test]
    fn chessboard_png_carries_physical_scale() {
        let spec = default_chessboard_spec();
        let page = chessboard_page_spec(&spec, PAGE_MARGIN_MM);
        let bundle = chessboard_spec_to_bundle(&spec, 300, page).expect("рендер шахматки");
        assert_eq!(&bundle.png_bytes[1..4], b"PNG", "не PNG-сигнатура");
        assert!(
            bundle.png_bytes.windows(4).any(|w| w == b"pHYs"),
            "в PNG шахматки нет pHYs — печать потеряет физический масштаб"
        );
    }

    #[test]
    fn charuco_fractional_square_size_fits_page_without_f32_overflow() {
        for sq in [12.3, 15.7, 20.1, 20.3, 33.7] {
            let spec = CharucoTargetSpec::new(11, 8, sq, 0.55, DICT_6X6_100)
                .with_marker_layout(OpenCvCharuco)
                .with_border_bits(1);
            let page = charuco_page_spec(&spec, PAGE_MARGIN_MM);
            let bundle = charuco_spec_to_bundle(&spec, 150, page)
                .unwrap_or_else(|e| panic!("square_size_mm={sq} должен помещаться на лист: {e}"));
            assert!(!bundle.png_bytes.is_empty());
        }
    }
}
