import numpy as np
import pytest
from PIL import Image

from core.image.glyph_mask import (
    UpscaledGlyphMap,
    composite_glyphs,
    glyphs_missed_by_fill,
    group_glyphs,
    page_glyph_probability,
    refine_box_mask_to_glyphs,
    refine_mask_to_glyphs,
    texts_sharing_detections,
    verified_glyph_box,
    verified_glyph_boxes,
)
from utils import cancellation
from utils.exceptions import CancellationError


def _dark_predictor(calls=None):
    """Fake text model: probability 1 wherever the window is dark."""

    def predict(window_rgb):
        if calls is not None:
            calls.append(window_rgb.shape)
        return (window_rgb.mean(axis=2) < 64).astype(np.float32)

    return predict


def _box(shape, x0, y0, x1, y1):
    mask = np.zeros(shape, bool)
    mask[y0:y1, x0:x1] = True
    return mask


def test_page_probability_maps_strokes_back_on_a_large_page():
    page = np.full((3496, 2480, 3), 255, np.uint8)
    page[2000:2040, 1500:1700] = 0  # a stroke far from the origin
    calls = []

    prob = page_glyph_probability(Image.fromarray(page), _dark_predictor(calls))

    assert prob.shape == (3496, 2480)
    assert calls and all(h <= 1024 and w <= 1024 for h, w, _ in calls)
    assert prob[2020, 1600] > 0.5
    assert prob[1000, 600] < 0.5
    assert prob[1960, 1600] < 0.5


def test_page_probability_pads_a_page_smaller_than_one_window():
    page = np.full((500, 400, 3), 255, np.uint8)
    page[100:110, 50:150] = 0
    calls = []

    prob = page_glyph_probability(Image.fromarray(page), _dark_predictor(calls))

    assert calls == [(500, 400, 3)]
    assert prob.shape == (500, 400)
    assert prob[105, 100] > 0.5


def test_refine_keeps_only_dilated_glyphs_inside_the_box():
    prob = np.zeros((1200, 830), np.float32)
    prob[500:504, 300:400] = 1.0  # text inside the box
    prob[100:104, 300:400] = 1.0  # art/text outside the box
    box = _box(prob.shape, 280, 480, 420, 530)

    mask = refine_mask_to_glyphs(box, prob, radius=7)

    assert mask[502, 350]
    assert mask[496, 350]  # dilated by 7 px above the stroke
    assert not mask[490, 350]
    assert not mask[102, 350]
    assert not mask[~box].any()
    assert not mask[520, 350]  # box pixels away from glyphs are dropped


def test_refine_handles_each_region_of_a_grouped_mask_separately():
    prob = np.zeros((400, 400), np.float32)
    prob[60:64, 60:120] = 1.0  # glyphs only in the first region
    first = _box(prob.shape, 50, 50, 150, 100)
    second = _box(prob.shape, 200, 250, 350, 330)

    mask = refine_mask_to_glyphs(first | second, prob, radius=3)

    assert mask[62, 90] and not mask[90, 140]
    np.testing.assert_array_equal(mask[second], np.ones(second.sum(), bool))


def _window_predictor(calls):
    """Fake text model whose output depends on the whole window it sees, so averages
    over overlapping windows differ unless every covering window is run."""

    def predict(window_rgb):
        calls.append(window_rgb.shape)
        dark = (window_rgb.mean(axis=2) < 64).astype(np.float32)
        return 0.8 * dark + 0.2 * window_rgb.mean() / 255

    return predict


def _upscaled_page():
    page = np.full((1200, 830, 3), 255, np.uint8)
    page[300:340, 200:500] = 0
    page[900:910, 100:700] = 40
    return Image.fromarray(page)


def test_upscaled_box_probability_matches_the_whole_upscaled_page_inside_the_box():
    page = _upscaled_page()
    full_calls, box_calls = [], []
    whole = UpscaledGlyphMap(page).box_probability(
        (0, 0, 830, 1200), _window_predictor(full_calls)
    )
    box = (180, 280, 520, 360)

    prob = UpscaledGlyphMap(page).box_probability(box, _window_predictor(box_calls))

    assert prob.shape == (80, 340)
    np.testing.assert_allclose(prob, whole[280:360, 180:520], atol=1e-6)
    # The 830 px page runs at 1660 px: windows of 1024 there, and only those near the box
    assert all(h <= 1024 and w <= 1024 for h, w, _ in full_calls)
    assert 0 < len(box_calls) < len(full_calls)


def test_upscaled_box_probability_runs_each_window_once():
    calls = []
    upscaled = UpscaledGlyphMap(_upscaled_page())
    predict = _window_predictor(calls)

    upscaled.box_probability((180, 280, 520, 360), predict)
    first = len(calls)
    upscaled.box_probability((200, 300, 400, 330), predict)

    assert len(calls) == first


def test_upscaled_box_probability_finds_strokes_on_a_large_page():
    page = np.full((3496, 2480, 3), 255, np.uint8)
    page[2000:2040, 1500:1700] = 0
    calls = []

    prob = UpscaledGlyphMap(Image.fromarray(page)).box_probability(
        (1480, 1980, 1720, 2060), _dark_predictor(calls)
    )

    assert calls and all(h <= 1024 and w <= 1024 for h, w, _ in calls)
    assert prob[40, 120] > 0.5  # page (1600, 2020)
    assert prob[5, 120] < 0.5


def test_box_refine_adds_glyphs_only_the_box_probability_finds():
    prob = np.zeros((300, 300), np.float32)
    prob[100:104, 50:100] = 0.9  # found by the page map
    box_prob = np.zeros((100, 200), np.float32)  # for box (30, 80, 230, 180)
    box_prob[60:64, 120:160] = (
        0.8  # a letter only the box pass finds, at (150-190, 140)
    )
    box = _box(prob.shape, 30, 80, 230, 180)

    mask = refine_box_mask_to_glyphs(box, prob, (30, 80, 230, 180), box_prob, 3)

    assert mask[102, 75] and mask[142, 170]
    assert not mask[120, 120]
    assert not mask[~box].any()
    assert prob[142, 170] == 0  # the page map is left alone


def test_box_refine_matches_the_page_refine_when_the_box_pass_finds_nothing():
    prob = np.zeros((300, 300), np.float32)
    prob[100:104, 25:100] = 0.9  # a stroke crossing the box edge
    box = _box(prob.shape, 30, 80, 230, 180)

    mask = refine_box_mask_to_glyphs(
        box, prob, (30, 80, 230, 180), np.zeros((100, 200), np.float32), 3
    )

    np.testing.assert_array_equal(mask, refine_mask_to_glyphs(box, prob, 3))


def _composite_case():
    """Original page with art and a stroke, and an edit-model redraw of it.

    The redraw erased the stroke but drew the art 1 px off and its paper 6 levels darker.
    """
    before = np.full((200, 300, 3), 255, np.uint8)
    before[60:100, 40:42] = 30  # art line crossing the box
    before[78:82, 100:200] = 0  # text stroke
    after = np.full_like(before, 249)
    after[60:100, 41:43] = 30
    prob = np.zeros((200, 300), np.float32)
    prob[78:82, 100:200] = 1.0
    return before, after, _box((200, 300), 30, 60, 230, 100), prob


def test_composite_keeps_original_art_and_replaces_glyphs_matched_to_paper():
    before, after, box, prob = _composite_case()

    out = composite_glyphs(before, after, box, prob, radius=6)

    np.testing.assert_array_equal(out[60:100, 30:60], before[60:100, 30:60])
    np.testing.assert_array_equal(out[~box], before[~box])
    # The stroke is gone and the redrawn paper takes the original's tone, so no
    # letter-shaped ghost is left; the misplaced art line doesn't skew the match
    assert (out[76:84, 100:200] >= 254).all()


def test_composite_feathers_the_edge_of_the_dilated_glyphs():
    before, after, box, prob = _composite_case()
    after[:] = 128  # a redraw so far off that tone matching ignores it

    out = composite_glyphs(before, after, box, prob, radius=6)

    column = out[70:90, 150, 0].astype(int)
    assert column[8:12].tolist() == [128] * 4  # the glyph core is fully redrawn
    edge = out[73, 150, 0]  # 5 px out from the stroke, inside the 6 px dilation
    assert 128 < edge < 255


def test_composite_takes_the_whole_box_when_no_glyph_is_found():
    before, after, box, _ = _composite_case()

    out = composite_glyphs(before, after, box, np.zeros((200, 300), np.float32), 6)

    np.testing.assert_array_equal(out[box], after[box])
    np.testing.assert_array_equal(out[~box], before[~box])


def test_composite_uses_box_probability_per_component_without_mutating_page_prob():
    before, after, box_a, prob = _composite_case()
    # Second component far away with a stroke only the 2x box pass detects
    before[150:154, 100:180] = 0
    box_b = _box((200, 300), 80, 130, 200, 180)
    combined = box_a | box_b
    seen_boxes = []

    def box_probability(box):
        seen_boxes.append(box)
        x0, y0, x1, y1 = box
        bp = np.zeros((y1 - y0, x1 - x0), np.float32)
        if y0 >= 120:
            bp[150 - y0 : 154 - y0, 100 - x0 : 180 - x0] = 0.9
        return bp

    out = composite_glyphs(
        before, after, combined, prob, radius=6, box_probability=box_probability
    )

    assert seen_boxes == [(30, 60, 230, 100), (80, 130, 200, 180)]
    assert (out[76:84, 100:200] >= 254).all()
    assert (out[148:156, 100:180] >= 254).all()
    np.testing.assert_array_equal(out[60:100, 30:60], before[60:100, 30:60])
    np.testing.assert_array_equal(out[130:142, 80:200], before[130:142, 80:200])
    assert prob[152, 140] == 0.0  # page map untouched


def test_composite_matches_page_composite_when_box_probability_finds_nothing():
    before, after, box, prob = _composite_case()

    base = composite_glyphs(before, after, box, prob, radius=6)
    with_zeros = composite_glyphs(
        before,
        after,
        box,
        prob,
        radius=6,
        box_probability=lambda b: np.zeros((b[3] - b[1], b[2] - b[0]), np.float32),
    )
    with_none = composite_glyphs(
        before, after, box, prob, radius=6, box_probability=lambda _b: None
    )

    np.testing.assert_array_equal(with_zeros, base)
    np.testing.assert_array_equal(with_none, base)


def test_refine_low_threshold_adds_faint_parts_connected_to_glyphs():
    prob = np.zeros((300, 300), np.float32)
    prob[100:104, 50:100] = 0.9  # confident stroke
    prob[100:104, 100:140] = 0.3  # its faint outline tail
    prob[200:204, 50:100] = 0.3  # faint marks with no confident part
    box = _box(prob.shape, 30, 80, 250, 230)

    strict = refine_mask_to_glyphs(box, prob, radius=3)
    loose = refine_mask_to_glyphs(box, prob, radius=3, low_threshold=0.15)

    assert not strict[102, 130] and loose[102, 130]
    assert not loose[202, 75]


def test_refine_spill_mask_clears_edge_glyph_outline_without_taking_outside_art():
    prob = np.zeros((300, 300), np.float32)
    prob[100:106, 50:100] = 0.9  # glyph touching the top edge (y=100) of the tight box
    prob[97:99, 180:200] = 0.9  # unrelated mark 1 px outside the box, inside spill_mask
    box = _box(prob.shape, 40, 100, 220, 160)
    spill = _box(prob.shape, 36, 96, 224, 164)

    mask = refine_mask_to_glyphs(box, prob, radius=7, spill_mask=spill)

    assert mask[97, 75]  # edge glyph dilates 3 px past box into spill_mask
    assert not mask[95, 75]  # capped to spill_mask
    assert not mask[98, 190]  # unrelated outside mark is not selected

    # Whole-box fallback (no glyphs inside box) stays strictly inside box, ignoring spill
    empty = refine_mask_to_glyphs(box, np.zeros_like(prob), radius=7, spill_mask=spill)
    np.testing.assert_array_equal(empty, box)


def _letters(shape=(830, 830)):
    glyph = np.zeros(shape, bool)
    glyph[100:140, 100:130] = True  # three 30x40 letters with 10 px gaps
    glyph[100:140, 140:170] = True
    glyph[100:140, 180:210] = True
    glyph[100:140, 600:630] = True  # a letter far from the others
    glyph[400:402, 400:402] = True  # a speck
    return glyph


def test_group_glyphs_merges_nearby_letters_and_drops_specks():
    groups = group_glyphs(_letters())

    assert sorted(g.box for g in groups) == [(100, 100, 210, 140), (600, 100, 630, 140)]
    (word,) = [g for g in groups if g.box[0] == 100]
    assert sorted(word.components) == [
        (100, 100, 130, 140),
        (140, 100, 170, 140),
        (180, 100, 210, 140),
    ]


def test_group_glyphs_sizes_long_strokes_by_their_width():
    glyph = np.zeros((830, 830), bool)
    glyph[100:104, 100:500] = True  # a long thin line
    glyph[124:164, 300:330] = True  # a letter 20 px below it

    # Measured by its 400 px length, the line would swallow the letter
    assert len(group_glyphs(glyph)) == 2


def test_group_glyphs_scales_the_minimum_area_with_the_page():
    small = np.zeros((830, 830), bool)
    small[100:113, 100:113] = True  # 169 px: a small letter at the reference scale
    large = np.zeros((1660, 1660), bool)
    large[100:113, 100:113] = True  # the same pixels are a speck on a page twice as big

    assert len(group_glyphs(small)) == 1
    assert group_glyphs(large) == []


def test_verified_box_keeps_only_components_inside_a_detection():
    glyph = _letters()
    glyph[100:140, 220:300] = True  # a solid bar right after the word
    (word,) = [g for g in group_glyphs(glyph) if g.box[0] == 100]

    assert word.box == (100, 100, 300, 140)
    assert verified_glyph_box(word, [(95, 95, 212, 145)]) == (100, 100, 210, 140)
    assert verified_glyph_box(word, [(400, 95, 500, 145)]) is None
    assert verified_glyph_box(word, []) is None


def test_verified_glyph_boxes_splits_sparse_diagonal_group_along_disjoint_detections():
    from core.image.glyph_mask import GlyphGroup

    # Mirrors manhwa/605316266 diagonal shout: one chained GlyphGroup whose letters
    # are covered by three disjoint RF-DETR detections (sum of sub-box areas << outer box).
    comps = [
        (289, 2226, 630, 2529),
        (383, 2715, 687, 2897),
        (649, 3169, 956, 3338),
        (941, 3544, 1242, 3725),
        (1172, 3733, 1419, 3903),
        (1241, 3864, 1700, 4383),
    ]
    group = GlyphGroup((289, 2226, 1700, 4383), comps)
    detections = [
        (271, 2199, 710, 2916),
        (639, 3162, 1262, 3737),
        (1165, 3726, 1708, 4383),
    ]

    assert sorted(verified_glyph_boxes(group, detections)) == sorted(
        [
            (289, 2226, 687, 2897),
            (649, 3169, 1242, 3725),
            (1172, 3733, 1700, 4383),
        ]
    )


def test_verified_glyph_boxes_keeps_straight_word_intact_even_with_two_half_detections():
    from core.image.glyph_mask import GlyphGroup

    # Normal horizontal word where two non-overlapping detections split left/right halves:
    # sub-box areas cover ~90% of the outer box, so it must stay as one box.
    comps = [
        (100, 100, 130, 140),
        (140, 100, 170, 140),
        (185, 100, 215, 140),
        (225, 100, 255, 140),
    ]
    group = GlyphGroup((100, 100, 255, 140), comps)
    detections = [(95, 95, 175, 145), (180, 95, 260, 145)]

    assert verified_glyph_boxes(group, detections) == [(100, 100, 255, 140)]


def test_boxes_inside_one_detection_form_one_text():
    words = [
        (100, 100, 160, 140),  # "MY"
        (180, 100, 300, 140),  # "VOICE", both on the line one detection covers
        (100, 160, 200, 200),  # the next line, linked to "VOICE" by a second detection
        (600, 100, 660, 140),  # a word no shared detection reaches
    ]
    detections = [(95, 95, 305, 145), (95, 95, 305, 205), (590, 90, 670, 150)]

    assert sorted(texts_sharing_detections(words, detections)) == [[0, 1, 2], [3]]


def test_a_box_mostly_outside_a_detection_stays_apart():
    words = [(100, 100, 160, 140), (180, 100, 300, 140)]

    # The detection holds all of the first word but only a sliver of the second
    assert sorted(texts_sharing_detections(words, [(95, 95, 200, 145)])) == [[0], [1]]


@pytest.fixture
def cancel_on_first_window():
    """A predictor that cancels the run during its first window; returns its calls."""
    manager = cancellation.CancellationManager()
    cancellation.activate(manager)
    calls = []

    def predict(window):
        calls.append(window.shape)
        manager.cancel()
        return np.zeros(window.shape[:2], np.float32)

    yield predict, calls
    cancellation.activate(cancellation.CancellationManager())


def test_cancelling_stops_the_page_map_between_windows(cancel_on_first_window):
    predict, calls = cancel_on_first_window
    page = Image.new("RGB", (830, 2000), "white")  # three windows tall

    with pytest.raises(CancellationError):
        page_glyph_probability(page, predict)

    assert len(calls) == 1


def test_cancelling_stops_the_upscaled_pass_between_windows(cancel_on_first_window):
    predict, calls = cancel_on_first_window
    upscaled = UpscaledGlyphMap(Image.new("RGB", (830, 830), "white"))

    with pytest.raises(CancellationError):
        upscaled.box_probability((0, 0, 830, 830), predict)  # four windows at 2x

    assert len(calls) == 1


def test_expand_mask_through_white_halo_clears_thick_outline_over_art():
    from core.image.glyph_mask import expand_mask_through_white_halo

    # Toned/colored art background with a blue stroke ringed by a 20 px white outline;
    # the initial 12 px dilated glyph mask stops inside the white outline.
    rgb = np.full((200, 240, 3), (165, 145, 150), dtype=np.uint8)
    rgb[75:125, 75:165] = (255, 255, 255)  # thick white outline (20 px around core)
    rgb[95:105, 95:145] = (0, 50, 250)  # blue letter core
    base_mask = np.zeros((200, 240), dtype=bool)
    base_mask[83:117, 83:157] = True  # stops 8 px short of the white outline's edge

    expanded = expand_mask_through_white_halo(rgb, base_mask, radius=12)

    assert expanded[76, 120]  # absorbed white outline
    assert expanded[74, 120]  # cleared outer AA edge
    assert not expanded[60, 120]  # surrounding art stays untouched


def test_expand_mask_through_white_halo_leaves_plain_white_paper_alone():
    from core.image.glyph_mask import expand_mask_through_white_halo

    # Black stroke on plain white paper with a thin black art line 14 px away
    rgb = np.full((200, 240, 3), 255, dtype=np.uint8)
    rgb[95:105, 95:145] = 10  # black letter
    rgb[72:75, 40:200] = 10  # nearby thin art line
    base_mask = np.zeros((200, 240), dtype=bool)
    base_mask[88:112, 88:152] = True

    expanded = expand_mask_through_white_halo(rgb, base_mask, radius=12)

    np.testing.assert_array_equal(expanded, base_mask)


def test_glyphs_missed_by_fill_recovers_small_seam_sliced_tail_without_taking_specks():
    region = np.zeros((200, 200), dtype=bool)
    region[100:, :] = True
    filled = region.copy()
    filled[100:110, 95:105] = False  # seam notch where contour fill indented
    filled[150:153, 150:153] = False  # uncovered region around standalone speck
    filled[140:142, 40:41] = False  # 2 px uncovered fringe on otherwise-covered letter
    measure_region = np.zeros_like(region)
    measure_region[:100, 80:120] = True  # conjoined neighbor side across the seam

    prob = np.zeros((200, 200), dtype=np.float32)
    prob[80:103, 98:102] = 1.0  # 92 px letter, only 12 px inside region (< ~18.6 px)
    prob[150:153, 150:153] = 1.0  # 9 px standalone speck
    prob[50:60, 50:60] = 1.0  # 100 px letter completely outside region
    prob[140:150, 40:50] = 1.0  # 100 px letter covered except 2 px fringe

    # Non-conjoined default ignores exterior pixels so border false positives stay out
    assert not glyphs_missed_by_fill(prob, region, filled, (800, 1150)).any()

    recovered = glyphs_missed_by_fill(
        prob, region, filled, (800, 1150), measure_region=measure_region
    )

    assert recovered[101, 100]
    assert not recovered[~region].any()
    assert not recovered[151, 151]
    assert not recovered[100:115, 45:65].any()
    assert not recovered[141, 40]


def test_glyphs_missed_by_fill_dilates_only_in_region_pixels():
    region = np.zeros((200, 200), dtype=bool)
    region[100:, :] = True
    filled = region.copy()
    filled[100:110, 95:130] = False
    measure_region = np.zeros_like(region)
    measure_region[:100, 90:135] = True

    prob = np.zeros((200, 200), dtype=np.float32)
    prob[85:103, 100:103] = (
        1.0  # leg crossing into region (9 px in region, 54 px total)
    )
    prob[85:88, 100:124] = 1.0  # top bridge inside measure_region
    prob[85:98, 121:124] = 1.0  # other leg stopping 3 px above region (< 7 px radius)

    recovered = glyphs_missed_by_fill(
        prob, region, filled, (800, 1150), measure_region=measure_region
    )

    assert recovered[101, 101]
    assert not recovered[100, 122]
