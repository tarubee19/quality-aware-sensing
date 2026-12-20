"""Build docs/slides.pptx and docs/RESEARCH_REPORT.html. python experiments/make_docs.py"""
import datetime, pathlib
import markdown
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

NAVY, GREY, PALE = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0x55, 0x55, 0x55), RGBColor(0xE8, 0xEE, 0xF6)
F = "results/figures/"
P = Presentation(); P.slide_width = Inches(13.333); P.slide_height = Inches(7.5)


def text(s, x, y, w, h, lines, size=18, color=GREY, bold=False, align=None):
    tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame; tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line; p.font.size = Pt(size); p.font.color.rgb = color; p.font.bold = bold; p.space_after = Pt(10)
        if align is not None: p.alignment = align


def slide(title):
    s = P.slides.add_slide(P.slide_layouts[6])
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, P.slide_width, Inches(0.12)); bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    text(s, 0.6, 0.35, 12.1, 0.8, [title], 28, NAVY, True)
    return s


def picture(s, path, x, y, w, h):
    iw, ih = Image.open(path).size; sc = min(w / iw, h / ih)
    s.shapes.add_picture(path, Inches(x + (w - iw * sc) / 2), Inches(y), width=Inches(iw * sc), height=Inches(ih * sc))


def table(s, x, y, widths, rows, size=15, bold_row=None):
    t = s.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)), Inches(0.42 * len(rows))).table
    for j, w in enumerate(widths): t.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j); c.fill.solid(); c.fill.fore_color.rgb = NAVY if i == 0 else (PALE if i == bold_row else RGBColor(255, 255, 255))
            p = c.text_frame.paragraphs[0]; p.text = v; p.font.size = Pt(size)
            p.font.color.rgb = RGBColor(255, 255, 255) if i == 0 else GREY; p.font.bold = i == 0 or i == bold_row


def box(s, x, y, w, h, label):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.fill.solid(); b.fill.fore_color.rgb = PALE; b.line.color.rgb = NAVY
    tf = b.text_frame; tf.word_wrap = True
    for i, line in enumerate(label.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.text = line; p.alignment = PP_ALIGN.CENTER
        p.font.size = Pt(14); p.font.color.rgb = NAVY; p.font.bold = i == 0


def arrow(s, x1, y1, x2, y2):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)); c.line.color.rgb = NAVY; c.line.width = Pt(1.75)
    ln = c.line._get_or_add_ln(); end = ln.makeelement(qn("a:tailEnd"), {"type": "triangle"}); ln.append(end)


s = slide("Heart-rate estimation from wearable PPG")
text(s, 0.6, 1.4, 6.0, 5.5, ["Wearables estimate heart rate from an optical pulse signal (PPG).",
                             "Movement and poor skin contact corrupt it, differently at each body site.",
                             "Sensors at several sites might compensate for one another, at the cost of more hardware.",
                             "Multi-site PPG dataset: earring, ring, watch and necklace recorded in daily life.",
                             "Independent reproduction and participant-level evaluation. Research use only."], 20)
picture(s, F + "example_synchronized_window.png", 6.9, 1.3, 5.9, 5.9)

s = slide("Motivation and research question")
text(s, 0.9, 1.6, 11.5, 1.5, ["Does combining multiple wearable PPG locations give a reliable heart-rate advantage over the strongest individual sensor, and does quality supervision improve fusion?"], 24, NAVY, True)
text(s, 0.9, 3.4, 11.5, 3.5, ["The dataset paper found no clear gain from simple four-site early fusion and named quality-aware fusion as future work.",
                             "The earring alone is by far the strongest site: 2.03 bpm, against 5.27 (ring), 7.80 (watch) and 8.59 (necklace); ResNet1D, one seed.",
                             "A fair answer needs a strong single-site baseline and a participant-level comparison."], 20)

s = slide("Dataset and methodology")
table(s, 0.6, 1.4, [2.6, 4.4], [["Item", "Design"], ["Participants", "20"], ["Sites", "earring, ring, watch, necklace"], ["Reference", "chest ECG (never a model input)"],
                              ["Input", "green PPG, 25 Hz, 8 s windows"], ["Aligned data", "105.6 h (paper reports 190.95 h)"], ["Evaluation", "participant-grouped 5-fold"],
                              ["Test windows", "190,033, same for all models"], ["Repetition", "3 seeds, main models"], ["Statistics", "paired participant bootstrap"]])
picture(s, F + "dataset_overview.png", 7.8, 2.2, 5.2, 4.0)

s = slide("Models and gated fusion architecture")
text(s, 0.6, 1.3, 12, 0.5, ["Single-site ResNet1D and DeepConvLSTM; early, late, fixed and gated multi-site fusion."], 18)
for i, name in enumerate(["Earring", "Ring", "Watch", "Necklace"]):
    y = 2.2 + i * 1.05
    box(s, 0.6, y, 1.9, 0.75, name + "\nPPG"); box(s, 3.2, y, 2.3, 0.75, "Encoder\nper site"); arrow(s, 2.5, y + 0.375, 3.2, y + 0.375); arrow(s, 5.5, y + 0.375, 6.3, 3.95)
box(s, 6.3, 3.4, 2.4, 1.1, "Gate\nmasked softmax weights"); box(s, 9.2, 3.4, 1.9, 1.1, "Weighted\nembedding sum"); box(s, 11.5, 3.4, 1.4, 1.1, "Heart\nrate")
arrow(s, 8.7, 3.95, 9.2, 3.95); arrow(s, 11.1, 3.95, 11.5, 3.95)
group = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(3.05), Inches(2.07), Inches(2.6), Inches(4.16)); group.fill.background(); group.line.color.rgb = NAVY; group.line.width = Pt(1); group.shadow.inherit = False
arrow(s, 5.65, 2.15, 10.15, 3.4); text(s, 7.4, 2.15, 4.6, 0.4, ["site embeddings, weighted and summed"], 13, NAVY)
text(s, 0.6, 6.5, 12.1, 0.8, ["Quality supervision: an auxiliary per-site loss during training (label: FFT heart rate within 5 bpm of ECG). The ablation removes it."], 16)

s = slide("Key experimental results")
table(s, 0.6, 1.35, [4.6, 1.2, 1.3], [["Model (mean of 3 seeds)", "MAE", "RMSE"], ["Earring, ResNet1D", "2.005", "3.90"], ["Earring, DeepConvLSTM", "1.875", "3.88"],
                                    ["4 sites, DeepConvLSTM fusion", "1.804", "3.54"], ["4 sites, quality-supervised gate", "1.833", "3.37"],
                                    ["4 sites, gate without supervision", "1.908", "3.49"], ["4 sites + accel, quality + motion gate", "1.832", "3.35"]], bold_row=3)
text(s, 0.6, 4.6, 7.0, 2.6, ["DeepConvLSTM fusion has the lowest MAE.", "Supervised gate improves on its ablation in MAE and RMSE.",
                            "A stronger earring model closes much of the gap to fusion.", "MAE and RMSE in bpm; lower is better."], 17)
picture(s, F + "final_mae_by_model.png", 8.0, 1.9, 5.1, 4.2)

s = slide("Participant-level findings and interpretation")
table(s, 0.6, 1.35, [5.2, 3.6, 1.8], [["Paired comparison", "MAE difference, bpm (95% CI)", "Better"],
                                    ["DeepConvLSTM fusion vs DeepConvLSTM earring", "-0.036 (-0.110, +0.045)", "12/20"],
                                    ["Supervised gate vs gate without supervision", "-0.070 (-0.125, -0.024)", "16/20"],
                                    ["DeepConvLSTM fusion vs ResNet1D earring", "-0.198 (-0.331, -0.081)", "15/20"]])
text(s, 0.6, 3.5, 12.1, 3.6, ["Fusion: encouraging but statistically inconclusive; per-seed difference +0.030 to -0.084.",
                             "Quality supervision: a modest positive result, clear on one seed and weaker on two.",
                             "The third comparison changes encoder and sensor count together.",
                             "Benefit varies between participants, so average error alone is not enough.",
                             "20 participants; DeepConvLSTM fusion was still improving at the epoch limit in 11 of 15 runs."], 19)

s = slide("Future research directions")
text(s, 0.9, 1.5, 11.5, 5.5, ["When does fusion help? Participant- and condition-level analysis.",
                             "Would longer training, chosen on validation data, change the fusion margin?",
                             "Leave-one-subject-out evaluation, matching the dataset paper.",
                             "Retraining per sensor subset, especially earring plus ring.",
                             "Signal-quality annotations independent of a heart-rate estimator.",
                             "Input-duration experiments with properly re-windowed data."], 22)

c = P.core_properties; c.title = "Multi-site PPG heart-rate fusion: reproduction and evaluation"; c.author = c.last_modified_by = c.comments = ""
c.created = c.modified = datetime.datetime(2026, 12, 20)
P.save("docs/slides.pptx")

body = markdown.markdown(pathlib.Path("docs/RESEARCH_REPORT.md").read_text(encoding="utf-8"), extensions=["tables"])
css = ("body{font-family:Segoe UI,Arial;font-size:11pt;margin:30px;line-height:1.4}h1,h2,h3{color:#1f3a5f}h2{border-bottom:1px solid #ccd;padding-bottom:3px}"
       "h2,h3,h4{break-after:avoid}table{border-collapse:collapse;margin:8px 0}tr{break-inside:avoid}td,th{border:1px solid #999;padding:3px 6px;font-size:10pt}"
       "th{background:#e8eef6}code{font-size:9.5pt}img{max-width:92%;max-height:500px}p:has(img){break-inside:avoid}")
pathlib.Path("docs/RESEARCH_REPORT.html").write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Multi-site PPG heart-rate fusion</title><style>{css}</style></head><body>{body}</body></html>", encoding="utf-8")
