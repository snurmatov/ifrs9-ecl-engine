"""Write the two-page memo from the model's own output."""
import json
from pathlib import Path

from PIL import Image as PI
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

OUT = Path(__file__).parent / "output"
h = json.loads((OUT / "headline.json").read_text())
p = lambda x, d=1: f"{x*100:.{d}f}%"
m = lambda x: f"${x/1e6:,.0f}m"
st = {str(r["stage"]): r for r in h["stages"]}
sc = {r["scenario"]: r for r in h["scenarios"]}
se = {r["test"]: r for r in h["sensitivity"]}
tr = {r["trigger"]: r for r in h["triggers"]}
bt = h["backtest"]
bm = {r["model"]: r["out_of_time_gini"] for r in h["benchmarks"]}
sat = h["satellite"]
lo, hi = se["Macro sensitivity 0.5x the industry's"]["change"], se["Macro sensitivity 1.5x the industry's"]["change"]
late, s3 = tr["Payment missed (1 to 89 days)"], tr["Stage 3"]
arrears_ecl, arrears_exp = (late["ecl"] + s3["ecl"]) / h["ecl"], (late["exposure"] + s3["exposure"]) / h["exposure"]

body = ParagraphStyle("b", fontName="Helvetica", fontSize=9.6, leading=13.3, spaceAfter=5)
head = ParagraphStyle("h", parent=body, fontName="Helvetica-Bold", fontSize=10.5, spaceBefore=6, spaceAfter=3, textColor=colors.HexColor("#1f3a5f"))
title = ParagraphStyle("t", parent=body, fontName="Helvetica-Bold", fontSize=14, leading=18, spaceAfter=2)
small = ParagraphStyle("s", parent=body, fontSize=8, leading=10.6, textColor=colors.HexColor("#555555"))
GH = '<link href="https://github.com/snurmatov/ifrs9-ecl-engine" color="#1155cc"><u>github.com/snurmatov/ifrs9-ecl-engine</u></link>'
ts = TableStyle([("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.6), ("FONT", (0, 1), (-1, -1), "Helvetica", 9),
                 ("FONT", (0, -1), (-1, -1), "Helvetica-Bold", 9),
                 ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
                 ("LINEABOVE", (0, -1), (-1, -1), 0.4, colors.black),
                 ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)])


def img(name, width):
    w, hgt = PI.open(OUT / name).size
    return Image(str(OUT / name), width=width * mm, height=width * mm * hgt / w)


rows = [["", "Exposure", "Share", "Expected credit loss", "Coverage"]]
for k, lab in (("1", "Stage 1: performing, 12-month loss"), ("2", "Stage 2: risk has risen, lifetime loss"), ("3", "Stage 3: in default (90 days past due)")):
    rows.append([lab, m(st[k]["exposure"]), p(st[k]["share_of_exposure"]), m(st[k]["ecl"]), p(st[k]["coverage"])])
rows.append(["Total", m(st["Total"]["exposure"]), "", m(st["Total"]["ecl"]), p(st["Total"]["coverage"])])
t1 = Table(rows, colWidths=[66*mm, 26*mm, 18*mm, 38*mm, 22*mm]); t1.setStyle(ts)
rate = [b["realised_loss"] / b["exposure"] for b in bt]

S = [Paragraph("Expected credit loss on a $9.5bn consumer loan book", title),
     Paragraph("Memo by Shukurullo Nurmatov, December 2026. Lending Club loans outstanding at 31 March 2019, measured with reference to IFRS 9. Not audited.", small),
     Paragraph("The question", head),
     Paragraph(
         f"What provision would a lender reporting under IFRS 9 hold against Lending Club's {h['loans']:,} outstanding loans, and how far can the "
         f"figure be trusted? I modelled the monthly chance that each loan defaults or is repaid early, staged the book, applied four unemployment "
         f"scenarios and then tested the method on two past dates against the losses that followed.", body),
     Paragraph("The answer", head),
     Paragraph(
         f"The probability-weighted expected credit loss is {m(h['ecl'])}, or {p(h['coverage'])} of the {m(h['exposure'])} outstanding. "
         f"Stage 1 holds {p(st['1']['share_of_exposure'])} of the book at coverage of {p(st['1']['coverage'])}. Stage 2 holds "
         f"{p(st['2']['share_of_exposure'])} at {p(st['2']['coverage'])}, and loans already 90 days past due make up {p(st['3']['share_of_exposure'])}.", body),
     t1, Spacer(1, 4),
     Paragraph("Evidence that the level is right", head),
     Paragraph(
         f"Run as at March 2017 with only the data available then, the model predicted {bt[0]['predicted_defaults']:,.0f} defaults over the next "
         f"12 months and {bt[0]['actual_defaults']:,} followed. As at March 2018 it predicted {bt[1]['predicted_defaults']:,.0f} against "
         f"{bt[1]['actual_defaults']:,}. On the amount of loss it reached {p(bt[0]['loss_ratio_predicted_to_realised'],0)} and "
         f"{p(bt[1]['loss_ratio_predicted_to_realised'],0)} of the outcome. Default rates on this book rose each year, and a model anchored on the "
         f"latest 12 months trails a rising trend. I scale the modelled loss on performing loans by {h['post_model_adjustment']:.2f}, the average "
         f"shortfall, which adds {m(h['ecl']-h['ecl_before_adjustment'])}.", body),
     img("chart_backtest.png", 128),
     Paragraph(
         f"Realised losses ran at {p(rate[0])} and {p(rate[1])} of balances in the two test years. My first version of this engine, which had "
         f"no back-test, put Stage 1 coverage at 4.6% and the whole provision at $478m.", body),
     PageBreak(),
     Paragraph("What drives the figure", head),
     Paragraph(
         f"Loans in arrears or default carry {p(arrears_ecl,0)} of the provision on {p(arrears_exp,0)} of the book. Those with a missed payment short of default hold "
         f"{m(tr['Payment missed (1 to 89 days)']['ecl'])} against {m(tr['Payment missed (1 to 89 days)']['exposure'])} of balances, because "
         f"{p(h['roll_rates']['one_payment_missed'],0)} of loans one payment behind and {p(h['roll_rates']['two_payments_missed'],0)} of loans two "
         f"behind go on to default. Charged-off loans recover about 9 cents in the dollar, so the loss given default is "
         f"{p(h['lgd_by_term']['36'],0)} and nearly everything depends on the probability of default.", body),
     img("chart_stage_triggers.png", 112),
     Paragraph(
         f"Early repayment matters more than the Stage 2 threshold. More than half of these loans are repaid before maturity, and a loan that has "
         f"been repaid cannot default. Leaving that out would raise the provision by {p(se['Early repayment ignored']['change'])}. Moving the "
         f"credit-score trigger for Stage 2 from 640 to 660 raises the Stage 2 share from {p(st['2']['share_of_exposure'])} to "
         f"{p(se['Score-fall trigger at 660 in place of 640']['stage2_share'])} and the provision by only "
         f"{p(se['Score-fall trigger at 660 in place of 640']['change'])}.", body),
     Paragraph("The economy", head),
     Paragraph(
         f"The loan file begins after the 2008 recession, so I took the link to the economy from the Federal Reserve's consumer loan charge-off "
         f"rate over {sat['quarters']} quarters to 2018. Each point added to unemployment over a year raises the log-odds of charge-off by "
         f"{sat['coefficients']['change_in_unemployment_4q']:.3f} in the quarter, with {sat['coefficients']['lagged_logit']:.2f} of the effect "
         f"carried forward. Unemployment follows the Federal Reserve's February 2019 supervisory paths. The weights come from the distribution of "
         f"unemployment rises since 1948: {p(h['weights']['Upside'],0)} upside, {p(h['weights']['Baseline'],0)} baseline, "
         f"{p(h['weights']['Adverse'],0)} adverse and {p(h['weights']['Severely adverse'],0)} severely adverse. The provision is "
         f"{m(sc['Baseline']['ecl_if_100pct_weight'])} in the baseline and {m(sc['Severely adverse']['ecl_if_100pct_weight'])} in the severe case; "
         f"the weighted figure is {p(h['uplift_weighted_vs_baseline'])} above the baseline.", body),
     Paragraph("Limits", head),
     Paragraph(
         f"The file is one snapshot, so cured arrears are invisible and the roll rates are steady-state estimates. I assume Lending Club's "
         f"defaults respond to the economy as bank consumer loans do; at half or one and a half times that sensitivity the provision moves by "
         f"{p(lo)} or +{p(hi)}. The "
         f"scorecard leaves out the lender's own grade and reaches a Gini of {p(bm['Scorecard (champion, no lender grade)'],0)} on loans issued in "
         f"2016 and 2017, against {p(bm['Scorecard plus sub-grade (challenger)'],0)} with the grade added. The contract rate stands in for the "
         f"effective interest rate, recoveries are assumed to arrive 12 months after default, and loss given default has no link to the economy. "
         f"Lending Club did not report under IFRS 9, and nothing here describes its actual accounts.", body),
     Paragraph(f"Data: Lending Club accepted loans 2007 to 2018 Q4 (public file); FRED series UNRATE and CORCACBS; Federal Reserve 2019 "
               f"Supervisory Scenarios. Code, tests and workings: {GH}", small)]
SimpleDocTemplate(str(OUT / "ECL_memo.pdf"), pagesize=A4, leftMargin=18*mm, rightMargin=18*mm, topMargin=14*mm, bottomMargin=12*mm,
                  title="Expected credit loss on a $9.5bn consumer loan book", author="Shukurullo Nurmatov").build(S)
print("memo written")
