"""Render a three-page, vector PDF from the frozen 14B training and evaluation records."""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

C = {
    "ink": "#172B45", "muted": "#5B6B7F", "paper": "#F5F7FA", "grid": "#DFE5EC",
    "base": "#78869A", "sft": "#356AC3", "grpo": "#118579", "bad": "#CB613B",
    "blue_tint": "#EEF3FC", "green_tint": "#EAF6F2", "orange_tint": "#FCF1EB",
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": C["ink"],
    "axes.labelcolor": C["muted"], "xtick.color": C["muted"], "ytick.color": C["muted"],
    "axes.edgecolor": C["grid"], "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.facecolor": C["paper"], "mathtext.fontset": "dejavusans",
})


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def text(fig, x, y, value, size=10, color=None, weight="normal", **kwargs):
    return fig.text(x, y, value, fontsize=size, color=color or C["ink"], weight=weight,
                    va="center", **kwargs)


def panel(fig, x, y, w, h, face="white", edge=None, radius=.012):
    patch = FancyBboxPatch((x, y), w, h, transform=fig.transFigure,
                          boxstyle=f"round,pad=0,rounding_size={radius}",
                          linewidth=.8, edgecolor=edge or C["grid"], facecolor=face, zorder=-2)
    fig.patches.append(patch)
    return patch


def arrow(fig, start, end, color=None, scale=12):
    patch = FancyArrowPatch(start, end, transform=fig.transFigure, arrowstyle="-|>",
                            mutation_scale=scale, color=color or C["muted"], linewidth=1.2)
    fig.patches.append(patch)


def node(fig, x, y, w, label, tint, color, h=.075, size=9.2):
    panel(fig, x, y, w, h, tint, edge=tint, radius=.008)
    text(fig, x+w/2, y+h/2, label, size, color, "bold", ha="center", linespacing=1.35)


def base_page(number, title, subtitle):
    fig = plt.figure(figsize=(11.69, 8.27), facecolor=C["paper"])
    text(fig, .055, .952, "QWEN3–14B  /  POST-TRAINING STUDY", 8.2, C["muted"], "bold")
    text(fig, .055, .898, title, 24, weight="bold")
    text(fig, .055, .853, subtitle, 10, C["muted"])
    text(fig, .945, .952, f"0{number} / 03", 9, C["muted"], "bold", ha="right")
    text(fig, .945, .035, "13 DEC 2026  •  MEASURED RUNS", 7.4, C["muted"], ha="right")
    return fig


def axes_style(ax, xlabel, ylabel):
    ax.set_facecolor("white")
    ax.set_xlabel(xlabel, fontsize=9, labelpad=5)
    ax.set_ylabel(ylabel, fontsize=9, labelpad=5)
    ax.tick_params(labelsize=8, length=3)
    ax.grid(axis="y", color=C["grid"], linewidth=.65, zorder=0)
    ax.set_axisbelow(True)


def setup_page(data):
    fig = base_page(1, "Two setups, one sequential pipeline",
                    "Pretrained Qwen3-14B → Number Cookbook SFT → synthetic-task GRPO; original model retained as a reference.")
    panel(fig, .055, .478, .54, .325)
    panel(fig, .620, .478, .325, .325)
    panel(fig, .055, .130, .54, .325)
    panel(fig, .620, .130, .325, .325)

    text(fig, .075, .774, "A  /  SUPERVISED NUMERACY", 12.5, C["sft"], "bold")
    text(fig, .075, .738, "Initialize a rank-128 LoRA adapter on the pretrained base.", 9.2, C["muted"])
    positions = [.075, .255, .435]
    labels = ["Number Cookbook\n1,024 Q/A examples", "Gold-answer tokens\nteacher forcing", "LoRA updates\nbase stays frozen"]
    for x, label in zip(positions, labels, strict=True):
        node(fig, x, .632, .14, label, C["blue_tint"], C["sft"])
    for x in positions[:-1]:
        arrow(fig, (x+.141, .670), (x+.177, .670), C["sft"])
    text(fig, .075, .600, "AdamW  •  LR 2×10⁻⁵  •  batch 2 × accumulation 8 = 16  •  BF16", 9.2)
    text(fig, .075, .568, "LoRA α=32, dropout=0.1  •  7 warmup steps, then constant LR", 9.2)
    node(fig, .075, .497, .500, "Export epoch 4 / step 256: lowest validation NLL", C["blue_tint"], C["sft"], h=.043)

    text(fig, .640, .774, "SFT loss & selection", 12, weight="bold")
    text(fig, .640, .720,
         r"$\mathcal{L}_{\rm SFT}=-\frac{1}{N}\sum_{t\in\mathrm{answer+EOS}}\log\pi_\theta(y_t\mid x,y_{<t})$", 13)
    text(fig, .640, .661, "Prompt tokens are masked; thinking is disabled.\nN is the number of supervised target tokens.",
         9.1, C["muted"], linespacing=1.6)
    text(fig, .640, .598, "Validation: 128 held-out arithmetic examples.\nTraining probe: 256 fixed examples; once per epoch.",
         9.1, linespacing=1.6)
    text(fig, .640, .529, "10 full epochs recorded; later validation worsened.\nSelected adapter is epoch 4, not the last checkpoint.",
         9.1, linespacing=1.6)

    text(fig, .075, .426, "B  /  SYMBOLIC-REGRESSION GRPO", 12.5, C["grpo"], "bold")
    text(fig, .075, .391, "Continue the SFT adapter; sample from 270 synthetic equation tasks.", 9.2, C["muted"])
    positions = [.075, .205, .335, .465]
    labels = ["Numeric matrix\n144 fitting rows", "Sample 8\nexpressions", "Fit on 144 rows\nScore on 48 rows", "GRPO update\nLoRA only"]
    for x, label in zip(positions, labels, strict=True):
        node(fig, x, .302, .11, label, C["green_tint"], C["grpo"], h=.066, size=8.6)
    for x in positions[:-1]:
        arrow(fig, (x+.111, .335), (x+.129, .335), C["grpo"], scale=10)
    arrow(fig, (.520, .299), (.520, .282), C["grpo"], scale=8)
    arrow(fig, (.520, .282), (.260, .282), C["grpo"], scale=8)
    arrow(fig, (.260, .282), (.260, .300), C["grpo"], scale=8)
    text(fig, .075, .257, "4 tasks × 8 samples per fresh round → 4 optimizer updates → new rollouts", 8.9)
    text(fig, .075, .225, "AdamW  •  LR 5×10⁻⁶  •  batch 1 × accumulation 8 = 8  •  dropout off", 8.9)
    text(fig, .075, .197, "Thinking on  •  prompt cap 24,576 / completion cap 8,192 tokens", 9.0)
    node(fig, .075, .144, .500, "Select step 32 on 6 separate synthetic validation tasks", C["green_tint"], C["grpo"], h=.035, size=9)

    text(fig, .640, .426, "GRPO loss & reward", 12, weight="bold")
    text(fig, .640, .388,
         r"$\ell_{it}=\min\!\left(\rho_{it}A_i,\mathrm{clip}(\rho_{it},0.8,1.2)A_i\right)$", 10.7)
    text(fig, .640, .354, r"$\mathcal{L}_{\rm GRPO}=-\mathrm{mean}_i\,\mathrm{mean}_{t\in i}\,\ell_{it}$", 12)
    text(fig, .640, .309, "ρ = current / old token probability.\nA = reward standardized within each group of 8.", 8.8,
         C["muted"], linespacing=1.6)
    text(fig, .640, .260, r"$R=\max\!\left(0,\frac{1}{1+\mathrm{NMSE}_{\rm valid}}-0.001K\right)$", 12)
    text(fig, .640, .218, "K = expression-tree nodes; invalid formulas score 0.\nNMSE = reward-row MSE / fitting-target variance¹.",
         8.8, linespacing=1.6)
    text(fig, .640, .163, "Clipping ε=0.2  •  KL β=0  •  no entropy bonus", 9.1, C["grpo"], "bold")

    text(fig, .055, .091, "Separate application evaluation: freeze weights → 8 formulas/task → validation selection → all test rows.", 10, weight="bold")
    text(fig, .055, .063, "Constants c0…c5 fit only on visible fitting rows. Real application data never enter GRPO updates or checkpoint selection.", 8.6, C["muted"])
    text(fig, .055, .035, "¹ Normalized variance floor: 10⁻¹². Sources: S1, S2, G1, G2 (sources.json).", 7.4, C["muted"])
    return fig


def curves_page(data):
    fig = base_page(2, "Training curves and stopping evidence",
                    "Measured checkpoints and logged updates; the evidence supports selection, with different limits for each stage.")
    specs = [(.08,.585,.37,.195),(.565,.585,.37,.195),(.08,.275,.37,.195),(.565,.275,.37,.195)]
    headings = ["A  SFT · fixed-set token loss", "B  GRPO · policy optimization loss",
                "C  GRPO · fresh-rollout training reward", "D  GRPO · fixed checkpoint validation"]
    for (x,y,_w,h), title in zip(specs, headings, strict=True):
        text(fig, x, y+h+.028, title, 11, weight="bold")
    axes = [fig.add_axes(spec) for spec in specs]
    epochs = np.array([r["epoch"] for r in data["sft_monitor"]])
    probe = np.array([r["train_probe_loss"] for r in data["sft_monitor"]])
    val = np.array([r["validation_loss"] for r in data["sft_monitor"]])
    ax=axes[0]
    axes_style(ax, "Completed SFT epoch", "Token NLL ↓")
    ax.axvspan(4,10,color=C["bad"],alpha=.05,zorder=0)
    ax.plot(epochs,probe,"o-",color=C["base"],lw=1.6,ms=3.5,label="Train probe (256)")
    ax.plot(epochs,val,"o-",color=C["sft"],lw=2,ms=3.5,label="Validation (128)")
    ax.axvline(4,color=C["sft"],ls="--",lw=1)
    ax.scatter([4],[val[4]],s=65,color=C["sft"],edgecolor="white",zorder=4)
    ax.annotate("Selected: epoch 4\nNLL 0.3586",xy=(4,val[4]),xytext=(5.1,.64),fontsize=8.4,
                color=C["sft"],arrowprops={"arrowstyle":"-","color":C["sft"],"lw":.8})
    ax.set(xlim=(-.15,10.2),ylim=(0,1.03),xticks=[0,2,4,6,8,10])
    ax.legend(loc="upper right",fontsize=7.4,frameon=False)
    text(fig,.08,.530,"Later validation rises while the fixed training-probe loss falls.",8.5,C["muted"])

    steps=np.array([r["step"] for r in data["grpo_steps"] if "loss" in r])
    losses=np.array([r["loss"] for r in data["grpo_steps"] if "loss" in r])
    ax=axes[1]
    axes_style(ax,"GRPO optimizer step","Clipped policy loss")
    ax.axhline(0,color=C["base"],lw=.8)
    ax.plot(steps,losses,color=C["grpo"],alpha=.35,lw=.85,label="Logged step loss")
    ax.plot(steps[3:],np.convolve(losses,np.ones(4)/4,mode="valid"),color=C["grpo"],lw=1.8,label="4-step moving mean")
    ax.axvline(32,color=C["grpo"],ls="--",lw=1)
    ax.set(xlim=(0,54),ylim=(-.61,.65),xticks=[0,16,32,52])
    ax.legend(loc="upper left",fontsize=7.4,frameon=False)
    text(fig,.565,.530,"Signed policy objective, not regression error; oscillation is expected.",8.5,C["muted"])

    rounds=[r for r in data["grpo_steps"] if "reward" in r]
    ax=axes[2]
    axes_style(ax,"Policy step at fresh rollout","Mean training reward ↑")
    ax.plot([r["step"]-1 for r in rounds],[r["reward"] for r in rounds],"o-",color=C["base"],lw=1.2,ms=4)
    ax.set(xlim=(-1,50),ylim=(0,.40),xticks=[0,16,32,48])
    ax.text(.03,.94,"13 rounds · 52 distinct tasks",transform=ax.transAxes,va="top",fontsize=8.3,color=C["muted"])
    text(fig,.08,.205,"Tasks change each round; this curve cannot establish convergence.",8.5,C["muted"])

    ax=axes[3]
    checks=data["grpo_validation"]
    vx=[r["step"] for r in checks]
    vy=[r["mean_all8_valid_reward"] for r in checks]
    axes_style(ax,"GRPO optimizer step","Mean validation reward ↑")
    ax.plot(vx,vy,"o--",color=C["grpo"],lw=1.5,ms=5)
    ax.scatter([32],[vy[1]],s=90,color=C["grpo"],edgecolor="white",zorder=4)
    for x,y in zip(vx,vy,strict=True):
        ax.annotate(f"{y:.4f}",(x,y),xytext=(0,9),textcoords="offset points",ha="center",fontsize=8.3,
                    weight="bold" if x==32 else "normal",color=C["grpo"])
    ax.axvline(32,color=C["grpo"],ls="--",lw=.8,alpha=.6)
    ax.set(xlim=(-5,57),ylim=(.325,.370),xticks=[0,32,52],yticks=[.33,.34,.35,.36,.37])
    ax.text(.03,.95,"6 synthetic tasks × 8 samples; y-axis zoomed",transform=ax.transAxes,va="top",fontsize=7.8,color=C["muted"])
    text(fig,.565,.205,"Step 32 selected; application test data played no role in selection.",8.5,C["muted"])

    panel(fig,.055,.065,.435,.103,C["blue_tint"],edge=C["blue_tint"])
    text(fig,.073,.145,"SFT: enough evidence to select the earlier checkpoint",9.6,C["sft"],"bold")
    text(fig,.073,.105,"Six later full epochs worsen validation. The training-loss\nstability criterion did not pass; early selection limits overfitting.",9.0,
         linespacing=1.5)
    panel(fig,.510,.065,.435,.103,C["orange_tint"],edge=C["orange_tint"])
    text(fig,.528,.145,"GRPO: useful checkpoint; convergence remains unproven",9.6,C["bad"],"bold")
    text(fig,.528,.105,"Budget stop at 52 updates, before the planned minimum of 64.\nOnly three fixed validation checks; the last reward fell.",9.0,
         linespacing=1.5)
    text(fig,.055,.035,"Sources: S1 / G1 training results; S3 monitoring; G3 step metrics; G4 validation. SFT uses full epochs 0–10 only.",7.3,C["muted"])
    return fig


def results_page(data):
    fig=base_page(3,"Transfer to ten application datasets",
                  "All 8,126 test rows per model · identical inputs and generation seeds · lower NMSE is better.")
    cells=["original","cookbook_sft","sft_grpo"]
    labels=["ORIGINAL QWEN3-14B","NUMBER COOKBOOK SFT","SFT + GRPO · STEP 32"]
    colors=[C["base"],C["sft"],C["grpo"]]
    means=[data["evaluation"]["cells"][c]["all_tasks"]["mean_selected_nmse"] for c in cells]
    for x,label,value,color in zip([.055,.36,.665],labels,means,colors,strict=True):
        panel(fig,x,.726,.280,.087,"white")
        text(fig,x+.016,.789,label,8.3,color,"bold")
        text(fig,x+.016,.751,f"{value:.4f}",21,color,"bold")
        text(fig,x+.130,.750,"mean NMSE",9,C["muted"])

    names={"wine":"Wine Quality","yacht":"Yacht","building":"Building","auto":"Auto MPG",
           "abalone":"Abalone","power":"Power Plant","forest":"Forest Fires*","appliances":"Appliances",
           "traffic":"Traffic","co2":"CO₂"}
    tasks=data["evaluation"]["cells"]["original"]["tasks"]
    values={c:[t["selected_test"]["nmse"] for t in data["evaluation"]["cells"][c]["tasks"]] for c in cells}
    panel(fig,.055,.274,.563,.421,"white",radius=.008)
    panel(fig,.519,.274,.099,.421,C["green_tint"],edge=C["green_tint"],radius=.008)
    headings=[(.071,"Dataset","left"),(.302,"Test n","right"),(.400,"Original","right"),(.490,"SFT","right"),(.600,"GRPO","right")]
    for x,label,ha in headings:
        text(fig,x,.666,label,9.2,C["muted"],"bold",ha=ha)
    for i,task in enumerate(tasks):
        y=.615-i*.035
        if i%2:
            fig.add_artist(plt.Rectangle((.056,y-.0175),.561,.035,transform=fig.transFigure,
                                         facecolor=C["paper"],alpha=.62,edgecolor="none",zorder=-1))
        text(fig,.071,y,names[task["source_task"]],10)
        text(fig,.302,y,f"{task['n_test']:,}",9.4,C["muted"],ha="right")
        minimum=min(values[c][i] for c in cells)
        for x,c in zip([.400,.490,.600],cells,strict=True):
            value=values[c][i]
            is_best=np.isclose(value,minimum,rtol=1e-6,atol=1e-9)
            text(fig,x,y,f"{value:.4f}",10,C["grpo"] if c=="sft_grpo" else C["ink"],
                 "bold" if is_best else "normal",ha="right")
    panel(fig,.055,.220,.563,.043,C["ink"],edge=C["ink"],radius=.006)
    text(fig,.071,.241,"Equal-weight mean",10,"white","bold")
    for x,value in zip([.400,.490,.600],means,strict=True):
        text(fig,x,.241,f"{value:.4f}",10,"white","bold",ha="right")

    text(fig,.805,.679,"GRPO vs SFT",11,weight="bold",ha="center")
    text(fig,.805,.653,"NMSE reduction (%)",9,C["muted"],ha="center")
    ax=fig.add_axes([.708,.2825,.230,.350])
    gains=100*(1-np.array(values['sft_grpo'])/np.array(values['cookbook_sft']))
    gains[np.abs(gains)<1e-4]=0
    ax.set_facecolor(C["paper"])
    ax.axvline(0,color=C["ink"],lw=.8)
    ax.barh(np.arange(10),gains,height=.52,color=[C["grpo"] if x>=0 else C["bad"] for x in gains],zorder=3)
    for i,gain in enumerate(gains):
        ax.text(gain+(2 if gain>=0 else -2),i,f"{gain:+.1f}" if gain else "0.0",va="center",
                ha="left" if gain>=0 else "right",fontsize=8.6,color=C["grpo"] if gain>=0 else C["bad"])
    ax.set(ylim=(9.5,-.5),xlim=(-44,88),yticks=[],xticks=[-25,0,25,50,75])
    ax.tick_params(axis="x",labelsize=8,length=3)
    ax.spines[['left','top','right']].set_visible(False)
    ax.grid(axis="x",color=C["grid"],lw=.65,zorder=0)
    text(fig,.708,.241,"← Worse",8.5,C["bad"])
    text(fig,.938,.241,"Better →",8.5,C["grpo"],ha="right")

    delta_sft=100*(1-means[2]/means[1])
    delta_base=100*(1-means[2]/means[0])
    text(fig,.055,.189,f"GRPO: {delta_sft:.1f}% lower mean NMSE than SFT; {delta_base:.1f}% lower than the original model.",12,C["grpo"],"bold")
    text(fig,.055,.154,"Gains are uneven: 4 datasets improve, 4 worsen, 2 are numerically tied versus SFT. Bold table entries mark the lowest error.",8.6,C["muted"])
    text(fig,.055,.122,"Protocol: 144 fitting rows/task; generate 8 formulas; fit coefficients on fitting rows; validation selects one; test every frozen test row.",8.6,C["muted"])
    text(fig,.055,.094,"Metric: test MSE / fitting-target variance (normalized floor 10⁻¹²); mean weights datasets equally. *Forest target remains log1p(area).",8.6,C["muted"])
    text(fig,.055,.066,"Scope: one run per training stage; matched generation seeds per task; no repeated-run uncertainty estimate. Evaluation data are separate from GRPO training.",8.3,C["muted"])
    text(fig,.055,.035,"Source: E1 comparison.json; E2 verification.json. Full-precision results and data provenance accompany this PDF.",7.4,C["muted"])
    return fig


def write_csv(path, rows, fields):
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--runs-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    sft=args.runs_root/'number-cookbook-convergence-20261212/14b'
    grpo=args.runs_root/'symbolic-regression-sft-grpo-14b-20261213/run-14b/training/sft_grpo'
    evaluation=args.runs_root/'real-data-eval-14b-20261213/report'
    sources={"S1":sft/'training_result.json',"S2":sft/'training_config.json',"S3":sft/'monitoring.jsonl',
             "G1":grpo/'training_result.json',"G2":grpo/'training_config.json',"G3":grpo/'step_metrics.jsonl',
             "G4":grpo/'validation_history.jsonl',"E1":evaluation/'comparison.json',"E2":evaluation/'verification.json'}
    data={"sft_result":read_json(sources['S1']),"sft_monitor":read_jsonl(sources['S3']),
          "grpo_result":read_json(sources['G1']),"grpo_steps":read_jsonl(sources['G3']),
          "grpo_validation":read_jsonl(sources['G4']),"evaluation":read_json(sources['E1'])}
    assert data['sft_result']['selected_best_step']==256 and data['sft_result']['steps']==640
    assert data['grpo_result']['optimizer_steps']==52 and data['grpo_result']['best_step']==32
    assert not data['grpo_result']['convergence_claim']
    assert len(data['sft_monitor'])==11 and len(data['grpo_validation'])==3
    for summary in data['evaluation']['cells'].values():
        assert len(summary['tasks'])==10 and sum(t['n_test'] for t in summary['tasks'])==8126
        assert summary['all_tasks']['selected_tasks_with_test_metrics']==10
    output=args.output/'Qwen3-14B_SFT_GRPO_Study.pdf'
    with PdfPages(output,metadata={"Title":"Qwen3-14B: SFT, GRPO, and real-data transfer", "Author":"sykim777 research workspace", "Subject":"Recorded training protocols, curves, and evaluation", "Keywords":"Qwen3-14B, Number Cookbook, SFT, GRPO, symbolic regression"}) as pdf:
        for number,builder in enumerate([setup_page,curves_page,results_page],start=1):
            fig=builder(data)
            pdf.savefig(fig)
            fig.savefig(args.output/f'page-{number}.png',dpi=170)
            plt.close(fig)
    write_csv(args.output/'sft_epoch_curves.csv',data['sft_monitor'],['step','epoch','train_probe_loss','validation_loss','validation_accuracy'])
    write_csv(args.output/'grpo_step_curves.csv',[r for r in data['grpo_steps'] if 'loss' in r],['step','loss','grad_norm','reward','reward_std'])
    write_csv(args.output/'grpo_validation_curves.csv',data['grpo_validation'],['step','mean_all8_valid_reward','selected_best_step'])
    (args.output/'evaluation_comparison.csv').write_bytes((evaluation/'comparison.csv').read_bytes())
    manifest={"created_at_utc":datetime.now(timezone.utc).isoformat(),"pages":3,  # noqa: UP017 -- standalone renderer supports Python 3.10
              "pdf_sha256":hashlib.sha256(output.read_bytes()).hexdigest(),
              "source_path_root":"--runs-root",
              "source_files":{key:{"path":str(path.relative_to(args.runs_root)),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()} for key,path in sources.items()},
              "builder_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "interpretation":"SFT supports checkpoint selection after observed validation deterioration; GRPO convergence is not established by a 52-step budget-limited run.",
              "plotting":"All 11 complete-epoch SFT monitoring points; 52 logged GRPO losses; 13 fresh-rollout rewards; all three fixed GRPO validation points. No data are interpolated beyond connecting recorded points. GRPO loss includes a labeled trailing 4-step mean."}
    (args.output/'sources.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({"pdf":str(output),"bytes":output.stat().st_size,"pages":3}))  # noqa: T201


if __name__=='__main__':
    main()
