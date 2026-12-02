"""Remaining report figures from local observations and archived results.

Run from any directory with system Python:
  python3 report/figures/make_remaining_figures.py

First generate timing_example.npz with make_timing_inputs.py (pipeline venv)
and data_hubness.pdf with make_hubness_figure.py (system Python).
No recognition settings or reserved test results are selected by this script.
"""
import csv
import json
import sys
import io
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patheffects as effects
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent
sys.path.insert(0, str(OUT))
import make_stage2_figures as shared

NATIVE = ROOT / "research/data/work/reconstruction_2x4l4_v1/inputs/native"
BANK = ROOT / "research/data/work/frozen_bank_v2/takes"
CACHE = ROOT / "research/experiments/bank_v2_experiments/cache_ref19"
MEDIA = ROOT / "presentation/pitch/media"
EXTERNAL = ROOT / "research/data/work/external_queries_v2"
BLUE, ORANGE, TEAL, RED, INK, GREY = "#2f62d0", "#e07a2e", "#159c86", "#c5463d", "#252b35", "#99a1ae"
SOURCES = {}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": INK, "text.color": INK})


def save(fig, name, **source):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=.07)
    fig.savefig(OUT / f"{name}.png", dpi=160, bbox_inches="tight", pad_inches=.07)
    SOURCES[name] = source
    plt.close(fig)


def native_file(take, view="front"):
    plan = ROOT / f"research/data/work/reconstruction_2x4l4_v1/plans/{take}.json"
    key = json.loads(plan.read_text())["mapping"][view] if plan.exists() else f"{view}/{take}"
    return NATIVE / f"{key}.npz"


def load_pose(path):
    with np.load(path, allow_pickle=False) as z:
        kp, score = z["kp"].astype(float), z["score"]
        body = score[:, [5, 6, 7, 8, 9, 10]]
        positive = body[np.isfinite(body) & (body > 0)]
        threshold = .25 * np.percentile(positive, 95) if len(positive) else np.inf
        valid = (score > threshold) & np.isfinite(kp).all(-1)
        valid &= (kp >= 0).all(-1) & (kp < z["wh"]).all(-1)
        P = np.where(valid[..., None], kp, np.nan)
        return P, z["source_frame_indices"].copy(), z["timestamps"].copy()


def activity_frame(q):
    wrists = q[:, [9, 10]]
    rest = np.nanmedian(np.concatenate([wrists[:2], wrists[-2:]]), axis=0)
    movement = np.nanmax(np.linalg.norm(wrists - rest, axis=-1), axis=1)
    assert np.isfinite(movement).any()
    return int(np.nanargmax(movement))


def failures():
    fig, axes = plt.subplots(1, 4, figsize=(7, 2.2))
    for ax, view, frame, label in zip(axes, ["front","left","front","left"], [58,58,59,59],
                                    ["(a) Front, frame 58","(b) Left, frame 58",
                                     "(c) Front, frame 59","(d) Left, frame 59"]):
        file = MEDIA / f"fail_{view}_{frame}.jpg"
        ax.imshow(Image.open(file))
        ax.set_title(label, fontsize=8)
        ax.axis("off")
    fig.tight_layout(w_pad=.5)
    save(fig, "lit_pose_failures", take="010495", frames=[58,59],
         source="presentation/pitch/media/fail_{front,left}_{58,59}.jpg",
         note="Observed camera disagreement on a blurred hand; not four independently verified failure categories.")


def video_file(take, view="front"):
    rows = csv.DictReader((ROOT / "research/reimplementation/data/splits.csv").open())
    row = next(r for r in rows if r["video_id"] == take and r["view"] == view)
    archive, member = row["source"].split("::", 1)
    archive = ROOT / archive
    unpacked = archive.with_suffix("") / member
    if unpacked.is_file():
        return unpacked
    target = Path(tempfile.gettempdir()) / "report-frame-cache" / f"{take}-{view}.mp4"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with zipfile.ZipFile(archive) as z, z.open(member) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    assert target.stat().st_size > 0
    return target


def source_image(video, frame, pose_path):
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select='eq(n,{frame})'",
         "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1"],
        check=True, capture_output=True)
    image = Image.open(io.BytesIO(result.stdout)).convert("RGB")
    with np.load(pose_path, allow_pickle=False) as z:
        assert image.size == tuple(z["wh"].astype(int)), (video, image.size, z["wh"])
    return image


def crop_limits(points, joints, image, aspect=.9, pad=.12):
    values = points[np.asarray(joints)]
    values = values[np.isfinite(values).all(1)]
    assert len(values) >= 2, "Insufficient observed joints for crop"
    if 0 in joints and np.isfinite(points[[0,5,6]]).all():
        width = np.linalg.norm(points[5]-points[6])
        values = np.vstack([values, points[0]-[0,.55*width]])
    lo, hi = values.min(0), values.max(0)
    centre = (lo + hi) / 2
    span = max(float(np.max(hi-lo)), .025*max(image.size))
    width = max(float(hi[0]-lo[0]), span*.5) * (1 + 2*pad)
    height = max(float(hi[1]-lo[1]), span*.5) * (1 + 2*pad)
    width = max(width, height*aspect)
    height = width/aspect
    return (centre[0]-width/2, centre[0]+width/2,
            centre[1]+height/2, centre[1]-height/2)


def overlay(ax, image, pose, limits, body=BLUE, hand=ORANGE, width=1.1,
            hand_only=None, selected=None):
    ax.imshow(image)
    edges = (shared.BODY_EDGES + [(h+a,h+b) for h in [91,112] for a,b in shared.HAND_LOCAL]
             if hand_only is None else [(hand_only+a,hand_only+b) for a,b in shared.HAND_LOCAL])
    for a,b in edges:
        if np.isfinite(pose[[a,b]]).all():
            colour = body if a < 91 else hand
            line, = ax.plot(*pose[[a,b]].T, color=colour, lw=width, alpha=.95)
            line.set_path_effects([effects.Stroke(linewidth=width+.8, foreground="white", alpha=.6),
                                   effects.Normal()])
    if selected is not None:
        pts = pose[np.asarray(selected)]
        good = np.isfinite(pts).all(1)
        ax.scatter(*pts[good].T, color=hand if hand_only else body,
                   edgecolor="white", linewidth=.3, s=12, zorder=4)
    ax.set_xlim(limits[:2])
    ax.set_ylim(limits[2:])
    ax.set_aspect("equal")
    ax.axis("off")


def external_variants():
    meta = json.loads((EXTERNAL/"selection.json").read_text())["queries"]
    csvrows = list(csv.DictReader((ROOT/"research/reimplementation/data/splits.csv").open()))
    row = next(r for r in csvrows if r["gloss"]=="Mùa hè" and r["view"]=="front"
               and native_file(r["video_id"]).exists())
    candidates = [("VSL400", native_file(row["video_id"]), row["video_id"],
                   video_file(row["video_id"]))]
    for region,label in [("B","QIPEDC North"),("T","QIPEDC Central"),("N","QIPEDC South")]:
        r = next(r for r in meta if r["label"]=="Mùa hè" and r["source"]=="qipedc"
                 and r["region_code"]==region)
        candidates.append((label, EXTERNAL/"native"/f"{r['query_id']}.npz",
                           r["query_id"], EXTERNAL/"videos"/f"{r['query_id']}.mp4"))
    r = next(r for r in meta if r["label"]=="Mùa hè" and r["source"]=="viesign")
    candidates.append(("VieSign", EXTERNAL/"native"/f"{r['query_id']}.npz",
                       r["query_id"], EXTERNAL/"videos"/f"{r['query_id']}.mp4"))
    fig,axes = plt.subplots(2,5,figsize=(7.2,4.2))
    frames_used = {}
    joints = [0,5,6,7,8,9,10,11,12]+list(range(91,133))
    for col,(title,file,identifier,video) in enumerate(candidates):
        raw,frames,_ = load_pose(file)
        q = shared.normalise2d(raw)
        wrists = q[:,[9,10]]
        rest = np.nanmedian(np.concatenate([wrists[:2],wrists[-2:]]),axis=0)
        active = np.flatnonzero(np.nanmax(np.linalg.norm(wrists-rest,axis=-1),axis=1)>.25)
        a,b = (int(active[0]),int(active[-1])) if len(active)>3 else (0,len(q)-1)
        chosen = [int(a+(b-a)*p) for p in [.35,.65]]
        frames_used[identifier] = [int(frames[k]) for k in chosen]
        for rr,k in enumerate(chosen):
            image = source_image(video,int(frames[k]),file)
            limits = crop_limits(raw[k],joints,image,aspect=.85,pad=.08)
            overlay(axes[rr,col],image,raw[k],limits,width=.75)
            if rr==0:
                axes[rr,col].set_title(title,fontsize=7.5,pad=5)
    fig.subplots_adjust(left=.01,right=.99,wspace=.035,hspace=.035,top=.94,bottom=.01)
    save(fig,"data_external_variants",label="Mùa hè",frames=frames_used,
         rendering="Source RGB frames with native-pixel skeleton overlays",
         note="Two frames per clip; rows are not temporal correspondences. B=North, T=Central, N=South. Sign equivalence unverified.")


def timing():
    z=np.load(OUT/"timing_example.npz")
    p,_,_=load_pose(native_file("001090"))
    d=np.linalg.norm(np.diff(p,axis=0),axis=-1)
    n=len(d)
    neighbours=np.nanmedian(np.stack([d[i:n-4+i] for i in [0,1,3,4]]),axis=0)
    cur=d[2:n-2]
    valid=np.isfinite(cur)&np.isfinite(neighbours)&(neighbours>3)
    ratio=np.where(valid,cur/np.maximum(neighbours,1e-6),np.nan)
    values=np.nanmedian(np.where(valid.sum(1,keepdims=True)>=3,ratio,np.nan),axis=1)
    phase=np.array([np.nanmedian(values[np.arange(2,n-2)%5==i]) for i in range(5)])
    assert np.isfinite(phase).all()
    fig,axes=plt.subplots(1,3,figsize=(7,2.5))
    colour=[GREY]*5;colour[int(phase.argmax())]=ORANGE
    axes[0].bar(range(5),phase,color=colour)
    axes[0].axhline(1,color=INK,ls="--",lw=.8)
    axes[0].set_xticks(range(5))
    axes[0].set_xlabel("Interval index modulo 5")
    axes[0].set_ylabel("Displacement / local median")
    axes[0].set_title("(a) Frame intervals")
    for view,col in [("front",BLUE),("left",ORANGE)]:
        signal=z[f"{view}_flow"][:,:4].mean(1)
        axes[1].plot(np.arange(len(signal))+.5,signal,label=view,color=col,lw=1.2)
    axes[1].set_xlabel("Native frame interval");axes[1].set_ylabel("RGB flow magnitude")
    axes[1].set_title("(b) RGB flow")
    axes[1].legend(frameon=False,fontsize=7)
    curve=z["curve"];lag=float(z["best_lag"])
    axes[2].plot(curve[:,0],curve[:,1],color=TEAL)
    axes[2].axvline(lag,color=ORANGE,ls="--",lw=1)
    axes[2].set_xlabel("Lag (frames)")
    axes[2].set_ylabel("Correlation")
    axes[2].set_title(f"(c) Lag {lag:+.1f}")
    fig.tight_layout(w_pad=.8)
    save(fig,"data_timing",take="001090",period_five_ratios=phase.tolist(),
         best_lag_native_frames=lag,ncc=float(np.nanmax(curve[:,1])),
         note="Displacement and RGB flow are observed; a 30 Hz capture history remains inferred. Native-frame NCC peak is not independent proof of synchronisation.")


def calibration():
    z=np.load(BANK/"001090/fusion_trajectories.npz")
    X=z["front__current_rts"].copy();raw=z["current_raw"].copy()
    raw[~z["current_raw_valid"]]=np.nan
    time=z["front__times"]-z["front__times"][0]
    width=np.nanmedian(np.linalg.norm(X[:,5]-X[:,6],axis=1))
    k=int(np.nanargmin(np.nanmean(X[:,[9,10],1],axis=1)))
    centres=np.array([-r.T@t for r,t in zip(z["R"],z["t"])])
    bones=[(5,6),(5,7),(6,8),(7,9),(8,10)]
    rl=np.array([np.linalg.norm(raw[:,a]-raw[:,b],axis=1)/width for a,b in bones])
    fl=np.array([np.linalg.norm(X[:,a]-X[:,b],axis=1)/width for a,b in bones])
    fig,axes=plt.subplots(1,3,figsize=(7,2.8),gridspec_kw={"width_ratios":[1,1.2,1]})
    ax=axes[0]
    for a,b in shared.BODY_EDGES:
        if np.isfinite(X[k,[a,b]]).all():ax.plot(X[k,[a,b],0],X[k,[a,b],2],color=BLUE,lw=1)
    for v,(c,r,label) in enumerate(zip(centres,z["R"],["F","L","R"])):
        direction=r.T@np.array([0,0,1.])
        ax.scatter(c[0],c[2],s=30,color=INK)
        ax.annotate(label,xy=(c[0],c[2]),xytext=(4,5),textcoords="offset points",fontsize=8)
        ax.arrow(c[0],c[2],direction[0]*.12,direction[2]*.12,head_width=.025,color=INK,length_includes_head=True)
    ax.set_aspect("equal");ax.invert_yaxis()
    ax.set_xlabel("Rig x (arbitrary units)");ax.set_ylabel("Rig depth")
    ax.set_title("(a) Camera rig")
    for name,inds,col in [("upper arm",[1,2],TEAL),("forearm",[3,4],ORANGE)]:
        rr=np.nanmean(rl[inds],axis=0);ff=np.nanmean(fl[inds],axis=0)
        axes[1].scatter(time,rr,s=5,color=col,alpha=.3)
        axes[1].plot(time,ff,color=col,lw=1.3,label=name)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Length / shoulder width")
    axes[1].set_title("(b) Bone lengths")
    axes[1].legend(frameon=False,fontsize=7)
    cv=lambda a:np.nanstd(a,axis=1)/np.nanmean(a,axis=1)
    pos=np.arange(len(bones))
    axes[2].bar(pos-.18,cv(rl),width=.36,color=GREY,label="raw")
    axes[2].bar(pos+.18,cv(fl),width=.36,color=BLUE,label="EKF/RTS")
    axes[2].set_xticks(pos,["shoulder","L upper","R upper","L fore","R fore"],rotation=55,ha="right",fontsize=6.7)
    axes[2].set_ylabel("Length CV")
    axes[2].set_title("(c) Length variation")
    axes[2].legend(frameon=False,fontsize=7)
    fig.tight_layout(w_pad=.9)
    save(fig,"stage1_calibration",take="001090",frame=k,
         raw_bone_cv=cv(rl).tolist(),filtered_bone_cv=cv(fl).tolist(),
         note="Final camera fit and raw-triangulation versus filtered trajectories. Not an isolated ablation of the bone prior.")


def descriptor():
    file = native_file("001090")
    raw,frames,times = load_pose(file)
    q = shared.normalise2d(raw)
    k = activity_frame(q)
    image = source_image(video_file("001090"),int(frames[k]),file)
    points = raw[k]
    active = 112 if np.nanstd(q[:,10])>=np.nanstd(q[:,9]) else 91
    inactive = 91 if active==112 else 112
    fig = plt.figure(figsize=(7.2,3.7))
    gs = fig.add_gridspec(2,3,height_ratios=[6,1],hspace=.07)
    joints = [0,5,6,7,8,9,10]+list(range(91,133))
    trajectory = [5,6,7,8,9,10]+[h+i for h in [91,112] for i in shared.TIPS]
    axes = [fig.add_subplot(gs[0,i]) for i in range(3)]
    limits = crop_limits(points,joints,image,aspect=.86,pad=.10)
    overlay(axes[0],image,points,limits,body=BLUE,hand="#b4b8c2",
            width=1.1,selected=trajectory)
    hand_limits = crop_limits(points,range(active,active+21),image,aspect=1,pad=.2)
    selected = [active+i for i in shared.BASES+shared.TIPS]
    overlay(axes[1],image,points,hand_limits,hand_only=active,selected=selected,width=1.3)
    inset = axes[1].inset_axes([.67,.01,.32,.32])
    other = crop_limits(points,range(inactive,inactive+21),image,aspect=1,pad=.2)
    overlay(inset,image,points,other,hand_only=inactive,
            selected=[inactive+i for i in shared.BASES+shared.TIPS],width=.8)
    inset.patch.set_edgecolor("white")
    inset.patch.set_linewidth(1)
    velocity_limits = crop_limits(points,[5,6,7,8,9,10]+list(range(91,133)),image,aspect=.86,pad=.13)
    overlay(axes[2],image,points,velocity_limits,body="#b4b8c2",hand="#b4b8c2",width=1)
    prev = max(k-2,0)
    for j in [9,10]:
        if np.isfinite(raw[[prev,k],j]).all():
            delta = (points[j]-raw[prev,j])*3
            axes[2].annotate("",xy=points[j]+delta,xytext=points[j],
                            arrowprops=dict(arrowstyle="-|>",color=TEAL,lw=2))
    for ax,title in zip(axes,["(a) Trajectory","(b) Handshape","(c) Velocity"]):
        ax.set_anchor("N")
        ax.set_title(title,fontsize=8.5,pad=5)
    ax = fig.add_subplot(gs[1,:])
    ax.axis("off")
    for start,size,col,label in [(0,32,BLUE,"32"),(32,40,ORANGE,"40"),(72,4,TEAL,"4")]:
        ax.add_patch(Rectangle((start,0),size,.7,facecolor=col,edgecolor="white",lw=1))
        ax.text(start+size/2,.35,label,ha="center",va="center",color="white",fontsize=8)
    ax.set_xlim(0,76);ax.set_ylim(-.1,.9)
    fig.subplots_adjust(left=.01,right=.99,top=.92,bottom=.03,wspace=.08)
    save(fig,"stage2_channels",take="001090",frame=int(frames[k]),dimensions=[32,40,4],
         rendering="Source RGB frame with native-pixel overlays; active-hand zoom and other-hand inset",
         note="Markers identify descriptor joints; root subtraction and palm scaling are computed features, not image warps. Velocity arrows show 3x two-frame displacements.")


def failure_example():
    record = json.loads((ROOT/"research/experiments/bank_v2_experiments/error_ref19.json").read_text())
    r = next(r for r in record["k"]["1"]["rows"] if r["truth"]=="Tháng năm" and
             r["pred"]=="Tháng tư" and r.get("blame")=="shape")
    rows = json.loads((CACHE/"takes.json").read_text())
    db = np.load(CACHE/"L_columns.npy")
    qt = rows[r["take"]]["take"]
    tt = rows[int(db[r["winner_col"]])]["take"]
    assert qt=="011679" and tt=="019635" and r["rank"]==2
    qfile,tfile = native_file(qt),native_file(tt)
    q,qframes,_ = load_pose(qfile)
    t,tframes,_ = load_pose(tfile)
    qi = activity_frame(shared.normalise2d(q))
    ti = activity_frame(shared.normalise2d(t))
    assert int(qframes[qi])==30 and int(tframes[ti])==31
    hand = 112 if np.nanstd(q[:,10])>=np.nanstd(q[:,9]) else 91
    fig,axes = plt.subplots(2,2,figsize=(6.5,5.2),gridspec_kw={"height_ratios":[1.2,1]})
    ids = [0,5,6,7,8,9,10]+list(range(91,133))
    for col,(take,file,pose,frame,title,colour) in enumerate([
        (qt,qfile,q[qi],int(qframes[qi]),"(a) Query: May",BLUE),
        (tt,tfile,t[ti],int(tframes[ti]),"(b) Match: April",RED)]):
        image = source_image(video_file(take),frame,file)
        top = crop_limits(pose,ids,image,aspect=1.05,pad=.10)
        overlay(axes[0,col],image,pose,top,body=colour,hand=ORANGE,width=1.2)
        axes[0,col].set_title(title,fontsize=8.5,pad=5)
        detail = crop_limits(pose,range(hand,hand+21),image,aspect=1.25,pad=.24)
        overlay(axes[1,col],image,pose,detail,body=colour,hand=colour,
                hand_only=hand,width=1.4,
                selected=[hand+i for i in shared.BASES+shared.TIPS])
        axes[1,col].set_title("(c) Query hand" if col==0 else "(d) Matched hand",
                              fontsize=8,pad=4)
    fig.subplots_adjust(left=.015,right=.985,top=.94,bottom=.015,wspace=.08,hspace=.17)
    save(fig,"abl_failure_case",query_take=qt,template_take=tt,query_row=r["take"],
         winner_column=r["winner_col"],query_frame=int(qframes[qi]),template_frame=int(tframes[ti]),
         yaw=float(np.load(CACHE/"yaw.npy")[0,r["take"]]),truth_rank=2,
         largest_adverse_channel=r["blame"],
         rendering="Original front RGB frames with native 2D pose overlays and hand close-ups",
         note="Displayed poses are native observations, not projected templates pasted onto images. Retrieval still uses the 3D projection; frames are illustrative, not learned DTW correspondences.")


def main():
    for fn in [failures,external_variants,timing,calibration,descriptor,failure_example]:
        fn()
        print("wrote",fn.__name__,flush=True)
    assert len(SOURCES)==6
    for name in SOURCES:
        assert (OUT/f"{name}.pdf").stat().st_size>1000
    (OUT/"remaining_figure_sources.json").write_text(json.dumps(SOURCES,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
