"""Local SDR patch compositor. Coordinates are normalized to the master frame."""
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess as sp
import tempfile
from fractions import Fraction
from pathlib import Path

import av
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
cv.setNumThreads(min(12, os.cpu_count() or 8))

def ffmpeg():
    # 1. Explicit override or bundled Windows / macOS binaries
    env_ff = os.getenv("FLOWPATCH_FFMPEG", "").strip()
    if env_ff and Path(env_ff).is_file():
        return env_ff
    cands = [
        ROOT / "runtime/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe",
        ROOT / "runtime/bin/ffmpeg.exe",
        ROOT / "runtime/bin/ffmpeg",
    ]
    for c in cands:
        if c.is_file():
            return str(c)
    # 2. Glob bundled imageio_ffmpeg binary (macOS arm64 / x86_64 / Linux / Windows)
    for pat in (
        "runtime/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*",
        "runtime/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-*",
    ):
        found = sorted(ROOT.glob(pat))
        for f in found:
            if f.is_file() and not f.name.endswith(".py"):
                return str(f)
    try:
        import imageio_ffmpeg
        p = imageio_ffmpeg.get_ffmpeg_exe()
        if p and Path(p).is_file():
            return str(p)
    except Exception:
        pass
    for sys_ff in (shutil.which("ffmpeg"), "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if sys_ff and Path(sys_ff).is_file():
            return str(sys_ff)
    raise FileNotFoundError("缺少随包的 FFmpeg，请完整解压或先在 Mac 上运行环境构建脚本。")

def ff(*args, **kwargs):
    return sp.Popen([ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", *map(str,args)],
                    creationflags=getattr(sp, "CREATE_NO_WINDOW", 0), **kwargs)

def capture(args):
    with ff(*args, stdout=sp.PIPE, stderr=sp.PIPE) as p:
        data, err = p.communicate()
        if p.returncode:
            raise ValueError(err.decode("utf8","replace"))
        return data

def info(path):
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        v.thread_type = "AUTO"
        gen = c.decode(v)
        f = next(gen)
        rate_f = float(v.average_rate or v.guessed_rate or 24)
        # Quick VFR probe on first 12 frames (costs <10ms)
        times = [float(f.time or 0)]
        for _ in range(11):
            nf = next(gen, None)
            if nf is None:
                break
            times.append(float(nf.time or 0))
        dts = [times[k + 1] - times[k] for k in range(len(times) - 1)]
        vfr = bool(len(dts) >= 2 and (max(dts) - min(dts)) > 0.003)
        duration = float(v.duration * v.time_base) if v.duration else (c.duration or 0) / av.time_base
        frames = int(v.frames) if v.frames else int(round(duration * rate_f))
        return dict(width=f.width, height=f.height, format=f.format.name, rate=str(v.average_rate or v.guessed_rate),
                    seconds=duration, frames=frames, start=float(f.time or 0), vfr=vfr,
                    sar=str(v.sample_aspect_ratio or 1), audio=len(c.streams.audio),
                    matrix=f.colorspace, primaries=f.color_primaries,
                    trc=f.color_trc, range=f.color_range, rotation=f.rotation)

def frame_at(path,t):
    with av.open(str(path)) as c:
        v=c.streams.video[0]
        c.seek(int(t/v.time_base)+(v.start_time or 0),stream=v)
        for f in c.decode(v):
            if (f.pts-(v.start_time or 0))*v.time_base+0.001>=t:
                return f.to_ndarray(format="bgr24")
    raise ValueError("当前时间超出可用画面。")

def sync(master,patch,start,end):
    from scipy.signal import correlate
    rate=8000
    def audio(path,where,duration):
        args=["-ss",where,"-i",path]
        if duration is not None: args+=["-t",duration]
        return np.frombuffer(capture(args+["-map","0:a:0","-ac",1,"-ar",rate,"-f","f32le","-"]),"<f4")
    b=audio(patch,0,None)
    win=min(1.,(end-start)*.35)
    offsets=[]
    if win<.15:raise ValueError("这段声音太短，请手动填写补丁起点。")
    for t in np.linspace(start,end-win,5):
        a=audio(master,t,win)
        if len(a)<800 or len(b)<len(a) or a.std()<.0007:continue
        a=a-a.mean()
        norm=np.r_[0,np.cumsum(b.astype(float)**2)]
        cor=correlate(b,a,"valid",method="fft")/np.sqrt(np.maximum(1e-14,(norm[len(a):]-norm[:-len(a)])*np.dot(a,a)))
        k=int(cor.argmax());peak=cor[k]
        cor[max(0,k-800):k+801]=0
        if peak>.27 and peak>cor.max()*1.25:
            offsets.append(k/rate-t)
    if len(offsets)<2 or np.max(np.abs(np.array(offsets)-np.median(offsets)))>.045:
        raise ValueError("没有找到一致的朗读声对齐点。请缩小主片区间，或手动填写补丁起点。")
    return max(0.,round(start+float(np.median(offsets)),4))

def prepare(project):
    project=Path(project).resolve()
    j=json.loads(project.read_text(encoding="utf-8-sig"))
    if j.get("version")!=1: raise ValueError("项目版本需要为 1。")
    def resolve(v):
        p=(project.parent/str(v)).resolve()
        if not p.is_file():raise ValueError("找不到素材 "+str(p))
        return str(p)
    j["master"]=resolve(j["master"])
    m=info(j["master"])
    allow_vfr = bool(j.get("allow_vfr", True))
    if (m["rotation"] or (not allow_vfr and abs(m["start"])>.001) or not re.fullmatch(r"yuv(420|422|444)p(10le|12le)?",m["format"])
        or m["trc"] in (16,18)): raise ValueError("主片需使用 SDR、无旋转标记、平面 YUV 8/10/12 位视频。")
    if not j.get("patches"):raise ValueError("请至少添加一个补丁。")
    for p in j["patches"]:p["file"]=resolve(p["file"])
    if j.get("preset"):raise ValueError("未知预设。")
    strict_color = bool(j.get("strict_color", False))
    for p in j["patches"]:
        pi=info(p["file"])
        if strict_color:
            for attr in ("trc","primaries","matrix"):
                if pi[attr]!=2 and m[attr]!=2 and pi[attr]!=m[attr]:raise ValueError("补丁与主片的色彩标记不同，请先统一色彩空间。")
        if pi["rotation"] or (strict_color and pi["range"] and m["range"] and pi["range"]!=m["range"]):raise ValueError("请统一素材旋转方向和视频亮度范围。")
        a,b=float(p["start"]),float(p["end"])
        if not (0<=a<b<=m["seconds"]+.001):raise ValueError("补丁的主片时间范围无效。")
        t=p.get("patch_start",0)
        t=sync(j["master"],p["file"],a,b) if t=="auto" else float(t)
        if not (t>=0 and t+b-a<=pi["seconds"]+.5/float(Fraction(pi["rate"]))):raise ValueError("补丁时长不足以覆盖选定的主片区间。")
        p.update(start=a,end=b,patch_start=t)
        if p.get("align","auto") not in ("auto","frame"):raise ValueError("align 需为 auto 或 frame。")
        if not 0<float(p.get("feather",16))<=256:raise ValueError("羽化宽度需在 0 到 256 像素之间。")
        keys=p["keys"]
        if not keys:raise ValueError("请标出需要替换的区域。")
        for k in keys:k["time"]=float(k["time"])
        times=[k["time"] for k in keys]
        if p.get("motion","keys") not in ("keys","track"):raise ValueError("motion 需为 keys 或 track。")
        if p.get("motion")=="track" and abs(times[0]-a)>.51/float(Fraction(m["rate"])):raise ValueError("自动跟踪的第一个关键帧需放在补丁的主片开始时间。")
        if not all(math.isfinite(t) for t in times) or any(t1>=t2 for t1,t2 in zip(times,times[1:])):raise ValueError("关键帧时间须按顺序且唯一。")
        count=len(keys[0]["points"])
        for k in keys:
            pts=np.asarray(k["points"],float)
            if pts.shape!=(count,2) or count<3 or not np.isfinite(pts).all() or pts.min()<0 or pts.max()>1:raise ValueError("每个关键帧需要相同数量的归一化多边形顶点。")
    return j,m

class Reader:
    def __init__(self,path):
        self.c=av.open(path);v=self.c.streams.video[0]
        self.origin=float((v.start_time or 0)*v.time_base)
        self.frames=self.c.decode(v);self.a=next(self.frames);self.b=next(self.frames,None)
    def get(self,t):
        while self.b and self.b.time-self.origin<=t:
            self.a=self.b;self.b=next(self.frames,None)
        if self.b and abs(self.b.time-self.origin-t)<abs(self.a.time-self.origin-t):return self.b
        return self.a

def planes(frame,copy=False):
    dtype=np.uint8 if frame.format.components[0].bits==8 else np.dtype("<u2")
    out=[]
    for p in frame.planes:
        a=np.frombuffer(p,dtype).reshape(p.height,-1)[:,:p.width]
        out.append(a.copy() if copy else a)
    return out

def small_luma(y):
    w=min(800,y.shape[1]);s=w/y.shape[1]
    img=cv.resize(y,(w,round(y.shape[0]*s)),interpolation=cv.INTER_AREA)
    return cv.normalize(img,None,0,255,cv.NORM_MINMAX,cv.CV_8U),s

def registration(source,patch):
    s,ss=small_luma(source);p,ps=small_luma(patch)
    sift=cv.SIFT_create(1700,contrastThreshold=.015)
    kp,dp=sift.detectAndCompute(p,None);ks,ds=sift.detectAndCompute(s,None)
    if dp is not None and ds is not None:
        pairs=[z[0] for z in cv.BFMatcher().knnMatch(dp,ds,k=2) if len(z)==2 and z[0].distance<.74*z[1].distance]
        if len(pairs)>=12:
            a=np.float32([kp[v.queryIdx].pt for v in pairs]);b=np.float32([ks[v.trainIdx].pt for v in pairs])
            mat,inliers=cv.estimateAffinePartial2D(a,b,ransacReprojThreshold=1.8)
            if mat is not None and inliers.sum()>=12 and inliers.mean()>.35:
                mat[:,:2]*=ps/ss;mat[:,2]/=ss
                return mat
    raise ValueError("共同画面特征不足。请检查时间对齐；同构图素材可选择“全画幅对应”。")

def points_at(p,t):
    keys=p["keys"];ts=[k["time"] for k in keys]
    i=int(np.searchsorted(ts,t));a=keys[max(0,i-1)];b=keys[min(i,len(keys)-1)]
    f=0 if a is b else (t-a["time"])/(b["time"]-a["time"])
    return np.asarray(a["points"])*(1-f)+np.asarray(b["points"])*f

def overlay(base,ref,donor,p,t,tracked=None,mat_override=None):
    src=planes(donor);h,w=ref.shape;ph,pw=src[0].shape
    if mat_override is not None:
        mat=np.array(mat_override,dtype=np.float64,copy=True)
    else:
        mat=registration(ref,src[0]) if p.get("align","auto")=="auto" else np.float64([[w/pw,0,0],[0,h/ph,0]])
    pts=np.rint((points_at(p,t) if tracked is None else tracked)*[w-1,h-1]).astype(np.int32)
    x,y,bw,bh=cv.boundingRect(pts)
    x,y=(x//4)*4,(y//4)*4
    right=min(w,(int(pts[:,0].max())//4+1)*4);bottom=min(h,(int(pts[:,1].max())//4+1)*4)
    bw,bh=right-x,bottom-y
    mask=np.zeros((bh+2,bw+2),np.uint8);cv.fillPoly(mask,[pts-[x-1,y-1]],1)
    alpha=np.minimum(1,cv.distanceTransform(mask,cv.DIST_L2,5)[1:-1,1:-1]/float(p.get("feather",16)))
    if not np.any(alpha>.05):raise ValueError("蒙版面积太小。")
    mat[:,2]-=(x,y)
    inv=cv.invertAffineTransform(mat)
    footprint=cv.transform((pts-[x,y]).astype(np.float32)[None],inv)[0]
    if np.any(footprint< -2) or np.any(footprint>[pw+1,ph+1]):raise ValueError("选区超出补丁可见范围，请缩小选区或调整区间。")
    do_color = bool(p.get("color_match", True))
    max_val = 1023.0 if base[0].dtype != np.uint8 else 255.0
    for s,b in zip(src,base):
        sy,sx=b.shape[0]/h,b.shape[1]/w
        sl=b[round(y*sy):round(bottom*sy),round(x*sx):round(right*sx)]
        if not sl.size:continue
        m=mat.copy();m[0]*=sx;m[1]*=sy;m[:,0]*=pw/s.shape[1];m[:,1]*=ph/s.shape[0]
        sz=(sl.shape[1],sl.shape[0])
        warped=cv.warpAffine(s,m,sz,flags=cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE).astype(np.float32)
        a=cv.resize(alpha,sz,interpolation=cv.INTER_AREA)
        if do_color:
            ring=(a>0.03)&(a<0.70)
            if ring.sum()>64:
                diff=warped[ring]-sl[ring].astype(np.float32)
                lim=max_val*0.08
                corr=float(np.clip(np.median(diff),-lim,lim))
                warped-=corr
        sl[:]=np.clip(np.rint(sl+(warped-sl)*a),0,max_val).astype(sl.dtype)

