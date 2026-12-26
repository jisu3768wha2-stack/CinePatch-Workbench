"""Independent verification. Re-decode both videos and compare all samples outside tracked rectangles."""
import hashlib
import json
from pathlib import Path
import av
import cv2 as cv
import numpy as np
from io_v4 import extract_planes_10bit
from v9_core import save_report


def audio_payloads(file):
    with av.open(str(file)) as c:
        hashes={s.index:hashlib.sha256() for s in c.streams.audio}
        if hashes:
            for pkt in c.demux(*list(c.streams.audio)):
                if pkt.size:
                    hashes[pkt.stream.index].update(bytes(pkt))
        return [v.hexdigest() for v in hashes.values()]


def video(file):
    with av.open(str(file)) as c:
        v=c.streams.video[0]
        v.thread_type='AUTO'
        for frame in c.decode(v):
            yield frame


def verify(master,result):
    path=Path(result)
    audit=json.loads(Path(str(path)+'.audit.json').read_text(encoding='utf8'))
    if not audit['native_roi'] or audit['codec']!='lossless':
        raise ValueError('逐样本原片核验仅适用于原尺寸 420 FFV1 局部合成')
    totals=[0]*3
    changed=[0]*3
    bad=[]
    n=0
    worst=0
    for i,(src,dst) in enumerate(zip(video(master),video(path),strict=True)):
        n+=1
        if (src.width,src.height)!=(dst.width,dst.height):
            raise ValueError('分辨率不匹配')
        if not i:
            t0=src.time
            t1=dst.time
        worst=max(worst,abs((src.time-t0)-(dst.time-t1)))
        regions=[tr['roi'] for tr in audit['tracks'] if any(a<=i<=b for a,b,_ in tr['spans'])]
        for j,(a,b) in enumerate(zip(extract_planes_10bit(src),extract_planes_10bit(dst))):
            diff=cv.absdiff(a,b)
            s=1 if j==0 else 2
            # Merge the intervals per horizontal band before counting.
            edges=sorted({0,diff.shape[0]}|{z//s for x,y,w,h in regions for z in (y,y+h)})
            covered=0
            for top,bottom in zip(edges,edges[1:]):
                stop=0
                for x,y,w,h in sorted(regions):
                    if y<=s*top<y+h:
                        x0=max(stop,x//s)
                        stop=max(stop,(x+w)//s)
                        covered+=(stop-x0)*(bottom-top)
                        diff[top:bottom,x0:stop]=0
            totals[j]+=diff.size-covered
            count=cv.countNonZero(diff)
            changed[j]+=count
            if count and (not bad or bad[-1]!=i):
                bad.append(i)
    audio=audio_payloads(master)==audio_payloads(path)
    report=dict(frames=n,checked_yuv=totals,changed_yuv=changed,frames_changed=bad,
                audio_payloads_equal=audio,max_relative_pts_error_ms=round(worst*1000,4),
                ok=not bad and audio and n==audit['frames'] and worst<=.0011)
    save_report(str(path)+'.verify.json',report)
    return report


if __name__=='__main__':
    import sys
    result=verify(*sys.argv[1:])
    print(json.dumps(result,ensure_ascii=False))
    sys.exit(0 if result['ok'] else 2)

